"""ADR-0032 fitness checks: landing through pull requests and upstream-native maintenance.

Offline only: these tests read committed files (workflows, the ruleset snapshot, mise.toml,
.pre-commit-config.yaml). The live ruleset is compared with the snapshot by a read-only
`gh api` call outside pytest, because that needs the network.
"""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import textwrap
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
RULESET_SNAPSHOT = REPO_ROOT / ".github" / "rulesets" / "protect-main.json"

REQUIRED_CHECKS = frozenset(
    {
        "Quality, AST, Formal Risk & Manifest Gate",
        "Lockfile No-Downgrade & Compose Config Proof",
        "Secret Scan (gitleaks)",
        "Filesystem Vulnerability Scan (Trivy)",
        "Workflow Security Audit (zizmor)",
    }
)
GITHUB_ACTIONS_APP_ID = 15368
# Live fan-out is independent of the shard count sealed in each historical receipt.
CI_SHARDS = range(1, 11)
LOCK_PROOF_EVENTS = """contains(fromJSON('["pull_request","merge_group"]'), github.event_name)"""
FULL_SHA = re.compile(r"[0-9a-f]{40}")
USES_LINE = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<ref>[^\s#]+)(?:\s+#\s*(?P<comment>.*?))?\s*$")
USES_KEY = re.compile(r"\buses\s*:")
PRE_COMMIT_REV = re.compile(r"^\s*rev:\s*(?P<rev>\S+)(?:\s+#\s*(?:frozen:\s*)?(?P<tag>\S+))?")
# The hooks that test_pre_commit_hooks_are_sha_pinned_and_match_mise ties to a mise.toml minor.
MISE_PINNED_HOOKS = frozenset(
    {
        "https://github.com/astral-sh/ruff-pre-commit",
        "https://github.com/gitleaks/gitleaks",
        "https://github.com/zizmorcore/zizmor-pre-commit",
    }
)
# (workflow file, job id) -> the only write scopes that job may hold.
WRITE_GRANTS: dict[tuple[str, str], frozenset[str]] = {
    ("release.yml", "draft-release"): frozenset({"contents"}),
    ("dependabot-auto-merge.yml", "enable-auto-merge"): frozenset({"contents", "pull-requests"}),
    ("release.yml", "attest"): frozenset({"id-token", "attestations"}),
}
# (workflow file, job id, step name) -> the only step conditional a required job (or its upstream
# gate job) may carry. `!cancelled()` runs whenever `success()` would, and also after a failure.
REQUIRED_JOB_STEP_CONDITIONS: dict[tuple[str, str, str], str] = {
    ("_pytest-shard.yml", "pytest-shard", "Upload JUnit XML test report"): "${{ !cancelled() }}",
    ("ci.yml", "docs-governance-pytest", "Upload JUnit XML test report"): "${{ !cancelled() }}",
}


def _load_workflows() -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        # PyYAML follows YAML 1.1, where the bare key `on` loads as the boolean True.
        doc["on"] = doc.pop(True, doc.get("on"))
        docs[path.name] = doc
    return docs


def _triggers(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    on = doc["on"]
    if isinstance(on, str):
        return {on: {}}
    if isinstance(on, list):
        return {str(event): {} for event in on}
    return {str(event): (config or {}) for event, config in on.items()}


def test_ruleset_snapshot_states_the_landing_decision() -> None:
    from scripts.run_multi_runtime_convergence import resolve_unredirected_ruleset_snapshot

    snap_path, snap_err = resolve_unredirected_ruleset_snapshot(REPO_ROOT)
    assert snap_err is None and snap_path == RULESET_SNAPSHOT
    ruleset = json.loads(snap_path.read_text(encoding="utf-8"))
    assert ruleset["name"] == "protect-main"
    assert ruleset["target"] == "branch"
    assert ruleset["enforcement"] == "active"
    assert ruleset["bypass_actors"] == []
    assert ruleset["conditions"]["ref_name"]["include"] == ["refs/heads/main"]
    rules = {rule["type"]: rule.get("parameters", {}) for rule in ruleset["rules"]}
    assert {"deletion", "non_fast_forward", "pull_request", "required_status_checks"} <= set(rules)
    reviews = rules["pull_request"]
    assert reviews["required_approving_review_count"] == 0
    assert reviews["require_code_owner_review"] is False
    assert reviews["required_review_thread_resolution"] is True
    checks = rules["required_status_checks"]
    assert checks["strict_required_status_checks_policy"] is True
    assert checks["do_not_enforce_on_create"] is False
    contexts = [check["context"] for check in checks["required_status_checks"]]
    assert sorted(contexts) == sorted(REQUIRED_CHECKS)
    assert {check["integration_id"] for check in checks["required_status_checks"]} == {
        GITHUB_ACTIONS_APP_ID
    }


def _needed_job_ids(jobs: dict[str, Any], root_job_id: str) -> set[str]:
    seen: set[str] = set()
    stack = [root_job_id]
    while stack:
        jid = stack.pop()
        if jid in seen:
            continue
        seen.add(jid)
        needs = jobs[jid].get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        stack.extend(str(n) for n in needs)
    return seen


def test_required_checks_are_unfiltered_pull_request_jobs() -> None:
    workflows = _load_workflows()
    producers: dict[str, list[tuple[str, str]]] = {}
    for file_name, doc in workflows.items():
        for job_id, job in doc["jobs"].items():
            producers.setdefault(str(job.get("name", job_id)), []).append((file_name, job_id))
    step_conditions: dict[tuple[str, str, str], Any] = {}
    for context in sorted(REQUIRED_CHECKS):
        assert len(producers.get(context, [])) == 1, (context, producers.get(context))
        file_name, job_id = producers[context][0]
        triggers = _triggers(workflows[file_name])
        assert "pull_request" in triggers, (context, file_name)
        assert "pull_request_target" not in triggers, (context, file_name)
        pull_request = triggers["pull_request"]
        assert not set(pull_request) & {"paths", "paths-ignore", "branches-ignore", "types"}, (
            file_name,
            sorted(pull_request),
        )
        assert "main" in pull_request.get("branches", ["main"]), file_name
        wf_jobs = workflows[file_name]["jobs"]
        job = wf_jobs[job_id]
        if (file_name, job_id) == ("ci.yml", "sota-quality-and-safety-gate"):
            assert job.get("if") == "${{ always() }}"
            assert set(job.get("needs", [])) == {
                "change-scope",
                "fast-quality-gate",
                "types-and-dependencies",
                "formal-and-docs",
                "shell-and-units",
                *(f"pytest-shard-{idx}" for idx in CI_SHARDS),
                "safety-evals-and-containers",
                "docs-governance-pytest",
            }
            assert not {"strategy", "continue-on-error"} & set(job), (context, sorted(job))
        elif (file_name, job_id) == ("ci.yml", "pr-lock-and-compose-proof"):
            assert job.get("if") == LOCK_PROOF_EVENTS
            assert not {"needs", "strategy", "continue-on-error"} & set(job), (
                context,
                sorted(job),
            )
        else:
            assert not {"if", "needs", "strategy", "continue-on-error"} & set(job), (
                context,
                sorted(job),
            )
        for dep_id in sorted(_needed_job_ids(wf_jobs, job_id)):
            dep_job = wf_jobs[dep_id]
            assert "continue-on-error" not in dep_job, (file_name, dep_id)
            assert "strategy" not in dep_job, (file_name, dep_id)
            if "uses" in dep_job:
                callee_ref = str(dep_job["uses"])
                assert callee_ref.startswith(("$/", "./")), (file_name, dep_id, callee_ref)
                callee_file = Path(callee_ref.removeprefix("$/").removeprefix("./")).name
                callee_doc = workflows[callee_file]
                for callee_job_id, callee_job in callee_doc["jobs"].items():
                    assert "continue-on-error" not in callee_job, (callee_file, callee_job_id)
                    assert "strategy" not in callee_job, (callee_file, callee_job_id)
                    for index, step in enumerate(callee_job.get("steps", [])):
                        step_name = str(step.get("name", f"steps[{index}]"))
                        assert "continue-on-error" not in step, (
                            callee_file,
                            callee_job_id,
                            step_name,
                        )
                        if "if" in step:
                            step_conditions[(callee_file, callee_job_id, step_name)] = step["if"]
                continue
            for index, step in enumerate(dep_job.get("steps", [])):
                step_name = str(step.get("name", f"steps[{index}]"))
                assert "continue-on-error" not in step, (file_name, dep_id, step_name)
                if "if" in step:
                    step_conditions[(file_name, dep_id, step_name)] = step["if"]
    assert step_conditions == REQUIRED_JOB_STEP_CONDITIONS


def test_merge_groups_run_quality_security_and_docs() -> None:
    workflows = _load_workflows()
    for name in ("ci.yml", "security.yml", "docs.yml"):
        assert _triggers(workflows[name])["merge_group"] == {"types": ["checks_requested"]}, name

    # The gitleaks Action rejects merge_group before scanning. The CLI must scan the checked-out
    # history on every event, not just declare a successful required context for the queue.
    harden, checkout, scan = workflows["security.yml"]["jobs"]["gitleaks"]["steps"]
    assert str(harden.get("uses", "")).startswith("step-security/harden-runner@")
    assert "if" not in harden
    assert checkout["with"]["fetch-depth"] == 0
    assert scan["env"]["BASE_SHA"] == (
        "${{ github.event.pull_request.base.sha || github.event.merge_group.base_sha || "
        "github.event.before }}"
    )
    assert 'range="$BASE_SHA..HEAD"' in scan["run"] and 'range="--all HEAD"' in scan["run"]
    assert (
        '"$GITLEAKS_IMAGE" git --redact --config .gitleaks.toml --log-opts="-m $range"'
        in scan["run"]
    )

    # Exercise the actual range selection with docker replaced by an argv printer.
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash is not None
        sha = "a" * 40
        for event, base, expected in (
            ("push", sha, f"{sha}..HEAD"),
            ("pull_request", sha, f"{sha}..HEAD"),
            ("merge_group", sha, f"{sha}..HEAD"),
            ("push", "0" * 40, "--all HEAD"),
            ("workflow_dispatch", "", "--all HEAD"),
            ("schedule", "", "--all"),
            ("pull_request", "", None),
        ):
            proc = subprocess.run(
                [bash, "-eu", "-c", "docker() { printf '%s\\n' \"$@\"; }\n" + scan["run"]],
                env={
                    "PATH": os.environ["PATH"],
                    "GITHUB_EVENT_NAME": event,
                    "BASE_SHA": base,
                    "GITLEAKS_IMAGE": "offline",
                },
                capture_output=True,
                text=True,
            )
            if expected is None:
                assert proc.returncode != 0
            else:
                assert proc.returncode == 0, proc.stderr
                assert f"--log-opts=-m {expected}" in proc.stdout.splitlines()


def test_live_surface_policy_reads_pr_blobs_from_a_base_only_checkout() -> None:
    workflows = _load_workflows()
    file = "policy-gate.yml"
    assert {name for name, doc in workflows.items() if "pull_request_target" in _triggers(doc)} == {
        file
    }
    workflow = workflows[file]
    assert set(workflow) == {"name", "on", "permissions", "concurrency", "jobs"}
    assert workflow["name"] == "Live Surface Policy (base-anchored)"
    # A constant group would let one pull request's run replace another's pending run.
    assert workflow["concurrency"] == {
        "group": "live-surface-policy-${{ github.run_id }}",
        "cancel-in-progress": False,
    }
    assert _triggers(workflow) == {
        "pull_request_target": {
            "branches": ["main"],
            "types": ["opened", "synchronize", "reopened", "ready_for_review"],
        },
    }
    assert workflow["permissions"] == {}
    assert "secrets" not in json.dumps(workflow).lower()
    assert set(workflow["jobs"]) == {"policy"}
    job = workflow["jobs"]["policy"]
    assert set(job) == {"name", "runs-on", "timeout-minutes", "permissions", "steps"}
    assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == 10
    assert job["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert job["name"] == workflow["name"] and job["name"] not in REQUIRED_CHECKS
    harden, checkout, setup, uv, policy_test, evaluate = job["steps"]
    for step in (harden, checkout, setup, uv):
        assert set(step) == {"name", "uses", "with"}
    assert set(policy_test) == {"name", "run", "shell"} and policy_test["shell"] == "bash"
    assert set(evaluate) == {"name", "run", "env", "shell"} and evaluate["shell"] == "bash"
    # Each step keeps its owner/action at a full commit SHA, so a Dependabot bump stays green.
    for step, action in zip(
        (harden, checkout, setup, uv),
        (
            "step-security/harden-runner",
            "actions/checkout",
            "jdx/mise-action",
            "astral-sh/setup-uv",
        ),
        strict=True,
    ):
        assert re.fullmatch(re.escape(action) + r"@[0-9a-f]{40}", step["uses"]), step["uses"]
    assert harden["with"] == {"egress-policy": "audit"}
    assert checkout["with"] == {
        "ref": "${{ github.event.pull_request.base.sha }}",
        "fetch-depth": 0,
        "persist-credentials": False,
    }
    lock = tomllib.loads((REPO_ROOT / "mise.lock").read_text(encoding="utf-8"))
    assert lock["tools"]["opa"][0]["backend"] == "aqua:open-policy-agent/opa"
    assert set(setup["with"]) == {"version", "install_args", "cache"}
    assert setup["with"]["install_args"] == "--locked opa" and setup["with"]["cache"] is False
    assert set(uv["with"]) == {"version", "enable-cache"} and uv["with"]["enable-cache"] is False
    # The tool versions follow ci.yml's own setup steps, so a lockstep toolchain bump stays green.
    ci_steps = [
        step for ci_job in workflows["ci.yml"]["jobs"].values() for step in ci_job.get("steps", [])
    ]
    for step, action in ((setup, "jdx/mise-action@"), (uv, "astral-sh/setup-uv@")):
        ci_versions = {
            str(ci["with"]["version"])
            for ci in ci_steps
            if str(ci.get("uses", "")).startswith(action)
        }
        assert ci_versions == {str(step["with"]["version"])}, (action, ci_versions)
        # A released version, never `latest`, an empty value or a workflow expression.
        assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", str(step["with"]["version"])), (
            action,
            step["with"]["version"],
        )
    # The base policy passes its Rego tests and real-file tests before it judges the head.
    assert policy_test["run"] == (
        "set -euo pipefail\n"
        "opa test policy -v\n"
        "uv run --frozen --only-group dev pytest policy/tests -p no:xdist -q\n"
    )
    assert evaluate["env"] == {
        "PR_NUMBER": "${{ github.event.number }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
        "BASE_SHA": "${{ github.event.pull_request.base.sha }}",
    }
    script = evaluate["run"]
    assert "set -euo pipefail" in script and "${{" not in script
    assert (
        'git fetch --no-tags --no-recurse-submodules origin "refs/pull/$PR_NUMBER/head"' in script
    )
    assert script.index('[[ "$(git rev-parse FETCH_HEAD)" == "$HEAD_SHA" ]]') < script.index(
        'git show "$HEAD_SHA:'
    )
    for path in ("$unit", "justfile", "$manifest"):
        assert f'git show "$HEAD_SHA:{path}"' in script
    for text in ("git checkout", "git switch", "git merge ", "git restore", "uv sync", "just "):
        assert text not in script
    assert "jq -n -f policy/input.jq" in script
    assert (REPO_ROOT / "policy/live_surface.rego").read_text().splitlines()[
        0
    ] == "package live_surface"
    guard = (
        'opa eval --fail --format raw --data policy/live_surface.rego --input "$tmp/input.json" '
        "'is_set(data.live_surface.deny); true' >/dev/null"
    )
    query = "--input \"$tmp/input.json\" 'data.live_surface.deny[_]'"
    assert guard in script and script.index(guard) < script.index(query)
    # The base launchers are blobs of the event base, never the checkout's filtered text.
    for path in ("$unit", "justfile"):
        assert f'git show "$BASE_SHA:{path}"' in script
    assert (
        '--rawfile base_unit "$tmp/base-unit" --rawfile base_justfile "$tmp/base-justfile"'
        in script
    )
    # Strict UTF-8 before jq, which would replace an undecodable byte with U+FFFD.
    assert script.index("iconv -f UTF-8 -t UTF-32LE") < script.index("jq -n -f policy/input.jq")
    assert "|| true" not in script
    assert 'if [[ "$mode" != 100644 && "$mode" != 100755 ]]; then' in script
    assert "git diff --no-ext-diff --no-textconv --no-renames --name-only -z" in script
    # Pin the control flow around the individual trust-boundary assertions as well.
    assert (
        hashlib.sha256(script.encode()).hexdigest()
        == "b88c9c08f8cf0e2724408588346b631a54ab766453da1189c284500dc9dba165"
    )
    assert "opa eval --strict-builtin-errors --fail-defined" in script
    assert "--data policy/live_surface.rego" in script
    assert 'tee -a "$GITHUB_STEP_SUMMARY"' in script


def test_policy_input_reads_top_level_lines_every_live_up_recipe_and_nul_delimited_paths(
    tmp_path: Path,
) -> None:
    jq = shutil.which("jq")
    assert jq, "jq is required to test the live-surface workflow"
    header = "[unix]\nlive-up *args:\n"
    body = "    echo first\n\n    echo last"
    recipe = header + body + "\n"
    args = [jq, "-n", "-f", str(REPO_ROOT / "policy/input.jq")]
    for name, value in {
        "unit": "",
        "previous_unit": "",
        "previous_justfile": recipe,
        "base_justfile": recipe,
        "base_unit": "",
        "base_manifest": "invalid JSON",
        "previous_manifest": "null",
        "head_manifest": "{}",
    }.items():
        args.extend(["--arg", name, value])
    paths = tmp_path / "paths"
    paths.write_bytes(b"justfile\x00name with spaces\x00line\nbreak\x00")
    args.extend(["--rawfile", "paths", str(paths)])
    other = "[windows]\nlive-up *args:\n    echo Windows\n"
    justfile = "x := 'a'\n" + recipe + "\n# note\n" + other
    ok = subprocess.run(
        [*args, "--arg", "justfile", justfile], capture_output=True, text=True, check=True
    )
    parsed = json.loads(ok.stdout)
    assert parsed["changed_paths"] == ["justfile", "name with spaces", "line\nbreak"]
    # Lines outside recipe bodies, and every live-up recipe with its attribute lines.
    launch = header + body + "\n" + other.rstrip("\n")
    assert parsed["live_up"] == {"launch": launch, "fixed": ["x := 'a'"]}
    assert parsed["unit"] == {"launch": "", "fixed": []} and parsed["base_manifest"] is None


def test_pr_automation_tool_pins_and_parallel_gates() -> None:
    tools = tomllib.loads((REPO_ROOT / "mise.toml").read_text(encoding="utf-8"))["tools"]
    assert tools["github:abhinav/git-spice"] == "0.33"
    assert tools["reviewdog"] == "0.21"
    groups = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "dependency-groups"
    ]
    assert "pytest-xdist>=3.8.0" in groups["dev"]
    assert "pytest-split==0.11.0" in groups["dev"]
    upstream_map = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    assert "pytest-split" in upstream_map["layers"]["L7"]["winners"]
    assert upstream_map["files"][".github/workflows/_pytest-shard.yml"]["upstream"] == (
        "jerry-git/pytest-split"
    )
    assert upstream_map["files"][".test_durations"]["upstream"] == "jerry-git/pytest-split"
    thread_vars = {
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "RAYON_NUM_THREADS",
        "TIER0_DUCKDB_THREADS",
        "TIER0_LGBM_THREADS",
        "TIER0_CATBOOST_THREAD_COUNT",
    }
    unix_flags = '-n auto --maxprocesses="${TIER0_PYTEST_MAXPROCESSES:-16}" --dist worksteal'
    win_flags = "-n auto --maxprocesses=$maxProcesses --dist worksteal"
    win_cap = "if ($env:TIER0_PYTEST_MAXPROCESSES) { $env:TIER0_PYTEST_MAXPROCESSES } else { 16 }"

    pytest_job = _load_workflows()["_pytest-shard.yml"]["jobs"]["pytest-shard"]
    (pytest_step,) = [s for s in pytest_job["steps"] if "pytest " in s.get("run", "")]
    assert "env -u INSPECT_LOG_DIR TMPDIR=/tmp" in pytest_step["run"]
    assert f"pytest {unix_flags} -q" in pytest_step["run"]
    assert (
        '--splits "$SHARD_TOTAL" --group "$SHARD_INDEX" --splitting-algorithm least_duration'
        in pytest_step["run"]
    )
    assert '--junitxml="$JUNIT_XML_PATH"' in pytest_step["run"]
    assert pytest_step["env"]["SHARD_INDEX"] == "${{ inputs.shard_index }}"
    assert pytest_step["env"]["SHARD_TOTAL"] == "${{ inputs.shard_total }}"
    assert pytest_step["env"]["TIER0_SKIP_UVX_CROSSHAIR"] == "1"
    assert all(pytest_step["env"][name] == "1" for name in thread_vars)

    just = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    env_list = re.search(r'^pytest_thread_vars := "([^"]+)"$', just, re.MULTILINE)
    assert env_list and set(env_list[1].split()) == thread_vars
    for platform in ("unix", "windows"):
        unix = platform == "unix"
        argv = '"$@"' if unix else "@args"
        for name in ("test", "test-report"):
            body = _extract_just_os_recipe(just, name, platform)
            assert f"pytest {unix_flags if unix else win_flags} -q" in body
            assert argv in body and "{{args}}" not in body
            if unix:
                assert 'for name in {{pytest_thread_vars}}; do export "$name=1"; done' in body
                assert "unset INSPECT_LOG_DIR" in body
                assert "export TMPDIR=/tmp" in body
            else:
                assert win_cap in body
                assert (
                    """'{{pytest_thread_vars}}'.Split(' ')""" in body
                    and 'Set-Item "Env:$name" 1' in body
                )
                assert "Remove-Item Env:INSPECT_LOG_DIR -ErrorAction SilentlyContinue" in body

        deps = f"[{platform}]\ncheck-fast *args: fmt-check lint typecheck ast z3\n"
        assert deps in just and "[parallel]" in just.split(deps)[0].rsplit("\n\n", 1)[-1]
        assert f"just test {argv}" in _extract_just_os_recipe(just, "check-fast", platform)
        full = _extract_just_os_recipe(just, "check", platform)
        assert full.index("gitleaks") < full.index("just docs-build") < full.index("just test")

    scripts = REPO_ROOT / "scripts"
    check_sh = (scripts / "check.sh").read_text(encoding="utf-8")
    release = (scripts / "live_release.sh").read_text(encoding="utf-8")
    assert "unset INSPECT_LOG_DIR" in check_sh and "export TMPDIR=/tmp" in check_sh
    assert (
        f'gate pytest uv run --no-sync pytest {unix_flags} -q -p no:cacheprovider "$@"' in release
    )
    for body in (release, check_sh):
        setup, _ = body.split(f"pytest {unix_flags}", 1)
        exports = re.findall(r"^\s*export (.+)$", setup, re.MULTILINE)
        assert {f"{name}=1" for name in thread_vars} <= set(" ".join(exports).split())
    check_ps1 = (scripts / "check.ps1").read_text(encoding="utf-8")
    setup, _ = check_ps1.split(f'"pytest.exe") {win_flags}', 1)
    assert "Remove-Item Env:INSPECT_LOG_DIR -ErrorAction SilentlyContinue" in setup
    assert win_cap in setup and all(f'$env:{name} = "1"' in setup for name in thread_vars)

    precommit = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "no-tracked-inspect-eval-logs" in precommit


def test_ci_static_gates_are_parallel_and_fail_closed(tmp_path: Path) -> None:
    ci_jobs = _load_workflows()["ci.yml"]["jobs"]
    # Each command is a native step. Jobs run on independent hosted filesystems.
    expected = {
        "fast-quality-gate": [
            "uv run --no-sync ruff check .",
            "uv run --no-sync ruff format --check src tests scripts evals",
        ],
        "types-and-dependencies": ["uv run --no-sync ty check", "uv run --no-sync deptry ."],
        "formal-and-docs": [
            "uv run --no-sync python evals/formal_risk_z3.py",
            "uv run --no-sync python scripts/sync_manifest.py --check",
            (
                "uv run --no-sync python scripts/sota_upstream_convergence_gate.py "
                "--repo-root . --json"
            ),
            "uv run --no-sync python scripts/nautilus_mcp_server.py --smoke",
            "uv run --no-sync zensical build --clean --strict",
        ],
        "shell-and-units": [
            "shellcheck scripts/*.sh",
            "systemd-analyze verify --man=no docker/systemd/*.service docker/systemd/*.timer",
        ],
    }
    for job_id, commands in expected.items():
        job = ci_jobs[job_id]
        assert not {"needs", "if", "strategy", "continue-on-error"} & job.keys()
        assert job["runs-on"] == "ubuntu-latest"
        expected_perms = (
            {"contents": "read", "actions": "read"}
            if job_id == "fast-quality-gate"
            else {"contents": "read"}
        )
        assert job["permissions"] == expected_perms
        steps = job["steps"]
        if job_id != "shell-and-units":
            (setup,) = [s for s in steps if s.get("uses", "").startswith("astral-sh/setup-uv@")]
            assert setup["with"]["save-cache"] is False
            commands = ["uv sync --frozen --no-progress", *commands]
        run_steps = [s for s in steps if "run" in s]
        if job_id == "fast-quality-gate":
            assert [s["run"] for s in run_steps[:-2]] == commands
            (checkout,) = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
            assert checkout["with"]["fetch-depth"] == 2
            assert "ref" not in checkout["with"]
            ast_step = run_steps[-2]
            assert ast_step["name"] == "AST rules" and ast_step["shell"] == "bash"
            assert ast_step["env"] == {"BASE_SHA": "${{ github.event.pull_request.base.sha }}"}
            ast_command = "uv run --no-sync ast-grep scan --config sgconfig.yml --threads 4"
            assert [
                line.strip() for line in ast_step["run"].splitlines() if "ast-grep" in line
            ] == [
                f"xargs -0 -r {ast_command} --",
                ast_command,
            ]
            verify_step = run_steps[-1]
            assert (
                verify_step["name"]
                == "Verify .test_durations provenance against GitHub Actions API"
            )
            assert verify_step.get("shell") == "bash"
            verify_env = verify_step.get("env", {})
            assert verify_env.get("GH_TOKEN") == "${{ secrets.GITHUB_TOKEN }}"
            assert verify_env.get("GITHUB_REPOSITORY") == "${{ github.repository }}"
            assert verify_env.get("GITHUB_REF") == "${{ github.ref }}"
            assert verify_env.get("GITHUB_SHA") == "${{ github.sha }}"
            assert "BASE_SHA" in verify_env
            assert "_make_github_api_fetchers" in verify_step["run"]
            assert "_verify_test_durations_with_github_evidence" in verify_step["run"]
        else:
            assert [s["run"] for s in run_steps] == commands
        assert all(s.get("name") for s in steps)
        assert all("if" not in s and "continue-on-error" not in s for s in steps)

    workflows = _load_workflows()
    ci_jobs = workflows["ci.yml"]["jobs"]
    assert "pytest-shards" not in ci_jobs
    assert {k for k in ci_jobs if k.startswith("pytest-shard-")} == {
        f"pytest-shard-{idx}" for idx in CI_SHARDS
    }
    for shard_idx in CI_SHARDS:
        shard_job = ci_jobs[f"pytest-shard-{shard_idx}"]
        assert shard_job["name"] == f"Parallel Pytest (Shard {shard_idx}/{len(CI_SHARDS)})"
        assert shard_job["needs"] == ["change-scope"]
        assert shard_job["if"] == "needs.change-scope.outputs.docs_only != 'true'"
        assert shard_job["permissions"] == {"contents": "read"}
        assert shard_job["uses"] == "./.github/workflows/_pytest-shard.yml"
        assert shard_job["with"] == {"shard_index": shard_idx, "shard_total": len(CI_SHARDS)}
        assert "strategy" not in shard_job

    shard_wf = workflows["_pytest-shard.yml"]
    wf_inputs = shard_wf["on"]["workflow_call"]["inputs"]
    assert wf_inputs["shard_index"]["type"] == "number"
    assert wf_inputs["shard_index"]["required"] is True
    assert wf_inputs["shard_total"]["type"] == "number"
    assert wf_inputs["shard_total"]["required"] is True
    shard_job_def = shard_wf["jobs"]["pytest-shard"]
    assert shard_job_def["timeout-minutes"] == 15
    (shard_checkout,) = [
        s for s in shard_job_def["steps"] if s.get("uses", "").startswith("actions/checkout@")
    ]
    assert shard_checkout["with"]["fetch-depth"] == 0
    assert shard_checkout["with"]["persist-credentials"] is False
    assert "default" not in wf_inputs["shard_total"]

    pytest_job = shard_wf["jobs"]["pytest-shard"]
    assert pytest_job["timeout-minutes"] == 15
    pytest_runs = "\n".join(str(s.get("run", "")) for s in pytest_job["steps"])
    for cmd in (
        "env -u INSPECT_LOG_DIR TMPDIR=/tmp",
        "pytest ",
        '--splits "$SHARD_TOTAL" --group "$SHARD_INDEX" --splitting-algorithm least_duration',
        "scripts/sync_manifest.py --check",
    ):
        assert cmd in pytest_runs
    (junit_upload,) = [
        s for s in pytest_job["steps"] if s.get("name") == "Upload JUnit XML test report"
    ]
    assert junit_upload["with"]["name"] == "junit-shard-${{ inputs.shard_index }}"
    assert junit_upload["with"]["if-no-files-found"] == "error"

    # Zero custom inline pytest shard plugin/hooks anywhere in .github/workflows/.
    forbidden_hooks = (
        "ci_pytest_shard",
        "_tier0_pytest_shard",
        "pytest_collection_modifyitems",
    )
    for wf_path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
        wf_text = wf_path.read_text(encoding="utf-8")
        for forbidden in forbidden_hooks:
            assert forbidden not in wf_text, (wf_path.name, forbidden)

    evals_job = ci_jobs["safety-evals-and-containers"]
    assert evals_job["needs"] == ["change-scope"]
    assert evals_job["if"] == "needs.change-scope.outputs.docs_only != 'true'"
    evals_runs = "\n".join(str(s.get("run", "")) for s in evals_job["steps"])
    for cmd in (
        "env -u INSPECT_LOG_DIR TMPDIR=/tmp",
        "verify_inspect_safety_suite",
        "crosshair check",
        "time just spec",
        "tests/test_wave25_cicd_velocity_and_native_cli.py",
        "caddy validate",
    ):
        assert cmd in evals_runs

    docs_pytest_job = ci_jobs["docs-governance-pytest"]
    assert docs_pytest_job["needs"] == ["change-scope"]
    assert docs_pytest_job["if"] == "needs.change-scope.outputs.docs_only == 'true'"
    docs_pytest_runs = "\n".join(str(s.get("run", "")) for s in docs_pytest_job["steps"])
    for cmd in (
        "env -u INSPECT_LOG_DIR TMPDIR=/tmp",
        "tests/test_architecture_manifest.py",
        "tests/test_agent_runtime.py",
        "tests/test_decision_quality_foundation.py",
        "tests/test_grand_reset_kit.py",
        "tests/test_live_e2e_stage_manifest.py",
        "test_t1_f6_03_madr4_adr0042_frontmatter_and_7col_evidence_table",
        "test_t1_f6_04_manifest_catalog_zensical_upstream_map_parity",
        "test_t4_s6_full_tier0_governance_formal_risk_and_living_adr_verification",
        "test_dspy_performance_health_gating_and_risk_invariants",
        "scripts/sync_manifest.py --check",
        "verify_inspect_safety_suite",
    ):
        assert cmd in docs_pytest_runs
    (docs_junit_upload,) = [
        s for s in docs_pytest_job["steps"] if s.get("name") == "Upload JUnit XML test report"
    ]
    assert docs_junit_upload["with"]["if-no-files-found"] == "error"

    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash is not None
        # Exercise Python change-scope NUL-delimited detector across docs, renames & errors.
        (detect_step,) = [s for s in ci_jobs["change-scope"]["steps"] if s.get("id") == "detect"]
        detect_script = str(detect_step["run"])
        assert (
            "git" in detect_script
            and "--find-copies-harder" in detect_script
            and "--name-status" in detect_script
        )
        stub_dir = tmp_path / "git_scope_stub"
        stub_dir.mkdir()
        git_stub = stub_dir / "git"
        git_stub.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ "${FAKE_GIT_RC:-0}" != "0" ]]; then\n'
            '  echo "fatal: bad revision" >&2\n'
            '  exit "${FAKE_GIT_RC}"\n'
            "fi\n"
            'cat "$FAKE_DIFF_FILE"\n',
            encoding="utf-8",
        )
        git_stub.chmod(0o755)
        scope_cases: tuple[tuple[str, bytes, int, str], ...] = (
            (
                "pull_request",
                b"M\x00docs/index.md\x00M\x00README.md\x00"
                b"M\x00zensical.toml\x00M\x00.github/pull_request_template.md\x00",
                0,
                "true",
            ),
            ("pull_request", b"R100\x00docs/old.md\x00docs/new.md\x00", 0, "true"),
            ("pull_request", b"C100\x00docs/orig.md\x00docs/copy.md\x00", 0, "true"),
            ("pull_request", b"C100\x00src/note.md\x00docs/example.md\x00", 0, "false"),
            ("pull_request", b"R100\x00src/foo.py\x00docs/foo.md\x00", 0, "false"),
            ("pull_request", b"R100\x00docs/foo.md\x00src/foo.md\x00", 0, "false"),
            ("pull_request", b"M\x00.github/foo.md\x00", 0, "false"),
            ("pull_request", b"M\x00src/foo.md\x00", 0, "false"),
            ("pull_request", b"M\x00tests/foo.md\x00", 0, "false"),
            ("pull_request", b"M\x00.agents/foo.md\x00", 0, "false"),
            ("pull_request", b"M\x00.gemini/foo.md\x00", 0, "false"),
            ("pull_request", b"M\x00GEMINI.md\x00", 0, "false"),
            ("pull_request", b"M\x00AGENTS.md\x00", 0, "false"),
            ("pull_request", b"M\x00docs/diagram.png\x00", 0, "false"),
            ("pull_request", b"M\x00.claude/skills/vcp-screener/SKILL.md\x00", 0, "false"),
            ("pull_request", b"", 0, "false"),
            ("pull_request", b"M\x00docs/index.md\x00", 128, "false"),
            ("push", b"M\x00docs/index.md\x00", 0, "false"),
            ("merge_group", b"M\x00docs/index.md\x00", 0, "false"),
        )
        for idx, (event_name, diff_bytes, fake_rc, expected_docs_only) in enumerate(scope_cases):
            diff_file = tmp_path / f"diff_{idx}.bin"
            diff_file.write_bytes(diff_bytes)
            gh_out = tmp_path / f"gh_out_{idx}.txt"
            gh_out.write_text("", encoding="utf-8")
            proc = subprocess.run(
                [bash, "-c", detect_script],
                env={
                    "PATH": f"{stub_dir}:{os.environ['PATH']}",
                    "EVENT_NAME": event_name,
                    "BASE_SHA": "a" * 40 if event_name == "pull_request" else "",
                    "HEAD_SHA": "b" * 40,
                    "FAKE_DIFF_FILE": str(diff_file),
                    "FAKE_GIT_RC": str(fake_rc),
                    "GITHUB_OUTPUT": str(gh_out),
                },
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            out_lines = dict(
                line.split("=", 1)
                for line in gh_out.read_text(encoding="utf-8").splitlines()
                if "=" in line
            )
            assert out_lines["docs_only"] == expected_docs_only, (
                event_name,
                diff_bytes,
                fake_rc,
                out_lines,
            )

        # Exercise unchanged-source copy & rename detection against real Git trees.
        real_git = shutil.which("git")
        assert real_git is not None
        real_repo = tmp_path / "real_copy_repo"
        real_repo.mkdir()
        git_env = {
            "PATH": os.environ["PATH"],
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }

        def _git(*args: str) -> str:
            res = subprocess.run(
                [real_git, *args],
                cwd=real_repo,
                env=git_env,
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()

        _git("init", "-q", "-b", "main")
        (real_repo / "src").mkdir()
        (real_repo / "docs").mkdir()
        (real_repo / "src" / "note.md").write_text("shared unchanged content\n", encoding="utf-8")
        (real_repo / "docs" / "orig.md").write_text("doc unchanged content\n", encoding="utf-8")
        _git("add", ".")
        _git("commit", "-q", "-m", "base")
        base_commit = _git("rev-parse", "HEAD")

        # 1. Copying unchanged src/note.md into docs/example.md MUST fail closed (docs_only=false).
        _git("checkout", "-q", "-b", "copy-from-src", base_commit)
        shutil.copyfile(real_repo / "src" / "note.md", real_repo / "docs" / "example.md")
        _git("add", ".")
        _git("commit", "-q", "-m", "copy unchanged src/note.md to docs/example.md")
        copy_src_head = _git("rev-parse", "HEAD")

        # 2. Copying an unchanged docs/orig.md into docs/copy.md stays docs_only=true.
        _git("checkout", "-q", "-b", "copy-within-docs", base_commit)
        shutil.copyfile(real_repo / "docs" / "orig.md", real_repo / "docs" / "copy.md")
        _git("add", ".")
        _git("commit", "-q", "-m", "copy unchanged docs/orig.md to docs/copy.md")
        copy_doc_head = _git("rev-parse", "HEAD")

        for label, head_commit, expected in (
            ("copy_from_src", copy_src_head, "false"),
            ("copy_within_docs", copy_doc_head, "true"),
        ):
            gh_out = tmp_path / f"real_gh_out_{label}.txt"
            gh_out.write_text("", encoding="utf-8")
            proc = subprocess.run(
                [bash, "-c", detect_script],
                cwd=real_repo,
                env={
                    **git_env,
                    "EVENT_NAME": "pull_request",
                    "BASE_SHA": base_commit,
                    "HEAD_SHA": head_commit,
                    "GITHUB_OUTPUT": str(gh_out),
                },
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            out_lines = dict(
                line.split("=", 1)
                for line in gh_out.read_text(encoding="utf-8").splitlines()
                if "=" in line
            )
            assert out_lines["docs_only"] == expected, (label, proc.stdout, out_lines)

        # Exercise the final non-cancelled aggregator gate fail-closed across all 10 shards.
        (agg_step,) = [s for s in ci_jobs["sota-quality-and-safety-gate"]["steps"] if "run" in s]
        agg_script = str(agg_step["run"])
        summary_file = tmp_path / "ci_gate_summary.md"
        for idx in CI_SHARDS:
            assert (
                agg_step["env"][f"PYTEST_SHARD_{idx}_RESULT"]
                == f"${{{{ needs.pytest-shard-{idx}.result }}}}"
            )

        def _run_agg(
            *,
            scope_r: str,
            docs_only: str,
            fast_r: str,
            shards: tuple[str, ...],
            evals_r: str,
            docs_pytest_r: str,
            static_results: dict[str, str] | None = None,
            omit_env_keys: tuple[str, ...] = (),
        ) -> subprocess.CompletedProcess[str]:
            summary_file.write_text("", encoding="utf-8")
            env_map = {
                "PATH": os.environ["PATH"],
                "SCOPE_RESULT": scope_r,
                "DOCS_ONLY": docs_only,
                "CHANGED_COUNT": "2",
                "FAST_RESULT": fast_r,
                "TYPES_RESULT": "success",
                "FORMAL_RESULT": "success",
                "SHELL_RESULT": "success",
                **(static_results or {}),
                **{f"PYTEST_SHARD_{i}_RESULT": r for i, r in enumerate(shards, 1)},
                "SAFETY_EVALS_RESULT": evals_r,
                "DOCS_PYTEST_RESULT": docs_pytest_r,
                "GITHUB_STEP_SUMMARY": str(summary_file),
            }
            for omit_key in omit_env_keys:
                env_map.pop(omit_key, None)
            return subprocess.run(
                [bash, "-c", agg_script],
                env=env_map,
                capture_output=True,
                text=True,
            )

        all_ok = ("success",) * len(CI_SHARDS)
        all_skip = ("skipped",) * len(CI_SHARDS)
        for scope_r, docs_only, fast_r, shards, evals_r, docs_pytest_r, expected_rc in (
            ("success", "false", "success", all_ok, "success", "skipped", 0),
            ("success", "true", "success", all_skip, "skipped", "success", 0),
            ("success", "true", "success", all_ok, "skipped", "success", 0),
            ("success", "true", "success", all_skip, "skipped", "failure", 1),
            ("success", "true", "success", all_skip, "skipped", "skipped", 1),
            ("success", "true", "success", all_skip, "failure", "success", 1),
            ("success", "false", "success", all_skip, "success", "skipped", 1),
            ("success", "false", "success", all_ok, "skipped", "skipped", 1),
            ("success", "false", "success", all_ok, "failure", "skipped", 1),
            ("success", "false", "failure", all_ok, "success", "skipped", 1),
            ("failure", "false", "success", all_skip, "skipped", "skipped", 1),
            ("success", "true", "failure", all_skip, "skipped", "success", 1),
        ):
            proc = _run_agg(
                scope_r=scope_r,
                docs_only=docs_only,
                fast_r=fast_r,
                shards=shards,
                evals_r=evals_r,
                docs_pytest_r=docs_pytest_r,
            )
            assert proc.returncode == expected_rc, (
                scope_r,
                docs_only,
                fast_r,
                shards,
                evals_r,
                docs_pytest_r,
                proc.stdout,
                proc.stderr,
            )

        # An earlier failure cannot be hidden by another job finishing successfully.
        for variable, job_id in (
            ("FAST_RESULT", "fast-quality-gate"),
            ("TYPES_RESULT", "types-and-dependencies"),
            ("FORMAL_RESULT", "formal-and-docs"),
            ("SHELL_RESULT", "shell-and-units"),
        ):
            assert agg_step["env"][variable] == "${{ needs." + job_id + ".result }}"
            for docs in (False, True):
                for result in ("cancelled", "failure", "skipped", ""):
                    proc = _run_agg(
                        scope_r="success",
                        docs_only="true" if docs else "false",
                        fast_r="success",
                        shards=all_skip if docs else all_ok,
                        evals_r="skipped" if docs else "success",
                        docs_pytest_r="success" if docs else "skipped",
                        static_results={variable: result},
                    )
                    assert proc.returncode == 1, (job_id, result, proc.stdout, proc.stderr)
                    assert job_id in proc.stdout

        # On the code path, ANY single missing/cancelled/failed/skipped shard across 1..10 MUST
        # fail closed and name the exact offending shard. This explicitly covers the e30493
        # post-step cancellation mode (PR #393 902s, main 49e9feeb 904s, PR #402 905s): even when
        # every visible step (setup, pytest, sync_manifest, JUnit upload under !cancelled())
        # succeeded before timeout-minutes: 15 triggered job cancellation, the aggregate gate MUST
        # still fail closed on needs.pytest-shard-<N>.result == "cancelled".
        assert pytest_job["timeout-minutes"] == 15
        assert junit_upload["if"] == "${{ !cancelled() }}"
        for bad_idx in CI_SHARDS:
            for bad_state in ("cancelled", "failure", "skipped", ""):
                shards_list = list(all_ok)
                shards_list[bad_idx - 1] = bad_state
                proc = _run_agg(
                    scope_r="success",
                    docs_only="false",
                    fast_r="success",
                    shards=tuple(shards_list),
                    evals_r="success",
                    docs_pytest_r="skipped",
                )
                assert proc.returncode == 1, (bad_idx, bad_state, proc.stdout, proc.stderr)
                expected_label = f"pytest-shard-{bad_idx}={bad_state or 'empty'}"
                assert expected_label in (proc.stdout + proc.stderr), (
                    expected_label,
                    proc.stdout,
                    proc.stderr,
                )

        # Completely omitting PYTEST_SHARD_10_RESULT from env MUST fail closed as empty.
        missing_shard_proc = _run_agg(
            scope_r="success",
            docs_only="false",
            fast_r="success",
            shards=all_ok,
            evals_r="success",
            docs_pytest_r="skipped",
            omit_env_keys=("PYTEST_SHARD_10_RESULT",),
        )
        assert missing_shard_proc.returncode == 1, (
            missing_shard_proc.stdout,
            missing_shard_proc.stderr,
        )
        assert "pytest-shard-10=empty" in (missing_shard_proc.stdout + missing_shard_proc.stderr)

        # On the docs-only path, ANY single cancelled/failed shard across 1..10 MUST fail closed.
        for bad_idx in CI_SHARDS:
            for bad_state in ("cancelled", "failure"):
                shards_list = list(all_skip)
                shards_list[bad_idx - 1] = bad_state
                proc = _run_agg(
                    scope_r="success",
                    docs_only="true",
                    fast_r="success",
                    shards=tuple(shards_list),
                    evals_r="skipped",
                    docs_pytest_r="success",
                )
                assert proc.returncode == 1, (bad_idx, bad_state, proc.stdout, proc.stderr)
                expected_label = f"pytest-shard-{bad_idx}={bad_state}"
                assert expected_label in (proc.stdout + proc.stderr), (
                    expected_label,
                    proc.stdout,
                    proc.stderr,
                )

    _assert_test_durations_governance(tmp_path)


def test_parallel_review_uses_read_only_lanes_and_local_artifacts() -> None:
    just = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    for os_name in ("unix", "windows"):
        body = _extract_just_os_recipe(just, "pr-review-parallel", os_name)
        assert f'[{os_name}]\npr-review-parallel base="origin/main":' in just
        assert "git rev-parse --verify --end-of-options" in body and "{{base}}" not in body
        assert "git merge-base HEAD" in body and "changes.patch" in body
        (diff,) = [line for line in body.splitlines() if line.startswith("git diff ")]
        assert diff.startswith("git diff --no-ext-diff --no-textconv ")
        assert diff.endswith(" -- . ':!uv.lock' ':!mise.lock' ':!ARCHITECTURE_MANIFEST.json'")
        assert "just --jobs 4 _pr-reviews" in body

    assert "[parallel]\n_pr-reviews: _pr-codex _pr-claude _pr-pi _pr-reviewdog" in just
    assert "_pr-codex:\n    just codex-review " in just
    assert "_pr-pi:\n    just review-pi " in just
    claude = just.split("_pr-claude:\n", 1)[1].split("\n\n", 1)[0]
    assert claude.strip().startswith("env -u ANTHROPIC_API_KEY claude --model claude-opus-5-5 -p ")
    assert "--permission-mode plan --strict-mcp-config --tools Read,Grep,Glob" in claude
    assert '--add-dir "{{review_dir}}" --no-session-persistence' in claude
    playbook = (REPO_ROOT / "docs/POST_RESTART_RESUME_PLAYBOOK.md").read_text(encoding="utf-8")
    for retired in ("sota-automation", "sota-evals", "anthropic-banked-sota", "multi-model-sota"):
        assert retired not in playbook
    assert not (WORKFLOWS_DIR / "multi-model-sota.yml").exists()
    assert all("run-gemini-cli" not in p.read_text() for p in WORKFLOWS_DIR.glob("*.yml"))
    cited = "test_orca_account_failover_and_ci_auth_policy"
    kit = ast.parse((REPO_ROOT / "tests/test_grand_reset_kit.py").read_text(encoding="utf-8"))
    check = next(n for n in kit.body if isinstance(n, ast.FunctionDef) and n.name == cited)
    assert "multi-model-sota.yml" not in ast.unparse(check)
    adr = (REPO_ROOT / "docs/adr/ADR-0032.md").read_text(encoding="utf-8")
    assert any(
        all(term in line for term in ("2026-12-20", "#560", "two Gemini", cited, "no longer"))
        for line in adr.splitlines()
    )
    dog = just.split("_pr-reviewdog:\n", 1)[1].split("\n\n", 1)[0]
    for arg in (
        "--output-format=rdjson",
        "-f=rdjson",
        "-reporter=local",
        "-filter-mode=added",
        "-fail-level=any",
    ):
        assert arg in dog
    assert "|| true" not in dog


def _uses_values(doc: dict[str, Any]) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for job in doc["jobs"].values():
        if "uses" in job:
            refs.append(("job", str(job["uses"])))
        refs.extend(("step", str(step["uses"])) for step in job.get("steps", []) if "uses" in step)
    return refs


def _uses_line_call_sites(raw_text: str) -> dict[int, str]:
    """Map 1-based line numbers of YAML ``uses:`` keys to ``'job'`` or ``'step'``."""
    root = yaml.compose(raw_text)
    if not isinstance(root, yaml.MappingNode):
        return {}
    jobs_node: yaml.Node | None = None
    for key_node, val_node in root.value:
        if isinstance(key_node, yaml.ScalarNode) and key_node.value == "jobs":
            jobs_node = val_node
            break
    if not isinstance(jobs_node, yaml.MappingNode):
        return {}
    line_sites: dict[int, str] = {}
    for _job_key, job_node in jobs_node.value:
        if not isinstance(job_node, yaml.MappingNode):
            continue
        for field_key, field_val in job_node.value:
            if not isinstance(field_key, yaml.ScalarNode):
                continue
            if field_key.value == "uses":
                line_sites[field_key.start_mark.line + 1] = "job"
            elif field_key.value == "steps" and isinstance(field_val, yaml.SequenceNode):
                for step_node in field_val.value:
                    if not isinstance(step_node, yaml.MappingNode):
                        continue
                    for step_key, _step_val in step_node.value:
                        if isinstance(step_key, yaml.ScalarNode) and step_key.value == "uses":
                            line_sites[step_key.start_mark.line + 1] = "step"
    return line_sites


def test_every_action_is_pinned_to_a_full_commit_sha() -> None:
    from scripts.build_sota_tracking_manifest import _is_valid_same_repo_uses

    # Every `uses` value as GitHub reads it, whatever the YAML style of the line.
    checked = 0
    for file_name, doc in _load_workflows().items():
        for call_site, ref in _uses_values(doc):
            if ref.startswith(("./", "$/")):
                assert _is_valid_same_repo_uses(ref, REPO_ROOT, call_site=call_site), (
                    file_name,
                    call_site,
                    ref,
                )
                continue
            assert not ref.startswith("docker://"), (file_name, ref)
            _action, _, version = ref.partition("@")
            assert FULL_SHA.fullmatch(version), (file_name, ref)
            checked += 1
    assert checked > 0
    # Every line that holds a `uses:` key is a block-style line with the release tag as a comment.
    for path in sorted(WORKFLOWS_DIR.glob("*.y*ml")):
        raw_text = path.read_text(encoding="utf-8")
        line_call_sites = _uses_line_call_sites(raw_text)
        for lineno, line in enumerate(raw_text.splitlines(), 1):
            if not USES_KEY.search(line.split("#", 1)[0]):
                continue
            match = USES_LINE.match(line)
            assert match is not None, f"{path.name}:{lineno}: put `uses:` on its own line"
            if match["ref"].startswith(("./", "$/")):
                call_site = line_call_sites.get(lineno, "unknown")
                assert _is_valid_same_repo_uses(match["ref"], REPO_ROOT, call_site=call_site), (
                    f"{path.name}:{lineno}: invalid same-repo uses ref "
                    f"{match['ref']!r} at {call_site!r}"
                )
                continue
            assert match["comment"], f"{path.name}:{lineno}: add the release tag as a comment"


def test_same_repo_uses_requires_job_call_site_and_workflow_call_trigger(tmp_path: Path) -> None:
    from scripts.build_sota_tracking_manifest import _is_valid_same_repo_uses

    pinned_sha = "3d3c42e5aac5ba805825da76410c181273ba90b1"

    # Real repo: job-level reusable workflow passes; non-workflow_call & step-level refs fail.
    assert _is_valid_same_repo_uses(
        "./.github/workflows/_pytest-shard.yml", REPO_ROOT, call_site="job"
    )
    assert _is_valid_same_repo_uses(
        "$/.github/workflows/_pytest-shard.yml", REPO_ROOT, call_site="job"
    )
    for bad_job_ref in (
        "./.github/workflows/security.yml",
        "$/.github/workflows/security.yml",
        "seathatflowsinourveins/noesis/.github/workflows/security.yml",
    ):
        assert not _is_valid_same_repo_uses(bad_job_ref, REPO_ROOT, call_site="job"), bad_job_ref

    for bad_step_ref in (
        "./.github/workflows/_pytest-shard.yml",
        "$/.github/workflows/_pytest-shard.yml",
        "seathatflowsinourveins/noesis/.github/workflows/_pytest-shard.yml",
        f"./.github/workflows/_pytest-shard.yml@{pinned_sha}",
        f"$/.github/workflows/_pytest-shard.yml@{pinned_sha}",
    ):
        assert not _is_valid_same_repo_uses(bad_step_ref, REPO_ROOT, call_site="step"), bad_step_ref

    assert not _is_valid_same_repo_uses(
        "./.github/workflows/_pytest-shard.yml", REPO_ROOT, call_site="unknown"
    )

    # Callee trigger forms: str, list, and dict declaring workflow_call pass ONLY at job level.
    from scripts.build_sota_tracking_manifest import _load_yaml12

    # Ensure global PyYAML SafeLoader implicit resolvers are never mutated by _Yaml12SafeLoader.
    assert yaml.safe_load("on: 1") == {True: 1}
    assert _load_yaml12("on: 1") == {"on": 1}

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    valid_triggers = {
        "str-bare.yml": "name: T\non: workflow_call\njobs: {}\n",
        "str-quoted.yml": 'name: T\n"on": workflow_call\njobs: {}\n',
        "str-single-quoted.yml": "name: T\n'on': workflow_call\njobs: {}\n",
        "list-form.yml": "name: T\non: [push, workflow_call]\njobs: {}\n",
        "dict-null.yml": "name: T\non:\n  workflow_call:\njobs: {}\n",
        "dict-empty.yml": "name: T\non:\n  workflow_call: {}\njobs: {}\n",
        "dict-schedule-and-call.yml": (
            "name: T\non:\n  schedule:\n    - cron: '0 0 * * *'\n  workflow_call:\njobs: {}\n"
        ),
        "dict-schedule-named-cron.yml": (
            "name: T\non:\n  schedule:\n    - cron: '*/15 0,12 1-15 JAN-DEC MON-FRI'\n"
            "  workflow_call:\njobs: {}\n"
        ),
        "dict-schedule-with-timezone.yml": (
            "name: T\non:\n  schedule:\n    - cron: '0 9 * * 1-5'\n"
            "      timezone: 'America/New_York'\n  workflow_call:\njobs: {}\n"
        ),
        "dict-schedule-with-etc-utc.yml": (
            "name: T\non:\n  schedule:\n    - cron: '0 9 * * 1-5'\n"
            "      timezone: 'Etc/UTC'\n  workflow_call:\njobs: {}\n"
        ),
        "dict-wc-input-typed-control.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n      label:\n"
            "        required: false\n        type: string\njobs: {}\n"
        ),
        "dict-full-workflow-call-and-alias.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n      a: &inp\n"
            "        description: Shared input\n        required: true\n"
            "        type: string\n        default: ok\n      b: *inp\n"
            "      n:\n        type: number\n        default: 4\n"
            "      flag:\n        type: boolean\n        default: false\n"
            "    outputs:\n      out1:\n        description: Result\n"
            "        value: ${{ jobs.a.outputs.x }}\n"
            "    secrets:\n      SEC_NULL:\n      SEC_REQ:\n"
            "        description: Token\n        required: true\njobs: {}\n"
        ),
    }
    for name, body in valid_triggers.items():
        (wf_dir / name).write_text(body, encoding="utf-8")
        assert _is_valid_same_repo_uses(f"./.github/workflows/{name}", tmp_path, call_site="job"), (
            name
        )
        assert _is_valid_same_repo_uses(f"$/.github/workflows/{name}", tmp_path, call_site="job"), (
            name
        )
        assert not _is_valid_same_repo_uses(
            f"./.github/workflows/{name}", tmp_path, call_site="step"
        ), name
        assert not _is_valid_same_repo_uses(
            f"$/.github/workflows/{name}", tmp_path, call_site="step"
        ), name

    invalid_triggers = {
        "list-push.yml": "name: T\non: [push]\njobs: {}\n",
        "dict-pr.yml": "name: T\non:\n  pull_request: {}\njobs: {}\n",
        "on-null.yml": "name: T\non: null\njobs: {}\n",
        "quoted-on-null-true-fallback.yml": (
            'name: T\n"on": null\ntrue: workflow_call\njobs: {}\n'
        ),
        "true-key-map.yml": "name: T\ntrue:\n  workflow_call:\njobs: {}\n",
        "title-true-key-map.yml": "name: T\nTrue:\n  workflow_call:\njobs: {}\n",
        "upper-true-key-map.yml": "name: T\nTRUE:\n  workflow_call:\njobs: {}\n",
        "yes-key-map.yml": "name: T\nyes:\n  workflow_call:\njobs: {}\n",
        "title-yes-key-map.yml": "name: T\nYes:\n  workflow_call:\njobs: {}\n",
        "y-key-map.yml": "name: T\ny:\n  workflow_call:\njobs: {}\n",
        "upper-on-key-map.yml": "name: T\nON:\n  workflow_call:\njobs: {}\n",
        "bool-tag-on-key.yml": 'name: T\n!!bool "on":\n  workflow_call:\njobs: {}\n',
        "int-one-not-bool-true.yml": "name: T\n1: workflow_call\njobs: {}\n",
        "int-one-map.yml": "name: T\n1:\n  workflow_call:\njobs: {}\n",
        "dup-on-keys.yml": "name: T\non: [push]\non: workflow_call\njobs: {}\n",
        "dup-quoted-on-keys.yml": 'name: T\n"on": null\non: workflow_call\njobs: {}\n',
        "list-non-str.yml": "name: T\non: [123, null, {workflow_call: null}]\njobs: {}\n",
        "list-with-int.yml": "name: T\non: [workflow_call, 123]\njobs: {}\n",
        "list-with-bool.yml": "name: T\non: [workflow_call, true]\njobs: {}\n",
        "list-with-null.yml": "name: T\non: [workflow_call, null]\njobs: {}\n",
        "list-with-empty-str.yml": 'name: T\non: [workflow_call, ""]\njobs: {}\n',
        "list-with-upper.yml": "name: T\non: [workflow_call, Push]\njobs: {}\n",
        "dict-call-list.yml": "name: T\non:\n  workflow_call: []\njobs: {}\n",
        "dict-call-bool.yml": "name: T\non:\n  workflow_call: true\njobs: {}\n",
        "dict-call-str.yml": 'name: T\non:\n  workflow_call: "bad"\njobs: {}\n',
        "dict-call-int.yml": "name: T\non:\n  workflow_call: 123\njobs: {}\n",
        "dict-bool-key.yml": "name: T\non:\n  true: {}\n  workflow_call:\njobs: {}\n",
        "dict-int-key.yml": "name: T\non:\n  1: {}\n  workflow_call:\njobs: {}\n",
        "dict-null-key.yml": "name: T\non:\n  null: {}\n  workflow_call:\njobs: {}\n",
        "dict-empty-key.yml": 'name: T\non:\n  "": {}\n  workflow_call:\njobs: {}\n',
        "dict-other-event-list.yml": "name: T\non:\n  push: []\n  workflow_call:\njobs: {}\n",
        "dict-schedule-empty.yml": "name: T\non:\n  schedule: []\n  workflow_call:\njobs: {}\n",
        "dict-schedule-dict.yml": "name: T\non:\n  schedule: {}\n  workflow_call:\njobs: {}\n",
        "dict-schedule-str-item.yml": (
            'name: T\non:\n  schedule:\n    - "0 0 * * *"\n  workflow_call:\njobs: {}\n'
        ),
        "dict-dup-call-key.yml": (
            "name: T\non:\n  workflow_call: []\n  workflow_call: {}\njobs: {}\n"
        ),
        "merge-top-level.yml": "name: T\n<<: {on: workflow_call}\njobs: {}\n",
        "merge-top-anchor.yml": "name: T\nbase: &b\n  on: workflow_call\n<<: *b\njobs: {}\n",
        "merge-nested-on.yml": "name: T\non:\n  <<: {workflow_call: null}\njobs: {}\n",
        "merge-explicit-tag.yml": "name: T\n!!merge <<: {on: workflow_call}\njobs: {}\n",
        "list-typo-event.yml": "name: T\non: [workflow_call, workflow_dispach]\njobs: {}\n",
        "list-schedule-event.yml": "name: T\non: [schedule, workflow_call]\njobs: {}\n",
        "dict-typo-event.yml": (
            "name: T\non:\n  workflow_dispach: {}\n  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-empty-entry.yml": (
            "name: T\non:\n  schedule: [{}]\n  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-empty-cron.yml": (
            'name: T\non:\n  schedule:\n    - cron: ""\n  workflow_call: {}\njobs: {}\n'
        ),
        "dict-schedule-int-cron.yml": (
            "name: T\non:\n  schedule:\n    - cron: 123\n  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-unknown-key.yml": (
            'name: T\non:\n  schedule:\n    - foo: "* * * * *"\n  workflow_call: {}\njobs: {}\n'
        ),
        "dict-schedule-extra-key.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      foo: "bar"\n'
            "  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-tz-int.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      timezone: 123\n'
            "  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-tz-empty.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      timezone: ""\n'
            "  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-tz-blank.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      timezone: "   "\n'
            "  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-tz-null.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n      timezone: null\n'
            "  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-tz-space.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n'
            '      timezone: "America/New York"\n  workflow_call: {}\njobs: {}\n'
        ),
        "dict-schedule-tz-only.yml": (
            'name: T\non:\n  schedule:\n    - timezone: "America/New_York"\n'
            "  workflow_call: {}\njobs: {}\n"
        ),
        "dict-schedule-6-fields.yml": (
            'name: T\non:\n  schedule:\n    - cron: "0 0 * * * *"\n  workflow_call: {}\njobs: {}\n'
        ),
        "dict-schedule-oob-min.yml": (
            'name: T\non:\n  schedule:\n    - cron: "99 0 * * *"\n  workflow_call: {}\njobs: {}\n'
        ),
        "dict-wc-inputs-int.yml": "name: T\non:\n  workflow_call:\n    inputs: 123\njobs: {}\n",
        "dict-wc-inputs-list.yml": "name: T\non:\n  workflow_call:\n    inputs: []\njobs: {}\n",
        "dict-wc-inputs-bad-id.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      1bad:\n        type: string\njobs: {}\n"
        ),
        "dict-wc-inputs-missing-type.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      label:\n        required: false\njobs: {}\n"
        ),
        "dict-wc-inputs-empty-spec.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n      label: {}\njobs: {}\n"
        ),
        "dict-wc-inputs-null-spec.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n      label:\njobs: {}\n"
        ),
        "dict-wc-inputs-bad-type.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      a:\n        type: choice\njobs: {}\n"
        ),
        "dict-wc-inputs-bad-type-env.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      a:\n        type: environment\njobs: {}\n"
        ),
        "dict-wc-inputs-bad-req.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            '      a:\n        type: string\n        required: "true"\njobs: {}\n'
        ),
        "dict-wc-inputs-bad-desc.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      a:\n        type: string\n        description: 123\njobs: {}\n"
        ),
        "dict-wc-inputs-bad-default.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      a:\n        type: string\n        default: [1, 2]\njobs: {}\n"
        ),
        "dict-wc-inputs-unknown-key.yml": (
            "name: T\non:\n  workflow_call:\n    inputs:\n"
            "      a:\n        type: string\n        extra: 1\njobs: {}\n"
        ),
        "dict-wc-outputs-int.yml": "name: T\non:\n  workflow_call:\n    outputs: 123\njobs: {}\n",
        "dict-wc-outputs-missing-val.yml": (
            "name: T\non:\n  workflow_call:\n    outputs:\n"
            "      o1:\n        description: d\njobs: {}\n"
        ),
        "dict-wc-outputs-empty-val.yml": (
            'name: T\non:\n  workflow_call:\n    outputs:\n      o1:\n        value: ""\njobs: {}\n'
        ),
        "dict-wc-outputs-null.yml": (
            "name: T\non:\n  workflow_call:\n    outputs:\n      o1:\njobs: {}\n"
        ),
        "dict-wc-secrets-int.yml": "name: T\non:\n  workflow_call:\n    secrets: 123\njobs: {}\n",
        "dict-wc-secrets-bad-req.yml": (
            "name: T\non:\n  workflow_call:\n    secrets:\n"
            '      S1:\n        required: "yes"\njobs: {}\n'
        ),
        "dict-wc-secrets-unknown-key.yml": (
            "name: T\non:\n  workflow_call:\n    secrets:\n      S1:\n        extra: 1\njobs: {}\n"
        ),
        "dict-wc-unknown-top-key.yml": (
            "name: T\non:\n  workflow_call:\n    unknown: {}\njobs: {}\n"
        ),
        "malformed.yml": "name: T\non: [unclosed\n",
        "non-mapping.yml": "- workflow_call\n",
    }
    for name, body in invalid_triggers.items():
        (wf_dir / name).write_text(body, encoding="utf-8")
        assert not _is_valid_same_repo_uses(
            f"./.github/workflows/{name}", tmp_path, call_site="job"
        ), name
        assert not _is_valid_same_repo_uses(
            f"$/.github/workflows/{name}", tmp_path, call_site="job"
        ), name

    import zoneinfo

    if zoneinfo.available_timezones():
        bad_tz_name = "dict-schedule-tz-unknown-iana.yml"
        (wf_dir / bad_tz_name).write_text(
            'name: T\non:\n  schedule:\n    - cron: "0 9 * * 1-5"\n'
            '      timezone: "Not/A_Real_Zone"\n  workflow_call: {}\njobs: {}\n',
            encoding="utf-8",
        )
        assert not _is_valid_same_repo_uses(
            f"./.github/workflows/{bad_tz_name}", tmp_path, call_site="job"
        )
        assert not _is_valid_same_repo_uses(
            f"$/.github/workflows/{bad_tz_name}", tmp_path, call_site="job"
        )

    # Verify _uses_values and _uses_line_call_sites preserve job vs step context accurately.
    sample_yaml = textwrap.dedent(
        """\
        name: Sample
        on: [pull_request]
        jobs:
          caller:
            uses: ./.github/workflows/_pytest-shard.yml
          runner:
            runs-on: ubuntu-latest
            steps:
              - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
              - name: Bad Step
                uses: ./.github/workflows/_pytest-shard.yml
        """
    )
    sample_doc = yaml.safe_load(sample_yaml)
    assert _uses_values(sample_doc) == [
        ("job", "./.github/workflows/_pytest-shard.yml"),
        ("step", "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"),
        ("step", "./.github/workflows/_pytest-shard.yml"),
    ]
    assert _uses_line_call_sites(sample_yaml) == {5: "job", 9: "step", 11: "step"}


def test_workflow_token_permissions_are_least_privilege() -> None:
    workflows = _load_workflows()
    for file_name, doc in workflows.items():
        assert doc.get("permissions") == {}, file_name
        for job_id, job in doc["jobs"].items():
            permissions = job.get("permissions")
            assert isinstance(permissions, dict), (file_name, job_id)
            writes = {scope for scope, level in permissions.items() if level == "write"}
            assert writes == WRITE_GRANTS.get((file_name, job_id), frozenset()), (
                file_name,
                job_id,
                sorted(writes),
            )
            if "uses" in job:
                callee = str(job["uses"])
                assert callee.startswith(("$/", "./")), (file_name, job_id, callee)
                assert "steps" not in job, (file_name, job_id)
                callee_name = Path(callee.removeprefix("$/").removeprefix("./")).name
                assert callee_name in workflows, (file_name, job_id, callee)
                continue
            steps = job.get("steps", [])
            assert steps, (file_name, job_id)
            first_step = steps[0]
            assert str(first_step.get("uses", "")).startswith("step-security/harden-runner@"), (
                file_name,
                job_id,
                first_step,
            )
            assert "if" not in first_step, (file_name, job_id)
            for step in steps:
                if str(step.get("uses", "")).startswith("actions/checkout@"):
                    assert step.get("with", {}).get("persist-credentials") is False, (
                        file_name,
                        job_id,
                    )


def test_ci_tool_versions_match_mise_pins() -> None:
    mise_tools = tomllib.loads((REPO_ROOT / "mise.toml").read_text(encoding="utf-8"))["tools"]
    used: list[tuple[str, str]] = []
    for doc in _load_workflows().values():
        for job in doc["jobs"].values():
            for step in job.get("steps", []):
                uses = str(step.get("uses", ""))
                inputs = step.get("with") or {}
                env = step.get("env") or {}
                if uses.startswith("astral-sh/setup-uv@"):
                    used.append(("uv", str(inputs["version"])))
                elif uses.startswith("aquasecurity/trivy-action@"):
                    used.append(("trivy", str(inputs["version"])))
                elif uses.startswith("zizmorcore/zizmor-action@"):
                    used.append(("zizmor", str(inputs["version"])))
                elif uses.startswith("anchore/sbom-action@"):
                    used.append(("syft", str(inputs["syft-version"])))
                elif "GITLEAKS_IMAGE" in env:
                    image = re.fullmatch(
                        r"ghcr\.io/gitleaks/gitleaks:v([0-9.]+)@sha256:[0-9a-f]{64}",
                        env["GITLEAKS_IMAGE"],
                    )
                    assert image, env["GITLEAKS_IMAGE"]
                    used.append(("gitleaks", image[1]))
    docker_uv_pins: list[str] = []
    for dockerfile in sorted((REPO_ROOT / "docker").glob("Dockerfile.*")):
        for ver in re.findall(
            r"(?m)^COPY\s+--from=ghcr\.io/astral-sh/uv:([^\s@]+)",
            dockerfile.read_text(encoding="utf-8"),
        ):
            docker_uv_pins.append(ver)
            used.append(("uv", ver))
    assert len(docker_uv_pins) >= 2, f"expected uv pins in Dockerfiles, got {docker_uv_pins}"
    assert {tool for tool, _ in used} == {"uv", "trivy", "zizmor", "syft", "gitleaks"}
    by_tool: dict[str, set[str]] = {}
    for tool, version in used:
        assert version.removeprefix("v").startswith(f"{mise_tools[tool]}."), (tool, version)
        by_tool.setdefault(tool, set()).add(version)
    for tool, versions in by_tool.items():
        assert len(versions) == 1, f"divergent {tool} versions across workflows: {sorted(versions)}"


def test_pre_commit_hooks_are_sha_pinned_and_match_mise() -> None:
    mise_tools = tomllib.loads((REPO_ROOT / "mise.toml").read_text(encoding="utf-8"))["tools"]
    hook_tool = {
        "https://github.com/astral-sh/ruff-pre-commit": "ruff",
        "https://github.com/gitleaks/gitleaks": "gitleaks",
        "https://github.com/zizmorcore/zizmor-pre-commit": "zizmor",
    }
    config_text = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    config_lines = config_text.splitlines()
    remote_repos = [r for r in yaml.safe_load(config_text)["repos"] if r["repo"] != "local"]
    assert remote_repos
    for repo in remote_repos:
        assert FULL_SHA.fullmatch(str(repo["rev"])), repo["repo"]
        rev_line = next(line for line in config_lines if str(repo["rev"]) in line)
        match = PRE_COMMIT_REV.match(rev_line)
        assert match is not None and match["tag"], repo["repo"]
        tool = hook_tool.get(repo["repo"])
        if tool is not None:
            assert match["tag"].removeprefix("v").startswith(f"{mise_tools[tool]}."), repo["repo"]


DOCKERFILE_FROM_LINE = re.compile(r"^FROM\s+(?P<rest>.+?)\s*$", re.IGNORECASE)
DOCKERFILE_INDENTED_FROM_LINE = re.compile(r"^\s+FROM\s+", re.IGNORECASE)
DOCKERFILE_PINNED_FROM = re.compile(
    r"^(?:--platform=\S+\s+)?(?P<image>(?:[^\s:/@$]+/)+[^\s:/@$]+):(?P<tag>[^\s@$]+)@sha256:(?P<digest>[0-9a-f]{64})(?:\s+(?i:AS)\s+\S+)?$"
)
COMPOSE_FILENAME_RE = re.compile(
    r"(docker-)?compose(-[\w]+)?(?>\.[\w-]+)?\.ya?ml", re.IGNORECASE | re.ASCII
)
# Explicit allowlist for `package-ecosystem: "docker"` ignores on `/docker` (ADR-0032 §4).
PERMITTED_DOCKER_IGNORES = frozenset({"python"})
EXPECTED_DOCKER_PYTHON_UPDATE_TYPES = [
    "version-update:semver-major",
    "version-update:semver-minor",
]


def _discover_compose_files(docker_dir: Path) -> list[Path]:
    """Return Compose files in `docker_dir` matched by dependabot-core docker_compose fetcher."""
    return sorted(
        p for p in docker_dir.iterdir() if p.is_file() and COMPOSE_FILENAME_RE.search(p.name)
    )


def _split_docker_image_ref(image_ref: str) -> tuple[str, str]:
    """Split a Docker image reference into (image_name, tag), stripping any @sha256 digest."""
    without_digest = image_ref.split("@", 1)[0]
    last_slash = without_digest.rfind("/")
    colon = without_digest.rfind(":")
    if colon > last_slash:
        return without_digest[:colon], without_digest[colon + 1 :]
    return without_digest, ""


def _dependabot_docker_dependency_name(image_name: str) -> str:
    """Strip registry host the same way dependabot-core sets Docker Dependency.name."""
    if "/" not in image_name:
        return image_name
    first, rest = image_name.split("/", 1)
    if "." in first or ":" in first or first == "localhost":
        return rest
    return image_name


def _dependabot_wildcard_match(pattern: str, dependency_name: str) -> bool:
    """Case-insensitive `*` wildcard match mirroring UpdateConfig.wildcard_match?."""
    regex = "^" + ".*".join(re.escape(part) for part in pattern.split("*")) + "$"
    return re.match(regex, dependency_name, re.IGNORECASE) is not None


def _dockerfile_pinned_from_images(
    compose_path: Path, svc: dict[str, Any], resolved_docker_dir: Path
) -> set[str] | None:
    """Return digest-pinned column-1 static FROM images for a local Compose build, or None."""
    if svc.get("pull_policy") != "never" or "build" not in svc:
        return None
    build = svc["build"]
    if isinstance(build, str):
        context = build
        dockerfile_rel = "Dockerfile"
    elif isinstance(build, dict) and isinstance(build.get("dockerfile"), str):
        context = str(build.get("context", "."))
        dockerfile_rel = build["dockerfile"]
    else:
        return None
    dockerfile_path = (compose_path.parent / context / dockerfile_rel).resolve()
    if (
        not dockerfile_path.is_file()
        or dockerfile_path.parent != resolved_docker_dir
        or not dockerfile_path.name.startswith("Dockerfile.")
    ):
        return None
    upstream_from_images: set[str] = set()
    for raw_line in dockerfile_path.read_text(encoding="utf-8").splitlines():
        if DOCKERFILE_INDENTED_FROM_LINE.match(raw_line):
            return None
        from_match = DOCKERFILE_FROM_LINE.match(raw_line)
        if from_match is None:
            continue
        pinned = DOCKERFILE_PINNED_FROM.fullmatch(from_match["rest"])
        if pinned is None or pinned["tag"].lower() == "latest":
            return None
        upstream_from_images.add(pinned["image"])
    return upstream_from_images or None


def _local_compose_builds_with_pinned_dockerfiles(docker_dir: Path) -> dict[str, dict[str, Any]]:
    """Return local-only Compose builds (pull_policy: never + build.dockerfile in /docker).

    Each returned image maps to metadata including its tag, backing Dockerfile path, and
    digest-pinned upstream FROM images tracked by the Dependabot `docker` ecosystem on `/docker`.
    """
    resolved_docker_dir = docker_dir.resolve()
    local_builds: dict[str, dict[str, Any]] = {}
    for compose_path in _discover_compose_files(docker_dir):
        doc = yaml.safe_load(compose_path.read_text(encoding="utf-8")) or {}
        for svc_name, svc in (doc.get("services") or {}).items():
            if not isinstance(svc, dict) or not isinstance(svc.get("image"), str):
                continue
            upstream_from_images = _dockerfile_pinned_from_images(
                compose_path, svc, resolved_docker_dir
            )
            if upstream_from_images is None:
                continue
            image_name, tag = _split_docker_image_ref(svc["image"])
            local_builds[image_name] = {
                "tag": tag,
                "compose_file": compose_path.name,
                "service": svc_name,
                "upstream_from_images": upstream_from_images,
            }
    return local_builds


def _assert_dependabot_docker_compose_local_ignore_policy(
    dependabot_config: dict[str, Any], docker_dir: Path
) -> None:
    """Enforce exact Dependabot docker-compose ignore semantics for local-only versioned builds."""
    updates = dependabot_config["updates"]
    (compose_upd,) = [
        u
        for u in updates
        if u["package-ecosystem"] == "docker-compose" and u["directory"] == "/docker"
    ]
    (docker_upd,) = [
        u for u in updates if u["package-ecosystem"] == "docker" and u["directory"] == "/docker"
    ]

    for job in (docker_upd, compose_upd):
        eco = job["package-ecosystem"]
        limit = job.get("open-pull-requests-limit")
        assert isinstance(limit, int) and not isinstance(limit, bool) and limit > 0, (
            f"{eco} /docker job must set positive integer open-pull-requests-limit, got {limit!r}"
        )
        assert "allow" not in job, (
            f"{eco} /docker job must not restrict coverage with 'allow': {job['allow']!r}"
        )
        assert "exclude-paths" not in job, (
            f"{eco} /docker job must not hide files with 'exclude-paths': {job['exclude-paths']!r}"
        )
        assert "target-branch" not in job, (
            f"{eco} /docker job must target the default branch (no 'target-branch'): "
            f"{job['target-branch']!r}"
        )

    resolved_docker_dir = docker_dir.resolve()
    local_builds: dict[str, dict[str, Any]] = {}
    required_local_ignores: dict[str, dict[str, Any]] = {}
    published_images: set[str] = set()
    non_local_images: set[str] = set()

    for compose_path in _discover_compose_files(docker_dir):
        doc = yaml.safe_load(compose_path.read_text(encoding="utf-8")) or {}
        for svc_name, svc in (doc.get("services") or {}).items():
            if not isinstance(svc, dict) or not isinstance(svc.get("image"), str):
                continue
            image_name, tag = _split_docker_image_ref(svc["image"])
            if svc.get("pull_policy") == "never" and "build" in svc:
                upstream_from_images = _dockerfile_pinned_from_images(
                    compose_path, svc, resolved_docker_dir
                )
                if tag and tag.lower() != "latest":
                    assert upstream_from_images is not None, (
                        f"{compose_path.name} service {svc_name!r} uses local-only versioned image "
                        f"{svc['image']!r} without a digest-pinned Dockerfile in /docker"
                    )
                    meta = {
                        "tag": tag,
                        "compose_file": compose_path.name,
                        "service": svc_name,
                        "upstream_from_images": upstream_from_images,
                    }
                    local_builds[image_name] = meta
                    required_local_ignores[image_name] = meta
                elif upstream_from_images is not None:
                    local_builds[image_name] = {
                        "tag": tag,
                        "compose_file": compose_path.name,
                        "service": svc_name,
                        "upstream_from_images": upstream_from_images,
                    }
            else:
                non_local_images.add(image_name)
                if svc.get("pull_policy") != "never" and "build" not in svc:
                    published_images.add(image_name)

    assert "tier0-sota-ibkr-paper" in required_local_ignores
    assert {
        "valkey/valkey",
        "grafana/grafana",
        "otel/opentelemetry-collector-contrib",
    } <= published_images

    compose_ignores = compose_upd.get("ignore", [])
    compose_ignore_names = [str(entry["dependency-name"]) for entry in compose_ignores]
    assert len(compose_ignore_names) == len(set(compose_ignore_names)), compose_ignore_names
    compose_ignore_map = {str(entry["dependency-name"]): entry for entry in compose_ignores}

    non_local_targets = {
        candidate
        for img in non_local_images
        for candidate in (img, _dependabot_docker_dependency_name(img))
    }
    for pattern in compose_ignore_names:
        matched_non_local = sorted(
            target for target in non_local_targets if _dependabot_wildcard_match(pattern, target)
        )
        assert not matched_non_local, (
            f"docker-compose ignore pattern {pattern!r} matches non-local Compose image(s) "
            f"{matched_non_local}; non-local Compose services must remain tracked"
        )

    for image_name, meta in required_local_ignores.items():
        assert image_name in compose_ignore_map, (
            f"local-only versioned Compose image {image_name}:{meta['tag']} "
            f"({meta['compose_file']} service {meta['service']!r}) must be completely ignored "
            f"in .github/dependabot.yml docker-compose to avoid Docker Hub 401 lookups"
        )
        entry = compose_ignore_map[image_name]
        assert set(entry.keys()) == {"dependency-name"}, (
            f"local-only Compose ignore for {image_name!r} must omit versions/update-types "
            f"so dependabot-core evaluates completely_ignored? before registry calls: {entry!r}"
        )

    for dep_name, entry in compose_ignore_map.items():
        if not (entry.get("versions") or entry.get("update-types")):
            assert dep_name in local_builds, (
                f"all-versions docker-compose ignore {dep_name!r} is only permitted for local-only "
                f"pull_policy: never builds with a digest-pinned Dockerfile in /docker"
            )
    assert set(compose_ignore_map) == set(required_local_ignores), (
        f"unexpected docker-compose ignore entries: {sorted(compose_ignore_map)} "
        f"(permitted={sorted(required_local_ignores)})"
    )

    upstream_targets = {
        candidate
        for meta in required_local_ignores.values()
        for from_img in meta["upstream_from_images"]
        for candidate in (from_img, _dependabot_docker_dependency_name(from_img))
    }
    assert {"ghcr.io/gnzsnz/ib-gateway", "gnzsnz/ib-gateway"} <= upstream_targets
    docker_ignores = docker_upd.get("ignore", [])
    for entry in docker_ignores:
        pattern = str(entry["dependency-name"])
        matched_upstream = sorted(
            target for target in upstream_targets if _dependabot_wildcard_match(pattern, target)
        )
        assert not matched_upstream, (
            f"docker ignore pattern {pattern!r} matches tracked upstream base image(s) "
            f"{matched_upstream}; upstream Dockerfile bases must remain tracked on /docker"
        )
        assert pattern in PERMITTED_DOCKER_IGNORES, (
            f"unexpected docker ignore pattern {pattern!r}; "
            f"permitted={sorted(PERMITTED_DOCKER_IGNORES)}"
        )
    python_ignores = [
        entry for entry in docker_ignores if str(entry["dependency-name"]).lower() == "python"
    ]
    assert len(python_ignores) == 1, (
        f"docker /docker must have exactly one python ignore entry, got {python_ignores!r}"
    )
    (python_ignore,) = python_ignores
    assert set(python_ignore.keys()) == {"dependency-name", "update-types"}, (
        f"docker python ignore must carry only dependency-name and update-types "
        f"(no versions/blanket hold): {python_ignore!r}"
    )
    assert python_ignore["update-types"] == EXPECTED_DOCKER_PYTHON_UPDATE_TYPES, (
        f"docker python ignore must hold only {EXPECTED_DOCKER_PYTHON_UPDATE_TYPES!r}, "
        f"got {python_ignore['update-types']!r}"
    )


def _dependabot_ignore_lines(config_text: str) -> list[tuple[int, str]]:
    """Return (line index, line) of every `- dependency-name:` entry inside an `ignore:` block."""
    lines = config_text.splitlines()
    entries: list[tuple[int, str]] = []
    block_indent: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if block_indent is not None and indent <= block_indent:
            block_indent = None
        if re.fullmatch(r"ignore:", stripped):
            block_indent = indent
        elif block_indent is not None and re.match(r"-\s+dependency-name:", stripped):
            entries.append((idx, line))
    return entries


def _assert_dependabot_ignore_comments(config_text: str, updates: list[dict[str, Any]]) -> None:
    """Verify every ignore entry has a dated comment naming its dependency and re-open trigger."""
    ignores = [(u["package-ecosystem"], i) for u in updates for i in u.get("ignore", [])]
    config_lines = config_text.splitlines()
    ignore_lines = _dependabot_ignore_lines(config_text)
    assert len(ignore_lines) == len(ignores)
    for (eco, entry), (idx, line) in zip(ignores, ignore_lines, strict=True):
        reason = re.fullmatch(r"#\s*(\d{4}-\d{2}-\d{2}): (\S.*)", config_lines[idx - 1].strip())
        assert reason is not None, f"ignore entry without a dated reason above it: {line.strip()!r}"
        date.fromisoformat(reason[1])
        text = reason[2]
        assert str(entry["dependency-name"]) in text, (eco, text)
        assert "https://" in text or "pyproject.toml" in text, (eco, text)
        assert "re-open when" in text, (eco, text)


def _insert_dated_dependabot_ignore(
    config_text: str,
    ecosystem: str,
    dep_name: str,
    extra_lines: tuple[str, ...] = (),
) -> str:
    """Insert a syntactically dated ignore entry into a Dependabot ecosystem block."""
    anchor = f'  - package-ecosystem: "{ecosystem}"'
    lines = config_text.splitlines()
    start = next(i for i, line in enumerate(lines) if line == anchor)
    ignore_idx = next(i for i in range(start + 1, len(lines)) if lines[i] == "    ignore:")
    injected = [
        f"      # 2026-12-14: {dep_name} synthetic evasion fixture "
        "(https://example.invalid/fixture); re-open when fixture ends",
        f'      - dependency-name: "{dep_name}"',
        *[f"        {extra}" for extra in extra_lines],
    ]
    return "\n".join([*lines[: ignore_idx + 1], *injected, *lines[ignore_idx + 1 :]]) + "\n"


def test_dependabot_covers_every_pinned_ecosystem() -> None:
    config_text = (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    updates = config["updates"]
    ecosystems = {update["package-ecosystem"] for update in updates}
    assert {"uv", "github-actions", "docker", "docker-compose", "pre-commit"} <= ecosystems
    directories = {(u["package-ecosystem"], u["directory"]) for u in updates}
    assert {
        ("uv", "/"),
        ("github-actions", "/"),
        ("docker", "/docker"),
        ("docker-compose", "/docker"),
        ("pre-commit", "/"),
    } <= directories
    for update in updates:
        assert update["schedule"]["interval"] == "weekly", update["package-ecosystem"]
        assert update["cooldown"]["default-days"] >= 7, update["package-ecosystem"]
        assert update.get("groups"), update["package-ecosystem"]
        limit = update.get("open-pull-requests-limit")
        assert isinstance(limit, int) and not isinstance(limit, bool) and limit > 0, (
            update["package-ecosystem"],
            limit,
        )
        assert "allow" not in update, update["package-ecosystem"]
        assert "exclude-paths" not in update, update["package-ecosystem"]
    (uv,) = [update for update in updates if update["package-ecosystem"] == "uv"]
    assert uv["versioning-strategy"] == "lockfile-only"
    # fetch-metadata reports the highest semver change of a pull request: patches need a group
    # of their own for the uv-patch auto-merge rule to ever apply.
    assert uv["groups"]["uv-patch"]["update-types"] == ["patch"]
    assert "patch" not in uv["groups"]["uv-minor"]["update-types"]
    # Holds: every ignore entry carries, on the comment line just above it, a date, a reason that
    # names the held dependency and its source, and the trigger that re-opens it.
    ignores = [(u["package-ecosystem"], i) for u in updates for i in u.get("ignore", [])]
    held = {(eco, str(entry["dependency-name"])) for eco, entry in ignores}
    assert {("uv", "numpy"), ("uv", "mcp"), ("docker", "python")} <= held
    local_compose_builds = _local_compose_builds_with_pinned_dockerfiles(REPO_ROOT / "docker")
    for eco, entry in ignores:
        has_narrow_scope = bool(entry.get("versions") or entry.get("update-types"))
        if eco == "docker-compose" and not has_narrow_scope:
            dep_name = str(entry["dependency-name"])
            assert dep_name in local_compose_builds, (
                f"all-versions docker-compose ignore {dep_name!r} requires a local-only "
                f"pull_policy: never build in docker/compose*.yml with a digest-pinned "
                f"Dockerfile in /docker; eligible={sorted(local_compose_builds)}"
            )
        else:
            assert has_narrow_scope, (eco, entry)
    _assert_dependabot_ignore_comments(config_text, updates)
    # Dependabot resolves a SHA-pinned hook through its `# frozen:` comment; without one it moves
    # the hook to the HEAD of the hook repository's default branch.
    hook_config = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    rev_lines = [line for line in hook_config.splitlines() if line.lstrip().startswith("rev:")]
    assert rev_lines
    assert all("# frozen: " in line for line in rev_lines), rev_lines
    # A minor bump of a hook that mise.toml pins is red until the toolchain pull request, so those
    # hooks get the first pre-commit group and every other group excludes them.
    (hooks,) = [u for u in updates if u["package-ecosystem"] == "pre-commit"]
    hook_groups = list(hooks["groups"].values())
    assert set(hook_groups[0]["patterns"]) == MISE_PINNED_HOOKS
    for group in hook_groups[1:]:
        assert set(group.get("exclude-patterns", [])) >= MISE_PINNED_HOOKS, group
    # uv inside Dockerfiles moves in lockstep with mise.toml + workflows, so keep it separated
    # from python/alpine bumps in the docker ecosystem.
    (docker_eco,) = [u for u in updates if u["package-ecosystem"] == "docker"]
    docker_groups = list(docker_eco["groups"].values())
    assert next(iter(docker_eco["groups"])) == "docker-with-mise-pins"
    assert set(docker_groups[0]["patterns"]) == {"ghcr.io/astral-sh/uv"}
    for group in docker_groups[1:]:
        assert "ghcr.io/astral-sh/uv" in set(group.get("exclude-patterns", [])), group
    # The auto-merge group must name exactly the actions that the required checks (and their
    # upstream gate jobs) run.
    workflows = _load_workflows()
    required_workflow_actions: set[str] = set()
    for file_name in ("ci.yml", "security.yml"):
        wf_jobs = workflows[file_name]["jobs"]
        for job_id, job in wf_jobs.items():
            if str(job.get("name", job_id)) not in REQUIRED_CHECKS:
                continue
            for dep_id in _needed_job_ids(wf_jobs, job_id):
                for step in wf_jobs[dep_id].get("steps", []):
                    if "uses" in step:
                        required_workflow_actions.add(str(step["uses"]).split("@", 1)[0])
    (actions,) = [u for u in updates if u["package-ecosystem"] == "github-actions"]
    assert next(iter(actions["groups"])) == "actions-in-required-checks"
    assert (
        set(actions["groups"]["actions-in-required-checks"]["patterns"])
        == required_workflow_actions
    )


def test_dependabot_docker_compose_excludes_local_versioned_builds_only(tmp_path: Path) -> None:
    """Ignore only local-only versioned Compose builds; keep published & base images tracked."""
    config_text = (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    docker_dir = REPO_ROOT / "docker"
    _assert_dependabot_docker_compose_local_ignore_policy(config, docker_dir)

    # Negative control 1: scoping the local-only build ignore with update-types defeats
    # dependabot-core's completely_ignored? pre-registry short-circuit and must fail.
    scoped_update_types = copy.deepcopy(config)
    (compose_upd,) = [
        u for u in scoped_update_types["updates"] if u["package-ecosystem"] == "docker-compose"
    ]
    compose_upd["ignore"] = [
        {
            "dependency-name": "tier0-sota-ibkr-paper",
            "update-types": ["version-update:semver-major", "version-update:semver-minor"],
        }
    ]
    with pytest.raises(AssertionError, match="omit versions/update-types"):
        _assert_dependabot_docker_compose_local_ignore_policy(scoped_update_types, docker_dir)

    # Negative control 2: scoping with versions: [">=0"] (not ALL_VERSIONS ">= 0") also fails
    # completely_ignored? in dependabot-core and must be rejected.
    scoped_versions = copy.deepcopy(config)
    (compose_upd,) = [
        u for u in scoped_versions["updates"] if u["package-ecosystem"] == "docker-compose"
    ]
    compose_upd["ignore"] = [
        {
            "dependency-name": "tier0-sota-ibkr-paper",
            "versions": [">=0"],
        }
    ]
    with pytest.raises(AssertionError, match="omit versions/update-types"):
        _assert_dependabot_docker_compose_local_ignore_policy(scoped_versions, docker_dir)

    # Negative control 3: ignoring a published Compose image (exact or wildcard) must fail,
    # even when accompanied by a validly dated governance comment and versions bound.
    for dep_name, extra_lines, expected_match in (
        ("valkey/valkey", (), "valkey/valkey"),
        ("valkey/*", ('versions: [">= 0"]',), "valkey/valkey"),
        ("VALKEY/*", ('versions: [">= 0"]',), "valkey/valkey"),
    ):
        mutated_text = _insert_dated_dependabot_ignore(
            config_text, "docker-compose", dep_name, extra_lines
        )
        mutated_cfg = yaml.safe_load(mutated_text)
        _assert_dependabot_ignore_comments(mutated_text, mutated_cfg["updates"])
        with pytest.raises(AssertionError, match=expected_match):
            _assert_dependabot_docker_compose_local_ignore_policy(mutated_cfg, docker_dir)

    # Negative control 4: ignoring the digest-pinned upstream base in docker/ must fail for
    # full ref, Dependabot registry-stripped Dependency.name (`gnzsnz/ib-gateway`), unscoped,
    # and case-insensitive `*` wildcard patterns (`gnzsnz/*`, `GNZSNZ/*`), even when dated.
    for dep_name, extra_lines, expected_match in (
        ("ghcr.io/gnzsnz/ib-gateway", ('versions: [">=11"]',), "ib-gateway"),
        ("gnzsnz/ib-gateway", ('versions: [">= 0"]',), "gnzsnz/ib-gateway"),
        ("gnzsnz/ib-gateway", (), "gnzsnz/ib-gateway"),
        ("gnzsnz/*", ('versions: [">= 0"]',), "gnzsnz/ib-gateway"),
        ("GNZSNZ/*", ('versions: [">= 0"]',), "gnzsnz/ib-gateway"),
    ):
        mutated_text = _insert_dated_dependabot_ignore(config_text, "docker", dep_name, extra_lines)
        mutated_cfg = yaml.safe_load(mutated_text)
        _assert_dependabot_ignore_comments(mutated_text, mutated_cfg["updates"])
        with pytest.raises(AssertionError, match=expected_match):
            _assert_dependabot_docker_compose_local_ignore_policy(mutated_cfg, docker_dir)

    # Negative control 5 (57/e7224 + P1-1): unpinned FROM (missing @sha256 digest) AND indented
    # FROM (invisible to dependabot-core's column-1 parser) must both fail on isolated fixtures
    # while the genuine pinned copy passes.
    isolated_docker = tmp_path / "docker_p1_1"
    isolated_docker.mkdir()
    for fname in ("compose.ibkr-paper.yml", "compose.sota.yml", "Dockerfile.ibkr-paper"):
        shutil.copy2(docker_dir / fname, isolated_docker / fname)
    _assert_dependabot_docker_compose_local_ignore_policy(config, isolated_docker)

    ibkr_df = isolated_docker / "Dockerfile.ibkr-paper"
    pinned_text = ibkr_df.read_text(encoding="utf-8")
    unpinned_text = re.sub(r"@sha256:[0-9a-f]{64}", "", pinned_text)
    assert unpinned_text != pinned_text
    ibkr_df.write_text(unpinned_text, encoding="utf-8")
    with pytest.raises(AssertionError, match="without a digest-pinned Dockerfile in /docker"):
        _assert_dependabot_docker_compose_local_ignore_policy(config, isolated_docker)

    indented_text = pinned_text.replace("FROM ", "  FROM ", 1)
    assert indented_text != pinned_text
    ibkr_df.write_text(indented_text, encoding="utf-8")
    with pytest.raises(AssertionError, match="without a digest-pinned Dockerfile in /docker"):
        _assert_dependabot_docker_compose_local_ignore_policy(config, isolated_docker)

    # Negative control 6 (P1-2 + R2 P1): restrictive allow, open-pull-requests-limit: 0,
    # exclude-paths, and target-branch must each fail on BOTH /docker jobs.
    for eco, key, val, expected_match in (
        ("docker", "allow", [{"dependency-name": "python"}], "restrict coverage with 'allow'"),
        (
            "docker-compose",
            "allow",
            [{"dependency-name": "valkey/valkey"}],
            "restrict coverage with 'allow'",
        ),
        ("docker", "open-pull-requests-limit", 0, "positive integer open-pull-requests-limit"),
        (
            "docker-compose",
            "open-pull-requests-limit",
            0,
            "positive integer open-pull-requests-limit",
        ),
        (
            "docker",
            "exclude-paths",
            ["**/Dockerfile.ibkr-paper"],
            "hide files with 'exclude-paths'",
        ),
        (
            "docker-compose",
            "exclude-paths",
            ["compose.sota.yml"],
            "hide files with 'exclude-paths'",
        ),
        ("docker", "target-branch", "maintenance", "no 'target-branch'"),
        ("docker-compose", "target-branch", "maintenance", "no 'target-branch'"),
    ):
        restricted_cfg = copy.deepcopy(config)
        (job,) = [u for u in restricted_cfg["updates"] if u["package-ecosystem"] == eco]
        job[key] = val
        with pytest.raises(AssertionError, match=expected_match):
            _assert_dependabot_docker_compose_local_ignore_policy(restricted_cfg, docker_dir)

    # Negative control 7 (P2-1): docker /docker must keep exactly one python major/minor hold
    # (reject duplicate python with versions: [">= 0"], broadened semver-patch, and blanket hold).
    dup_py_text = _insert_dated_dependabot_ignore(
        config_text, "docker", "python", ('versions: [">= 0"]',)
    )
    dup_py_cfg = yaml.safe_load(dup_py_text)
    _assert_dependabot_ignore_comments(dup_py_text, dup_py_cfg["updates"])
    with pytest.raises(AssertionError, match="exactly one python ignore entry"):
        _assert_dependabot_docker_compose_local_ignore_policy(dup_py_cfg, docker_dir)

    patch_py_cfg = copy.deepcopy(config)
    (docker_upd,) = [u for u in patch_py_cfg["updates"] if u["package-ecosystem"] == "docker"]
    docker_upd["ignore"][0]["update-types"].append("version-update:semver-patch")
    with pytest.raises(AssertionError, match="must hold only"):
        _assert_dependabot_docker_compose_local_ignore_policy(patch_py_cfg, docker_dir)

    blanket_py_cfg = copy.deepcopy(config)
    (docker_upd,) = [u for u in blanket_py_cfg["updates"] if u["package-ecosystem"] == "docker"]
    docker_upd["ignore"] = [{"dependency-name": "python"}]
    with pytest.raises(AssertionError, match="no versions/blanket hold"):
        _assert_dependabot_docker_compose_local_ignore_policy(blanket_py_cfg, docker_dir)

    # Negative control 8 (P2-2): alternate Compose filenames matched by dependabot-core's
    # docker_compose/file_fetcher.rb FILENAME_REGEX (case-insensitive, unanchored, single dot
    # qualifier) and pull-capable build services must not collide with the local-only exemption,
    # whereas non-matching filenames (`compose.extra.other.yml`) are excluded and a distinct
    # published service in a matched alternate filename passes.
    matcher_probe_dir = tmp_path / "docker_p2_2_matcher"
    matcher_probe_dir.mkdir()
    for fname in ("DOCKER-COMPOSE.YAML", "prod.compose.yaml", "compose.extra.other.yml"):
        (matcher_probe_dir / fname).write_text("services: {}\n", encoding="utf-8")
    discovered_names = [p.name for p in _discover_compose_files(matcher_probe_dir)]
    assert discovered_names == ["DOCKER-COMPOSE.YAML", "prod.compose.yaml"]

    distinct_docker = tmp_path / "docker_p2_2_distinct"
    distinct_docker.mkdir()
    for fname in ("compose.ibkr-paper.yml", "compose.sota.yml", "Dockerfile.ibkr-paper"):
        shutil.copy2(docker_dir / fname, distinct_docker / fname)
    (distinct_docker / "docker-compose.yaml").write_text(
        "services:\n  distinct:\n    image: registry.example.org/distinct-tool:1.2.3\n",
        encoding="utf-8",
    )
    _assert_dependabot_docker_compose_local_ignore_policy(config, distinct_docker)

    for idx, (alt_name, service_yaml) in enumerate(
        (
            (
                "docker-compose.yaml",
                "services:\n  extra:\n"
                "    image: registry.example.org/tier0-sota-ibkr-paper:1.2.3\n",
            ),
            (
                "DOCKER-COMPOSE.YAML",
                "services:\n  extra:\n"
                "    image: registry.example.org/tier0-sota-ibkr-paper:1.2.3\n",
            ),
            (
                "prod.compose.yaml",
                "services:\n  extra:\n"
                "    image: registry.example.org/tier0-sota-ibkr-paper:1.2.3\n",
            ),
            (
                "compose.new.yaml",
                "services:\n  extra:\n    image: tier0-sota-ibkr-paper:1.2.3\n",
            ),
            (
                "compose.pullable.yml",
                "services:\n  pullable:\n    image: tier0-sota-ibkr-paper:1.2.3\n"
                "    pull_policy: missing\n    build: .\n",
            ),
        )
    ):
        colliding_docker = tmp_path / f"docker_p2_2_collide_{idx}"
        colliding_docker.mkdir()
        for fname in ("compose.ibkr-paper.yml", "compose.sota.yml", "Dockerfile.ibkr-paper"):
            shutil.copy2(docker_dir / fname, colliding_docker / fname)
        (colliding_docker / alt_name).write_text(service_yaml, encoding="utf-8")
        with pytest.raises(AssertionError, match="tier0-sota-ibkr-paper"):
            _assert_dependabot_docker_compose_local_ignore_policy(config, colliding_docker)


def test_dependabot_auto_merge_is_scoped_and_spoof_proof() -> None:
    workflow_text = (WORKFLOWS_DIR / "dependabot-auto-merge.yml").read_text(encoding="utf-8")
    doc = _load_workflows()["dependabot-auto-merge.yml"]
    assert set(_triggers(doc)) == {"pull_request"}
    (job,) = doc["jobs"].values()
    # The pull request author, not the actor of the triggering event, identifies Dependabot,
    # and the job condition is a conjunction, so no clause can widen it.
    assert "||" not in job["if"]
    assert "github.event.pull_request.user.login == 'dependabot[bot]'" in job["if"].split(" && ")
    assert "github.actor" not in workflow_text
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert len(job["steps"]) == 3
    harden_step, metadata, merge_step = job["steps"]
    assert str(harden_step["uses"]).startswith("step-security/harden-runner@")
    assert "if" not in harden_step
    assert str(metadata["uses"]).startswith("dependabot/fetch-metadata@")
    assert metadata["id"] == "metadata"
    # Default verification: fetch-metadata checks that dependabot[bot] authored the pull request
    # and its first commit, and that commit's signature; the skip inputs turn those checks off.
    assert not {"skip-commit-verification", "skip-verification"} & set(metadata.get("with", {}))
    assert merge_step["run"] == 'gh pr merge --auto --squash "$PR_URL"'
    # Exactly one group, patch or minor only: no other group, ecosystem or major can qualify.
    condition = " ".join(str(merge_step["if"]).split())
    assert condition == (
        "steps.metadata.outputs.dependency-group == 'actions-in-required-checks'"
        " && (steps.metadata.outputs.update-type == 'version-update:semver-patch'"
        " || steps.metadata.outputs.update-type == 'version-update:semver-minor')"
    )
    dependabot = yaml.safe_load(
        (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    (actions,) = [u for u in dependabot["updates"] if u["package-ecosystem"] == "github-actions"]
    assert "actions-in-required-checks" in actions["groups"]


def test_dependency_review_runs_on_every_pull_request() -> None:
    doc = _load_workflows()["dependency-review.yml"]
    triggers = _triggers(doc)
    assert set(triggers) == {"pull_request"}
    assert not set(triggers["pull_request"]) & {"paths", "paths-ignore", "branches-ignore", "types"}
    assert "main" in triggers["pull_request"].get("branches", ["main"])
    (job_id,) = doc["jobs"]
    job = doc["jobs"][job_id]
    assert job["name"] == "Dependency Review"
    # A skipped or tolerated job reports success, which a check that may become required
    # must not do.
    assert not {"if", "needs", "strategy", "continue-on-error"} & set(job)
    (review,) = [
        step
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/dependency-review-action@")
    ]
    assert not {"if", "continue-on-error"} & set(review)
    inputs = review.get("with", {})
    assert inputs.get("fail-on-severity") in {"low", "moderate", "high", "critical"}
    # warn-only overrides fail-on-severity; vulnerability-check: false skips the check itself;
    # a config-file can set either unseen; fail-on-scopes and allow-ghsas narrow what fails.
    assert not {
        "warn-only",
        "vulnerability-check",
        "config-file",
        "fail-on-scopes",
        "allow-ghsas",
    } & set(inputs)


def test_release_attests_build_provenance_and_sbom() -> None:
    jobs = _load_workflows()["release.yml"]["jobs"]
    attest = jobs["attest"]
    assert attest["needs"] == ["verify-and-package"]
    assert not {"if", "continue-on-error"} & set(attest)
    assert attest["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
    }
    # The signing job builds nothing: it attests the assets the verified job uploaded.
    uses = [str(step.get("uses", "")) for step in attest["steps"]]
    assert not any(u.startswith(("actions/checkout@", "astral-sh/setup-uv@")) for u in uses)
    attest_steps = [
        step for step in attest["steps"] if str(step.get("uses", "")).startswith("actions/attest@")
    ]
    assert len(attest_steps) == 2
    assert not any({"if", "continue-on-error"} & set(step) for step in attest_steps)
    # No predicate inputs: actions/attest generates SLSA build provenance for every asset
    # listed in SHA256SUMS.txt.
    assert attest_steps[0]["with"] == {"subject-checksums": "dist/SHA256SUMS.txt"}
    assert attest_steps[1]["with"]["sbom-path"] == "dist/noesis.sbom.cdx.json"
    assert "attest" in jobs["draft-release"]["needs"]
    for job_id, job in jobs.items():
        if job_id != "attest":
            assert "id-token" not in job["permissions"], job_id


def test_zizmor_audits_the_repository_root() -> None:
    jobs = _load_workflows()["security.yml"]["jobs"]

    def zizmor_inputs(job_id: str) -> dict[str, Any]:
        (step,) = [
            s for s in jobs[job_id]["steps"] if str(s.get("uses", "")).startswith("zizmorcore/")
        ]
        assert not {"if", "continue-on-error"} & set(step)
        return step["with"]

    required = zizmor_inputs("zizmor")
    assert required["inputs"] == "."
    assert required["online-audits"] == "false"
    # Online audits call the GitHub API, so they run on a schedule in a job that is not required
    # and that no pull_request event can start.
    online_job = jobs["zizmor-online"]
    assert online_job["name"] not in REQUIRED_CHECKS
    assert online_job["if"] == (
        "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    )
    online = zizmor_inputs("zizmor-online")
    assert online["inputs"] == "."
    assert online["online-audits"] == "true"
    assert online["version"] == required["version"]
    justfile = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s+zizmor --offline --persona=pedantic \.\s*$", justfile)


def test_trivy_scanners_match_between_ci_and_just() -> None:
    jobs = _load_workflows()["security.yml"]["jobs"]

    def trivy_inputs(job_id: str) -> list[dict[str, Any]]:
        return [
            dict(s["with"])
            for s in jobs[job_id]["steps"]
            if str(s.get("uses", "")).startswith("aquasecurity/trivy-action@")
        ]

    # The required scan names its scanners: an empty input would silently follow Trivy's defaults.
    (required,) = trivy_inputs("trivy")
    assert required["scanners"] == "vuln,secret"
    ci_scanners = set(str(required["scanners"]).split(","))
    license_job = jobs["trivy-license-audit"]
    assert license_job["if"] == "github.event_name != 'pull_request'"
    assert license_job["name"] not in REQUIRED_CHECKS
    assert len(trivy_inputs("trivy-license-audit")) == 2
    for license_scan in trivy_inputs("trivy-license-audit"):
        assert license_scan["scanners"] == "license"
    justfile = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    match = re.search(
        r"(?m)^trivy:\n\s+trivy fs --scanners (\S+) --severity (\S+)"
        r" --exit-code 1 --skip-dirs (\S+) \.$",
        justfile,
    )
    assert match is not None
    # `just trivy` runs what the required check runs, plus misconfig, which only runs locally.
    assert set(match[1].split(",")) == ci_scanners | {"misconfig"}
    assert match[2] == required["severity"]
    assert match[3] == required["skip-dirs"]


def test_pyproject_caps_agree_with_dependabot_holds() -> None:
    """ADR-0032 §4: upper-bounded caps in pyproject.toml carry dated reasons and holds."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject = tomllib.loads(pyproject_text)
    dependabot = yaml.safe_load(
        (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    (uv_upd,) = [u for u in dependabot["updates"] if u["package-ecosystem"] == "uv"]
    (docker_upd,) = [u for u in dependabot["updates"] if u["package-ecosystem"] == "docker"]
    uv_names = [str(entry["dependency-name"]) for entry in uv_upd.get("ignore", [])]
    assert len(uv_names) == len(set(uv_names)), f"one uv ignore entry per package: {uv_names}"
    uv_holds = {str(entry["dependency-name"]): entry for entry in uv_upd.get("ignore", [])}
    docker_names = [str(entry["dependency-name"]) for entry in docker_upd.get("ignore", [])]
    assert len(docker_names) == len(set(docker_names)), (
        f"one docker ignore entry per package: {docker_names}"
    )
    docker_holds = {str(entry["dependency-name"]): entry for entry in docker_upd.get("ignore", [])}

    # Upper-bounded requires-python must match the docker python hold.
    requires_python = str(pyproject["project"]["requires-python"])
    assert "<" in requires_python
    assert "python" in docker_holds
    assert set(docker_holds["python"].keys()) == {"dependency-name", "update-types"}
    assert docker_holds["python"]["update-types"] == EXPECTED_DOCKER_PYTHON_UPDATE_TYPES

    # Every dependency with an upper bound (`<` or `<=`) across project/extras/groups must carry
    # a dated rationale comment in pyproject.toml and a matching uv hold in dependabot.yml.
    all_specs: list[str] = [str(s) for s in pyproject["project"]["dependencies"]]
    for extra_specs in pyproject["project"].get("optional-dependencies", {}).values():
        all_specs.extend(str(s) for s in extra_specs)
    for group_specs in pyproject.get("dependency-groups", {}).values():
        all_specs.extend(str(s) for s in group_specs if isinstance(s, str))

    capped_deps: dict[str, str] = {}
    for spec in all_specs:
        req = Requirement(spec)
        if any(s.operator in {"<", "<="} for s in req.specifier):
            capped_deps[req.name.lower()] = spec
    assert {"mcp", "numpy"} <= set(capped_deps)

    lines = pyproject_text.splitlines()
    for pkg_name, full_spec in capped_deps.items():
        assert pkg_name in uv_holds, f"pyproject.toml cap {full_spec!r} missing dependabot uv hold"
        spec_idx = next(i for i, line in enumerate(lines) if f'"{full_spec}"' in line)
        assert spec_idx > 0
        reason_line = lines[spec_idx - 1].strip()
        reason = re.fullmatch(r"#\s*(\d{4}-\d{2}-\d{2}): (\S.*)", reason_line)
        assert reason is not None, f"missing dated rationale above {full_spec!r}: {reason_line!r}"
        date.fromisoformat(reason[1])
        assert pkg_name in reason[2]
        assert "https://" in reason[2]
        assert "re-open when" in reason[2]
        # M-R08: the cap and the hold carry the same bound. A `versions` hold (one specifier, no
        # update-types) starts exactly where the cap ends; a `semver-major` hold sits on a `<` cap
        # at the major after the floor's.
        specifier = Requirement(full_spec).specifier
        caps = [s for s in specifier if s.operator in {"<", "<="}]
        assert len(caps) == 1, (pkg_name, full_spec)
        (cap,) = caps
        hold = uv_holds[pkg_name]
        if "versions" in hold:
            assert "update-types" not in hold, (pkg_name, hold)
            assert len(hold["versions"]) == 1, (pkg_name, hold["versions"])
            (held,) = hold["versions"]
            starts = list(SpecifierSet(str(held)))
            assert len(starts) == 1, (pkg_name, held)
            (start,) = starts
            assert start.operator == (">=" if cap.operator == "<" else ">"), (
                pkg_name,
                held,
                str(cap),
            )
            assert Version(start.version) == Version(cap.version), (pkg_name, held, str(cap))
        else:
            assert hold.get("update-types") == ["version-update:semver-major"], pkg_name
            assert cap.operator == "<", (pkg_name, str(cap))
            assert re.fullmatch(r"\d+(?:\.0)*", cap.version), (pkg_name, str(cap))
            floors = [s for s in specifier if s.operator == ">="]
            assert len(floors) == 1, (pkg_name, full_spec)
            assert Version(cap.version).major == Version(floors[0].version).major + 1, (
                pkg_name,
                full_spec,
            )


def test_crosshair_pin_matches_across_justfile_ci_and_release() -> None:
    """ADR-0032 §4: crosshair-tool exact pin matches across justfile, ci.yml, and release.yml."""
    pin_re = re.compile(r"crosshair-tool==(\d+(?:\.\d+)+)")
    just_pins = set(pin_re.findall((REPO_ROOT / "justfile").read_text(encoding="utf-8")))
    ci_pins = set(pin_re.findall((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")))
    release_pins = set(pin_re.findall((WORKFLOWS_DIR / "release.yml").read_text(encoding="utf-8")))
    assert len(just_pins) == 1, just_pins
    assert ci_pins == just_pins, (ci_pins, just_pins)
    assert release_pins == just_pins, (release_pins, just_pins)


# ADR-0032 §4 (M-R08): an image tag names a full patch release, [v]major.minor.patch, optionally
# with a letter suffix on the patch (ib-gateway's 10.50.1h) and a -variant (-slim-bookworm).
EXACT_IMAGE_TAG_RE = re.compile(r"v?\d+\.\d+\.\d+(?:[a-z][0-9a-z]*)?(?:-[A-Za-z0-9._-]+)?")


def test_compose_images_have_no_unpinned_floating_tags() -> None:
    """ADR-0032 §4: external images in docker/compose*.yml name a full patch release or a digest."""
    compose_files = sorted((REPO_ROOT / "docker").glob("compose*.yml"))
    assert compose_files
    checked_external = 0
    for compose_path in compose_files:
        doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        for svc_name, svc in doc.get("services", {}).items():
            image = str(svc.get("image", ""))
            assert image, (compose_path.name, svc_name)
            if image.startswith("tier0-sota-"):
                has_local_build = isinstance(svc.get("build"), dict) and bool(
                    svc["build"].get("dockerfile")
                )
                assert has_local_build or svc.get("pull_policy") == "never", (
                    compose_path.name,
                    svc_name,
                    image,
                )
                continue
            checked_external += 1
            if "@sha256:" in image:
                assert re.search(r"@sha256:[0-9a-f]{64}$", image), (compose_path.name, svc_name)
                continue
            assert ":" in image, (compose_path.name, svc_name, image)
            tag = image.rsplit(":", 1)[1]
            assert tag.lower() not in {"latest", "stable", "edge", "nightly", "main", "master"}, (
                compose_path.name,
                svc_name,
                image,
            )
            assert EXACT_IMAGE_TAG_RE.fullmatch(tag), (
                compose_path.name,
                svc_name,
                image,
            )
    assert checked_external >= 5


def test_scheduled_drift_audit_and_release_verification_parity() -> None:
    """Scheduled CI drift job is read-only & non-required; release.yml mirrors ci.yml gates."""
    workflows = _load_workflows()

    # 1. ci.yml scheduled/dispatch read-only drift & compose audit job.
    ci_jobs = workflows["ci.yml"]["jobs"]
    drift_job = ci_jobs["upstream-drift-and-compose-audit"]
    assert drift_job["name"] not in REQUIRED_CHECKS
    assert drift_job["if"] == (
        "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    )
    assert drift_job["permissions"] == {"contents": "read"}
    drift_runs = "\n".join(str(step.get("run", "")) for step in drift_job["steps"])
    assert "docker compose --profile '*' -f docker/compose.sota.yml config -q" in drift_runs
    assert "docker compose -f docker/compose.ibkr-paper.yml config -q" in drift_runs
    for df in (
        "docker/Dockerfile.research",
        "docker/Dockerfile.sandbox",
        "docker/Dockerfile.xerj",
        "docker/Dockerfile.ibkr-paper",
    ):
        assert f"docker buildx build --check -f {df} ." in drift_runs
    assert "uv tree --frozen --outdated" in drift_runs
    assert "_evaluate_upstream_watch_triggers" in drift_runs
    (report_step,) = [
        step
        for step in drift_job["steps"]
        if "uv tree --frozen --outdated" in str(step.get("run", ""))
    ]
    assert report_step.get("shell") == "bash"
    assert "set -euo pipefail" in str(report_step["run"])

    # 2. release.yml verify-and-package mirrors ci.yml (zensical strict, Inspect AI 7/7, CrossHair).
    rel_job = workflows["release.yml"]["jobs"]["verify-and-package"]
    rel_runs = "\n".join(str(step.get("run", "")) for step in rel_job["steps"])
    assert "zensical build --clean --strict" in rel_runs
    assert "verify_inspect_safety_suite" in rel_runs
    assert "crosshair check --per_condition_timeout=10 evals/symbolic_risk_crosshair.py" in rel_runs


def test_systemd_workstation_guard_pytest_hygiene_safety() -> None:
    """Workstation guard unit escapes $$, guards pytest-current, and checks active pytest."""
    unit_path = REPO_ROOT / "docker" / "systemd" / "tier0-workstation-sota-guard.service"
    raw = unit_path.read_bytes()
    assert b"\r\n" not in raw, "systemd unit must use LF line endings"
    text = raw.decode("utf-8")
    assert "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" in text
    for live_port in ("4001", "7496", "8798", "8796"):
        assert live_port in text
    assert 'd="/tmp/pytest-of-$$(id -un)"' in text
    assert 'readlink -f "$$d/pytest-current"' in text
    assert 'pgrep -u "$$(id -u)" -f "bin/[p]ytest|-m [p]ytest"' in text
    assert 'chmod -R u+w "$$p"' in text
    assert 'name "garbage-*"' in text
    assert 'name "pytest-[0-9]*"' in text


def test_dockerfile_images_pin_an_exact_version() -> None:
    """ADR-0032 §4: every registry image a docker/Dockerfile* builds or copies from, or loads as its
    `# syntax=` frontend, names a full patch release or a digest; build stages, scratch and the
    local tier0-sota-* builds excepted."""
    from_re = r"(?mi)^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)"
    dockerfiles = sorted((REPO_ROOT / "docker").glob("Dockerfile*"))
    assert dockerfiles
    for path in dockerfiles:
        text = path.read_text(encoding="utf-8")
        stages = {stage.lower() for _, stage in re.findall(from_re + r"\s+AS\s+(\S+)", text)}
        stages.add("scratch")
        refs = re.findall(from_re, text)
        refs += re.findall(r"(?mi)^\s*COPY\b[^\n]*?--from=(\S+)", text)
        refs += re.findall(r"--mount=\S*?\bfrom=([^,\s]+)", text)
        refs += re.findall(r"(?mi)^#\s*syntax\s*=\s*(\S+)", text)
        assert refs, path.name
        for ref in refs:
            if ref.lower() in stages or ref.isdigit() or ref.startswith("tier0-sota-"):
                continue
            if "@sha256:" in ref:
                assert re.search(r"@sha256:[0-9a-f]{64}$", ref), (path.name, ref)
                continue
            last = ref.rsplit("/", 1)[-1]
            assert ":" in last, (path.name, ref)
            assert EXACT_IMAGE_TAG_RE.fullmatch(last.rsplit(":", 1)[1]), (path.name, ref)


def _extract_just_os_recipe(just_text: str, name: str, os_name: str) -> str:
    """Return the dedented body of a `[unix]`/`[windows]` justfile recipe."""
    lines = just_text.splitlines()
    for idx, line in enumerate(lines[:-1]):
        if line.strip() == f"[{os_name}]" and re.match(
            rf"^{re.escape(name)}(?: [^:]*)?:", lines[idx + 1]
        ):
            body: list[str] = []
            for nxt in lines[idx + 2 :]:
                if nxt and not nxt.startswith("    "):
                    break
                body.append(nxt)
            return textwrap.dedent("\n".join(body))
    raise AssertionError(f"missing [{os_name}] recipe {name!r} in justfile")


def _extract_pyeof_heredoc(script_text: str) -> str:
    match = re.search(r"<<'PYEOF'\n(.*?)\nPYEOF", script_text, flags=re.DOTALL)
    assert match is not None, "missing PYEOF heredoc"
    return textwrap.dedent(match.group(1)).strip()


def test_lock_proof_catches_downgrades_and_matches_ci(tmp_path: Path) -> None:
    """ADR-0032 §4: lock-proof matches CI PR proof and fails closed on any package downgrade."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    unix_body = _extract_just_os_recipe(just_text, "lock-proof", "unix")
    win_body = _extract_just_os_recipe(just_text, "lock-proof", "windows")
    unix_py = _extract_pyeof_heredoc(unix_body)

    # Verify required read-only CI job in ci.yml runs the exact same no-downgrade script.
    ci_jobs = _load_workflows()["ci.yml"]["jobs"]
    pr_job = ci_jobs["pr-lock-and-compose-proof"]
    assert pr_job["name"] in REQUIRED_CHECKS
    assert pr_job["if"] == LOCK_PROOF_EVENTS
    assert pr_job["permissions"] == {"contents": "read"}
    (checkout_step,) = [
        step
        for step in pr_job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkout_step.get("with", {}).get("fetch-depth") == 0
    assert checkout_step.get("with", {}).get("persist-credentials") is False
    pr_runs = "\n".join(str(step.get("run", "")) for step in pr_job["steps"])
    assert "docker compose --profile '*' -f docker/compose.sota.yml config -q" in pr_runs
    assert "docker compose -f docker/compose.ibkr-paper.yml config -q" in pr_runs
    for df in (
        "docker/Dockerfile.research",
        "docker/Dockerfile.sandbox",
        "docker/Dockerfile.xerj",
        "docker/Dockerfile.ibkr-paper",
    ):
        assert f"docker buildx build --check -f {df} ." in pr_runs
    (lock_step,) = [
        step for step in pr_job["steps"] if "LOCK_PROOF_OK=1" in str(step.get("run", ""))
    ]
    assert lock_step.get("shell") == "bash"
    assert lock_step.get("env", {}).get("BASE_SHA") == "${{ github.event.pull_request.base.sha }}"
    assert "set -euo pipefail" in str(lock_step["run"])
    assert "2>&1 <<'PYEOF'" in str(lock_step["run"])
    ci_py = _extract_pyeof_heredoc(str(lock_step["run"]))
    assert ci_py == unix_py, "ci.yml lock-proof script drifted from justfile [unix] lock-proof"

    # Extract Windows -c one-liner so both OS implementations are empirically verified.
    win_match = re.search(r"python -c '([^']+)' '\{\{base\}\}'", win_body)
    assert win_match is not None, "missing Windows lock-proof python -c command"
    win_py = win_match.group(1)

    git = shutil.which("git")
    assert git is not None
    repo = tmp_path / "lock-repo"
    repo.mkdir()
    base_lock = (
        "version = 1\n\n"
        '[[package]]\nname = "hftbacktest"\nversion = "2.4.4"\n\n'
        '[[package]]\nname = "nautilus-trader"\nversion = "2.0.0rc9"\n\n'
        '[[package]]\nname = "numpy"\nversion = "2.2.6"\n'
    )
    (repo / "uv.lock").write_text(base_lock, encoding="utf-8")
    for cmd in (
        [git, "init", "-q"],
        [git, "config", "user.email", "test@example.com"],
        [git, "config", "user.name", "Test"],
        [git, "add", "uv.lock"],
        [git, "commit", "-q", "-m", "base"],
    ):
        subprocess.run(cmd, cwd=repo, check=True)
    base_sha = subprocess.run(
        [git, "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()

    def run_both(base_ref: str) -> list[subprocess.CompletedProcess[str]]:
        return [
            subprocess.run(
                [sys.executable, "-c", code, base_ref],
                cwd=repo,
                capture_output=True,
                text=True,
                check=False,
            )
            for code in (unix_py, win_py)
        ]

    # 1. Identical lockfile -> pass.
    for res in run_both(base_sha):
        assert res.returncode == 0, res.stderr
        assert "LOCK_PROOF_OK=1" in res.stdout

    # 2. Pure upgrade (including rc -> final) -> pass.
    (repo / "uv.lock").write_text(
        base_lock.replace('version = "2.0.0rc9"', 'version = "2.0.0"'), encoding="utf-8"
    )
    for res in run_both(base_sha):
        assert res.returncode == 0, res.stderr
        assert "upgraded=1 downgraded=0" in res.stdout

    # 3. PR #2-class silent downgrade (hftbacktest 2.4.4 -> 2.4.2) -> fail closed.
    (repo / "uv.lock").write_text(
        base_lock.replace('version = "2.4.4"', 'version = "2.4.2"'), encoding="utf-8"
    )
    for res in run_both(base_sha):
        assert res.returncode != 0
        assert "LOCK_PROOF_FAIL downgraded=1" in res.stderr
        payload = json.loads(res.stdout)
        assert payload["downgraded"] == {"hftbacktest": {"base": ["2.4.4"], "head": ["2.4.2"]}}

    # 4. Prerelease downgrade (2.0.0rc9 -> 2.0.0rc8) -> fail closed.
    (repo / "uv.lock").write_text(
        base_lock.replace('version = "2.0.0rc9"', 'version = "2.0.0rc8"'), encoding="utf-8"
    )
    for res in run_both(base_sha):
        assert res.returncode != 0
        assert "LOCK_PROOF_FAIL downgraded=1" in res.stderr

    # 5. Invalid base ref -> fail closed (zero silent fallback).
    for res in run_both("nonexistent-base-ref"):
        assert res.returncode != 0
        assert "cannot read nonexistent-base-ref:uv.lock" in res.stderr


def test_docker_proof_and_prod_sync_recipes_are_fail_closed() -> None:
    """ADR-0032 §4: docker-proof refuses :latest; prod-sync enforces main/clean/risk/ports."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert re.search(r"(?m)^docker-proof tag=\"pr-proof\": compose-config$", just_text)
    for os_name in ("unix", "windows"):
        body = _extract_just_os_recipe(just_text, "docker-proof", os_name)
        assert "latest" in body, os_name
        for dockerfile in (
            "docker/Dockerfile.research",
            "docker/Dockerfile.sandbox",
            "docker/Dockerfile.xerj",
            "docker/Dockerfile.ibkr-paper",
        ):
            assert dockerfile in body, (os_name, dockerfile)
        assert "tier0-sota-ibkr-paper" in body, os_name
        assert "DOCKER_PROOF_OK=1" in body, os_name

    audit_body = _extract_just_os_recipe(just_text, "docker-audit", "unix")
    for dockerfile in (
        "docker/Dockerfile.research",
        "docker/Dockerfile.sandbox",
        "docker/Dockerfile.xerj",
        "docker/Dockerfile.ibkr-paper",
    ):
        assert f"docker buildx build --check -f {dockerfile} ." in audit_body, dockerfile

    prod_body = _extract_just_os_recipe(just_text, "prod-sync", "unix")
    assert "set -euo pipefail" in prod_body
    assert (
        "if ! ss_out=\"$(ss -lntH '( sport = :4001 or sport = :7496 or sport = :8798 "
        'or sport = :8796 or sport = :9223 )\' 2>&1)" || [[ -n "$ss_out" ]]; then'
    ) in prod_body
    assert "ss -lntH | grep" not in prod_body
    compound = _extract_just_os_recipe(just_text, "compounding-loop-once", "unix")
    assert "compounding-loop-once FAIL: cannot exclude" in compound
    assert (
        "ss -lntH '( sport = :4001 or sport = :7496 or sport = :8798 or sport = :8796 )'"
        in compound
    )
    assert "9223" not in compound
    for port in ("4001", "7496", "8798", "8796", "9223"):
        assert port in prod_body, port
    assert "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" in prod_body
    pre_merge_risk = 'git -C "$inspect" show "$after:src/tier0_sota/risk.py"'
    assert pre_merge_risk in prod_body
    assert prod_body.index(pre_merge_risk) < prod_body.index('merge --ff-only "$after"')
    assert prod_body.index(pre_merge_risk) < prod_body.index("PROD_SYNC_DRY_RUN_OK=1")
    assert 'merge --ff-only "$after"' in prod_body
    assert "--force-recreate tearsheets" in prod_body
    assert "--profile alerting up -d --wait --wait-timeout" in prod_body
    assert "MISE_IGNORED_CONFIG_PATHS" in prod_body
    assert 'mise -C "$repo" install --locked' in prod_body
    assert 'docker compose -p docker -f "$repo/docker/compose.sota.yml" build mlflow' in prod_body
    assert "docker/compose.ibkr-paper.yml" in prod_body
    assert "docker/Dockerfile.ibkr-paper" in prod_body
    for forbidden in ("-p ibkr-paper", "IBKR_PAPER_ENV_FILE", "TWS_", "docker inspect"):
        assert forbidden not in prod_body
    ibkr_up_body = _extract_just_os_recipe(just_text, "ibkr-up", "unix")
    assert (
        'TWS_USERID="$ibkr_tws_userid" TWS_PASSWORD="$ibkr_tws_password" '
        "docker compose -p ibkr-paper -f docker/compose.ibkr-paper.yml "
        "up -d --wait --wait-timeout 60" in ibkr_up_body
    )
    assert "IBKR_PAPER_ENV_FILE" in ibkr_up_body
    for bad_up_flag in ("--pull", "--no-build", "--build"):
        assert bad_up_flag not in ibkr_up_body, (bad_up_flag, ibkr_up_body)
    ibkr_compose_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.ibkr-paper.yml").read_text(encoding="utf-8")
    )
    ibkr_compose_svc = ibkr_compose_doc["services"]["ibkr-paper"]
    assert "env_file" not in ibkr_compose_svc
    assert ibkr_compose_svc["environment"].get("TWS_USERID") == "${TWS_USERID:-}"
    assert ibkr_compose_svc["environment"].get("TWS_PASSWORD") == "${TWS_PASSWORD:-}"
    assert ibkr_compose_svc.get("image") == "tier0-sota-ibkr-paper:10.53.1c"
    assert ibkr_compose_svc.get("pull_policy") == "never"
    assert ibkr_compose_svc.get("build") == {
        "context": ".",
        "dockerfile": "Dockerfile.ibkr-paper",
    }
    assert "docker/systemd/*" in prod_body
    assert (REPO_ROOT / ".dockerignore").is_file()
    bake_hcl = (REPO_ROOT / "docker" / "docker-bake.hcl").read_text(encoding="utf-8")
    assert 'variable "TAG"' in bake_hcl
    assert 'targets = ["research", "sandbox", "xerj", "ibkr-paper"]' in bake_hcl
    for target_name in ("research", "sandbox", "xerj", "ibkr-paper"):
        assert f'target "{target_name}"' in bake_hcl
    assert 'dockerfile = "docker/Dockerfile.ibkr-paper"' in bake_hcl
    for df_name in (
        "Dockerfile.research",
        "Dockerfile.sandbox",
        "Dockerfile.xerj",
        "Dockerfile.ibkr-paper",
    ):
        df_text = (REPO_ROOT / "docker" / df_name).read_text(encoding="utf-8")
        assert "org.opencontainers.image." in df_text, df_name
    research_df = (REPO_ROOT / "docker" / "Dockerfile.research").read_text(encoding="utf-8")
    assert "--no-install-project" in research_df
    assert "--mount=type=cache,target=/root/.cache/uv" in research_df
    assert "pgrep" not in prod_body and "uv sync" not in prod_body
    assert "--force-recreate dagster-code-server dagster-daemon dagster-webserver" in prod_body
    assert "docker/systemd/*.service" in prod_body and "ops/systemd/*.service" in prod_body
    assert "tier0-openbb-backend.service" in prod_body
    assert "engine_units=" not in prod_body
    assert prod_body.index("remote get-url origin") < prod_body.index("ls-remote")
    assert prod_body.index(pre_merge_risk) < prod_body.index('git -C "$repo" fetch')
    assert "prod_sync_last_applied_sha" in prod_body
    for forbidden in (
        "systemctl enable",
        "systemctl daemon-reload",
        "install -m",
        "systemctl stop",
    ):
        assert forbidden not in prod_body
    assert "--timestamp=us+utc -p ActiveEnterTimestamp" in prod_body
    assert "http://127.0.0.1:16900/" in prod_body
    assert "TIER0_TAILSCALE_HOST" in prod_body
    assert "TIER0_TAILSCALE_SHORT" in prod_body
    assert "TIER0_TAILSCALE_IP" in prod_body
    assert ".ts.net" not in prod_body
    assert "dry-run" in prod_body
    assert 'bash "$repo/scripts/preflight_resume.sh"' in prod_body
    assert 'systemd_dir="/etc/systemd/system"' in prod_body
    assert (
        'canonical_native_repo="$(realpath -m -- "${HOME}/noesis" 2>/dev/null || '
        'python3 -c \'import os,sys; print(os.path.realpath(sys.argv[1]))\' "${HOME}/noesis")"'
        in prod_body
    )
    assert '[[ "$repo_real" != "/mnt/z/noesis"' not in prod_body
    assert "TIER0_SYSTEMD_UNIT_DIR" not in prod_body
    assert "sudo -n true" not in prod_body
    assert "s5-panel-chain" not in prod_body

    preflight_sh = (REPO_ROOT / "scripts" / "preflight_resume.sh").read_text(encoding="utf-8")
    assert "config --services" in preflight_sh
    assert " up -d " not in preflight_sh


def test_prod_sync_handles_lockfiles_rebuilds_daemons_and_retry(tmp_path: Path) -> None:
    """Offline E2E proof for prod-sync lockfiles, release handoff, displays & EADDRINUSE retry."""
    if os.name == "nt":
        return
    bash_exe = shutil.which("bash")
    git_exe = shutil.which("git")
    assert bash_exe is not None and git_exe is not None

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    prod_template = _extract_just_os_recipe(just_text, "prod-sync", "unix")

    def render_script(repo_dir: Path, mode: str) -> Path:
        rendered = prod_template.replace("{{repo}}", str(repo_dir)).replace("{{mode}}", mode)
        rendered = rendered.replace(
            'systemd_dir="/etc/systemd/system"', f'systemd_dir="{tmp_path}/units"'
        )
        script_path = tmp_path / f"prod_sync_{mode}.sh"
        script_path.write_text(rendered + "\n", encoding="utf-8")
        return script_path

    # Static syntax + shellcheck verification on the rendered prod-sync script itself.
    lint_script = render_script(tmp_path / "repo", "apply")
    syntax = subprocess.run([bash_exe, "-n", str(lint_script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    shellcheck_exe = shutil.which("shellcheck")
    if shellcheck_exe is not None:
        sc = subprocess.run([shellcheck_exe, str(lint_script)], capture_output=True, text=True)
        assert sc.returncode == 0, sc.stdout + sc.stderr

    # Build synthetic origin + seed + production checkout on main with real risk.py SHA-256.
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    prod_repo = tmp_path / "prod"

    def git(cwd: Path, *args: str) -> None:
        proc = subprocess.run([git_exe, *args], cwd=cwd, capture_output=True, text=True)
        assert proc.returncode == 0, (args, proc.stdout, proc.stderr)

    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(seed))
    git(seed, "config", "user.email", "test@example.com")
    git(seed, "config", "user.name", "Test")
    (seed / "src" / "tier0_sota").mkdir(parents=True)
    (seed / "docker").mkdir(parents=True)
    (seed / "scripts").mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "src" / "tier0_sota" / "risk.py", seed / "src/tier0_sota/risk.py")
    (seed / "src" / "tier0_sota" / "demo.py").write_text("V = 1\n", encoding="utf-8")
    (seed / "mise.lock").write_text("lockfile_version = 4\n", encoding="utf-8")
    (seed / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (seed / "docker" / "compose.sota.yml").write_text("services: {}\n", encoding="utf-8")
    (seed / "docker" / "Caddyfile").write_text("# v1\n", encoding="utf-8")
    preflight_stub = seed / "scripts" / "preflight_resume.sh"
    preflight_stub.write_text(
        '#!/usr/bin/env bash\nif [[ -f "$HOME/guard-failure" ]]; then\n'
        '  echo "[FAIL] paper_farm_preflight: missing publication_generation_id"\n'
        '  echo "[VERDICT: FAIL]"\n  exit 1\nfi\necho PREFLIGHT_STUB_OK\n',
        encoding="utf-8",
    )
    preflight_stub.chmod(preflight_stub.stat().st_mode | stat.S_IXUSR)
    git(seed, "add", ".")
    git(seed, "commit", "-m", "init")
    git(seed, "push", "-u", "origin", "main")
    git(tmp_path, "clone", "-b", "main", str(origin), str(prod_repo))

    # Build isolated HOME with .profile Tailscale exports and mock CLI shims on PATH.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    (fake_home / ".profile").write_text(
        'export TIER0_TAILSCALE_HOST="demo.example.ts.net"\n'
        'export TIER0_TAILSCALE_SHORT="demo"\n'
        'export TIER0_TAILSCALE_IP="100.64.0.9"\n',
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "calls.log"
    fail_count_file = tmp_path / "docker_up_fail_remaining"
    pgrep_rc_file = tmp_path / "pgrep_rc"
    restart_fail_file = tmp_path / "systemctl_restart_fail"
    restart_fail_file.write_text("0\n", encoding="utf-8")

    def write_shim(name: str, body: str) -> None:
        path = bin_dir / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    write_shim("ss", "exit 0")
    write_shim("sleep", "exit 0")
    write_shim(
        "sudo",
        'if [[ "${1:-}" == "-n" ]]; then shift; fi\n'
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == /etc/* ]]; then\n'
        '    echo "REFUSED_REAL_ETC=$arg" >&2\n'
        "    exit 99\n"
        "  fi\n"
        "done\n"
        'exec "$@"',
    )
    write_shim(
        "mise",
        f'printf "mise MISE_IGNORED=%s %s\\n" '
        f'"${{MISE_IGNORED_CONFIG_PATHS:-}}" "$*" >> "{log_file}"',
    )
    write_shim(
        "uv",
        f'printf "uv VENV=%s %s\\n" "${{UV_PROJECT_ENVIRONMENT:-}}" "$*" >> "{log_file}"',
    )
    write_shim("pgrep", f'rc="$(cat "{pgrep_rc_file}")"; exit "$rc"')
    write_shim(
        "systemctl",
        f'if [[ "${{1:-}}" == "is-active" ]]; then exit 0; fi\n'
        f'printf "systemctl %s\\n" "$*" >> "{log_file}"\n'
        f'if [[ "${{1:-}}" == "restart" ]]; then\n'
        f'  if [[ "$(cat "{restart_fail_file}")" -gt 0 ]]; then\n'
        f'    echo "simulated restart failure" >&2\n'
        f"    exit 1\n"
        f"  fi\n"
        f"fi\n",
    )
    write_shim("curl", f'printf "curl %s\\n" "$*" >> "{log_file}"')
    write_shim(
        "docker",
        f'printf "docker HOST=%s SHORT=%s IP=%s %s\\n" '
        f'"${{TIER0_TAILSCALE_HOST:-}}" "${{TIER0_TAILSCALE_SHORT:-}}" "${{TIER0_TAILSCALE_IP:-}}" '
        f'"$*" >> "{log_file}"\n'
        f'if [[ "$*" == *" up "* ]]; then\n'
        f'  rem="$(cat "{fail_count_file}")"\n'
        f'  if [[ "$rem" -gt 0 ]]; then\n'
        f'    echo $((rem - 1)) > "{fail_count_file}"\n'
        f"    exit 1\n"
        f"  fi\n"
        f"fi\n",
    )

    # macOS lacks procfs. Model the fixture checkout's native mount as in the
    # ext4/9p controls below, while Linux continues to test its actual mountinfo.
    mount_env: dict[str, str] = {}
    if sys.platform == "darwin":
        mountinfo = tmp_path / "mountinfo"
        mountinfo.write_text("22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n", encoding="utf-8")
        mount_env["TIER0_MOUNTINFO_PATH"] = str(mountinfo)

    # Rewrite only the test-copy script's canonical path/origin to target tmp_path
    # (production justfile has zero env-var bypass for /etc/systemd/system).
    def render_systemd_fixture_script() -> Path:
        raw = render_script(prod_repo, "apply").read_text(encoding="utf-8")
        canon_line = (
            'canonical_native_repo="$(realpath -m -- "${HOME}/noesis" 2>/dev/null || '
            'python3 -c \'import os,sys; print(os.path.realpath(sys.argv[1]))\' "${HOME}/noesis")"'
        )
        assert canon_line in raw
        assert '[[ "$repo_real" != "/mnt/z/noesis"' not in raw
        origin_rx = (
            r"^(https://github\.com/|git@github\.com:)seathatflowsinourveins/noesis(\.git)?$"
        )
        assert origin_rx in raw
        patched = raw.replace(
            canon_line,
            f'canonical_native_repo="{prod_repo.resolve()}"',
            1,
        ).replace(origin_rx, f"^{re.escape(str(origin))}$", 1)
        script_path = tmp_path / "prod_sync_systemd_fixture.sh"
        script_path.write_text(patched, encoding="utf-8")
        return script_path

    def run_sync(
        mode: str, *, pgrep_rc: int, docker_up_fails: int, trusted: bool = True
    ) -> subprocess.CompletedProcess[str]:
        log_file.write_text("", encoding="utf-8")
        pgrep_rc_file.write_text(f"{pgrep_rc}\n", encoding="utf-8")
        fail_count_file.write_text(f"{docker_up_fails}\n", encoding="utf-8")
        env = {
            **mount_env,
            "HOME": str(fake_home),
            "TMPDIR": str(tmp_path),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TIER0_PROD_SYNC_RETRY_SLEEP": "0",
        }
        script = (
            render_systemd_fixture_script()
            if mode == "apply" and trusted
            else render_script(prod_repo, mode)
        )
        return subprocess.run([bash_exe, str(script)], env=env, capture_output=True, text=True)

    # Scenario A: full multi-layer update with busy venv + transient EADDRINUSE retry on attempt 1.
    (seed / "mise.lock").write_text("lockfile_version = 4\n# bump\n", encoding="utf-8")
    (seed / "uv.lock").write_text("version = 1\n# bump\n", encoding="utf-8")
    (seed / "docker" / "compose.sota.yml").write_text("services: {} # bump\n", encoding="utf-8")
    (seed / "docker" / "Caddyfile").write_text("# v2\n", encoding="utf-8")
    (seed / "src" / "tier0_sota" / "demo.py").write_text("V = 2\n", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "full update")
    git(seed, "push", "origin", "main")

    for reply in ("exit 2", "echo 'permission denied' >&2", "echo 'LISTEN 0 1 127.0.0.1:7496'"):
        write_shim("ss", reply)
        blocked = run_sync("dry-run", pgrep_rc=0, docker_up_fails=0)
        assert blocked.returncode != 0
        assert "prod-sync FAIL: cannot exclude" in blocked.stderr
        assert "PROD_SYNC_DRY_RUN_OK" not in blocked.stdout
        assert log_file.read_text(encoding="utf-8") == ""

    write_shim("ss", "exit 0")
    dry = run_sync("dry-run", pgrep_rc=0, docker_up_fails=0)
    assert dry.returncode == 0, dry.stderr
    assert "PROD_SYNC_DRY_RUN_OK=1" in dry.stdout
    assert log_file.read_text(encoding="utf-8") == ""

    res_a = run_sync("apply", pgrep_rc=0, docker_up_fails=1)
    assert res_a.returncode == 0, res_a.stdout + res_a.stderr
    assert "PROD_SYNC_OK=1" in res_a.stdout
    assert "shared .venv installed lock unknown" in res_a.stdout
    assert "[RETRY] docker compose up attempt 1/5 failed" in res_a.stderr
    calls_a = log_file.read_text(encoding="utf-8").splitlines()
    assert any(
        f"mise MISE_IGNORED={fake_home}/.config/mise -C {prod_repo} install --locked" in c
        for c in calls_a
    ), calls_a
    assert any("build mlflow" in c for c in calls_a), calls_a
    assert not any(c.startswith("uv ") for c in calls_a), calls_a
    up_calls = [
        c
        for c in calls_a
        if "--profile alerting up -d --wait --wait-timeout 90" in c and "--force-recreate" not in c
    ]
    assert len(up_calls) == 2, calls_a
    for c in up_calls:
        assert "HOST=demo.example.ts.net SHORT=demo IP=100.64.0.9" in c, c
    assert not any(" rm -sf " in c for c in calls_a), calls_a
    assert any("--force-recreate tearsheets" in c for c in calls_a), calls_a
    assert not any("dagster-code-server" in c for c in calls_a), calls_a
    assert "systemctl restart tier0-paper-farm-execution.service" not in calls_a
    assert "systemctl restart tier0-openbb-backend.service" in calls_a
    assert any("http://127.0.0.1:16900/" in c for c in calls_a), calls_a
    assert "Release Ops" in res_a.stdout
    sha_a = subprocess.run(
        [git_exe, "rev-parse", "HEAD"], cwd=seed, capture_output=True, text=True, check=True
    ).stdout.strip()
    marker_file = fake_home / "tier0-sota-state" / "prod_sync_last_applied_sha"
    assert marker_file.is_file()
    assert marker_file.read_text(encoding="utf-8").strip() == sha_a

    # A2. No replay when the supervisor exits. The handoff survives the marker.
    res_a2 = run_sync("apply", pgrep_rc=1, docker_up_fails=0)
    assert res_a2.returncode == 0, res_a2.stdout + res_a2.stderr
    calls_a2 = log_file.read_text(encoding="utf-8").splitlines()
    assert calls_a2 == []
    assert [s for s in res_a.stdout.splitlines() if "Release Ops" in s] == [
        s for s in res_a2.stdout.splitlines() if "Release Ops" in s
    ]
    assert marker_file.read_text(encoding="utf-8").strip() == sha_a

    # Scenario B: src/tier0_sota/* only -> refreshes Dagster + host daemons without image rebuild.
    (seed / "src" / "tier0_sota" / "demo.py").write_text("V = 3\n", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "src only")
    git(seed, "push", "origin", "main")

    # The display update succeeds while the older release fails the current guard.
    guard_failure = fake_home / "guard-failure"
    guard_failure.touch()
    res_b = run_sync("apply", pgrep_rc=0, docker_up_fails=0)
    assert res_b.returncode == 1, res_b.stdout + res_b.stderr
    assert "PROD_SYNC_OK=1" not in res_b.stdout
    sha_b = subprocess.run(
        [git_exe, "rev-parse", "HEAD"], cwd=seed, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert marker_file.read_text().strip() == sha_b
    calls_b = log_file.read_text(encoding="utf-8").splitlines()
    assert not any("build mlflow" in c for c in calls_b), calls_b
    assert any(
        "--force-recreate dagster-code-server dagster-daemon dagster-webserver" in c
        for c in calls_b
    ), calls_b
    assert "systemctl restart tier0-paper-farm-execution.service" not in calls_b
    assert "systemctl restart tier0-openbb-backend.service" in calls_b
    marker_time = marker_file.stat().st_mtime_ns
    retry_b = run_sync("apply", pgrep_rc=0, docker_up_fails=0)
    for failed in (res_b, retry_b):
        assert failed.returncode == 1
        assert "PROD_SYNC_OK=1" not in failed.stdout
        assert "guard failed" in failed.stderr
        assert "missing publication_generation_id" in failed.stderr.splitlines()[-1]
    assert not log_file.read_text()
    assert "updated, guard failed" in res_b.stderr
    assert "updated" not in retry_b.stderr
    guard_failure.unlink()
    recovered_b = run_sync("apply", pgrep_rc=0, docker_up_fails=0)
    assert recovered_b.returncode == 0, recovered_b.stderr
    assert "PREFLIGHT_STUB_OK" in recovered_b.stdout and "PROD_SYNC_OK=1" in recovered_b.stdout
    assert "guard failed" not in recovered_b.stderr
    assert not log_file.read_text()
    assert marker_file.stat().st_mtime_ns == marker_time

    # Scenario C: uv.lock with idle venv still leaves the shared environment alone.
    (seed / "uv.lock").write_text("version = 1\n# idle\n", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "uv lock idle")
    git(seed, "push", "origin", "main")

    res_c = run_sync("apply", pgrep_rc=1, docker_up_fails=0)
    assert res_c.returncode == 0, res_c.stdout + res_c.stderr
    calls_c = log_file.read_text(encoding="utf-8").splitlines()
    assert not any(c.startswith("uv ") for c in calls_c)
    assert "Release Ops" in res_c.stdout

    # Scenario D: persistent Compose failure exhausts 5 attempts and fails closed.
    (seed / "docker" / "compose.sota.yml").write_text("services: {} # fail\n", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "compose fail")
    git(seed, "push", "origin", "main")

    before_d = marker_file.read_bytes()
    res_d = run_sync("apply", pgrep_rc=0, docker_up_fails=5)
    assert res_d.returncode != 0
    assert "[RETRY] docker compose up attempt 4/5 failed" in res_d.stderr
    assert "update failed" in res_d.stderr and "docker compose up" in res_d.stderr
    assert "guard failed" not in res_d.stderr and "PREFLIGHT_STUB_OK" not in res_d.stdout
    assert marker_file.read_bytes() == before_d

    # E. Canonical checkout/origin guard and a non-executable preflight script.
    (seed / "docker" / "systemd").mkdir(parents=True, exist_ok=True)
    guard_body = (
        "[Unit]\nDescription=Guard Test\n[Service]\nType=oneshot\nExecStart=/usr/bin/true\n"
    )
    (seed / "docker" / "systemd" / "tier0-workstation-sota-guard.service").write_text(
        guard_body, encoding="utf-8"
    )
    git(seed, "add", ".")
    git(seed, "commit", "-m", "guard unit sync")
    git(seed, "push", "origin", "main")

    git(prod_repo, "config", "core.fileMode", "false")
    prod_preflight = prod_repo / "scripts" / "preflight_resume.sh"
    prod_preflight.chmod(0o644)

    # E1. Reject a non-canonical checkout or origin before advancing it.
    res_e_noncanon = run_sync("apply", pgrep_rc=1, docker_up_fails=0, trusted=False)
    assert res_e_noncanon.returncode != 0
    assert "refusing to apply from non-canonical checkout" in (res_e_noncanon.stderr)
    assert "REFUSED_REAL_ETC" not in res_e_noncanon.stderr
    assert "PROD_SYNC_OK=1" not in res_e_noncanon.stdout

    env_e = {
        **mount_env,
        "HOME": str(fake_home),
        "TMPDIR": str(tmp_path),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TIER0_PROD_SYNC_RETRY_SLEEP": "0",
    }
    fixture_script = render_systemd_fixture_script()
    res_e = subprocess.run(
        [bash_exe, str(fixture_script)], env=env_e, capture_output=True, text=True
    )
    assert res_e.returncode == 0, res_e.stdout + res_e.stderr
    assert "PREFLIGHT_STUB_OK" in res_e.stdout
    assert "tier0-workstation-sota-guard.service unit file changed" in res_e.stdout

    # E5: Real `systemctl restart` failure fails closed (stderr preserved, no PROD_SYNC_OK=1).
    (seed / "src" / "tier0_sota" / "demo.py").write_text("V = 4\n", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "trigger restart fail")
    git(seed, "push", "origin", "main")

    log_file.write_text("", encoding="utf-8")
    restart_fail_file.write_text("1\n", encoding="utf-8")
    res_e5 = subprocess.run(
        [bash_exe, str(fixture_script)],
        env=env_e,
        capture_output=True,
        text=True,
    )
    assert res_e5.returncode != 0
    assert "PROD_SYNC_OK=1" not in res_e5.stdout
    assert "simulated restart failure" in res_e5.stderr
    assert "prod-sync FAIL: systemctl restart tier0-openbb-backend.service failed" in (
        res_e5.stderr
    )

    # E6. Display refreshes still run. Unit and timer deployment needs a global reload.
    (seed / "docker" / "prometheus_rules.yml").write_text("groups: []\n", encoding="utf-8")
    (seed / "docker" / "alertmanager.yml").write_text("route: {}\n", encoding="utf-8")
    (seed / "docker" / "otel-collector-config.yaml").write_text("receivers: {}\n", encoding="utf-8")
    (seed / "docker" / "loki-config.yaml").write_text("auth_enabled: false\n", encoding="utf-8")
    (seed / "docker" / "dagster.yaml").write_text(
        "telemetry:\n  enabled: false\n", encoding="utf-8"
    )
    (seed / "docs").mkdir(parents=True, exist_ok=True)
    (seed / "docs" / "index.md").write_text("# Docs\n", encoding="utf-8")
    duckdb_body = "[Unit]\nDescription=DuckDB Test\n[Service]\nExecStart=/usr/bin/true\n"
    (seed / "docker" / "systemd" / "tier0-duckdb-ui.service").write_text(
        duckdb_body, encoding="utf-8"
    )
    exec_body = "[Unit]\nDescription=Paper Exec Test\n[Service]\nExecStart=/usr/bin/true\n"
    (seed / "docker" / "systemd" / "tier0-paper-farm-execution.service").write_text(
        exec_body, encoding="utf-8"
    )
    timer_body = "[Unit]\nDescription=Timer Test\n[Timer]\nOnCalendar=hourly\n"
    (seed / "docker" / "systemd" / "tier0-early-mover-compound.timer").write_text(
        timer_body, encoding="utf-8"
    )
    conv_timer_body = "[Unit]\nDescription=Conv Timer\n[Timer]\nOnCalendar=*:0/120\n"
    (seed / "docker" / "systemd" / "tier0-multi-runtime-convergence.timer").write_text(
        conv_timer_body, encoding="utf-8"
    )
    marimo_body = "[Unit]\nDescription=User Unit\n[Service]\nExecStart=/usr/bin/true\n"
    (seed / "docker" / "systemd" / "tier0-marimo-workbench.service").write_text(
        marimo_body, encoding="utf-8"
    )
    live_body = "[Unit]\nDescription=Unlisted Live Unit\n[Service]\nExecStart=/usr/bin/true\n"
    (seed / "docker" / "systemd" / "tier0-live-supervisor.service").write_text(
        live_body, encoding="utf-8"
    )
    git(seed, "add", ".")
    git(seed, "commit", "-m", "wave c config recreates and allowlisted systemd sync")
    git(seed, "push", "origin", "main")

    log_file.write_text("", encoding="utf-8")
    restart_fail_file.write_text("0\n", encoding="utf-8")
    res_e6 = subprocess.run(
        [bash_exe, str(fixture_script)],
        env=env_e,
        capture_output=True,
        text=True,
    )
    assert res_e6.returncode == 0, res_e6.stdout + res_e6.stderr
    assert "PROD_SYNC_OK=1" in res_e6.stdout
    calls_e6 = log_file.read_text(encoding="utf-8").splitlines()
    for expected_recreate in (
        "--force-recreate prometheus",
        "--force-recreate alertmanager",
        "--force-recreate telemetry-exporter",
        "--force-recreate loki",
        "--force-recreate zensical",
        "--force-recreate dagster-code-server dagster-daemon dagster-webserver",
    ):
        assert any(expected_recreate in c for c in calls_e6), (expected_recreate, calls_e6)
    assert not (tmp_path / "units").exists()
    for unit in (seed / "docker/systemd").iterdir():
        assert any(
            unit.name in line and "Release Ops" in line for line in res_e6.stdout.splitlines()
        )
    assert not any("enable" in c or "daemon-reload" in c or "paper-farm" in c for c in calls_e6)

    # E7: First-run (NO pre-existing marker) failed recreate after HEAD fast-forward seeds
    # marker with `before`, so retrying when before == after still replays `--force-recreate`.
    last_applied_file = fake_home / "tier0-sota-state" / "prod_sync_last_applied_sha"
    sha_before_e7 = subprocess.run(
        [git_exe, "rev-parse", "HEAD"], cwd=prod_repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    last_applied_file.unlink(missing_ok=True)
    assert not last_applied_file.exists()

    (seed / "docker" / "prometheus_rules.yml").write_text(
        "groups: [] # retry test\n", encoding="utf-8"
    )
    git(seed, "add", ".")
    git(seed, "commit", "-m", "trigger failed prometheus recreate")
    git(seed, "push", "origin", "main")
    sha_e7 = subprocess.run(
        [git_exe, "rev-parse", "HEAD"], cwd=seed, capture_output=True, text=True, check=True
    ).stdout.strip()

    log_file.write_text("", encoding="utf-8")
    fail_count_file.write_text("0\n", encoding="utf-8")
    state_dir = fake_home / "tier0-sota-state"
    state_dir.chmod(0o555)
    try:
        res_e7_ro = subprocess.run(
            [bash_exe, str(fixture_script)],
            env=env_e,
            capture_output=True,
            text=True,
        )
    finally:
        state_dir.chmod(0o755)
    assert res_e7_ro.returncode != 0
    assert "unable to write" in res_e7_ro.stderr
    head_after_ro = subprocess.run(
        [git_exe, "rev-parse", "HEAD"], cwd=prod_repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head_after_ro == sha_before_e7

    log_file.write_text("", encoding="utf-8")
    fail_count_file.write_text("5\n", encoding="utf-8")
    res_e7_fail = subprocess.run(
        [bash_exe, str(fixture_script)],
        env=env_e,
        capture_output=True,
        text=True,
    )
    assert res_e7_fail.returncode != 0
    assert "PROD_SYNC_OK=1" not in res_e7_fail.stdout
    assert last_applied_file.is_file()
    assert last_applied_file.read_text(encoding="utf-8").strip() == sha_before_e7

    log_file.write_text("", encoding="utf-8")
    fail_count_file.write_text("0\n", encoding="utf-8")
    res_e7_retry = subprocess.run(
        [bash_exe, str(fixture_script)],
        env=env_e,
        capture_output=True,
        text=True,
    )
    assert "repeating display work" in res_e7_retry.stdout
    assert res_e7_retry.returncode == 0, res_e7_retry.stdout + res_e7_retry.stderr
    assert "PROD_SYNC_OK=1" in res_e7_retry.stdout
    calls_e7_retry = log_file.read_text(encoding="utf-8").splitlines()
    assert any("--force-recreate prometheus" in c for c in calls_e7_retry), calls_e7_retry
    assert last_applied_file.read_text(encoding="utf-8").strip() == sha_e7

    # Scenario F: docker/Caddyfile change triggers `compose_up_wait --force-recreate tearsheets`;
    # when attempt 1 fails, `docker compose ... rm -sf tearsheets` runs before attempt 2 succeeds.
    (seed / "docker" / "Caddyfile").write_text("# v3\n", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "caddyfile force-recreate rm -sf retry")
    git(seed, "push", "origin", "main")

    log_file.write_text("", encoding="utf-8")
    fail_count_file.write_text("1\n", encoding="utf-8")
    restart_fail_file.write_text("0\n", encoding="utf-8")
    res_f = subprocess.run(
        [bash_exe, str(fixture_script)],
        env=env_e,
        capture_output=True,
        text=True,
    )
    assert res_f.returncode == 0, res_f.stdout + res_f.stderr
    assert "PROD_SYNC_OK=1" in res_f.stdout
    assert "[RETRY] docker compose up attempt 1/5 failed" in res_f.stderr
    calls_f = log_file.read_text(encoding="utf-8").splitlines()
    tearsheets_up_indices = [
        idx
        for idx, c in enumerate(calls_f)
        if "--profile alerting up -d --wait --wait-timeout 90 --force-recreate tearsheets" in c
    ]
    tearsheets_rm_indices = [
        idx for idx, c in enumerate(calls_f) if "--profile alerting rm -sf tearsheets" in c
    ]
    assert len(tearsheets_up_indices) == 2, calls_f
    assert len(tearsheets_rm_indices) == 1, calls_f
    assert tearsheets_up_indices[0] < tearsheets_rm_indices[0] < tearsheets_up_indices[1], calls_f
    assert "HOST=demo.example.ts.net SHORT=demo IP=100.64.0.9" in calls_f[tearsheets_rm_indices[0]]


def test_prod_sync_canonical_ext4_origin_and_mount_controls(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    """Offline whole-recipe prod-sync apply controls with unmodified canonical-path,
    trusted-origin regex, and ext4 mountinfo guards (Item 569 / PR #271)."""
    if os.name == "nt":
        return
    bash_exe = shutil.which("bash")
    real_git = shutil.which("git")
    assert bash_exe is not None and real_git is not None

    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    prod_template = _extract_just_os_recipe(just_text, "prod-sync", "unix")
    assert 'systemd_dir="/etc/systemd/system"' in prod_template
    assert (
        'canonical_native_repo="$(realpath -m -- "${HOME}/noesis" 2>/dev/null || '
        'python3 -c \'import os,sys; print(os.path.realpath(sys.argv[1]))\' "${HOME}/noesis")"'
        in prod_template
    )
    assert (
        r"^(https://github\.com/|git@github\.com:)seathatflowsinourveins/noesis(\.git)?$"
        in prod_template
    )

    def git(cwd: Path, *args: str) -> str:
        proc = subprocess.run([real_git, *args], cwd=cwd, capture_output=True, text=True)
        assert proc.returncode == 0, (args, proc.stdout, proc.stderr)
        return proc.stdout.strip()

    # Build local bare origin + seed repository with real risk.py and tracked systemd units.
    origin_bare = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin_bare))
    git(tmp_path, "clone", str(origin_bare), str(seed))
    git(seed, "config", "user.email", "test@example.com")
    git(seed, "config", "user.name", "Test")
    (seed / "src" / "tier0_sota").mkdir(parents=True)
    (seed / "docker" / "systemd").mkdir(parents=True)
    (seed / "scripts").mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "src" / "tier0_sota" / "risk.py", seed / "src/tier0_sota/risk.py")
    (seed / "docker" / "compose.sota.yml").write_text("services: {}\n", encoding="utf-8")
    preflight_stub = seed / "scripts" / "preflight_resume.sh"
    preflight_stub.write_text("#!/usr/bin/env bash\necho PREFLIGHT_STUB_OK\n", encoding="utf-8")
    preflight_stub.chmod(0o755)
    git(seed, "add", ".")
    git(seed, "commit", "-m", "commit A: base")
    git(seed, "push", "-u", "origin", "main")
    sha_a = git(seed, "rev-parse", "HEAD")

    guard_v1 = "[Unit]\nDescription=Guard V1\n[Service]\nType=oneshot\nExecStart=/usr/bin/true\n"
    timer_v1 = "[Unit]\nDescription=Timer V1\n[Timer]\nOnCalendar=hourly\n"
    user_unit_v1 = "[Unit]\nDescription=User Unit\n[Service]\nExecStart=/usr/bin/true\n"
    (seed / "docker" / "systemd" / "tier0-workstation-sota-guard.service").write_text(
        guard_v1, encoding="utf-8"
    )
    (seed / "docker" / "systemd" / "tier0-early-mover-compound.timer").write_text(
        timer_v1, encoding="utf-8"
    )
    (seed / "docker" / "systemd" / "tier0-marimo-workbench.service").write_text(
        user_unit_v1, encoding="utf-8"
    )
    git(seed, "add", ".")
    git(seed, "commit", "-m", "commit B: tracked system and user units")
    git(seed, "push", "origin", "main")
    sha_b = git(seed, "rev-parse", "HEAD")
    assert sha_b != sha_a

    # Redirect ls-remote and fetch to the local bare repo
    # so `git remote get-url origin` returns the exact configured URL against the unmodified
    # prod-sync trusted-origin regex; block any /etc/* write in sudo as defense-in-depth.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "calls.log"

    def write_shim(name: str, body: str) -> None:
        p = bin_dir / name
        p.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        p.chmod(0o755)

    write_shim("ss", "exit 0")
    write_shim("sleep", "exit 0")
    write_shim("pgrep", '[[ "$CASE" != idle ]]')
    write_shim("curl", f'printf "curl %s\\n" "$*" >> "{log_file}"')
    write_shim("mise", f'printf "mise %s\\n" "$*" >> "{log_file}"')
    write_shim("uv", f'printf "uv %s\\n" "$*" >> "{log_file}"')
    write_shim("docker", f'printf "docker %s\\n" "$*" >> "{log_file}"')
    write_shim(
        "git",
        'if [[ "$3" == ls-remote || "$3" == fetch ]]; then echo "$3" >> "$HOME/remote"; fi\n'
        'if [[ "$3" == "ls-remote" ]]; then '
        f'exec "{real_git}" ls-remote "{origin_bare}" refs/heads/main; fi\n'
        'if [[ "$CASE" == stale ]]; then\n'
        '  set -- "${@//e9ae2fb12100eb262b86f3cbcdf9d0438715ace0/$PARENT}"\n'
        "fi\n"
        f'if [[ "${{1:-}}" == "-C" && "${{3:-}}" == "fetch" && "${{4:-}}" == "--quiet" '
        f'&& "${{5:-}}" == "origin" && "${{6:-}}" == "main" ]]; then\n'
        f'  exec "{real_git}" -C "$2" fetch --quiet "{origin_bare}" '
        f'"refs/heads/main:refs/remotes/origin/main"\n'
        f"fi\n"
        f'exec "{real_git}" "$@"',
    )
    write_shim(
        "sudo",
        'if [[ "${1:-}" == "-n" ]]; then shift; fi\n'
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == /etc/* ]]; then\n'
        '    echo "REFUSED_REAL_ETC=$arg" >&2\n'
        "    exit 99\n"
        "  fi\n"
        "done\n"
        'exec "$@"',
    )
    write_shim(
        "systemctl",
        'if [[ "$1" == --user && ( "$2" == is-active || "$2" == show ) ]]; then\n'
        '  echo "$*" >> "$HOME/user-queries"; shift\n'
        "fi\n"
        'if [[ "$CASE" == inactive && "$*" == *openbb-backend* ]]; then exit 3; fi\n'
        'if [[ "$CASE" == bus && "$1" == show ]]; then exit 1; fi\n'
        'if [[ "$CASE" == bad-time && "$1" == show ]]; then echo invalid; exit 0; fi\n'
        'if [[ "$CASE" == idle && "$*" == *tier0-live-supervisor.service* ]]; then exit 3; fi\n'
        f'if [[ "${{1:-}}" == "is-active" ]]; then exit 0; fi\n'
        f'if [[ "$CASE" == newer && "$*" == *ActiveEnterTimestamp* ]]; then '
        'echo "2020-01-01 UTC"; exit 0; fi\n'
        'if [[ "$1" == show ]]; then echo "2100-01-01 UTC"; exit 0; fi\n'
        f'printf "systemctl %s\\n" "$*" >> "{log_file}"',
    )

    def clone_at_a(target: Path, origin_url: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        git(tmp_path, "clone", "-b", "main", str(origin_bare), str(target))
        git(target, "reset", "--hard", sha_a)
        git(target, "update-ref", "refs/remotes/origin/main", sha_a)
        git(target, "remote", "set-url", "origin", origin_url)

    def run_isolated_prod_sync(
        *,
        label: str,
        home_dir: Path,
        repo_dir: Path,
        systemd_out_dir: Path,
        mountinfo_path: Path,
        mode: str = "apply",
        parent: str = "",
    ) -> subprocess.CompletedProcess[str]:
        # Only redirect systemd_dir to an isolated disposable directory; canonical path check,
        # trusted origin regex, and ext4 mountinfo checks remain 100% unmodified from justfile.
        rendered = (
            prod_template.replace("{{repo}}", str(repo_dir))
            .replace("{{mode}}", mode)
            .replace('systemd_dir="/etc/systemd/system"', f'systemd_dir="{systemd_out_dir}"', 1)
        )
        script_path = tmp_path / f"prod_sync_{label}.sh"
        script_path.write_text(rendered + "\n", encoding="utf-8")
        log_file.write_text("", encoding="utf-8")
        env = {
            "HOME": str(home_dir),
            "TMPDIR": str(tmp_path),
            "CASE": label,
            "PARENT": parent,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TIER0_MOUNTINFO_PATH": str(mountinfo_path),
            "TIER0_PROD_SYNC_RETRY_SLEEP": "0",
        }
        return subprocess.run([bash_exe, str(script_path)], env=env, capture_output=True, text=True)

    trusted_https = "https://github.com/seathatflowsinourveins/noesis.git"
    trusted_ssh = "git@github.com:seathatflowsinourveins/noesis.git"

    # Build fixtures for all 4 positive/adverse cases.
    pos_home = tmp_path / "home-pos"
    pos_repo = pos_home / "noesis"
    pos_units = tmp_path / "units-pos"
    pos_units.mkdir()
    clone_at_a(pos_repo, trusted_https)

    wrong_home = tmp_path / "home-wrong-root"
    wrong_home.mkdir()
    wrong_repo = tmp_path / "wrong-root" / "noesis"
    wrong_units = tmp_path / "units-wrong-root"
    wrong_units.mkdir()
    clone_at_a(wrong_repo, trusted_https)

    fork_home = tmp_path / "home-untrusted-origin"
    fork_repo = fork_home / "noesis"
    fork_units = tmp_path / "units-untrusted-origin"
    fork_units.mkdir()
    clone_at_a(fork_repo, "https://github.com/untrusted-fork/noesis.git")

    spoof_home = tmp_path / "home-spoofed-origin"
    spoof_repo = spoof_home / "noesis"
    spoof_units = tmp_path / "units-spoofed-origin"
    spoof_units.mkdir()
    clone_at_a(spoof_repo, "https://github.com/seathatflowsinourveins/noesis-fork.git")

    ninep_home = tmp_path / "home-9p"
    ninep_repo = ninep_home / "noesis"
    ninep_units = tmp_path / "units-9p"
    ninep_units.mkdir()
    clone_at_a(ninep_repo, trusted_https)

    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        "45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw\n"
        f"46 22 0:39 / {ninep_repo.resolve()} rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )

    def snapshot(root: Path) -> dict[Path, tuple[bytes, int]]:
        return {
            f.relative_to(root): (f.read_bytes(), f.stat().st_mtime_ns)
            for f in root.rglob("*")
            if f.is_file()
        }

    # 1. Positive (HTTPS): canonical ext4 checkout + trusted origin -> rc=0 & manual handoff.
    res_pos = run_isolated_prod_sync(
        label="pos_https",
        home_dir=pos_home,
        repo_dir=pos_repo,
        systemd_out_dir=pos_units,
        mountinfo_path=mountinfo,
    )
    assert res_pos.returncode == 0, res_pos.stdout + res_pos.stderr
    assert "PROD_SYNC_OK=1" in res_pos.stdout
    assert "PREFLIGHT_STUB_OK" in res_pos.stdout
    assert "REFUSED_REAL_ETC" not in res_pos.stderr
    assert not list(pos_units.iterdir())
    assert not log_file.read_text()
    for unit in (seed / "docker/systemd").iterdir():
        assert any(
            unit.name in line and "Release Ops" in line for line in res_pos.stdout.splitlines()
        )
    assert (pos_home / "tier0-sota-state" / "prod_sync_last_applied_sha").read_text(
        encoding="utf-8"
    ).strip() == sha_b

    # 1b. Positive (SSH): canonical native ext4 checkout + trusted SSH origin -> rc=0.
    guard_v2 = "[Unit]\nDescription=Guard V2\n[Service]\nType=oneshot\nExecStart=/usr/bin/true\n"
    (seed / "docker" / "systemd" / "tier0-workstation-sota-guard.service").write_text(
        guard_v2, encoding="utf-8"
    )
    git(seed, "add", ".")
    git(seed, "commit", "-m", "commit C: update guard unit")
    git(seed, "push", "origin", "main")
    sha_c = git(seed, "rev-parse", "HEAD")
    git(pos_repo, "remote", "set-url", "origin", trusted_ssh)
    res_pos_ssh = run_isolated_prod_sync(
        label="pos_ssh",
        home_dir=pos_home,
        repo_dir=pos_repo,
        systemd_out_dir=pos_units,
        mountinfo_path=mountinfo,
    )
    assert res_pos_ssh.returncode == 0, res_pos_ssh.stdout + res_pos_ssh.stderr
    assert "PROD_SYNC_OK=1" in res_pos_ssh.stdout
    assert not list(pos_units.iterdir())
    assert "tier0-workstation-sota-guard.service unit file changed" in res_pos_ssh.stdout
    assert (pos_home / "tier0-sota-state" / "prod_sync_last_applied_sha").read_text(
        encoding="utf-8"
    ).strip() == sha_c

    # 2. Adverse: non-canonical wrong-root checkout on ext4 + trusted origin -> rc=1 fail-closed.
    res_wrong = run_isolated_prod_sync(
        label="adv_wrong_root",
        home_dir=wrong_home,
        repo_dir=wrong_repo,
        systemd_out_dir=wrong_units,
        mountinfo_path=mountinfo,
    )
    assert res_wrong.returncode == 1, res_wrong.stdout + res_wrong.stderr
    assert "refusing to apply from non-canonical checkout" in res_wrong.stderr
    assert "PROD_SYNC_OK=1" not in res_wrong.stdout
    assert "REFUSED_REAL_ETC" not in res_wrong.stderr
    assert list(wrong_units.iterdir()) == []
    assert log_file.read_text(encoding="utf-8").strip() == ""
    assert git(wrong_repo, "rev-parse", "HEAD") == sha_a
    assert not (wrong_home / "tier0-sota-state").exists()

    # 3. Adverse: canonical checkout + untrusted/fork & spoofed origins -> rc=1 fail-closed.
    for label, h_dir, r_dir, u_dir in (
        ("adv_untrusted_fork", fork_home, fork_repo, fork_units),
        ("adv_spoofed_origin", spoof_home, spoof_repo, spoof_units),
    ):
        res_bad_origin = run_isolated_prod_sync(
            label=label,
            home_dir=h_dir,
            repo_dir=r_dir,
            systemd_out_dir=u_dir,
            mountinfo_path=mountinfo,
        )
        assert res_bad_origin.returncode == 1, res_bad_origin.stdout + res_bad_origin.stderr
        assert "refusing to apply from non-canonical checkout" in (res_bad_origin.stderr)
        assert "PROD_SYNC_OK=1" not in res_bad_origin.stdout
        assert "REFUSED_REAL_ETC" not in res_bad_origin.stderr
        assert list(u_dir.iterdir()) == []
        assert log_file.read_text(encoding="utf-8").strip() == ""
        assert git(r_dir, "rev-parse", "HEAD") == sha_a
        assert not (h_dir / "tier0-sota-state").exists()

    # Even a missing systemd tree cannot exempt an untrusted URL. Check Git bytes too.
    for home, repo_dir in (
        (wrong_home, wrong_repo),
        (fork_home, fork_repo),
        (spoof_home, spoof_repo),
    ):
        with subtests.test(refusal=home.name):
            assert not (home / "remote").exists()
            assert git(repo_dir, "rev-parse", "origin/main") == sha_a
            assert not (repo_dir / ".git/FETCH_HEAD").exists()

    # 4. Adverse: canonical checkout + trusted origin on 9p filesystem -> rc=1 fail-closed early.
    res_9p = run_isolated_prod_sync(
        label="adv_9p_mount",
        home_dir=ninep_home,
        repo_dir=ninep_repo,
        systemd_out_dir=ninep_units,
        mountinfo_path=mountinfo,
    )
    assert res_9p.returncode == 1, res_9p.stdout + res_9p.stderr
    assert "FAIL-CLOSED" in res_9p.stderr and "9p" in res_9p.stderr
    assert "PROD_SYNC_OK=1" not in res_9p.stdout
    assert "REFUSED_REAL_ETC" not in res_9p.stderr
    assert git(ninep_repo, "rev-parse", "HEAD") == sha_a
    assert list(ninep_units.iterdir()) == []
    assert log_file.read_text(encoding="utf-8").strip() == ""
    assert not (ninep_home / "tier0-sota-state" / "prod_sync_last_applied_sha").exists()

    # Each case starts with its own checkout and empty state. The Git shim maps the
    # incident's old marker to the synthetic parent without using production data.
    paper = "tier0-paper-farm-execution.service"
    live = "tier0-live-supervisor.service"
    incident = "e9ae2fb12100eb262b86f3cbcdf9d0438715ace0"
    paper_path = f"docker/systemd/{paper}"
    unit_text = "[Service]\nExecStart=%h/noesis/bin/demo\n"
    duck = "tier0-duckdb-ui.service"
    for name in (duck, live):
        (seed / "docker/systemd" / name).write_text(unit_text)
    (seed / paper_path).write_text(unit_text)
    (seed / "uv.lock").write_text("# initial lock\n")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "initial paper unit")
    git(seed, "push", "origin", "main")

    def run_case(case: str, home: Path, old: str) -> tuple[list[str], str, str]:
        result = run_isolated_prod_sync(
            label=case,
            home_dir=home,
            repo_dir=home / "noesis",
            systemd_out_dir=home / "units",
            mountinfo_path=mountinfo,
            mode="dry-run" if case == "dry" else "apply",
            parent=old,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        notices = [line for line in result.stdout.splitlines() if "Release Ops" in line]
        return notices, log_file.read_text(), result.stdout

    for case, path, action in (
        ("src", "src/tier0_sota/demo.py", "--force-recreate dagster-code-server"),
        ("paper", paper_path, ""),
        ("funded", f"docker/systemd/{live}", ""),
        ("busy", "uv.lock", "build mlflow"),
        ("idle", "uv.lock", "build mlflow"),
        ("docker", "docker/Caddyfile", "--force-recreate tearsheets"),
        ("ibkr-compose", "docker/compose.ibkr-paper.yml", ""),
        ("ibkr-image", "docker/Dockerfile.ibkr-paper", ""),
        ("compose", "docker/compose.sota.yml", "--profile alerting up"),
        ("dry", "docs/index.md", "--force-recreate zensical"),
        ("stale", "uv.lock", "build mlflow"),
        ("newer", "", ""),
        ("drift", "", ""),
        ("duck", "", ""),
        ("bus", "", ""),
        ("bad-time", "", ""),
        ("inactive", "src/tier0_sota/demo.py", "--force-recreate dagster-code-server"),
        ("receipt-dir", "", ""),
        ("ops", "ops/systemd/custom.service", ""),
        ("script", "scripts/run_wsl_24x5_daemon.py", ""),
    ):
        with subtests.test(case=case):
            home = tmp_path / case
            checkout = home / "noesis"
            units = home / "units"
            units.mkdir(parents=True)
            git(home, "clone", "-b", "main", str(origin_bare), str(checkout))
            git(checkout, "remote", "set-url", "origin", trusted_https)
            old = git(seed, "rev-parse", "HEAD")
            installed = units / paper
            for name in (
                "tier0-workstation-sota-guard.service",
                "tier0-early-mover-compound.timer",
            ):
                shutil.copyfile(seed / "docker" / "systemd" / name, units / name)
            installed.write_text(
                "local edit\n" if case == "drift" else (seed / paper_path).read_text()
            )
            if case == "duck":
                (units / duck).write_text("local change")
            original = snapshot(units)
            if path:
                (seed / path).parent.mkdir(parents=True, exist_ok=True)
                if case == "ops":
                    for name in (
                        "tier0-wsl-24x5-daemon",
                        "tier0-live-tier1-telemetry",
                        "tier0-workstation-sota-guard",
                    ):
                        base = "ops" if "24x5" in name else "docker"
                        for ext in ("service", "timer"):
                            rel = f"{base}/systemd/{name}.{ext}"
                            shutil.copyfile(REPO_ROOT / rel, seed / rel)
                    (seed / path).write_text("[Service]\nWorkingDirectory=%h/noesis/lab\n")
                    (seed / "ops/systemd/demo.service").write_text(
                        "# fnox exec --profile paper\n[Service]\nEnvironment=ROOT=$HOME/noesis\n"
                    )
                    (seed / "ops/systemd/unrelated.service").write_text(
                        "# /noesis\nExecStart=/bin/true\n"
                    )
                    system = seed / "docker/systemd"
                    for name in ("tier0-compounding-loop", "tier0-early-mover-compound"):
                        service = f"docker/systemd/{name}.service"
                        shutil.copyfile(REPO_ROOT / service, seed / service)
                    (system / "dropin.service").write_text("[Service]\nExecStart=/bin/true\n")
                    dropins = system / "dropin.service.d"
                    dropins.mkdir()
                    (dropins / "10-checkout.conf").write_text(
                        "[Service]\nEnvironment=TIER0_REPO_ROOT=%h/noesis\n"
                        "WorkingDirectory=%h/noesis\n"
                    )
                    (system / "renamed.service").write_text(
                        "[Service]\nExecStart=fnox exec --profile paper -- %h/noesis/run\n"
                    )
                else:
                    (seed / path).write_text(
                        (unit_text if path.endswith(".service") else "") + f"# {case}\n"
                    )
                git(seed, "add", ".")
                git(seed, "commit", "-m", case)
                git(seed, "push", "origin", "main")
            current = git(seed, "rev-parse", "HEAD")
            state = home / "tier0-sota-state"
            marker = state / "prod_sync_last_applied_sha"
            receipt = state / "prod_sync_installed_uv_lock_sha256"
            if case in {"busy", "idle"}:
                state.mkdir()
                receipt.write_text(hashlib.sha256((checkout / "uv.lock").read_bytes()).hexdigest())
            if case in {"dry", "stale"}:
                git(checkout, "fetch", str(origin_bare), "main:refs/remotes/origin/main")
                if case == "stale":
                    git(checkout, "merge", "--ff-only", current)
                    marker.parent.mkdir()
                    marker.write_text(incident + "\n")
            if not path:
                marker.parent.mkdir()
                marker.write_text(current + "\n")

            if case == "receipt-dir":
                receipt.mkdir()
            daemon = "tier0-wsl-24x5-daemon"
            if case in {"ops", "script"}:
                user_units = home / ".config/systemd/user"
                user_units.mkdir(parents=True)
                for ext in ("service", "timer"):
                    filename = f"{daemon}.{ext}"
                    shutil.copyfile(seed / "ops/systemd" / filename, user_units / filename)
                if case == "script":
                    (user_units / f"{daemon}.service").write_text("local edit\n")
            initial_git = snapshot(checkout / ".git")
            notices, calls, plan = run_case(case, home, old)
            if case == "dry":
                assert snapshot(checkout / ".git") == initial_git
                assert not state.exists() and not calls
                assert action in plan and "cached origin/main" in plan
                continue
            assert snapshot(units) == original
            assert "ibkr-paper" not in calls and "uv " not in calls
            assert all(
                line == "systemctl restart tier0-openbb-backend.service"
                for line in calls.splitlines()
                if line.startswith("systemctl ")
            ), calls
            if action:
                assert action in calls
            else:
                assert not calls
            if case in {"src", "busy", "idle", "stale"}:
                assert "systemctl restart tier0-openbb-backend.service" in calls
                for name in (paper, live):
                    assert sum(name in line and "restart gate" in line for line in notices) == 1
            if case in {"busy", "idle", "stale"}:
                expected = "unknown" if case == "stale" else "differs"
                assert any(
                    "uv.lock changed" in line and ".venv" in line and expected in line
                    for line in notices
                )
            if case in {"drift", "newer", "paper", "funded"}:
                name = live if case == "funded" else paper
                reason = {
                    "drift": "installed file differs",
                    "newer": "newer than last start",
                }.get(case, "unit file changed")
                assert any(
                    name in line and reason in line and "restart gate" in line for line in notices
                )
            if case in {"bus", "bad-time"}:
                assert any(paper in line and "unknown" in line for line in notices)
            if case == "duck":
                assert any(duck in line and "installed file differs" in line for line in notices)
            if case == "inactive":
                assert "not restarted" in plan
                assert "systemctl restart" not in calls and "curl" not in calls
            if case == "receipt-dir":
                assert "installed lock unknown" in plan
            if case in {"ops", "script"}:
                with subtests.test(control="user units"):
                    assert not any(daemon in line and "missing locally" in line for line in notices)
                    assert any(
                        daemon in line and "installed file differs" in line for line in notices
                    ) == (case == "script")
                    queries = (home / "user-queries").read_text().splitlines()
                    for ext in ("service", "timer"):
                        for verb in ("is-active", "show"):
                            assert any(
                                q.startswith(f"--user {verb} ") and q.endswith(f"{daemon}.{ext}")
                                for q in queries
                            )
                heading = "load their code from the checkout"
                assert plan.count(heading) == 2
                first, second = plan.split(heading)[1:]
                assert "Fast-forward" in first
                for section in (first.split("Fast-forward")[0], second):
                    with subtests.test(control="drop-in"):
                        assert section.count("  docker/systemd/dropin.service\n") == 1
                    with subtests.test(control="paper profile"):
                        for name in (
                            "tier0-compounding-loop",
                            "tier0-early-mover-compound",
                            "renamed",
                        ):
                            assert f"[ACCOUNT] docker/systemd/{name}.service" in section
                        assert "[ACCOUNT] ops/systemd/demo.service" not in section
                    assert "custom.service" in section and "demo.service" in section
                    assert "unrelated.service" not in section
                    for name in (
                        "tier0-wsl-24x5-daemon",
                        "tier0-live-tier1-telemetry",
                        "tier0-workstation-sota-guard",
                    ):
                        assert any(
                            "[ACCOUNT]" in ln and f"{name}.service" in ln and f"{name}.timer" in ln
                            for ln in section.splitlines()
                        )
                if case == "ops":
                    assert any(path in line for line in notices)
            if case == "stale":
                assert "repeating display work" in plan
            if case.startswith("ibkr"):
                assert any(path in line and "restart gate" in line for line in notices)
                assert "Before fast-forward" in plan and "Update summary" not in plan
            assert marker.read_text().strip() == current
            settled = snapshot(state), snapshot(checkout / ".git")
            repeated, calls, _ = run_case(case, home, old)
            assert not calls
            assert repeated == notices
            assert (snapshot(state), snapshot(checkout / ".git")) == settled
            assert snapshot(units) == original
            if case in {"busy", "idle"}:
                # Release Ops attests the installed lock and acknowledges the reviewed commit.
                receipt.write_text(hashlib.sha256((checkout / "uv.lock").read_bytes()).hexdigest())
                (state / "prod_sync_release_base_sha").write_text(current + "\n")
                acknowledged, calls, _ = run_case(case, home, old)
                assert not calls
                assert not any("uv.lock" in line or paper in line for line in acknowledged)

    # Refusal must preserve every file, including remote-tracking refs and FETCH_HEAD.
    for case in ("marker-dir", "release-dir", "broken", "readonly", "diverged", "no-units", "risk"):
        with subtests.test(reject=case):
            home = tmp_path / case
            checkout = home / "noesis"
            units = home / "units"
            units.mkdir(parents=True)
            git(home, "clone", "-b", "main", str(origin_bare), str(checkout))
            git(checkout, "remote", "set-url", "origin", trusted_https)
            if case in {"marker-dir", "release-dir"}:
                filename = (
                    "prod_sync_last_applied_sha"
                    if case == "marker-dir"
                    else "prod_sync_release_base_sha"
                )
                (home / "tier0-sota-state" / filename).mkdir(parents=True)
            state = home / "tier0-sota-state"
            if case == "broken":
                state.mkdir()
                (state / "prod_sync_last_applied_sha").write_text("not-a-sha\n")
            if case == "readonly":
                state.mkdir(mode=0o555)
            previous_state = snapshot(state)
            if case == "risk":
                (seed / "src/tier0_sota/risk.py").write_text("# mismatched digest\n")
            if case == "diverged":
                git(checkout, "config", "user.name", "Test")
                git(checkout, "config", "user.email", "test@example.com")
                git(checkout, "commit", "--allow-empty", "-m", "local divergence")
            if case == "no-units":
                git(checkout, "remote", "set-url", "origin", "https://github.com/untrusted/noesis")
                git(seed, "rm", "-r", "docker/systemd", "ops/systemd")
            (seed / "docs/index.md").write_text(case)
            git(seed, "add", ".")
            git(seed, "commit", "-m", case)
            git(seed, "push", "origin", "main")
            previous = snapshot(checkout)
            refused = run_isolated_prod_sync(
                label=case,
                home_dir=home,
                repo_dir=checkout,
                systemd_out_dir=units,
                mountinfo_path=mountinfo,
            )
            assert refused.returncode != 0, refused.stdout
            if case.endswith("-dir") or case == "broken":
                assert "invalid or unrelated marker" in refused.stderr
            if case == "readonly":
                assert "unable to write display marker" in refused.stderr
            if case in {"broken", "readonly"}:
                assert snapshot(state) == previous_state and snapshot(checkout) == previous
                assert not (home / "remote").exists()
            if case == "no-units":
                assert not (home / "remote").exists()
                assert "non-canonical checkout" in refused.stderr
            if case == "diverged":
                assert "not an ancestor" in refused.stderr
            if case == "risk":
                assert "incoming origin/main risk.py" in refused.stderr
            assert snapshot(checkout) == previous and not log_file.read_text()


def test_guard_exec_mode_systemd_verify_and_cockpit_automation(tmp_path: Path) -> None:
    """Offline proof for preflight_resume.sh 100755 mode, bash guard ExecStart, systemd-analyze
    verify, synchronous best-effort persymbol refresh, and self-healing `just cockpit`."""
    # 1. scripts/preflight_resume.sh is tracked with executable git mode 100755.
    git_exe = shutil.which("git")
    assert git_exe is not None
    ls_proc = subprocess.run(
        [
            git_exe,
            "-c",
            f"safe.directory={REPO_ROOT.as_posix()}",
            "ls-files",
            "-s",
            "--",
            "scripts/preflight_resume.sh",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    mode_field = ls_proc.stdout.strip().split()[0]
    assert mode_field == "100755", f"Expected 100755 git mode, got: {ls_proc.stdout!r}"

    # 2. Workstation guard invokes bash explicitly for primary & --reconcile fallback (no 126).
    guard_path = REPO_ROOT / "docker" / "systemd" / "tier0-workstation-sota-guard.service"
    guard_text = guard_path.read_text(encoding="utf-8")
    assert "/usr/bin/bash scripts/preflight_resume.sh" in guard_text
    assert "/usr/bin/bash scripts/preflight_resume.sh --reconcile" in guard_text
    assert "(/mnt/z/noesis/scripts/preflight_resume.sh" not in guard_text
    assert "|| /mnt/z/noesis/scripts/preflight_resume.sh" not in guard_text

    # 3. Compounding loop unit carries synchronous best-effort persymbol E2E manifest refresh hook.
    loop_path = REPO_ROOT / "docker" / "systemd" / "tier0-compounding-loop.service"
    loop_bytes = loop_path.read_bytes()
    assert b"\r\n" not in loop_bytes
    loop_text = loop_bytes.decode("utf-8")
    assert "ExecStartPost=-" in loop_text
    assert "scripts/build_persymbol_e2e_manifest.py" in loop_text

    # 4. Native systemd-analyze verify passes on both updated units when available on Linux.
    sa_exe = shutil.which("systemd-analyze")
    if os.name != "nt" and sa_exe is not None:
        sa = subprocess.run(
            [sa_exe, "verify", "--man=no", str(guard_path), str(loop_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sa.returncode == 0, sa.stdout + sa.stderr

    # 5. Idempotent `just cockpit` recipe passes static syntax/shellcheck and safety contracts.
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    cockpit_unix = _extract_just_os_recipe(just_text, "cockpit", "unix")
    cockpit_win = _extract_just_os_recipe(just_text, "cockpit", "windows")
    assert "wsl.exe" in cockpit_win and "just cockpit" in cockpit_win
    assert "--cd '{{justfile_directory()}}'" in cockpit_win
    assert "-e bash -lc" in cockpit_win and 'TIER0_REPO_ROOT="$HOME/noesis"' in cockpit_win
    assert "noesis-sota-cockpit" in cockpit_unix
    assert 'target="=${session}"' in cockpit_unix
    assert "noesis-24x5" not in cockpit_unix
    assert "unavailable" in cockpit_unix
    for window in ("live-ops", "operator-shell", "paper-and-tv", "backtest-and-regime"):
        assert f'"{window}"' in cockpit_unix, window
    assert "${HOME}/.local/share/mise/shims" in cockpit_unix
    assert cockpit_unix.index("${HOME}/.local/share/mise/shims") < cockpit_unix.index(
        "${HOME}/.local/bin"
    )
    for forbidden in (
        "4001",
        "7496",
        "8798",
        "8796",
        "9223",
        "xdg-open",
        "google-chrome",
        "http://127.0.0.1:11420/",
    ):
        assert forbidden not in cockpit_unix, forbidden
    assert "http://localhost:11420/" in cockpit_unix
    for port in ("16900", "13001", "19090", "18793", "15000", "18080", "13000", "4213", "18010"):
        assert f"http://127.0.0.1:{port}/" in cockpit_unix, port

    if os.name == "nt":
        return

    bash_exe = shutil.which("bash")
    assert bash_exe is not None
    cockpit_script = tmp_path / "cockpit.sh"
    cockpit_script.write_text(cockpit_unix + "\n", encoding="utf-8")
    syntax = subprocess.run([bash_exe, "-n", str(cockpit_script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    shellcheck_exe = shutil.which("shellcheck")
    if shellcheck_exe is not None:
        sc = subprocess.run([shellcheck_exe, str(cockpit_script)], capture_output=True, text=True)
        assert sc.returncode == 0, sc.stdout + sc.stderr

    # 6. Live isolated tmux E2E proof (separate TMUX_TMPDIR, never touches host tmux sessions).
    tmux_exe = shutil.which("tmux")
    if tmux_exe is not None:
        tmux_dir = tmp_path / "tmux"
        tmux_dir.mkdir()
        env = {
            "HOME": str(tmp_path),
            "PATH": os.environ["PATH"],
            "TMUX_TMPDIR": str(tmux_dir),
            "TIER0_REPO_ROOT": str(REPO_ROOT),
            "TIER0_DATA_ROOT": str(tmp_path),
        }
        try:
            subprocess.run(
                [tmux_exe, "new-session", "-d", "-s", "noesis-24x5", "-n", "lane1-paper-live"],
                env=env,
                check=True,
            )
            run1 = subprocess.run(
                [bash_exe, str(cockpit_script)], env=env, capture_output=True, text=True
            )
            assert run1.returncode == 0, run1.stdout + run1.stderr
            assert "COCKPIT_OK=1 session=noesis-sota-cockpit state=created" in run1.stdout
            win_out = subprocess.run(
                [
                    tmux_exe,
                    "list-windows",
                    "-t",
                    "=noesis-sota-cockpit",
                    "-F",
                    "#{window_name}:#{window_panes}",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            assert win_out == [
                "live-ops:3",
                "operator-shell:1",
                "paper-and-tv:2",
                "backtest-and-regime:1",
            ]
            path_out = subprocess.run(
                [tmux_exe, "show-environment", "-t", "=noesis-sota-cockpit", "PATH"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            assert path_out.startswith(f"PATH={tmp_path}/.local/share/mise/shims:")
            # Existing noesis-24x5 must stay untouched.
            legacy_out = subprocess.run(
                [tmux_exe, "list-windows", "-t", "=noesis-24x5", "-F", "#{window_name}"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            assert legacy_out == ["lane1-paper-live"]
            # Second invocation is strictly idempotent.
            run2 = subprocess.run(
                [bash_exe, str(cockpit_script)], env=env, capture_output=True, text=True
            )
            assert run2.returncode == 0, run2.stdout + run2.stderr
            assert "COCKPIT_OK=1 session=noesis-sota-cockpit state=existing" in run2.stdout
            # Killing a window and rerunning repairs the missing window and its expected panes.
            subprocess.run(
                [tmux_exe, "kill-window", "-t", "=noesis-sota-cockpit:paper-and-tv"],
                env=env,
                check=True,
            )
            run3 = subprocess.run(
                [bash_exe, str(cockpit_script)], env=env, capture_output=True, text=True
            )
            assert run3.returncode == 0, run3.stdout + run3.stderr
            assert "COCKPIT_OK=1 session=noesis-sota-cockpit state=repaired" in run3.stdout
            repaired_wins = set(
                subprocess.run(
                    [
                        tmux_exe,
                        "list-windows",
                        "-t",
                        "=noesis-sota-cockpit",
                        "-F",
                        "#{window_name}:#{window_panes}",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.splitlines()
            )
            assert repaired_wins == {
                "live-ops:3",
                "operator-shell:1",
                "paper-and-tv:2",
                "backtest-and-regime:1",
            }
            # Killing one pane inside a surviving window triggers in-place pane repair
            # while preserving all surviving pane IDs.
            live_panes = subprocess.run(
                [tmux_exe, "list-panes", "-t", "=noesis-sota-cockpit:live-ops", "-F", "#{pane_id}"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            assert len(live_panes) == 3
            surviving_panes = set(live_panes[:-1])
            subprocess.run(
                [tmux_exe, "kill-pane", "-t", live_panes[-1]],
                env=env,
                check=True,
            )
            run4 = subprocess.run(
                [bash_exe, str(cockpit_script)], env=env, capture_output=True, text=True
            )
            assert run4.returncode == 0, run4.stdout + run4.stderr
            assert "COCKPIT_OK=1 session=noesis-sota-cockpit state=repaired" in run4.stdout
            after_live_panes = subprocess.run(
                [tmux_exe, "list-panes", "-t", "=noesis-sota-cockpit:live-ops", "-F", "#{pane_id}"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            assert len(after_live_panes) == 3
            assert surviving_panes.issubset(set(after_live_panes)), (
                surviving_panes,
                after_live_panes,
            )
            healed_wins = set(
                subprocess.run(
                    [
                        tmux_exe,
                        "list-windows",
                        "-t",
                        "=noesis-sota-cockpit",
                        "-F",
                        "#{window_name}:#{window_panes}",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.splitlines()
            )
            assert healed_wins == {
                "live-ops:3",
                "operator-shell:1",
                "paper-and-tv:2",
                "backtest-and-regime:1",
            }
            legacy_after = subprocess.run(
                [tmux_exe, "list-windows", "-t", "=noesis-24x5", "-F", "#{window_name}"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            assert legacy_after == ["lane1-paper-live"]
        finally:
            subprocess.run([tmux_exe, "kill-server"], env=env, capture_output=True, check=False)


def test_bootstrap_env_orders_mise_shims_before_local_bin() -> None:
    """Orca worktree setup resolves mise-pinned uv/zizmor/syft ahead of ~/.local/bin."""
    script = (REPO_ROOT / "scripts" / "bootstrap_env.sh").read_text(encoding="utf-8")
    match = re.search(r'(?m)^export PATH="([^"]+)"$', script)
    assert match is not None
    path_expr = match.group(1)
    assert "$HOME/.local/share/mise/shims" in path_expr
    assert "$HOME/.local/bin" in path_expr
    assert path_expr.index("$HOME/.local/share/mise/shims") < path_expr.index("$HOME/.local/bin")


def test_mise_lock_resolves_every_mise_tool() -> None:
    """ADR-0032 §4 (M14): mise.lock pins each mise.toml request to one version, with a checksummed
    download on both desktop architectures for Mac-only tools, or WSL and Windows otherwise."""
    mise = tomllib.loads((REPO_ROOT / "mise.toml").read_text(encoding="utf-8"))
    assert mise["settings"]["lockfile"] is True
    lock = tomllib.loads((REPO_ROOT / "mise.lock").read_text(encoding="utf-8"))
    assert set(lock["tools"]) == set(mise["tools"])
    for name, request in mise["tools"].items():
        entries = lock["tools"][name]
        assert len(entries) == 1, (name, [entry["version"] for entry in entries])
        (entry,) = entries
        platforms = ("linux-x64", "windows-x64")
        if name == "powershell":
            assert request["os"] == ["macos"]
            request = request["version"]
            platforms = ("macos-arm64", "macos-x64")
        assert entry["specifiers"] == [request], (name, entry["specifiers"], request)
        assert entry["version"].startswith(f"{request}."), (name, entry["version"], request)
        for platform in platforms:
            pinned = entry.get(f"platforms.{platform}", {})
            assert str(pinned.get("checksum", "")).startswith(("sha256:", "sha512:")), (
                name,
                platform,
            )
            assert str(pinned.get("url", "")).startswith("https://"), (name, platform)


def test_pr_governance_stacked_cli_and_orca_lifecycle_recipes() -> None:
    """PR, git-spice stack, 6-runtime review & Orca CLI recipes exist and fail closed."""
    just = (REPO_ROOT / "justfile").read_text(encoding="utf-8")

    gov_audit = _extract_just_os_recipe(just, "pr-governance-audit", "unix")
    assert "gh api" in gov_audit
    assert ".github/rulesets/protect-main.json" in gov_audit
    assert "allow_auto_merge" in gov_audit and "delete_branch_on_merge" in gov_audit

    pr_ship = _extract_just_os_recipe(just, "pr-ship", "unix")
    for token in (
        '"$top" == "${HOME:-}/noesis"',
        '"$top" == "/mnt/z/noesis"',
        "git status --porcelain",
        "scripts/sync_manifest.py --check",
        "gh pr create",
        "gh pr merge",
        "--auto --squash",
        '"$orca_bin" reference add',
        "gh pr checks",
    ):
        assert token in pr_ship, f"pr-ship missing {token!r}"

    for stack_recipe, subcmd in (
        ("stack-sync", "git-spice repo sync"),
        ("stack-restack", "git-spice stack restack"),
        ("stack-submit", "git-spice stack submit --fill"),
    ):
        body = _extract_just_os_recipe(just, stack_recipe, "unix")
        assert '"$top" == "${HOME:-}/noesis"' in body
        assert '"$top" == "/mnt/z/noesis"' in body
        assert subcmd in body

    full_rev = _extract_just_os_recipe(just, "pr-review-full", "unix")
    for token in (
        "chmod 700",
        "Refusing protected credential path in review diff",
        "just codex-review",
        "launch claude bash -c 'env -u ANTHROPIC_API_KEY claude --model claude-opus-5-5 "
        "-p --permission-mode plan --strict-mcp-config --tools Read,Grep,Glob",
        "just omp-review",
        "just opencode-agent paper-gatekeeper",
        "just review-pi",
        "just review-gemini",
        "reviewdog -f=rdjson",
    ):
        assert token in full_rev, f"pr-review-full missing {token!r}"

    fleet = _extract_just_os_recipe(just, "orca-fleet-status", "unix")
    assert "orca-ide" in fleet and "ORCA_CLI_COMMAND" in fleet
    assert '"/usr/bin/orca"' in fleet
    for subcmd in (
        "status --json",
        "worktree ps --limit 20 --json",
        "orchestration run-list --json",
        "orchestration worker-list --json",
        "automations list --json",
        "account list --json",
        "diagnostics memory --json",
    ):
        assert subcmd in fleet

    fw_audit = _extract_just_os_recipe(just, "sota-frameworks-audit", "unix")
    for token in (
        "ultrafast_mode",
        "repo_claude_skills",
        "orca_runtime_not_ready",
        "agy_cli_settings_missing",
    ):
        assert token in fw_audit, f"sota-frameworks-audit missing {token!r}"
    for retired in ("omx doctor", "omc doctor", "omx_plugin_cache_present"):
        assert retired not in fw_audit, f"sota-frameworks-audit still references {retired!r}"


def test_framework_audit_runs_without_omc_or_omx(tmp_path: Path) -> None:
    """sota-frameworks-audit checks Orca, Codex features, AGY, and skills with no OMC/OMX CLIs."""
    just = shutil.which("just")
    if just is None or os.name == "nt":
        return
    for name, body in {
        "orca-ide": """echo '{"result":{"runtime":{"state":"ready"}}}'""",
        "codex": 'printf \'%s\\n\' "fast_mode stable false" "ultrafast_mode stable $ULTRAFAST" '
        '"multi_agent_v2 stable true" "memories stable true" "goals stable true"',
        "agy": """case "$1" in --version) echo 1.5.20;; *) echo '[{"name":"astral"}]';; esac""",
    }.items():
        stub = tmp_path / name
        stub.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        stub.chmod(0o755)
    fake_home = tmp_path / "home"
    agy_cfg_dir = fake_home / ".gemini" / "antigravity-cli"
    agy_cfg_dir.mkdir(parents=True)
    (agy_cfg_dir / "settings.json").write_text(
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
    for ultrafast, expected_rc in (("false", 0), ("true", 1)):
        env = {
            **os.environ,
            "HOME": str(fake_home),
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "ORCA_CLI_COMMAND": str(tmp_path / "orca-ide"),
            "ULTRAFAST": ultrafast,
        }
        proc = subprocess.run(  # noqa: S603
            [just, "sota-frameworks-audit"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == expected_rc, proc.stderr or proc.stdout
        payload = json.loads(proc.stdout)
        assert payload["ok"] is (expected_rc == 0)
        assert "omx" not in payload
        assert "omc" not in payload
        assert "omx_plugin_cache_present" not in payload


def test_pr_ship_refuses_production_checkout(tmp_path: Path) -> None:
    """A PR cannot ship from the production checkout or from its Disk-Z cold archive."""
    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"ORCA_TERMINAL_HANDLE", "ORCA_CLI_COMMAND", "BASH_ENV"}
    }
    home = clean_env.get("HOME", "")
    base_path = clean_env.get("PATH", "")

    # The production tree first, then both spellings of its Disk-Z cold archive.
    for index, toplevel in enumerate((f"{home}/noesis", "/mnt/z/noesis", "Z:/noesis")):
        stub_dir = tmp_path / f"stubs-{index}"
        stub_dir.mkdir()
        git_stub = stub_dir / "git"
        # The stub answers the guard's one question and fails every other git call, so a guard
        # that stopped refusing ends here instead of reaching the recipe's push and merge steps.
        git_stub.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ "${1:-}" == "rev-parse" && "${2:-}" == "--show-toplevel" ]]; then\n'
            f"  echo {shlex.quote(toplevel)}\n"
            "  exit 0\n"
            "fi\n"
            'echo "unexpected git call past the production guard: $*" >&2\n'
            "exit 97\n",
            encoding="utf-8",
        )
        git_stub.chmod(0o755)
        clean_env["PATH"] = f"{stub_dir.as_posix()}:{base_path}"

        ship_blocked = subprocess.run(  # noqa: S603
            [just_bin, "pr-ship", "blocked title"],
            cwd=REPO_ROOT,
            env=clean_env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert ship_blocked.returncode == 1, (toplevel, ship_blocked.stderr)
        assert (
            f"refusing to run inside production or cold-archive tree {toplevel}"
            in ship_blocked.stderr
        ), (toplevel, ship_blocked.stderr)
        assert "unexpected git call" not in ship_blocked.stderr


def test_pr_ship_guard_lets_an_isolated_worktree_past(tmp_path: Path) -> None:
    """The guard refuses only the named trees: any other toplevel reaches the next git call."""
    just_bin = shutil.which("just")
    if just_bin is None or os.name == "nt":
        return

    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    git_stub = stub_dir / "git"
    git_stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "rev-parse" && "${2:-}" == "--show-toplevel" ]]; then\n'
        f"  echo {shlex.quote((tmp_path / 'workspaces' / 'noesis').as_posix())}\n"
        "  exit 0\n"
        "fi\n"
        'echo "stub stops after the guard: $*" >&2\n'
        "exit 97\n",
        encoding="utf-8",
    )
    git_stub.chmod(0o755)

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"ORCA_TERMINAL_HANDLE", "ORCA_CLI_COMMAND", "BASH_ENV"}
    }
    clean_env["PATH"] = f"{stub_dir.as_posix()}:{clean_env.get('PATH', '')}"

    passed_guard = subprocess.run(  # noqa: S603
        [just_bin, "pr-ship", "isolated title"],
        cwd=REPO_ROOT,
        env=clean_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert passed_guard.returncode != 0
    assert "refusing to run inside" not in passed_guard.stderr
    assert "stub stops after the guard: rev-parse --abbrev-ref HEAD" in passed_guard.stderr


def test_pr_auto_update_workflow_is_native_safe_and_never_force_pushes(tmp_path: Path) -> None:
    """pr-auto-update.yml avoids GITHUB_TOKEN CI trap, surfaces HTTP errors & never force-pushes."""
    wf_path = WORKFLOWS_DIR / "pr-auto-update.yml"
    raw = wf_path.read_text(encoding="utf-8")
    doc = _load_workflows()["pr-auto-update.yml"]
    triggers = _triggers(doc)
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"]["branches"] == ["main"]
    assert doc["permissions"] == {}
    assert "--force" not in raw and "git push" not in raw
    assert "secrets.GITHUB_TOKEN" not in raw

    (job_id,) = doc["jobs"]
    assert job_id == "update-behind-prs"
    job = doc["jobs"][job_id]
    assert job["permissions"] == {"contents": "read"}
    assert job["if"] == "github.repository == 'seathatflowsinourveins/noesis'"
    assert len(job["steps"]) == 2
    harden, update_step = job["steps"]
    assert str(harden["uses"]).startswith("step-security/harden-runner@")
    assert "if" not in harden
    assert update_step["env"] == {
        "GH_TOKEN": "${{ secrets.PR_AUTO_UPDATE_TOKEN }}",
        "REPO": "${{ github.repository }}",
    }
    script = str(update_step["run"])
    assert "gh api -i -X PUT" in script
    assert "/pulls/${pr_num}/update-branch" in script
    assert "expected_head_sha=${head_sha}" in script
    assert "PR_AUTO_UPDATE_SKIPPED_NO_APP_TOKEN=1" in script

    if os.name == "nt":
        return

    bash_exe = shutil.which("bash")
    jq_exe = shutil.which("jq")
    assert bash_exe is not None
    script_file = tmp_path / "pr_auto_update.sh"
    script_file.write_text("#!/usr/bin/env bash\n" + script + "\n", encoding="utf-8")
    syn = subprocess.run([bash_exe, "-n", str(script_file)], capture_output=True, text=True)
    assert syn.returncode == 0, syn.stderr
    sc = shutil.which("shellcheck")
    if sc is not None:
        sc_proc = subprocess.run([sc, str(script_file)], capture_output=True, text=True)
        assert sc_proc.returncode == 0, sc_proc.stdout + sc_proc.stderr

    if jq_exe is None:
        return

    calls_log = tmp_path / "gh_calls.log"
    summary_md = tmp_path / "summary.md"
    fake_prs = json.dumps(
        [
            {
                "number": 101,
                "isDraft": False,
                "isCrossRepository": False,
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "BEHIND",
                "headRefName": "feat/clean-behind",
                "headRefOid": "1" * 40,
            },
            {
                "number": 102,
                "isDraft": False,
                "isCrossRepository": False,
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefName": "feat/conflicting",
                "headRefOid": "2" * 40,
            },
            {
                "number": 103,
                "isDraft": True,
                "isCrossRepository": False,
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "BEHIND",
                "headRefName": "feat/draft",
                "headRefOid": "3" * 40,
            },
            {
                "number": 104,
                "isDraft": False,
                "isCrossRepository": True,
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "BEHIND",
                "headRefName": "fork/behind",
                "headRefOid": "4" * 40,
            },
            {
                "number": 105,
                "isDraft": False,
                "isCrossRepository": False,
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "CLEAN",
                "headRefName": "feat/up-to-date",
                "headRefOid": "5" * 40,
            },
        ]
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh_stub = bin_dir / "gh"
    gh_stub.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "pr" && "${2:-}" == "list" ]]; then\n'
        '  printf "%s\\n" "$FAKE_PRS"\n'
        "  exit 0\n"
        "fi\n"
        f'printf "%s\\n" "$*" >> "{calls_log}"\n'
        'printf "%s\\n" "$FAKE_PUT_OUT"\n'
        'exit "${FAKE_PUT_RC:-0}"\n',
        encoding="utf-8",
    )
    gh_stub.chmod(0o755)

    def _run_update(
        *,
        auth_val: str = "stub-app-auth",
        prs_payload: str = fake_prs,
        put_out: str = 'HTTP/2.0 202 Accepted\r\n\r\n{"message":"Updating pull request branch."}',
        put_rc: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        calls_log.write_text("", encoding="utf-8")
        summary_md.write_text("", encoding="utf-8")
        return subprocess.run(
            [bash_exe, str(script_file)],
            env={
                "TMPDIR": str(tmp_path),
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "REPO": "seathatflowsinourveins/noesis",
                "GH_TOKEN": auth_val,
                "FAKE_PRS": prs_payload,
                "FAKE_PUT_OUT": put_out,
                "FAKE_PUT_RC": str(put_rc),
                "GITHUB_STEP_SUMMARY": str(summary_md),
            },
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. Unset PR_AUTO_UPDATE_TOKEN exits 0 cleanly without calling update-branch.
    no_tok = _run_update(auth_val="")
    assert no_tok.returncode == 0, no_tok.stdout + no_tok.stderr
    assert "PR_AUTO_UPDATE_SKIPPED_NO_APP_TOKEN=1" in no_tok.stdout
    assert calls_log.read_text(encoding="utf-8") == ""

    # 2. HTTP 202 updates only PR #101 and skips conflicting/draft/fork/clean PRs.
    ok_res = _run_update()
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
    assert (
        "PR_AUTO_UPDATE_OK=1 updated=1 failed=0 skipped_conflict=1 skipped_draft=1 "
        "skipped_fork=1 skipped_race=0 skipped_other=1"
    ) in ok_res.stdout
    expected_put = (
        "api -i -X PUT repos/seathatflowsinourveins/noesis/pulls/101/update-branch "
        f"-f expected_head_sha={'1' * 40}"
    )
    assert calls_log.read_text(encoding="utf-8").splitlines() == [expected_put]

    # 3. Explicit HTTP 422 head-race and already-up-to-date responses are tolerated cleanly.
    for ok_422 in (
        (
            "HTTP/2.0 422 Unprocessable Entity\r\n\r\n"
            '{"message":"expected head sha didn\'t match current head ref."}'
        ),
        'HTTP/2.0 422 Unprocessable Entity\r\n\r\n{"message":"No merge needed"}',
    ):
        race_res = _run_update(put_out=ok_422, put_rc=1)
        assert race_res.returncode == 0, (ok_422, race_res.stdout, race_res.stderr)
        assert (
            "PR_AUTO_UPDATE_OK=1 updated=0 failed=0 skipped_conflict=1 skipped_draft=1 "
            "skipped_fork=1 skipped_race=1 skipped_other=1"
        ) in race_res.stdout

    # 4. HTTP 403/404/500/503 and non-race 422 validation errors MUST fail non-zero.
    for status_out in (
        'HTTP/2.0 403 Forbidden\r\n\r\n{"message":"Resource not accessible by integration"}',
        'HTTP/2.0 404 Not Found\r\n\r\n{"message":"Not Found"}',
        'HTTP/2.0 500 Internal Server Error\r\n\r\n{"message":"Internal Server Error"}',
        'HTTP/2.0 503 Service Unavailable\r\n\r\n{"message":"Service Unavailable"}',
        'HTTP/2.0 422 Unprocessable Entity\r\n\r\n{"message":"Branch protection rule failed"}',
        'HTTP/2.0 422 Unprocessable Entity\r\n\r\n{"message":"Invalid expected_head_sha format"}',
        (
            "HTTP/2.0 422 Unprocessable Entity\r\n\r\n"
            '{"message":"Validation Failed",'
            '"errors":[{"resource":"PullRequest","field":"expected_head_sha","code":"invalid"}]}'
        ),
    ):
        err_res = _run_update(put_out=status_out, put_rc=1)
        assert err_res.returncode != 0, (status_out, err_res.stdout, err_res.stderr)
        assert "PR_AUTO_UPDATE_FAIL=1" in err_res.stderr

    # 5. Malformed JSON and TSV/jq row-conversion errors fail closed before any PUT.
    bad_json = _run_update(prs_payload="not-json")
    assert bad_json.returncode != 0
    assert calls_log.read_text(encoding="utf-8") == ""

    # Valid JSON list that passes the first unknown_count jq check, but fails @tsv conversion.
    bad_tsv_prs = json.dumps(
        [
            {
                "number": 106,
                "isDraft": False,
                "isCrossRepository": False,
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "BEHIND",
                "headRefName": {"nested": "invalid-for-tsv"},
                "headRefOid": "6" * 40,
            }
        ]
    )
    bad_tsv = _run_update(prs_payload=bad_tsv_prs)
    assert bad_tsv.returncode != 0
    assert calls_log.read_text(encoding="utf-8") == ""


TEST_DURATIONS_PATH = REPO_ROOT / ".test_durations"
MODE_B_DEFAULT_DELTA_XML_REL = ".github/test-durations-delta.xml"
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION = "tier0.test-durations-provenance.v2"
TEST_DURATIONS_MAX_AGE_DAYS = 90
TEST_DURATIONS_MAX_FUTURE_SKEW_SECONDS = 300
TEST_DURATIONS_PROVENANCE: dict[str, Any] = {
    "schema_version": "tier0.test-durations-provenance.v2",
    "source_mode": "main_push_green_plus_local_delta",
    "base_anchor": {
        "schema_version": "tier0.test-durations-provenance.v2",
        "source_mode": "main_push_green",
        "workflow_file": ".github/workflows/ci.yml",
        "event": "push",
        "head_branch": "main",
        "conclusion": "success",
        "run_id": 50165644929,
        "run_attempt": 1,
        "head_sha": "c7e8c581f2154f3bb5b983e9dac4972908db0c9e",
        "checkout_sha": "c7e8c581f2154f3bb5b983e9dac4972908db0c9e",
        "tree_sha": "6f0ed6e534d72b19cdf70b4e3abb6a931e38d995",
        "completed_at": "2026-12-17T21:57:36Z",
        "expected_shard_count": 10,
        "pair_count": 11215,
        "pairs_sha256": "5522f89633a9f8384a84b18b2b95b0f0cc6610d81d578cfb877f014e4da06614",
        "junit_artifacts": {
            "junit-shard-1": {
                "source_run_id": 50165644929,
                "shard_index": 1,
                "job_id": 154700244745,
                "job_conclusion": "success",
                "artifact_id": 17166708896,
                "zip_sha256": "40e9c382a44fa86ca6eb7508f7fedf972e30d689b77a10edcfea79557d76d580",
                "xml_sha256": "45236d8dc3c839f0b769a653d2dbe100b91e24ad09c69613584986c1fc388548",
                "classed_node_count": 1118,
                "shard_pairs_sha256": (
                    "d064c5de12050f33a04a170d3b46311a5239ca955061d677d1c8a4a3b61fabff"
                ),
            },
            "junit-shard-2": {
                "source_run_id": 50165644929,
                "shard_index": 2,
                "job_id": 154700244941,
                "job_conclusion": "success",
                "artifact_id": 17169005952,
                "zip_sha256": "bda588734bc1938c8cc1570afc15d1b7cad3cf1c9f83289611506d74696a2b91",
                "xml_sha256": "fa0cc32e2a2c17248979ae9c4a7c40381b918373c8cd2bc28b3075db696882ba",
                "classed_node_count": 1119,
                "shard_pairs_sha256": (
                    "010a9f2990fa10a7676f9ea9a32f2a335d3fa77bf3f7dbf1a9e5afaa72772f8b"
                ),
            },
            "junit-shard-3": {
                "source_run_id": 50165644929,
                "shard_index": 3,
                "job_id": 154700244944,
                "job_conclusion": "success",
                "artifact_id": 17167213196,
                "zip_sha256": "28d24988a52c3ff7e42b3bc40f1a8bba6568818f4a3f5f5973a984e9f170511a",
                "xml_sha256": "66bba05a7048e00215faac6a89228e3676e9aad87c1d08389aae6c27a8474e7c",
                "classed_node_count": 1119,
                "shard_pairs_sha256": (
                    "037b775dd82cb556369fc562543a6a9c172d3792de97d632c7890a46291464b3"
                ),
            },
            "junit-shard-4": {
                "source_run_id": 50165644929,
                "shard_index": 4,
                "job_id": 154700245079,
                "job_conclusion": "success",
                "artifact_id": 17166628929,
                "zip_sha256": "c69ed38c1a7a4457ac5fa44d8767b0822839046a8f3695d853e090909cb2bf10",
                "xml_sha256": "66ebd15bffdfcb143a25c60e1fbd02a653ab5768966be608cd78ad9b5a6c05ad",
                "classed_node_count": 1121,
                "shard_pairs_sha256": (
                    "6f50b87be966951a0ad67fc705b539619857fe98418925aa52575e07819c3238"
                ),
            },
            "junit-shard-5": {
                "source_run_id": 50165644929,
                "shard_index": 5,
                "job_id": 154700245018,
                "job_conclusion": "success",
                "artifact_id": 17168872932,
                "zip_sha256": "cf3ef85872cd732f788749df55dd95ea8c199dde4b89c7aff973b0a8f2cfaac9",
                "xml_sha256": "07f2aeabc191dfe41625bda9fd2c410b63698a01294c508e6674f23c806fef26",
                "classed_node_count": 1121,
                "shard_pairs_sha256": (
                    "7a6ffd853be272584997d1d1e2b9375903c5149361b27ffefc82626ca8e06b61"
                ),
            },
            "junit-shard-6": {
                "source_run_id": 50165644929,
                "shard_index": 6,
                "job_id": 154700244712,
                "job_conclusion": "success",
                "artifact_id": 17169185843,
                "zip_sha256": "d8f86240dcee6ebbdb4911b24800d1e06cac4061944504707716b599d0e494d6",
                "xml_sha256": "36b96867a777d4e091b0dfd2ea0c2c0b99708e5849b359239a9ffdb7fed1ebf3",
                "classed_node_count": 1121,
                "shard_pairs_sha256": (
                    "3e326225a690ace9d3ac76803e713d998682e68117eb9424d67917fb0efd156a"
                ),
            },
            "junit-shard-7": {
                "source_run_id": 50165644929,
                "shard_index": 7,
                "job_id": 154700245332,
                "job_conclusion": "success",
                "artifact_id": 17169510259,
                "zip_sha256": "a960323ea876bc7d0af659c75857bb3708f0477f308a4fd7b1d4a52b4a608a90",
                "xml_sha256": "fd8b458d95ceb0e32d21e0d9200014a158cb5da24f5fcbdbf393aa49515dbee8",
                "classed_node_count": 1121,
                "shard_pairs_sha256": (
                    "b245c80eae5736a3861d1f0f3dd0bdbcd6b28df3524be706f26ce46f138d8922"
                ),
            },
            "junit-shard-8": {
                "source_run_id": 50165644929,
                "shard_index": 8,
                "job_id": 154700244990,
                "job_conclusion": "success",
                "artifact_id": 17168064985,
                "zip_sha256": "a22108d3c0ac26188c29a1f7d0db0fb77f10687d08dd3c7797b3d4871f0f712d",
                "xml_sha256": "20698bded8205d5e7b6acbf38a842ffb81782625e08fb96879297d7a9046f949",
                "classed_node_count": 1133,
                "shard_pairs_sha256": (
                    "9ada69c99b2001b930f93b98f0454fdbc5e484df0e8b693f323a607abfefe910"
                ),
            },
            "junit-shard-9": {
                "source_run_id": 50165644929,
                "shard_index": 9,
                "job_id": 154700244995,
                "job_conclusion": "success",
                "artifact_id": 17166848562,
                "zip_sha256": "5fc1adc8639762c2110f5218919d8df19a37651d2209972b03fd6025e31e5dc4",
                "xml_sha256": "34a7ca48bba9dbf77870470ff91cf69fadd6b1011737dadd34342f97cd62bd17",
                "classed_node_count": 1121,
                "shard_pairs_sha256": (
                    "317d69e015df9dc4682dd1310b56a1e39b4fe451f55363f5fe613bc86078dae4"
                ),
            },
            "junit-shard-10": {
                "source_run_id": 50165644929,
                "shard_index": 10,
                "job_id": 154700244656,
                "job_conclusion": "success",
                "artifact_id": 17168827018,
                "zip_sha256": "73bd899806161aac214e4b3d93ade88227ee68c7e2914055a422479ab9b753a7",
                "xml_sha256": "ce76d085f914e06e501cda510b72323d5ad3ca2161200de2aadfcad6ab8f82a2",
                "classed_node_count": 1121,
                "shard_pairs_sha256": (
                    "34b66ae56ab0bb1d6c55f1b3d84fa9947e8d653665b481829223c62a4382d1e9"
                ),
            },
        },
        "provenance_sha256": "74cebbc932262935a2c8005a857573a04bc3aa5d30c2cf85d44f3a8f2d2d7571",
    },
    "local_delta": {
        "attribution": "local_single_process_pytest_junit",
        "conclusion": "success",
        "measured_at": "2026-12-24T19:12:00Z",
        "base_pair_count": 11215,
        "base_pairs_sha256": "5522f89633a9f8384a84b18b2b95b0f0cc6610d81d578cfb877f014e4da06614",
        "unchanged_pair_count": 10512,
        "added_node_ids": [
            (
                "tests/e2e_catalyst/test_tier1_happy_path.py::test_t1_f2_04_sec_filing_dates_are_"
                "observed_only"
            ),
            (
                "tests/test_architecture_manifest.py::test_retired_pine_digest_cannot_supply_the_"
                "new_script"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_allows_pinned_u"
                "pstreams_and_httpx2"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_aliased_eval.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_backslash_import_litellm.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_backslash_multi_import_litellm.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattr_alias_fstring.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattr_alias_import_module.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattr_alias_join_list.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattr_alias_join_suffix.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattr_alias_split_imp.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattr_x_module_import_module.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_getattribute_alias_split.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_import_module_litellm.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_langchain_from_import.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_litellm_import.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_live_exec_true.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_multi_import_litellm.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_nonliteral_exec.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_nonliteral_import_module.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_sys_modules_alias.py]"
            ),
            (
                "tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_detects_forbidd"
                "en_patterns[bad_yfinance_import.py]"
            ),
            "tests/test_ast_grep_evals_upstream_guard.py::test_live_evals_pass_ast_grep_scan",
            (
                "tests/test_backtest_node_and_h110.py::test_lake_reflection_lock_refuses_second_r"
                "un_and_releases_on_failure"
            ),
            (
                "tests/test_backtest_node_and_h110.py::test_offline_reflection_atomic_summary_ign"
                "ores_precreated_tmp_symlink"
            ),
            (
                "tests/test_backtest_node_and_h110.py::test_offline_reflection_refuses_shared_sta"
                "te[inspect_log_dir]"
            ),
            (
                "tests/test_backtest_node_and_h110.py::test_offline_reflection_refuses_shared_sta"
                "te[manifest_dir]"
            ),
            (
                "tests/test_backtest_node_and_h110.py::test_offline_reflection_refuses_shared_sta"
                "te[optuna_db]"
            ),
            (
                "tests/test_backtest_node_and_h110.py::test_reflection_blank_ledger_lines_and_siz"
                "e_change"
            ),
            (
                "tests/test_catalyst_multi_model_rag.py::test_live_xerj_upsert_384d_refusal_http_"
                "404_vs_500_and_bound_recall"
            ),
            (
                "tests/test_catalyst_multi_model_rag.py::test_synthesis_adopts_only_safe_positive"
                "_score_reflection_and_protects_checkpoint"
            ),
            (
                "tests/test_catalyst_multi_model_rag.py::test_xerj_768d_bound_recall_and_384d_rei"
                "ndex_alias_migration"
            ),
            (
                "tests/test_catalyst_schedule.py::test_discovery_extensions_and_unreadable_filing"
                "_counts"
            ),
            "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[alfred-observation_date]",
            "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[alfred-vintage_date]",
            "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[bars-date]",
            (
                "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[fda_catalysts-known"
                "_at_ns]"
            ),
            (
                "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[fda_catalysts-targe"
                "t_date_utc]"
            ),
            (
                "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[incentive_calendar-"
                "known_at_ns]"
            ),
            (
                "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[ipo_events-accepted"
                "_at_utc]"
            ),
            "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[ipo_events-known_at_ns]",
            "tests/test_catalyst_schedule.py::test_feed_bad_input_is_loud[sec_symbols-cik]",
            "tests/test_catalyst_schedule.py::test_feed_caller_errors",
            "tests/test_catalyst_schedule.py::test_feed_count_contract[bad0]",
            "tests/test_catalyst_schedule.py::test_feed_count_contract[bad1]",
            "tests/test_catalyst_schedule.py::test_feed_count_contract[bad2]",
            "tests/test_catalyst_schedule.py::test_feed_count_contract[bad3]",
            "tests/test_catalyst_schedule.py::test_feed_count_contract[bad4]",
            "tests/test_catalyst_schedule.py::test_feed_daily_bar_wall",
            "tests/test_catalyst_schedule.py::test_feed_filing_clocks_and_items",
            "tests/test_catalyst_schedule.py::test_feed_optional_acceptance_and_vintage",
            "tests/test_catalyst_schedule.py::test_feed_plan_and_bar_instants",
            "tests/test_catalyst_schedule.py::test_feed_seal_before_count[cols0-0]",
            "tests/test_catalyst_schedule.py::test_feed_seal_before_count[cols1-2]",
            "tests/test_catalyst_schedule.py::test_feed_seal_before_count[cols2-1]",
            "tests/test_catalyst_schedule.py::test_feed_seal_before_count[cols3-1]",
            "tests/test_catalyst_schedule.py::test_feed_seal_before_count[cols4-1]",
            "tests/test_catalyst_schedule.py::test_schedule_seal_before_collect",
            (
                "tests/test_dual_machine_remote.py::test_remote_profiles_exclude_openclaw_from_de"
                "fault_grants"
            ),
            (
                "tests/test_e2e_1000rpm_ecosystem_resolution.py::test_tier1_f6_mcp_smoke_cli_retu"
                "rns_11_tools_and_fail_closed"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[acc"
                "epted_504]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[bef"
                "ore_send]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[lat"
                "e_fill_504]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[los"
                "t_response]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[rej"
                "ected]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[thr"
                "ottled]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_partial_ioc_double_refusal_exit"
                "s_only_free_inventory[False-False-throttled]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_partial_ioc_double_refusal_exit"
                "s_only_free_inventory[False-True-throttled]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_partial_ioc_double_refusal_exit"
                "s_only_free_inventory[True-False-throttled]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_partial_ioc_double_refusal_exit"
                "s_only_free_inventory[True-True-throttled]"
            ),
            "tests/test_formal_and_evals.py::test_catalyst_structured_output",
            (
                "tests/test_formal_and_evals.py::test_deterministic_inspect_scores_require_litera"
                "l_bound_pass[catalyst]"
            ),
            (
                "tests/test_formal_and_evals.py::test_deterministic_inspect_scores_require_litera"
                "l_bound_pass[memory]"
            ),
            (
                "tests/test_formal_and_evals.py::test_deterministic_inspect_scores_require_litera"
                "l_bound_pass[replay]"
            ),
            (
                "tests/test_hypothesis_stateful_invariants.py::TestBankedApiPoolLedgerStateMachin"
                "e::runTest"
            ),
            (
                "tests/test_hypothesis_stateful_invariants.py::TestDetPreGateAndTvAlertStateMachi"
                "ne::runTest"
            ),
            (
                "tests/test_hypothesis_stateful_invariants.py::TestImmutableRiskKernelStateMachin"
                "e::runTest"
            ),
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[2]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[H]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[P]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[Q]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[boundary]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[crossed]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[embedded]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[expired]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[inner mtf]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[locked]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[manual]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[missing ask_size]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[missing bid_size]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[no resume]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[old mtf]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[old row]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[untimed mtf]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[untimed row]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[zero ask_size]",
            "tests/test_item1184_scan_generation.py::test_live_add_evidence[zero bid_size]",
            "tests/test_item1184_scan_generation.py::test_live_add_final_check[MTF_STALE]",
            "tests/test_item1184_scan_generation.py::test_live_add_final_check[SCAN_CHANGED]",
            "tests/test_item1184_scan_generation.py::test_live_cta_resume",
            "tests/test_item1184_scan_generation.py::test_live_entry_status[2]",
            "tests/test_item1184_scan_generation.py::test_live_entry_status[D]",
            "tests/test_item1184_scan_generation.py::test_live_entry_status[M]",
            "tests/test_item1184_scan_generation.py::test_live_entry_status[]",
            "tests/test_item1184_scan_generation.py::test_live_queue_survives_rebuild[queue pass]",
            (
                "tests/test_item1184_scan_generation.py::test_live_queue_survives_rebuild[queue r"
                "ebuild]"
            ),
            "tests/test_item1184_scan_generation.py::test_live_restart_claimed_reverse[accepted]",
            (
                "tests/test_item1184_scan_generation.py::test_live_restart_claimed_reverse[before"
                " send]"
            ),
            "tests/test_item1184_scan_generation.py::test_live_restart_claimed_reverse[locked]",
            "tests/test_item1184_scan_generation.py::test_live_restart_drops_reverse[0]",
            "tests/test_item1184_scan_generation.py::test_live_restart_drops_reverse[301]",
            "tests/test_item1184_scan_generation.py::test_live_restart_drops_reverse[61]",
            "tests/test_item1184_scan_generation.py::test_live_restart_drops_reverse[7]",
            (
                "tests/test_item1184_scan_generation.py::test_live_restart_in_supervisor[flatten-"
                "flatten]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_restart_in_supervisor[flip-can"
                "didate]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_restart_in_supervisor[fresh pe"
                "ak-peak arm]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_restart_in_supervisor[peak exi"
                "t-candidate]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_restart_in_supervisor[peak-pea"
                "k arm]"
            ),
            "tests/test_item1184_scan_generation.py::test_live_restart_opened_reverse",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[boundary]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[crossed]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[embedded]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[expired]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[inner mtf]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[locked]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[manual]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[missing ask_size]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[missing bid_size]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[no resume]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[old mtf]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[old row]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[untimed benchmark]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[untimed mtf]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[untimed row]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[zero ask_size]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_evidence[zero bid_size]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_final_check[QUOTE_STALE]",
            (
                "tests/test_item1184_scan_generation.py::test_live_reverse_final_check[REVERSE_RO"
                "W_STALE]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_reverse_final_check[REVERSE_SC"
                "AN_CHANGED]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_reverse_final_check[TRADING_ST"
                "ATUS_HALTED]"
            ),
            "tests/test_item1184_scan_generation.py::test_live_reverse_lineage_handoff[no history]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_lineage_handoff[other]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_lineage_handoff[owner]",
            "tests/test_item1184_scan_generation.py::test_live_reverse_lineage_handoff[readable]",
            "tests/test_item1184_scan_generation.py::test_live_row_replaced_during_sync",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse 2]",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse D]",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse H]",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse M]",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse Q]",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse missing]",
            "tests/test_item1184_scan_generation.py::test_live_running_reverse[reverse]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[aged]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[breach]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[current]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[deleted]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[elapsed]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[future]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[missing]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[no level]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[race]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[torn]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[unreadable]",
            "tests/test_item1184_scan_generation.py::test_live_signal_print[withdrawn]",
            (
                "tests/test_item1184_scan_generation.py::test_live_startup_needs_both_reads[get_a"
                "ll_positions]"
            ),
            (
                "tests/test_item1184_scan_generation.py::test_live_startup_needs_both_reads[get_o"
                "rders]"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_edgar_testm"
                "odel_counts_one_request_and_skips_provider_receipt"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_m"
                "ixed_usage_round_trips_and_goes_stale"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_m"
                "lflow_failure_reaches_journal_with_suite_counts"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_p"
                "reflight_refuses_unfunded_runs_and_offline_never_publishes"
            ),
            (
                "tests/test_item827_google_meter_and_jobs.py::test_promptfoo_job_refuses_before_t"
                "he_google_provider_or_ledger"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_google_promptfoo_refuses_proxy"
                "_even_with_fallback_disabled"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_thinking_tokens_are_counted_as"
                "_output"
            ),
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[None]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage1]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage2]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage3]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage4]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage5]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage6]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage7]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage8]",
            "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero[usage9]",
            (
                "tests/test_item835_exit_ladder_reads.py::test_supervise_rest_keepalive_fallback_"
                "opt_in_drives_guard_deterministically"
            ),
            "tests/test_item851_trim_close.py::test_funded_restart_above_peak_trigger[False]",
            "tests/test_item851_trim_close.py::test_funded_restart_above_peak_trigger[True]",
            "tests/test_item851_trim_close.py::test_funded_restart_closed_reverse[False]",
            "tests/test_item851_trim_close.py::test_funded_restart_closed_reverse[True]",
            "tests/test_item851_trim_close.py::test_funded_restart_new_flip",
            "tests/test_item851_trim_close.py::test_funded_restart_rebuild[candidate]",
            "tests/test_item851_trim_close.py::test_funded_restart_rebuild[decision]",
            "tests/test_item851_trim_close.py::test_funded_restart_rebuild[flatten]",
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[micro-Fa"
                "lse-False]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[micro-Fa"
                "lse-None]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[micro-Tr"
                "ue-None]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[off-Fals"
                "e-None]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[scaled-F"
                "alse-False]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[scaled-F"
                "alse-None]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_reverse_origin_on_handoff[scaled-T"
                "rue-None]"
            ),
            "tests/test_item851_trim_close.py::test_funded_reverse_rebuild[climax]",
            "tests/test_item851_trim_close.py::test_funded_reverse_rebuild[flip]",
            "tests/test_item851_trim_close.py::test_funded_reverse_rebuild[peak]",
            (
                "tests/test_item851_trim_close.py::test_funded_unreadable_reverse_state[lowercase"
                "-nan-False]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_unreadable_reverse_state[lowercase"
                "-nan-True]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_unreadable_reverse_state[trailing-"
                "comma-False]"
            ),
            (
                "tests/test_item851_trim_close.py::test_funded_unreadable_reverse_state[trailing-"
                "comma-True]"
            ),
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[before-flip]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[before-peak]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[close-flip]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[close-peak]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[none-flip]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[none-peak]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[parent-flip]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[parent-peak]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[save-flip]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[save-peak]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[side-flip]",
            "tests/test_item851_trim_close.py::test_live_restart_after_read_fault[side-peak]",
            "tests/test_item851_trim_close.py::test_live_restart_boundaries[arm-False-peak arm]",
            (
                "tests/test_item851_trim_close.py::test_live_restart_boundaries[candidate-False-c"
                "andidate]"
            ),
            "tests/test_item851_trim_close.py::test_live_restart_boundaries[cleared-False-]",
            (
                "tests/test_item851_trim_close.py::test_live_restart_boundaries[climax-False-cand"
                "idate, peak arm, flatten, decision]"
            ),
            (
                "tests/test_item851_trim_close.py::test_live_restart_boundaries[climax-True-journ"
                "alled, candidate, peak arm, flatten, decision]"
            ),
            (
                "tests/test_item851_trim_close.py::test_live_restart_boundaries[decision-False-de"
                "cision]"
            ),
            "tests/test_item851_trim_close.py::test_live_restart_boundaries[flip-False-flatten]",
            "tests/test_item851_trim_close.py::test_live_restart_boundaries[memory-False-]",
            (
                "tests/test_item851_trim_close.py::test_live_restart_boundaries[rerouted-True-jou"
                "rnalled]"
            ),
            "tests/test_item851_trim_close.py::test_live_restart_boundaries[withdrawn-False-]",
            "tests/test_item851_trim_close.py::test_live_restart_print_after_recovery",
            (
                "tests/test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one[ca"
                "nceled in part-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one[ca"
                "nceled in part-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one[no"
                "thing-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one[no"
                "thing-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one[wo"
                "rking-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one[wo"
                "rking-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[end of "
                "day, a part-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[end of "
                "day, a part-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[end of "
                "day, all-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[end of "
                "day, all-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[entry-live]",
            "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[entry-paper]",
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[exit af"
                "ter hours-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[exit af"
                "ter hours-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[exit-live]",
            "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[exit-paper]",
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[first s"
                "top-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[first s"
                "top-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[raised "
                "stop-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_answers_in_time_change_nothing[raised "
                "stop-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, a part-False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, a part-False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, a part-True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, a part-True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, all-False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, all-False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, all-True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[end of day, all-True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[exit-False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[exit-False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[exit-True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[exit-True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[first stop-False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[first stop-False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[first stop-True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[first stop-True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[stop moves-False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[stop moves-False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[stop moves-True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_any_single_request_may_run_into_its_li"
                "mit[stop moves-True-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_cancel_of_a_late_order_takes_a_slot",
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-4 s-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-4 s-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-4 s-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-4 s-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-60 s-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-60 s-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-60 s-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-60 s-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-never-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-never-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-never-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[False-never-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-4 s-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-4 s-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-4 s-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-4 s-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-60 s-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-60 s-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-60 s-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-60 s-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-never-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-never-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-never-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_ou"
                "t[True-never-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_stop_leg_that_gets_no_slot"
                "[and for the leg]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_of_a_stop_leg_that_gets_no_slot"
                "[for the look-up]"
            ),
            "tests/test_item960_pending_entry.py::test_cancel_that_fails_ends_nothing_else",
            (
                "tests/test_item960_pending_entry.py::test_cancel_that_is_not_carried_out_yet[Fal"
                "se-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_that_is_not_carried_out_yet[Fal"
                "se-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_that_is_not_carried_out_yet[Tru"
                "e-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_cancel_that_is_not_carried_out_yet[Tru"
                "e-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_candidate_in_a_blocked_name_costs_no_r"
                "equest"
            ),
            "tests/test_item960_pending_entry.py::test_clock_of_the_next_position_begins_anew",
            (
                "tests/test_item960_pending_entry.py::test_closed_entry_is_looked_up_each_minute_"
                "and_then_more_rarely"
            ),
            "tests/test_item960_pending_entry.py::test_closed_guard_explains_nothing",
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-False-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[130-True-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-False-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[5-True-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-False-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[65-True-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-False-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-sale-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-sale-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-sale-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-sale-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after_the_p"
                "osition[restart-True-stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_earlier_replacement_does_not_answer_an"
                "other_request[asked0-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_earlier_replacement_does_not_answer_an"
                "other_request[asked0-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_earlier_replacement_does_not_answer_an"
                "other_request[asked1-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_earlier_replacement_does_not_answer_an"
                "other_request[asked1-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_earlier_replacement_does_not_answer_an"
                "other_request[asked2-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_earlier_replacement_does_not_answer_an"
                "other_request[asked2-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ended_stop_with_a_random_id_is_not_sen"
                "t_again"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_from_the_open_orders_is_read_by_"
                "its_number[False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_from_the_open_orders_is_read_by_"
                "its_number[False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_from_the_open_orders_is_read_by_"
                "its_number[True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_from_the_open_orders_is_read_by_"
                "its_number[True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_is_watched_for_its_time_in_force"
                "[AFTER_HOURS-4]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_is_watched_for_its_time_in_force"
                "[RTH-90]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_of_a_process_that_ended_while_it"
                "_waited"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[a"
                "t once-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[a"
                "t once-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[a"
                "t once-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[a"
                "t once-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "o answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "o answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "o answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "o answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "ot found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "ot found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "ot found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_closes_a_position_exactly[n"
                "ot found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_filled_and_was_sold_between"
                "_two_passes"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_is_found_beside_shares_of_s"
                "omebody_else[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_is_found_beside_shares_of_s"
                "omebody_else[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_entry_that_is_in_the_open_orders_later",
            "tests/test_item960_pending_entry.py::test_entry_that_is_still_open_frees_no_name",
            (
                "tests/test_item960_pending_entry.py::test_entry_that_never_filled_beside_a_posit"
                "ion_opened_by_hand[False-no answer]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_never_filled_beside_a_posit"
                "ion_opened_by_hand[False-not found]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_never_filled_beside_a_posit"
                "ion_opened_by_hand[True-no answer]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_never_filled_beside_a_posit"
                "ion_opened_by_hand[True-not found]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_never_filled_hands_the_shar"
                "es_over"
            ),
            "tests/test_item960_pending_entry.py::test_entry_that_the_broker_does_not_have[live]",
            "tests/test_item960_pending_entry.py::test_entry_that_the_broker_does_not_have[paper]",
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[None-False]",
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[None-True]",
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[in part-"
                "False]"
            ),
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[in part-True]",
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[order fi"
                "rst-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[order fi"
                "rst-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[position"
                " first-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[position"
                " first-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[seen ope"
                "n before-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[seen ope"
                "n before-True]"
            ),
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[slow-False]",
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[slow-True]",
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[sold-False]",
            "tests/test_item960_pending_entry.py::test_entry_that_turns_up_after_all[sold-True]",
            "tests/test_item960_pending_entry.py::test_entry_that_waits_without_shares[False]",
            "tests/test_item960_pending_entry.py::test_entry_that_waits_without_shares[True]",
            "tests/test_item960_pending_entry.py::test_every_client_has_the_limits[False]",
            "tests/test_item960_pending_entry.py::test_every_client_has_the_limits[True]",
            "tests/test_item960_pending_entry.py::test_every_order_has_an_id_of_our_own[live]",
            "tests/test_item960_pending_entry.py::test_every_order_has_an_id_of_our_own[paper]",
            (
                "tests/test_item960_pending_entry.py::test_every_way_to_save_a_row_keeps_its_lost"
                "_orders[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_every_way_to_save_a_row_keeps_its_lost"
                "_orders[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[cancele"
                "d-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[cancele"
                "d-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[cancele"
                "d-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[cancele"
                "d-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[filled-"
                "LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[filled-"
                "LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[filled-"
                "SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[filled-"
                "SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[never-L"
                "ONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[never-L"
                "ONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[never-S"
                "HORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale[never-S"
                "HORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_restart_waits_for_a_lost_"
                "partial_sale[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_after_a_restart_waits_for_a_lost_"
                "partial_sale[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[bef"
                "ore-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[bef"
                "ore-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[bef"
                "ore-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[bef"
                "ore-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[dur"
                "ing-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[dur"
                "ing-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[dur"
                "ing-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_lost_stop[dur"
                "ing-SHORT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[1-live]",
            (
                "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[1-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[2-live]",
            (
                "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[2-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[3-live]",
            (
                "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[3-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[4-live]",
            (
                "tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it_sells[4-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_exit_of_a_row_from_an_older_program",
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-0-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-0-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-0-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-0-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-3-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-3-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-3-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[50"
                "4-3-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[br"
                "oken-0-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[br"
                "oken-0-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[br"
                "oken-0-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[br"
                "oken-0-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-1-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-1-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-1-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-1-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-60-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-60-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-60-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_again[ti"
                "meout-60-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[after it-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[after it-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[after it-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[after it-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[before the next try-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[before the next try-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[before the next try-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[before the next try-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[never-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[never-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[never-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again_un"
                "der_its_id[never-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[a closed entry-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[a closed entry-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[another order-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[another order-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[its entry-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[its entry-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[nothing-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_that_the_broker_refuses_for_an_or"
                "der_in_its_way[nothing-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_waits_a_second_at_most_for_a_read"
                "_that_was_not_sent[LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_waits_a_second_at_most_for_a_read"
                "_that_was_not_sent[LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_waits_a_second_at_most_for_a_read"
                "_that_was_not_sent[SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_exit_waits_a_second_at_most_for_a_read"
                "_that_was_not_sent[SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_fault_ends_with_its_position[BLOCKED_B"
                "Y_OPPOSITE_SIDE_ORDER]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_fault_ends_with_its_position[STOP_LEG_"
                "WITHOUT_POSITION]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_that_has_to"
                "_wait[always taken-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_that_has_to"
                "_wait[always taken-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_that_has_to"
                "_wait[filled in part-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_that_has_to"
                "_wait[filled in part-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_that_has_to"
                "_wait[no slot-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_that_has_to"
                "_wait[no slot-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_when_the_id"
                "_is_taken[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_first_stop_after_a_restart_when_the_id"
                "_is_taken[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_full_sale_after_a_lost_partial_one[live]",
            "tests/test_item960_pending_entry.py::test_full_sale_after_a_lost_partial_one[paper]",
            "tests/test_item960_pending_entry.py::test_job_with_its_own_limits_keeps_them",
            "tests/test_item960_pending_entry.py::test_late_fill_is_an_alert_in_the_status[live]",
            "tests/test_item960_pending_entry.py::test_late_fill_is_an_alert_in_the_status[paper]",
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[list-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[list-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[list-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[list-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[rebuild-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[rebuild-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[rebuild-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_seen_long_before_its_shares_"
                "have_a_guard[rebuild-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[5-order-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[5-order-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[5-position-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[5-position-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[65-order-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[65-order-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[65-position-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_that_one_read_shows_before_t"
                "he_other[65-position-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_fill_waits_for_a_position_that_ca"
                "n_be_read"
            ),
            "tests/test_item960_pending_entry.py::test_late_fill_whose_shares_never_get_a_guard",
            (
                "tests/test_item960_pending_entry.py::test_late_orders_in_a_name_that_is_held_aga"
                "in[2-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_orders_in_a_name_that_is_held_aga"
                "in[2-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_orders_in_a_name_that_is_held_aga"
                "in[200-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_orders_in_a_name_that_is_held_aga"
                "in[200-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_sale_that_works_for_its_own_posit"
                "ion[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_sale_that_works_for_its_own_posit"
                "ion[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stays_without"
                "_a_guard[True-SHORT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_late_write_goes_to_the_row_of_the_order",
            "tests/test_item960_pending_entry.py::test_ledger_error_ends_nothing_else",
            "tests/test_item960_pending_entry.py::test_ledger_error_holds_no_cancel_back",
            "tests/test_item960_pending_entry.py::test_ledger_error_is_no_silence",
            "tests/test_item960_pending_entry.py::test_ledger_that_is_held_for_a_minute",
            (
                "tests/test_item960_pending_entry.py::test_leg_counts_towards_the_three_of_a_pass"
                "[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_leg_counts_towards_the_three_of_a_pass"
                "[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_leg_on_its_way_out_is_not_cancelled_ag"
                "ain[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_leg_on_its_way_out_is_not_cancelled_ag"
                "ain[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_leg_that_the_open_orders_leave_out[live]",
            "tests/test_item960_pending_entry.py::test_leg_that_the_open_orders_leave_out[paper]",
            (
                "tests/test_item960_pending_entry.py::test_level_of_a_short_beside_a_late_buy_is_"
                "watched[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_level_of_a_short_beside_a_late_buy_is_"
                "watched[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_listed_entry_is_not_given_up",
            "tests/test_item960_pending_entry.py::test_live_opens_no_row_again[LONG]",
            "tests/test_item960_pending_entry.py::test_live_opens_no_row_again[SHORT]",
            (
                "tests/test_item960_pending_entry.py::test_live_sends_no_entry_in_that_name_for_a"
                "_day[False-day order]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_live_sends_no_entry_in_that_name_for_a"
                "_day[False-gtc]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_live_sends_no_entry_in_that_name_for_a"
                "_day[True-day order]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_live_sends_no_entry_in_that_name_for_a"
                "_day[True-gtc]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_up_after_a_lost_order_is_always_s"
                "ent[504-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_up_after_a_lost_order_is_always_s"
                "ent[504-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_up_after_a_lost_order_is_always_s"
                "ent[timeout-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_up_after_a_lost_order_is_always_s"
                "ent[timeout-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_up_that_is_refused_lets_the_other"
                "s_pass[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_up_that_is_refused_lets_the_other"
                "s_pass[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_look_up_without_a_slot_is_no_answer[live]",
            "tests/test_item960_pending_entry.py::test_look_up_without_a_slot_is_no_answer[paper]",
            "tests/test_item960_pending_entry.py::test_look_ups_for_a_position_of_somebody_else",
            "tests/test_item960_pending_entry.py::test_look_ups_of_a_lost_order",
            (
                "tests/test_item960_pending_entry.py::test_look_ups_of_one_pass_have_a_limit[Fals"
                "e-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_ups_of_one_pass_have_a_limit[Fals"
                "e-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_ups_of_one_pass_have_a_limit[True"
                "-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_look_ups_of_one_pass_have_a_limit[True"
                "-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_cancel_is_read_back[504-live]",
            "tests/test_item960_pending_entry.py::test_lost_cancel_is_read_back[504-paper]",
            "tests/test_item960_pending_entry.py::test_lost_cancel_is_read_back[broken-live]",
            "tests/test_item960_pending_entry.py::test_lost_cancel_is_read_back[broken-paper]",
            "tests/test_item960_pending_entry.py::test_lost_cancel_is_read_back[timeout-live]",
            "tests/test_item960_pending_entry.py::test_lost_cancel_is_read_back[timeout-paper]",
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[False-504-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[False-504-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[False-broken-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[False-broken-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[False-timeout-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[False-timeout-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[True-504-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[True-504-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[True-broken-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[True-broken-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[True-timeout-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_cancel_of_the_stop_before_an_exit"
                "[True-timeout-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_entry[at once-504-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[at once-504-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[at once-broken-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[at once-broken-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[at once-timeout-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[at once-timeout-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[late-504-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[late-504-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[late-broken-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[late-broken-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[late-timeout-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[late-timeout-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[never-504-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[never-504-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[never-broken-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[never-broken-paper]",
            "tests/test_item960_pending_entry.py::test_lost_entry[never-timeout-live]",
            "tests/test_item960_pending_entry.py::test_lost_entry[never-timeout-paper]",
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[False-other side-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[False-other side-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[False-same side-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[False-same side-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[True-other side-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[True-other side-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[True-same side-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_entry_arrives_beside_a_position_o"
                "pened_by_hand[True-same side-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_entry_that_fills_into_a_later_position",
            "tests/test_item960_pending_entry.py::test_lost_entry_without_a_record",
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-0-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-0-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-0-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-0-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-3-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-3-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-3-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-504"
                "-3-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-bro"
                "ken-0-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-bro"
                "ken-0-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-bro"
                "ken-0-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-bro"
                "ken-0-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-1-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-1-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-1-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-1-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-60-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-60-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-60-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[after the next try-tim"
                "eout-60-SHORT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-0-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-0-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-0-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-0-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-3-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-3-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-3-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-504-3-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-broken-0-LONG-live]",
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-broken-0-LONG-"
                "paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-broken-0-SHORT"
                "-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-broken-0-SHORT"
                "-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-1-LONG"
                "-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-1-LONG"
                "-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-1-SHOR"
                "T-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-1-SHOR"
                "T-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-60-LON"
                "G-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-60-LON"
                "G-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-60-SHO"
                "RT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[at once-timeout-60-SHO"
                "RT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-0-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-0-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-0-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-0-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-3-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-3-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-3-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-504-3-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-broken-0-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-broken-0-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-broken-0-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-broken-0-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-1-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-1-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-1-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-1-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-60-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-60-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-60-SHORT-live]",
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[late-timeout-60-SHORT-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-0-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-0-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-0-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-0-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-3-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-3-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-3-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-504-3-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-broken-0-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-broken-0-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-broken-0-SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-broken-0-SHORT-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-1-LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-1-LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-1-SHORT-live]",
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-1-SHORT-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-60-LONG-live]",
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-60-LONG-"
                "paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-60-SHORT"
                "-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_first_stop[never-timeout-60-SHORT"
                "-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "after the next try-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "after the next try-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "after the next try-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "after the next try-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "at once-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "at once-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "at once-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "at once-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "late-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "late-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "late-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "late-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "never-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "never-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "never-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[504-"
                "never-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-after the next try-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-after the next try-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-after the next try-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-after the next try-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-at once-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-at once-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-at once-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-at once-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-late-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-late-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-late-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-late-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-never-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-never-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-never-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_price[brok"
                "en-never-SHORT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_full_sale_at_the_close[LONG-live]",
            "tests/test_item960_pending_entry.py::test_lost_full_sale_at_the_close[LONG-paper]",
            "tests/test_item960_pending_entry.py::test_lost_full_sale_at_the_close[SHORT-live]",
            "tests/test_item960_pending_entry.py::test_lost_full_sale_at_the_close[SHORT-paper]",
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[0-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[0-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[0-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[0-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[1-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[1-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[1-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_"
                "still_held[1-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_partial_sale_and_the_next_passes["
                "False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_partial_sale_and_the_next_passes["
                "False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_partial_sale_and_the_next_passes["
                "True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_partial_sale_and_the_next_passes["
                "True-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-504-0-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-504-0-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-504-3-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-504-3-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-broken-0-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-broken-0-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-timeout-1-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-timeout-1-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-timeout-60-live]",
            (
                "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[False-timeout-60-"
                "paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-504-0-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-504-0-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-504-3-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-504-3-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-broken-0-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-broken-0-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-timeout-1-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-timeout-1-paper]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-timeout-60-live]",
            "tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop[True-timeout-60-paper]",
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[False-new id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[False-new id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[False-old id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[False-old id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[True-new id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[True-new id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[True-old id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_is_looked_up_under_bo"
                "th_ids[True-old id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[0-"
                "False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[0-"
                "False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[0-"
                "True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[0-"
                "True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[1-"
                "False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[1-"
                "False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[1-"
                "True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry[1-"
                "True-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_lost_resize_of_a_trailing_stop[live]",
            "tests/test_item960_pending_entry.py::test_lost_resize_of_a_trailing_stop[paper]",
            "tests/test_item960_pending_entry.py::test_lost_stop_blocks_no_name_for_a_day",
            (
                "tests/test_item960_pending_entry.py::test_name_is_blocked_until_the_first_clear_"
                "answer[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_name_is_blocked_until_the_first_clear_"
                "answer[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_new_guard_of_a_row_takes_no_shares_of_"
                "somebody_else"
            ),
            (
                "tests/test_item960_pending_entry.py::test_next_try_of_an_exit_has_the_current_pr"
                "ice[429-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_next_try_of_an_exit_has_the_current_pr"
                "ice[429-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_next_try_of_an_exit_has_the_current_pr"
                "ice[504-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_next_try_of_an_exit_has_the_current_pr"
                "ice[504-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_end_of_day_sale_of_a_position_that_"
                "is_not_the_entrys[False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_end_of_day_sale_of_a_position_that_"
                "is_not_the_entrys[False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_end_of_day_sale_of_a_position_that_"
                "is_not_the_entrys[True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_end_of_day_sale_of_a_position_that_"
                "is_not_the_entrys[True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[429-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_no_other_sale_while_a_full_one_gets_no"
                "_answer[503-True-SHORT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_nothing_is_asked_in_normal_running[live]",
            "tests/test_item960_pending_entry.py::test_nothing_is_asked_in_normal_running[paper]",
            (
                "tests/test_item960_pending_entry.py::test_number_that_the_broker_forgets_holds_n"
                "o_exit_back"
            ),
            (
                "tests/test_item960_pending_entry.py::test_old_fill_is_not_said_of_the_next_posit"
                "ion[ended-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_old_fill_is_not_said_of_the_next_posit"
                "ion[ended-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_old_fill_is_not_said_of_the_next_posit"
                "ion[filled-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_old_fill_is_not_said_of_the_next_posit"
                "ion[filled-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_one_broken_lane_ends_only_its_own_step"
                "[reused]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_one_broken_lane_ends_only_its_own_step"
                "[timeout]"
            ),
            "tests/test_item960_pending_entry.py::test_one_exit_keeps_its_ids",
            (
                "tests/test_item960_pending_entry.py::test_only_a_failed_connect_is_a_clear_not_s"
                "ent[new]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_only_a_failed_connect_is_a_clear_not_s"
                "ent[refused]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_only_a_failed_connect_is_a_clear_not_s"
                "ent[reused]"
            ),
            "tests/test_item960_pending_entry.py::test_only_a_missing_one_opens_again",
            (
                "tests/test_item960_pending_entry.py::test_open_order_of_the_owner_keeps_a_stop_a"
                "way[LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_open_order_of_the_owner_keeps_a_stop_a"
                "way[LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_open_order_of_the_owner_keeps_a_stop_a"
                "way[SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_open_order_of_the_owner_keeps_a_stop_a"
                "way[SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body0-new-F"
                "alse-1]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body1-pendi"
                "ng_cancel-False-0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body2-cance"
                "led-True-0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body3-503-T"
                "rue-0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body4-nothi"
                "ng lost-True-0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body5-new-T"
                "rue-0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[body6-new-T"
                "rue-0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_order_that_a_refusal_names[no JSON-new"
                "-True-0]"
            ),
            "tests/test_item960_pending_entry.py::test_outage_does_not_shorten_the_minute[False]",
            "tests/test_item960_pending_entry.py::test_outage_does_not_shorten_the_minute[True]",
            "tests/test_item960_pending_entry.py::test_position_of_another_account_is_left_alone",
            (
                "tests/test_item960_pending_entry.py::test_position_of_somebody_else_is_not_the_l"
                "ost_entry"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-1-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-22-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-6-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-60-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[no answer-restart-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-1-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-22-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-6-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-60-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-beyond the stop-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-beyond the stop-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-beyond the stop-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-beyond the stop-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-more shares-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-more shares-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-more shares-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-more shares-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-other side-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-other side-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-other side-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-other side-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-worse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-worse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-worse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_opened_by_hand_beside_a_lost_"
                "entry[not found-restart-worse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_read_is_not_a_"
                "flat_one[odd0-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_read_is_not_a_"
                "flat_one[odd0-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_read_is_not_a_"
                "flat_one[odd1-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_read_is_not_a_"
                "flat_one[odd1-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_read_is_not_a_"
                "flat_one[odd2-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_read_is_not_a_"
                "flat_one[odd2-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[beyond the stop-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[beyond the stop-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[later row-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[later row-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[no limit-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[no limit-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[price-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[price-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[size-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_position_that_cannot_be_the_lost_entry"
                "[size-SHORT]"
            ),
            "tests/test_item960_pending_entry.py::test_position_that_grew_beyond_the_entry[live]",
            "tests/test_item960_pending_entry.py::test_position_that_grew_beyond_the_entry[paper]",
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-12-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-120-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-30-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-4-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list and "
                "single read-8-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-F"
                "alse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-F"
                "alse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-F"
                "alse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-F"
                "alse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-T"
                "rue-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-T"
                "rue-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-T"
                "rue-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-12-T"
                "rue-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-120-"
                "True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-F"
                "alse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-F"
                "alse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-F"
                "alse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-F"
                "alse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-T"
                "rue-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-T"
                "rue-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-T"
                "rue-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-30-T"
                "rue-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Fa"
                "lse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Fa"
                "lse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Fa"
                "lse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Fa"
                "lse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Tr"
                "ue-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Tr"
                "ue-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Tr"
                "ue-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-4-Tr"
                "ue-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Fa"
                "lse-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Fa"
                "lse-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Fa"
                "lse-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Fa"
                "lse-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Tr"
                "ue-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Tr"
                "ue-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Tr"
                "ue-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_positions_behind_the_look_up[list-8-Tr"
                "ue-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_price_of_another_name_waits_for_one_li"
                "mit[four reads-1]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_price_of_another_name_waits_for_one_li"
                "mit[order-2]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_price_of_another_name_waits_for_one_li"
                "mit[quote-1]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_price_of_another_name_waits_for_one_li"
                "mit[read-1]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_process_that_ends_while_it_waits_for_a"
                "_first_stop[at once-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_process_that_ends_while_it_waits_for_a"
                "_first_stop[at once-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_process_that_ends_while_it_waits_for_a"
                "_first_stop[late-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_process_that_ends_while_it_waits_for_a"
                "_first_stop[late-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_process_that_ends_while_it_waits_for_a"
                "_first_stop[never-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_process_that_ends_while_it_waits_for_a"
                "_first_stop[never-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_quote_client_of_the_scanner_gets_the_l"
                "imits[supervisor]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_quote_client_of_the_scanner_gets_the_l"
                "imits[ticket]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_quote_client_of_the_scanner_sends_a_re"
                "quest_once[429]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_quote_client_of_the_scanner_sends_a_re"
                "quest_once[504]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_reads_after_a_silent_one_fail_at_once["
                "silent0]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_reads_after_a_silent_one_fail_at_once["
                "silent1]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_rebuild_keeps_the_id_of_the_first_stop"
                "_used[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_rebuild_keeps_the_id_of_the_first_stop"
                "_used[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_record_without_its_time_of_sending_blo"
                "cks_too"
            ),
            (
                "tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_itself["
                "entry-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_itself["
                "entry-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_itself["
                "exit-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_itself["
                "exit-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_itself["
                "stop-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_itself["
                "stop-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_replaced_leg_has_ended[live]",
            "tests/test_item960_pending_entry.py::test_replaced_leg_has_ended[paper]",
            "tests/test_item960_pending_entry.py::test_request_that_sets_no_limit_gets_one",
            "tests/test_item960_pending_entry.py::test_request_with_its_own_limit_is_left_alone",
            (
                "tests/test_item960_pending_entry.py::test_request_without_an_answer_is_followed_"
                "by_none_for_ten_seconds[cancel_order_by_id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_request_without_an_answer_is_followed_"
                "by_none_for_ten_seconds[cancel_order_by_id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_request_without_an_answer_is_followed_"
                "by_none_for_ten_seconds[get_order_by_id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_request_without_an_answer_is_followed_"
                "by_none_for_ten_seconds[get_order_by_id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[known"
                "-AFTER_HOURS-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[known"
                "-AFTER_HOURS-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[known"
                "-RTH-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[known"
                "-RTH-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[lost-"
                "AFTER_HOURS-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[lost-"
                "AFTER_HOURS-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[lost-"
                "RTH-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_in_the_middle_of_an_exit[lost-"
                "RTH-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_while_an_exit_is_unknown[False"
                "-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_restart_while_an_exit_is_unknown[False"
                "-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_restart_while_an_exit_is_unknown[True-live]",
            (
                "tests/test_item960_pending_entry.py::test_restart_while_an_exit_is_unknown[True-"
                "paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opened_again_ends_with_its_ex"
                "it[False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opened_again_ends_with_its_ex"
                "it[True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[exit"
                " begins-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[exit"
                " begins-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[foun"
                "d-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[foun"
                "d-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[noth"
                "ing-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[noth"
                "ing-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[rest"
                "art-LONG]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_minute[rest"
                "art-SHORT]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[None-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[flat-True-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-False-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-False-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-False-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-False-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-True-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-True-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-True-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_ends_the"
                "_position[held-True-SHORT-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_scan_of_a_blocked_name_ends_at_its_lock",
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[exit-0-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[exit-0-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[exit-2-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[exit-2-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[stop-0-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[stop-0-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[stop-2-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_settled_order_does_not_hold_back_the_n"
                "ext_position[stop-2-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_a_row_that_was_never_closed_"
                "stay_its_own[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_a_row_that_was_never_closed_"
                "stay_its_own[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in full-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-with stop-in part-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in full-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[AFTER_HOURS-without-in part-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in full-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-with stop-in part-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in full-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_an_entry_that_is_not_shown_c"
                "an_be_sold[RTH-without-in part-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_such_an_entry_are_not_read_a"
                "t_every_price[AFTER_HOURS-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_such_an_entry_are_not_read_a"
                "t_every_price[AFTER_HOURS-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_such_an_entry_are_not_read_a"
                "t_every_price[RTH-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_such_an_entry_are_not_read_a"
                "t_every_price[RTH-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_the_entry_that_are_gone_were"
                "_sold[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_of_the_entry_that_are_gone_were"
                "_sold[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_shares_start_the_sixty_seconds_again",
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[f"
                "irst row-LONG-AFTER_HOURS]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[f"
                "irst row-LONG-RTH]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[f"
                "irst row-SHORT-AFTER_HOURS]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[f"
                "irst row-SHORT-RTH]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[o"
                "pened again-LONG-AFTER_HOURS]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[o"
                "pened again-LONG-RTH]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[o"
                "pened again-SHORT-AFTER_HOURS]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop[o"
                "pened again-SHORT-RTH]"
            ),
            "tests/test_item960_pending_entry.py::test_shares_that_are_sold_before_a_pass_saw_them",
            (
                "tests/test_item960_pending_entry.py::test_shares_without_cover_are_asked_for_fir"
                "st[False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_without_cover_are_asked_for_fir"
                "st[False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_without_cover_are_asked_for_fir"
                "st[True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_shares_without_cover_are_asked_for_fir"
                "st[True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silence_about_a_partial_sale_ends_afte"
                "r_ten_seconds[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silence_about_a_partial_sale_ends_afte"
                "r_ten_seconds[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silent_request_of_one_account_ends_onl"
                "y_its_own_step[RequestException-end of day]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silent_request_of_one_account_ends_onl"
                "y_its_own_step[RequestException-pass]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silent_request_of_one_account_ends_onl"
                "y_its_own_step[RequestException-rebuild]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silent_request_of_one_account_ends_onl"
                "y_its_own_step[Timeout-end of day]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silent_request_of_one_account_ends_onl"
                "y_its_own_step[Timeout-pass]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_silent_request_of_one_account_ends_onl"
                "y_its_own_step[Timeout-rebuild]"
            ),
            "tests/test_item960_pending_entry.py::test_single_read_waits_for_its_turn",
            "tests/test_item960_pending_entry.py::test_sixty_seconds_of_clear_readings[live]",
            "tests/test_item960_pending_entry.py::test_sixty_seconds_of_clear_readings[paper]",
            (
                "tests/test_item960_pending_entry.py::test_start_looks_up_what_the_last_process_g"
                "ave_up[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_start_looks_up_what_the_last_process_g"
                "ave_up[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_start_with_a_lost_order_of_last_year[live]",
            "tests/test_item960_pending_entry.py::test_start_with_a_lost_order_of_last_year[paper]",
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[120-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[20-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-no answer-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-no answer-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-no answer-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-no answer-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-not found-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-not found-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-not found-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_comes_soon_after_the_broker_shows"
                "_the_entry[900-not found-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_fills_while_its_replacement_is_un"
                "known[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_fills_while_its_replacement_is_un"
                "known[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_stop_leg_without_a_position[live]",
            "tests/test_item960_pending_entry.py::test_stop_leg_without_a_position[paper]",
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[all-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[all-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[all-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[all-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[part-LONG-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[part-LONG-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[part-SHORT-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_of_such_an_entry_goes_and_the_pri"
                "ce_runs_through[part-SHORT-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_that_fills_just_after_the_positio"
                "n_ended[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_stop_that_fills_just_after_the_positio"
                "n_ended[paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ten_seconds_begin_when_the_request_has"
                "_run_into_its_limit[cancel_order_by_id-5-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ten_seconds_begin_when_the_request_has"
                "_run_into_its_limit[cancel_order_by_id-5-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ten_seconds_begin_when_the_request_has"
                "_run_into_its_limit[get_order_by_id-3-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ten_seconds_begin_when_the_request_has"
                "_run_into_its_limit[get_order_by_id-3-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ten_seconds_of_the_test_clock_are_ten_"
                "seconds"
            ),
            "tests/test_item960_pending_entry.py::test_throttled_entry_frees_its_name[live]",
            "tests/test_item960_pending_entry.py::test_throttled_entry_frees_its_name[paper]",
            "tests/test_item960_pending_entry.py::test_throttled_entry_waits_for_the_next_scan",
            (
                "tests/test_item960_pending_entry.py::test_throttled_stop_is_not_sent_again_in_th"
                "e_same_pass[replace_order_by_id-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_throttled_stop_is_not_sent_again_in_th"
                "e_same_pass[replace_order_by_id-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_throttled_stop_is_not_sent_again_in_th"
                "e_same_pass[submit_order-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_throttled_stop_is_not_sent_again_in_th"
                "e_same_pass[submit_order-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ticket_asks_the_ledger_for_a_blocked_n"
                "ame[False-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ticket_asks_the_ledger_for_a_blocked_n"
                "ame[False-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ticket_asks_the_ledger_for_a_blocked_n"
                "ame[True-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_ticket_asks_the_ledger_for_a_blocked_n"
                "ame[True-paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_time_counts_from_the_last_try_of_the_l"
                "ibrary[live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_time_counts_from_the_last_try_of_the_l"
                "ibrary[paper]"
            ),
            "tests/test_item960_pending_entry.py::test_trade_needs_both_fills[exit-False]",
            "tests/test_item960_pending_entry.py::test_trade_needs_both_fills[exit-True]",
            "tests/test_item960_pending_entry.py::test_trade_needs_both_fills[stop-False]",
            "tests/test_item960_pending_entry.py::test_trade_needs_both_fills[stop-True]",
            "tests/test_item960_pending_entry.py::test_trim_after_a_lost_smaller_stop[live]",
            "tests/test_item960_pending_entry.py::test_trim_after_a_lost_smaller_stop[paper]",
            "tests/test_item960_pending_entry.py::test_two_lost_legs_of_a_reverse[live]",
            "tests/test_item960_pending_entry.py::test_two_lost_legs_of_a_reverse[paper]",
            "tests/test_item960_pending_entry.py::test_two_stops_are_left_alone",
            "tests/test_item960_pending_entry.py::test_two_stops_come_to_one_price[LONG-live]",
            "tests/test_item960_pending_entry.py::test_two_stops_come_to_one_price[LONG-paper]",
            "tests/test_item960_pending_entry.py::test_two_stops_come_to_one_price[SHORT-live]",
            "tests/test_item960_pending_entry.py::test_two_stops_come_to_one_price[SHORT-paper]",
            (
                "tests/test_item960_pending_entry.py::test_waiting_entry_does_not_step_back[False"
                "-live]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_waiting_entry_does_not_step_back[False"
                "-paper]"
            ),
            "tests/test_item960_pending_entry.py::test_waiting_entry_does_not_step_back[True-live]",
            (
                "tests/test_item960_pending_entry.py::test_waiting_entry_does_not_step_back[True-"
                "paper]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-101-101-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-101.01-101-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-150-None-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-98-101-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-98-None-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-98.01-101-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-1-None-101-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-10-100-101-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[LON"
                "G-11-100-101-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[SHO"
                "RT-1-50-None-True]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[SHO"
                "RT-1-95.99-96-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[SHO"
                "RT-1-98-96-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[SHO"
                "RT-1-98-None-False]"
            ),
            (
                "tests/test_item960_pending_entry.py::test_what_can_be_the_shares_of_an_entry[SHO"
                "RT-10-97-96-True]"
            ),
            "tests/test_mcp_server.py::test_fastmcp_registry_all_11_tools_and_dispatch",
            "tests/test_mcp_server.py::test_manifests_ranking",
            "tests/test_mcp_server.py::test_mcp_watchlist_tv_sync",
            "tests/test_mcp_server.py::test_read_only_stdio_omits_the_stager_server_side[default]",
            (
                "tests/test_mcp_server.py::test_read_only_stdio_omits_the_stager_server_side[read"
                "-only]"
            ),
            (
                "tests/test_mcp_server.py::test_readonly_entry_registers_exactly_two_tools_and_ke"
                "eps_eleven_stdio"
            ),
            (
                "tests/test_prompt_cache_bank.py::test_dspy_gepa_bounded_sources_and_operational_"
                "timestamps"
            ),
            "tests/test_prompt_cache_bank.py::test_paid_dspy_builder_absent_and_fable_plan_refused",
            (
                "tests/test_promptfoo_live.py::test_promptfoo_refuses_live_anthropic_and_checks_o"
                "ffline_budget_and_mlflow"
            ),
            "tests/test_promptfoo_live.py::test_w44b_catalyst_research_eval_zero_auto_slugs",
            (
                "tests/test_promptfoo_live.py::test_w44b_neon_budget3072_and_anthropic_4096_and_f"
                "lash38_retired"
            ),
            (
                "tests/test_promptfoo_live.py::test_w44b_promptfoo_omniroute_direct_env_and_auto_"
                "fable_rejection"
            ),
            (
                "tests/test_promptfoo_live.py::test_w45c_edgar_neon_5120_thinking_budget_and_prom"
                "ptfoo_live_configs_hardened"
            ),
            "tests/test_provenance_and_ducklake.py::test_lake_rescores_after_another_study_appends",
            (
                "tests/test_tv_pine_v6_and_bridge.py::test_pure_upstream_pine_delegates_rule612_m"
                "ath_to_immutable_risk_kernel"
            ),
            (
                "tests/test_tv_pine_v6_and_bridge.py::test_pure_upstream_pine_v6_companion_contra"
                "ct_loc_plots_and_alerts"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_fixture_payloads_validate_and_fail_cl"
                "osed_under_jsonschema[live_meta_trend_manifest.v1.schema.json-meta-rows-not-an-a"
                "rray]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_fixture_payloads_validate_and_fail_cl"
                "osed_under_jsonschema[tv_alert_publication.v1.schema.json-alert-alerts-not-an-ar"
                "ray]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_fixture_payloads_validate_and_fail_cl"
                "osed_under_jsonschema[tv_publication_receipt.v1.schema.json-receipt-byte_length-"
                "not-an-integer]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_fixture_payloads_validate_and_fail_cl"
                "osed_under_jsonschema[tv_watchlist_sync_payload.v2.schema.json-display-sections-"
                "not-an-array]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_schemas_are_valid_draft_2020"
                "_12_with_model_parity[live_meta_trend_manifest.v1.schema.json-MetaManifest]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_schemas_are_valid_draft_2020"
                "_12_with_model_parity[tv_alert_publication.v1.schema.json-AlertManifest]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_schemas_are_valid_draft_2020"
                "_12_with_model_parity[tv_publication_receipt.v1.schema.json-PublicationReceipt]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_schemas_are_valid_draft_2020"
                "_12_with_model_parity[tv_subminute_alert_receipt.v1.schema.json-SubMinuteAlertRe"
                "ceipt]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_schemas_are_valid_draft_2020"
                "_12_with_model_parity[tv_watchlist_sync_payload.v2.schema.json-DisplayPayload]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_nested_nullability_drift_is_rejected_"
                "by_shape_parity"
            ),
            "tests/test_tv_publisher_integration.py::test_publisher_has_no_decision11_intake",
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_direct_google_plan"
                "_enforces_key_and_endpoint_isolation"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[anthropic/claude-haiku-5-5-anthropic-anthropic/cla"
                "ude-haiku-5-5-openai/anthropic/claude-haiku-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[anthropic/claude-opus-5-5-anthropic-anthropic/clau"
                "de-opus-5-5-openai/anthropic/claude-opus-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[anthropic/claude-sonnet-5-5-anthropic-anthropic/cl"
                "aude-sonnet-5-5-openai/anthropic/claude-sonnet-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[gemini/gemini-4-carbon-google-gemini/gemini-4-carb"
                "on-openai/gemini/gemini-4-carbon]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[gemini/gemini-4-hydrogen-google-gemini/gemini-4-hy"
                "drogen-openai/gemini/gemini-4-hydrogen]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[gemini/gemini-4-neon-google-gemini/gemini-4-neon-o"
                "penai/gemini/gemini-4-neon]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[google/gemini-4-hydrogen-google-gemini/gemini-4-hy"
                "drogen-openai/gemini/gemini-4-hydrogen]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offline_"
                "plan_validates_three_families[openai/gpt-6.3-astra-openai-openai/gpt-6.3-astra-o"
                "penai/openai/gpt-6.3-astra]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_refuses_live_endpo"
                "ints_without_probing_any_port"
            ),
            (
                "tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::test_catalyst_refuses"
                "_live_reflection_and_reports_offline_evidence_for_three_families"
            ),
            (
                "tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::test_legacy_transport"
                "_refused_and_offline_iterable_models_keep_api_base"
            ),
            (
                "tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::test_three_family_cat"
                "alog_validates_plans_without_paid_lm_builders"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_dspy_cache_ttl_rejects_opaque_nested"
                "_and_cyclic_settings"
            ),
            "tests/test_w42_tiers_review_policy.py::test_dspy_review_limits_and_effort",
            (
                "tests/test_w42_tiers_review_policy.py::test_retained_decimal_meter_token_guards_"
                "and_ast_hygiene"
            ),
            (
                "tests/test_w50_p1_residuals_and_live_catalog.py::test_gap_omni_1_fable_max_is_re"
                "fused_without_a_paid_builder"
            ),
            (
                "tests/test_w58_cache_floor_promptfoo_and_dspy_guards.py::test_google_dspy_has_no"
                "_live_builder_or_budget_callback"
            ),
            "tests/test_w61_pine_isticks_guard.py::test_display_alerts_require_confirmed_bars",
            (
                "tests/test_w61_pine_isticks_guard.py::test_w61_pine_isticks_guards_request_volum"
                "e_delta_and_request_security"
            ),
            (
                "tests/test_w61_pine_isticks_guard.py::test_w61_timeframe_matrix_1t_1s_1m_5m_1d_a"
                "nd_tick_htf_inputs"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_constitutional_a"
                "gents_md_and_review_md_codify_provenance_law"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_live_repo_zero_s"
                "elf_invention_provenance_gate_passes"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_debt_re"
                "gister_cap_overflow_and_new_unmapped_runner_fail_gate"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[Agent-Field/pr-af-pr-af]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[LegoX/LegoReview-legoreview]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[The-PR-Agent/pr-agent-pr-agent]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[block/review-block-review]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[kodustech/kodus-ai-kodus-ai]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[miracodeai/mira-mira-reviewer]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[seoes/proval-proval]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[steph-dove/klaussy-agents-klaussy-agent"
                "s]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_firewal"
                "led_pr_review_frameworks_blocked_in_deps[the-open-engine/zeroshot-zeroshot]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_invalid"
                "_how_own_logic_and_missing_adr_fail_gate"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[docker/unmapped_workbench.py]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[evals/unmapped_custom_eval.py]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[evals/unmapped_grader.cjs]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[evals/unmapped_harness.mjs]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[ops/unmapped_service.py]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[pine/pure_upstream/unmapped_indicator.pine]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[scripts/unmapped_custom_runner.py]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[scripts/unmapped_helper.sh]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_negative_unmappe"
                "d_synthetic_file_fails_gate[src/tier0_sota/unmapped_helper.py]"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r6_p1_5_executabl"
                "e_init_py_rhs_and_annotation_cannot_bypass_provenance"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r6_p1_6_non_ascii"
                "_and_quoted_tracked_paths_discovered_via_nul_delimited_git"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r6_p1_7_pr_review"
                "_firewall_blocks_build_system_requires_and_workflow_run_steps"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r6_p2_5_base_debt"
                "_register_retrieval_failure_fails_closed"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r7_p1_d_boilerpla"
                "te_init_blocks_arbitrary_subscripts_and_shadowed_typing"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r7_p1_e_workflow_"
                "run_firewall_does_not_truncate_at_quoted_hash"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r7_p2_c_git_ls_fi"
                "les_raw_bytes_preserves_cr_vs_lf_paths"
            ),
            (
                "tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r8_p1_03_unquoted"
                "_cmdsub_hash_suffix_does_not_hide_pr_agent"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::TestLivePromotionStateM"
                "achine::runTest"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_compute_causal_mar"
                "ket_regime_prefix_non_lookahead"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_detect_skchange_re"
                "gime_anomalies_rejects_bad_inputs[empty]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_detect_skchange_re"
                "gime_anomalies_rejects_bad_inputs[nan_value]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_detect_skchange_re"
                "gime_anomalies_rejects_bad_inputs[neg_inf]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_detect_skchange_re"
                "gime_anomalies_rejects_bad_inputs[pos_inf]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_detect_skchange_re"
                "gime_anomalies_stationary_and_shift"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discovery_bar_sche"
                "ma_and_causal_validation_pass"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discovery_validate"
                "_causal_bars_rejects_invalid_frames[inverted_high_low]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discovery_validate"
                "_causal_bars_rejects_invalid_frames[nan_close]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discovery_validate"
                "_causal_bars_rejects_invalid_frames[negative_volume]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discovery_validate"
                "_causal_bars_rejects_invalid_frames[non_positive_open]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discovery_validate"
                "_causal_bars_rejects_invalid_frames[post_wall_timestamp]"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_live_promotion_pap"
                "er_to_promoted_to_demoted_liveness"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_river_adwin_detect"
                "s_step_shift_and_ignores_stationary"
            ),
            (
                "tests/test_w89_upstream_discovery_and_promotion_sota.py::test_ruptures_pelt_thre"
                "shold_parity_short_and_shifted"
            ),
            (
                "tests/test_wave24_b29a_regressions.py::test_f2_legacy_funded_replay_refuses_miss"
                "ing_run_id"
            ),
            (
                "tests/test_wave24_b29a_regressions.py::test_f4_promptfoo_dry_run_prices_boundary"
                "_without_dispatch"
            ),
            (
                "tests/test_wave24_frontier_metering_edgar_rag.py::test_edgar_daily_limit_and_pro"
                "mptfoo_http_guard_prevent_dispatch"
            ),
            (
                "tests/test_wave24_frontier_metering_edgar_rag.py::test_pinned_pricing_cannot_be_"
                "overridden"
            ),
            (
                "tests/test_wave24_frontier_metering_edgar_rag.py::test_projected_spend_rejects_i"
                "nvalid_token_counts"
            ),
            (
                "tests/test_wave27_banked_api_sota_workloads.py::test_fable_is_prohibited_regardl"
                "ess_of_utilization"
            ),
            (
                "tests/test_wave27_banked_api_sota_workloads.py::test_launch_template_must_bind_i"
                "ts_target_and_required_arguments"
            ),
            (
                "tests/test_wave27_banked_api_sota_workloads.py::test_w115_p2_shared_credit_ceili"
                "ng_fails_closed_in_both_orders"
            ),
            (
                "tests/test_wave27_lane_upstream_wiring.py::test_lane_upstream_contract_jsonschem"
                "a_rejects_governance_drift[allow_admin_bypass]"
            ),
            (
                "tests/test_wave27_lane_upstream_wiring.py::test_lane_upstream_contract_jsonschem"
                "a_rejects_governance_drift[bad_risk_sha]"
            ),
            (
                "tests/test_wave27_lane_upstream_wiring.py::test_lane_upstream_contract_jsonschem"
                "a_rejects_governance_drift[missing_trading_lane]"
            ),
            (
                "tests/test_wave27_lane_upstream_wiring.py::test_lane_upstream_contract_jsonschem"
                "a_rejects_governance_drift[non_https_upstream_url]"
            ),
            (
                "tests/test_wave27_lane_upstream_wiring.py::test_lane_upstream_contract_jsonschem"
                "a_rejects_governance_drift[nonzero_p0_cap]"
            ),
            (
                "tests/test_wave27_lane_upstream_wiring.py::test_lane_upstream_contract_passes_dr"
                "aft_2020_12_jsonschema"
            ),
            (
                "tests/test_wave37_unified_diff_eval_corpus.py::test_w4_sentinel_standalone_carbo"
                "n_pr_review_requires_8192_floor"
            ),
            "tests/test_wave38_tv_ta14_and_layout_manifest.py::test_retired_tv_surfaces_are_absent",
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_rule_612_stops_and_ris"
                "k_kernel_digest"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r2_p1_01_schedule_and_spa"
                "ce_iso_preserve_exact_ns"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r2_p1_02_pushdown_blocks_"
                "oct6_acceptance_and_schedule_before_collect"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r2_p1_04_shared_accession"
                "_dilution_veto_is_order_invariant"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r2_p1_08_convergence_gate"
                "_blocks_annassign_annotation_bypass"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r3_iso_comma_fractional_n"
                "s_and_lowercase_t_reject_lookahead"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r3_pushdown_blocks_lowerc"
                "ase_t_and_unparseable_nonempty_before_collect"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r4_p1_04_and_p2_01_malfor"
                "med_double_colon_and_whitespace_never_collect"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r4_p2_02_hour_only_iso_of"
                "fset_parses_exact_ns_python_and_polars"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r10_p2_01_load_sec_cataly"
                "st_schedule_preserves_exact_ns_acceptance"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r5_p1_02_polars_ten_digit"
                "_trailing_zero_s3_still_blocks"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r5_p1_03_minute_precision"
                "_iso_parses_in_python_and_blocks_s3"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r5_p1_04_non_ascii_unicod"
                "e_digits_rejected_python_and_polars"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r5_p1_05_and_06_polars_re"
                "jects_leap_second_and_ns_overflow_years"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r6_p1_01_sec14_dst_gap_an"
                "d_ambiguous_fallback_fail_closed_python_and_polars"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r6_p2_01_polars_clamps_ty"
                "ped_datetime_and_pre_epoch_utc_window"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r8_p2_01_uint64_oversized"
                "_known_at_ns_parquet_does_not_crash"
            ),
        ],
        "removed_node_ids": [
            (
                "tests/e2e_catalyst/test_tier1_happy_path.py::test_t1_f2_04_sec_forward_periodic_"
                "10q_10k_windows"
            ),
            (
                "tests/e2e_catalyst/test_tier1_happy_path.py::test_t1_f4_04_polymarket_pit_odds_0"
                "78_weighting"
            ),
            (
                "tests/e2e_catalyst/test_tier2_boundaries.py::test_t2_f4_03_stale_or_zero_volume_"
                "polymarket_snapshot_ignored"
            ),
            (
                "tests/test_catalyst_multi_model_rag.py::test_live_reflection_and_synthesis_rejec"
                "t_unsafe_or_zero_score_completions"
            ),
            (
                "tests/test_catalyst_multi_model_rag.py::test_live_xerj_upsert_384d_refusal_http_"
                "404_vs_500_recall_and_staleness"
            ),
            (
                "tests/test_catalyst_multi_model_rag.py::test_xerj_768d_crud_staleness_and_384d_r"
                "eindex_alias_migration"
            ),
            "tests/test_catalyst_schedule.py::test_discovery_extensions_and_macro_regime_adapter",
            (
                "tests/test_e2e_1000rpm_ecosystem_resolution.py::test_tier1_f5_mcp_stage_semi_aut"
                "o_preset_forces_qty1_and_unconfirmed"
            ),
            (
                "tests/test_e2e_1000rpm_ecosystem_resolution.py::test_tier1_f6_mcp_smoke_cli_retu"
                "rns_12_tools_and_fail_closed"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[acc"
                "epted_504-4-3]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[bef"
                "ore_send-0-0]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[lat"
                "e_fill_504-4-3]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[los"
                "t_response-1-0]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[rej"
                "ected-1-0]"
            ),
            (
                "tests/test_execution_pyramid_protection.py::test_exit_sdk_transport_outcomes[thr"
                "ottled-4-3]"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_edgar_workf"
                "low_with_the_model_sdk_counts_one_request_and_writes_the_receipt"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_c"
                "ase_without_usage_is_published_unmeasured_and_bad_usage_is_reported"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_m"
                "eter_failure_keeps_quality_and_uses_the_gate_cache_ttl"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_m"
                "lflow_failure_after_the_suite_keeps_the_meter_receipt_and_is_not_ok"
            ),
            (
                "tests/test_item425_option_a_observability_and_clean_install.py::test_promptfoo_s"
                "uite_receipt_carries_run_facts_and_refreshes_the_meter_receipt"
            ),
            (
                "tests/test_item827_google_meter_and_jobs.py::test_promptfoo_job_fails_and_keeps_"
                "its_receipt_when_the_suite_stops_on_a_429"
            ),
            (
                "tests/test_item827_google_meter_and_jobs.py::test_promptfoo_job_runs_the_tracked"
                "_google_suite_through_the_ledger"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_a_case_that_times_out_settles_"
                "at_the_worst_case_and_stops"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_a_ledger_refusal_between_cases"
                "_stops_before_the_next_process"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_a_rendered_prompt_above_its_pr"
                "iced_bound_stops_the_suite"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_a_settle_above_the_reserve_is_"
                "written_as_spent_and_stops_the_suite"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_a_stale_output_file_is_never_r"
                "ead_as_this_run"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour0-STOPPED_PROMPTFOO_EXIT]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour1-STOPPED_OUTPUT_MISSING]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour10-STOPPED_SERVICE_TIER_NOT_STANDARD]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour11-STOPPED_SERVICE_TIER_NOT_STANDARD]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour2-STOPPED_OUTPUT_MALFORMED]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour3-STOPPED_ROW_COUNT]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour4-STOPPED_ROW_COUNT]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour5-STOPPED_ROW_NOT_THIS_CASE]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour6-STOPPED_ROW_PROVIDER]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour7-STOPPED_CACHED_RESPONSE]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour8-STOPPED_SERVED_MODEL_MISMATCH]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_anything_but_one_clean_row_sto"
                "ps_the_suite_at_the_worst_case[behaviour9-STOPPED_SERVED_MODEL_MISMATCH]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_cli_defaults_to_google_and_exi"
                "ts_zero_on_a_clean_run"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_cli_exits_non_zero_when_the_su"
                "ite_stops"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_daily_budget_counts_only_this_"
                "job_and_only_today"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_each_case_is_reserved_before_i"
                "ts_process_starts"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_every_settle_is_written_before"
                "_telemetry_can_fail"
            ),
            "tests/test_item827_promptfoo_google_pool.py::test_exactly_one_result_row_is_required",
            (
                "tests/test_item827_promptfoo_google_pool.py::test_exit_100_is_still_parsed_and_s"
                "ettled"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_fixture_suite_runs_one_gated_p"
                "rocess_per_case"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_google_observations_are_not_pu"
                "blished_to_the_meter_receipt"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_no_invocation_when_the_monthly"
                "_cap_is_reached"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_promptfoo_suite_honors_200_mon"
                "thly_cap_soft_alert_and_transport_guard"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_provider_error_label_is_read_f"
                "rom_the_http_status"
            ),
            "tests/test_item827_promptfoo_google_pool.py::test_row_vars_are_matched_by_json_value",
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_a_ledger_it_cannot"
                "_vouch_for"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_an_unpinned_prompt"
                "foo_version[0.126.0]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_an_unpinned_prompt"
                "foo_version[0.127.0-beta]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_an_unpinned_prompt"
                "foo_version[0.127.1]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_an_unpinned_prompt"
                "foo_version[0.128.0]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_an_unpinned_prompt"
                "foo_version[1.0.0]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[-GOOGLE_API_KEY]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[-GOOGLE_GENAI_USE_VERTEXAI]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[-PALM_API_KEY]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[-VERTEX_API_KEY]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[another-key-GOOGLE_API_KEY]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[another-key-GOOGLE_GENAI_USE_VERTEXAI]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[another-key-PALM_API_KEY]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_each_forbidden_key"
                "_variable[another-key-VERTEX_API_KEY]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_when_the_promptfoo"
                "_version_cannot_be_read"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_when_today_plus_th"
                "e_whole_suite_passes_the_daily_budget"
            ),
            "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_without_a_ledger",
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_without_a_pool_lab"
                "el[None]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_without_a_pool_lab"
                "el[unlabeled]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_without_the_gemini"
                "_key[   ]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_without_the_gemini"
                "_key[None]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_run_refuses_without_the_gemini"
                "_key[]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_settle_is_written_when_the_cas"
                "e_runner_raises"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_suite_stops_after_the_first_pr"
                "ovider_error_case[http_402-STOPPED_PROVIDER_HTTP_402]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_suite_stops_after_the_first_pr"
                "ovider_error_case[http_429-STOPPED_PROVIDER_HTTP_429]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_suite_stops_after_the_first_pr"
                "ovider_error_case[http_500-STOPPED_PROVIDER_ERROR]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_the_suite_runs_when_it_fits_th"
                "e_cap_exactly"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_thinking_tokens_are_billed_as_"
                "output"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[None]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage1]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage2]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage3]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage4]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage5]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage6]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage7]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage8]"
            ),
            (
                "tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_settles_at_the_w"
                "orst_case_not_at_zero[usage9]"
            ),
            "tests/test_mcp_server.py::test_fastmcp_registry_all_10_tools_and_dispatch",
            "tests/test_mcp_server.py::test_manifests_ranking_and_semi_auto_staging",
            (
                "tests/test_mcp_server.py::test_mcp_stage_preset_24x5_session_parity_and_watchlis"
                "t_tv_sync"
            ),
            (
                "tests/test_mcp_server.py::test_mcp_stage_preset_4session_minimal_and_v1_parity_a"
                "nd_broker_transparency"
            ),
            "tests/test_mcp_server.py::test_mcp_stage_preset_fail_closed_adversarial_matrix",
            (
                "tests/test_mcp_server.py::test_r2_p1_3_minimal_v1_atomic_merge_duckdb_readback_a"
                "nd_concurrency"
            ),
            (
                "tests/test_mcp_server.py::test_r2_p1_4_p1_5_p1_7_p1_8_p1_9_p1_10_comprehensive_c"
                "ontract_hardening"
            ),
            (
                "tests/test_mcp_server.py::test_r2_p1_6_mcp_protocol_boundary_rejects_coerced_out"
                "er_qty"
            ),
            (
                "tests/test_mcp_server.py::test_r3_f1_rth_oto_entry_limit_vs_stop_risk_cap_both_f"
                "orms_and_sides"
            ),
            (
                "tests/test_mcp_server.py::test_r3_f2_explicit_stop_synchronizes_active_session_s"
                "top_and_collar"
            ),
            "tests/test_mcp_server.py::test_r3_f3_rth_entry_limit_collar_matches_5bps_ssot",
            (
                "tests/test_mcp_server.py::test_r3_f6_persisted_v1_rows_carry_broker_metadata_and"
                "_validate"
            ),
            (
                "tests/test_mcp_server.py::test_r3_f7_minimal_sell_enforces_watchlist_borrow_gate"
                "_all_sessions"
            ),
            (
                "tests/test_mcp_server.py::test_r3_f9_f10_minimal_ts_utc_ms_age_pruning_and_unkno"
                "wn_duckdb_data_source"
            ),
            (
                "tests/test_mcp_server.py::test_r5_p1_4_minimal_rth_staging_uses_shared_stop_cont"
                "ract_through_live_intake"
            ),
            "tests/test_mcp_server.py::test_read_only_stdio_omits_the_stager_server_side",
            (
                "tests/test_mcp_server.py::test_readonly_entry_registers_exactly_two_tools_and_ke"
                "eps_twelve_stdio"
            ),
            (
                "tests/test_multi_runtime_convergence.py::test_multi_model_ci_workflow_defaults_a"
                "way_from_loopback_omniroute"
            ),
            (
                "tests/test_prompt_cache_bank.py::test_build_direct_dspy_lm_omits_temperature_for"
                "_claude_5_models"
            ),
            (
                "tests/test_prompt_cache_bank.py::test_dspy_gepa_gap3_v1_base_operational_timesta"
                "mps_port_and_spend_cap"
            ),
            (
                "tests/test_promptfoo_cold_cache.py::test_concurrent_live_run_refused_and_lock_re"
                "leased"
            ),
            "tests/test_promptfoo_cold_cache.py::test_priced_snapshot_is_dispatched_once",
            "tests/test_promptfoo_live.py::test_run_promptfoo_live_dry_run_budget_and_mlflow_gates",
            (
                "tests/test_sip_alert_outcome_capture.py::test_immutable_safety_locks_and_risk_ke"
                "rnel_sha256"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_1_four_duckdb_tables_sql_holdou"
                "t_checks_immutability_and_parquet_mirror"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_1_p1_10_alpaca_adapter_same_day"
                "_ssr_and_stale_daily_session_gap"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_1_p1_3_entry_quote_invariants_f"
                "reshness_recheck_and_event_id_match"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_1_p1_4_parent_alert_id_side_bin"
                "ding_no_dangling_fallback"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_1_p1_5_p1_6_p1_8_p1_12_shared_s"
                "tore_bars_watermark_short_gate_and_ffill"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_1_token_bucket_sliding_60s_wind"
                "ow_never_exceeds_10_rpm"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_2_end_to_end_capture_then_evalu"
                "ate_no_injected_exit_quotes_jbl_gap"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_2_integer_share_floors_forbid_f"
                "ractional_splits"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_2_jbl_35bp_vs_track2_50bp_recov"
                "ery_short_mirror_and_cost_aware_ratchet"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_3_promotion_gate_rejects_duplic"
                "ates_restamps_synthetics_and_missing_ledger"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_4_p0_1_quarantine_non_self_rene"
                "wing_per_track_and_live_lane_first_block"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_4_wilson_ci_horizon_deduped_rea"
                "diness_and_holdout_rejection"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_p0_5_p1_9_real_nbbo_spread_htb_bor"
                "row_alpaca_etb_and_ssr_fail_closed"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r2_p1_1_widened_policy_and_ibkr_li"
                "ve_lane_blocked_with_normalized_record_only"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r2_p1_3_live_intake_clock_alignmen"
                "t_feeds_evaluator_without_lookahead_poison"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r2_p1_4_session_crossing_horizons_"
                "never_fill_stop_market_in_after_hours"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r2_p1_5_overnight_pre_midnight_sam"
                "e_day_rule201_ssr_blocks_ibkr_short"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r2_p2_ffill_consistency_bar_enrich"
                "ment_upsert_and_strict_inputs"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r3_p1_b_host_clock_skew_returns_pe"
                "nding_and_advances_in_store"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r3_p1_c_friday_close_and_weekday_1"
                "959_exit_nbbo_and_allowed_feeds"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r3_p1_d_promotion_gate_requires_ma"
                "ture_evidence_and_allows_distinct_shortfalls"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r3_p1_e_split_adjusted_requests_an"
                "d_pre_to_rth_stop_limit_and_record_only"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r4_p1_1_per_bar_evidence_tokens_bl"
                "ock_evasion_and_prevent_quote_only_collisions"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r4_p1_2_sweep_capture_race_unclose"
                "d_bar_returns_pending_then_matures"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r4_p1_3_ssr_fails_closed_when_skip"
                "ped_and_checks_alert_minute_price"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_r5_p1_1_and_p1_2_canonical_decimal"
                "_label_invariance_and_intra_cohort_ban"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_sealed_holdout_ban_boundaries_utc_"
                "and_et"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_w48d_readiness_fail_closed_session"
                "s_expectancy_chase_penalty_and_cpcv_pbo"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_w48d_xnys_calendar_degraded_teleme"
                "try_and_no_silent_broad_swallow"
            ),
            (
                "tests/test_sip_alert_outcome_capture.py::test_w48d_zero_legacy_sip_outcome_grade"
                "r_coupling_and_et_rth_close_parity"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_banked_and_promo_pool_money"
                "_bounds_floor_caps_and_secrets"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_cli_plan_json_integrity_che"
                "cksum_and_plan_validation"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_credits_only_ceiling_exact_"
                "boundary_and_cumulative_overflow"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_dec17_pool_registry_models_"
                "all_13_omniroute_keys_direct_pools_and_native_seats"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_dec17_w37_live_routing_plan"
                "_routes_all_18_workloads_zero_deferred_and_3lab_jev"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_default_repo_entrypoints_uv"
                "_lock_pins_and_immutable_policy_tables"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_dynamic_failover_and_allow_"
                "dynamic_failover_opt_out"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_every_non_live_pool_status_"
                "is_cleanly_skipped_and_never_routed[INVALID_KEY]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_every_non_live_pool_status_"
                "is_cleanly_skipped_and_never_routed[PAUSED_CAP]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_every_non_live_pool_status_"
                "is_cleanly_skipped_and_never_routed[QUOTA_EXHAUSTED]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_every_non_live_pool_status_"
                "is_cleanly_skipped_and_never_routed[UNPROVISIONED]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_every_non_live_pool_status_"
                "is_cleanly_skipped_and_never_routed[ZERO_CREDIT_BALANCE]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_fable_only_50pct_policy_and"
                "_mandatory_registry_clamp"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[ GEMINI-4-NEON ]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-carbon]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-hydrogen]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-neon-xhigh]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-neon/v1]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-neon:embedding]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-neon:latest]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-neon@001]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[gemini-4-neon]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[google/gemini-4-neon:free]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[google/gemini-4-neon]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[google:gemini-4-hydrogen:thinking]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[google:gemini-4-neon]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[models/gemini-4-neon]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini4_thinking_token_floo"
                "r_blocks_below_4096_and_8192[tunedModels/tier0-ft-1]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini_embedding_2_requires"
                "_zero_output_tokens_and_explicit_3072_dims[gemini-embedding-2]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini_embedding_2_requires"
                "_zero_output_tokens_and_explicit_3072_dims[google/gemini-embedding-2]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_gemini_embedding_2_requires"
                "_zero_output_tokens_and_explicit_3072_dims[models/gemini-embedding-2]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_litellm_and_omniroute_trans"
                "ports_hard_blocked[LITE_LLM]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_litellm_and_omniroute_trans"
                "ports_hard_blocked[http://127.0.0.1:20128/v1]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_litellm_and_omniroute_trans"
                "ports_hard_blocked[lite-llm]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_litellm_and_omniroute_trans"
                "ports_hard_blocked[litellm]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_litellm_and_omniroute_trans"
                "ports_hard_blocked[omni-route]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_litellm_and_omniroute_trans"
                "ports_hard_blocked[omniroute]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_live_wall_clock_ttl_and_rep"
                "lay_gate_fail_closed"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:20128/v1/model"
                "s]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:4001]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:4002]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:4318?access_to"
                "ken=abc123]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:4318?token=abc"
                "123]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:4318@collector"
                ".attacker.example/v1/traces]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:43\\t18]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:43\\x7f18]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:7496]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:7497]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:8796]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:8798]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://127.0.0.1:badport]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[http://user:pass@127.0.0.1:4318"
                "/v1/traces]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_local_infra_urlsplit_blocks"
                "_control_chars_userinfo_broker_ports_and_secrets[https://127.0.0.1:4318]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_mirrors_cannot_starve_activ"
                "e_workloads_and_unknown_pool_id_fails_closed"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_model_copy_bypasses_are_def"
                "eated_at_every_public_entrypoint_and_registry_query"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_module_has_zero_asserts_and"
                "_only_stdlib_plus_pydantic"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_normalize_model_identifier_"
                "rejects_slash_only_without_index_error[ / / ]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_normalize_model_identifier_"
                "rejects_slash_only_without_index_error[///]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_normalize_model_identifier_"
                "rejects_slash_only_without_index_error[/]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_python_dash_o_cli_produces_"
                "identical_canonical_manifest_seal"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_reviewer_selection_round_do"
                "wn_budget_credential_binding_and_self_cert_refusal"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_risk_kernel_missing_in_repo"
                "_or_tampered_fails_closed"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_safety_custody_locks_and_on"
                "_disk_risk_kernel_verification"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_unique_env_var_seat_label_a"
                "nd_cli_prefix_plus_allowlist"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_validate_routing_plan_defea"
                "ts_r3_p1_reproducer_and_every_forgery"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_wave37_omniroute_direct_api"
                "_key_only_allowed_and_fail_closed_blocks"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_wave37_opus55_multisymbol_4"
                "096_floor_and_multi_key_coupled_credits"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_workload_validation_roundin"
                "g_consistency_and_gateway_laundering_blocked"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[anthropic.claude-3-5-sonnet-20240620-v1:0]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[anthropic/claude-opus-4-6]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[chatgpt-4o-latest]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[claude-3-5-sonnet]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[claude-4-sonnet]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gemini-3.5-flash-lite]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gemini-3.8-flash]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gemini-embedding-001]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gemini-exp-1206]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gemini-flash-latest]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[google/gemini-3-pro]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gpt-35-turbo]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gpt-4o]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gpt-5.4]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gpt-5]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gpt-6.2-codex]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[gpt-6.2]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[haiku-4]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[o3]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[opus-4]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[sonnet-4]"
            ),
            (
                "tests/test_sota_frameworks_api_power_router.py::test_zero_legacy_models_hard_blo"
                "cked[us.anthropic.claude-sonnet-4-20250514-v1:0]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_conflicting_payload_retry_f"
                "ails_closed_leaving_first_receipt_untouched"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_entry_four_of_five_unanimit"
                "y_emits_zero_presets_while_five_of_five_qualified_succeeds"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_entry_with_abstaining_calib"
                "ration_fails_closed_zero_presets"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forged_or_mismatched_event_"
                "id_fails_closed[0000000000000000000000000000000000000000000000000000000000000000"
                "]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forged_or_mismatched_event_"
                "id_fails_closed[123456]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forged_or_mismatched_event_"
                "id_fails_closed[AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                "]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forged_or_mismatched_event_"
                "id_fails_closed[None]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forged_or_mismatched_event_"
                "id_fails_closed[]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forged_or_mismatched_event_"
                "id_fails_closed[not-a-sha256]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[attested_false-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[bar_complete_false-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[forming_bar-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[future_bar_close-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[h04_floored_quote-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[h04_relabeled-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[h04_self_asserted-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[h04_unattested_src-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[off_grid_close-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[placeholder_true-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[tv_finality_source-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[unattested_no_finality-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[wrong_scan_id-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_forming_unattested_relabele"
                "d_h04_offgrid_or_future_bar_fails_closed[wrong_symbol-<lambda>]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_licensed_local_sip_boats_ib"
                "kr_and_daily_positive_diagnostics"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>0]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>10]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>11]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>12]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>1]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>2]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>3]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>4]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>5]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>6]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>7]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>8]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_live_broker_port_host_or_un"
                "authorized_route_fails_closed[<lambda>9]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_master_synthetic_paper_diag"
                "nostic_two_ids_one_bar_one_retry_zero_presets"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[   ]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[1]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[AUTO]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[None]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[SIGNAL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[diagnostic]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_missing_or_unknown_event_di"
                "sposition_fails_closed_no_default_entry[entry]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_p1_1_licensed_local_rejects"
                "_synthetic_bars_generator_seed_unjoined_source_and_missing_ref"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_p1_2_disarmed_ineligible_mi"
                "ssing_or_mismatched_governing_row_fails_closed"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_p1_3_receipt_time_freshness"
                "_boundaries_and_unclosed_bar_at_receipt_fail_closed"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_p1_4_and_p1_5_exact_publish"
                "er_preview_event_id_join_and_non_mega_trigger_dispatch"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_p1_4_pinned_buy_event_id_ve"
                "ctors_and_long_short_rejection"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_p1_6_contradictory_target_b"
                "ar_and_mtf_slot_copy_fails_closed"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_1000-ALPACA_PA1-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_1000-ALPACA_PA2-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_1000-ALPACA_PA3-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_1000-IBKR_DU_4002-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_200-ALPACA_PA1-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_200-ALPACA_PA2-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_200-ALPACA_PA3-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[ALPACA_PAPER_200-IBKR_DU_4002-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[IBKR_PAPER_4002-ALPACA_PA1-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[IBKR_PAPER_4002-ALPACA_PA2-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[IBKR_PAPER_4002-ALPACA_PA3-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_paper_venue_and_lane_3x4_po"
                "licy_matrix[IBKR_PAPER_4002-IBKR_DU_4002-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[APPROACHING_REVERSAL_EARLY_WARN"
                "-BUY]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[APPROACHING_REVERSAL_EARLY_WARN"
                "-SELL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[DECISIVE_REVERSAL_RECONCILE_AUT"
                "O_REVERSE-BUY]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[DECISIVE_REVERSAL_RECONCILE_AUT"
                "O_REVERSE-SELL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[EARLY_EXTREME_VOL_BREAKPOINT-BU"
                "Y]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[EARLY_EXTREME_VOL_BREAKPOINT-SE"
                "LL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[MEGA_TREND_MTF_UNANIMOUS-BUY]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_eight_publisher_preview_"
                "joins_reach_first_receipt_on_both_receiver_paths[MEGA_TREND_MTF_UNANIMOUS-SELL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_p1_1_retained_producer_e"
                "vidence_positive_controls"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_p1_2_and_p1_5_positive_c"
                "ontrols"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_p1_2_publisher_withholds"
                "_preview_on_the_same_retained_rows"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_p1_3_retained_clock_cust"
                "ody_controls"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_p1_4_publisher_withholds"
                "_preview_when_retained_trigger_absent"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_agreement_b_vs_held_a_cached_ga"
                "te]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_agreement_b_vs_held_a_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_delayed_sip_bars_alpaca_sip_cac"
                "hed_gate]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_delayed_sip_bars_alpaca_sip_doc"
                "s]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_delayed_sip_incoming_alpaca_sip"
                "_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_held_rights_ref_absent_cached_g"
                "ate]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_held_rights_ref_absent_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_1_held_rights_ref_conflict]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_2_volume_retained_target_forming_"
                "cached_gate]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_2_volume_retained_target_forming_"
                "docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_2_volume_retained_target_unavaila"
                "ble_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_3_cached_gate_clock_a_incoming_b_"
                "no_retained]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_3_cached_gate_clock_a_retained_b_"
                "incoming_b]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_mega_retained_buy_incoming_sell"
                "]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_mega_retained_sell_incoming_buy"
                "]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_no_retained_candidate_cached_ga"
                "te]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_retained_missing_approaching_re"
                "versal_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_retained_missing_decisive_rever"
                "sal_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_retained_missing_volume_breakpo"
                "int_cached_gate]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_retained_missing_volume_breakpo"
                "int_docs]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_volume_retained_buy_incoming_se"
                "ll]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_4_volume_retained_sell_incoming_b"
                "uy]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_5_daily_one_minute_copy_fin_ref_d"
                "iffer]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_5_mega_fin_refs_agree_but_contrad"
                "ict_outer]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r3_sentinel_498_round2_coun"
                "terexamples_fail_closed_at_durable_boundary[p1_5_mega_target_vs_copy_fin_ref_dif"
                "fer]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_1_cached_gate_bound_t"
                "o_exact_producer_observation"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_1_held_movers_manifes"
                "t_alone_is_re_evaluated_not_trusted"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_raw_mover_without_s"
                "ide_is_not_required_to_copy_ranked_fields"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[APPROACHING_REVERSAL_EARLY_W"
                "ARN-BUY]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[APPROACHING_REVERSAL_EARLY_W"
                "ARN-SELL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[DECISIVE_REVERSAL_RECONCILE_"
                "AUTO_REVERSE-BUY]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[DECISIVE_REVERSAL_RECONCILE_"
                "AUTO_REVERSE-SELL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[EARLY_EXTREME_VOL_BREAKPOINT"
                "-BUY]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[EARLY_EXTREME_VOL_BREAKPOINT"
                "-SELL]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[MEGA_TREND_MTF_UNANIMOUS-BUY"
                "]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_previe"
                "ws_reach_identical_receipts_on_docs_and_bound_cache[MEGA_TREND_MTF_UNANIMOUS-SEL"
                "L]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_ranked"
                "_contradictions_still_refuse[ranked_opposite_side]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_ranked"
                "_contradictions_still_refuse[ranked_trigger_missing]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_ranked"
                "_contradictions_still_refuse[raw_opposite_side]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_2_real_scanner_ranked"
                "_contradictions_still_refuse[raw_other_scan]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_3_contradiction_insid"
                "e_an_inventory_slot_refuses"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_3_single_and_duplicat"
                "ed_target_explicit_reference_contradiction[False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r4_p1_3_single_and_duplicat"
                "ed_target_explicit_reference_contradiction[True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_1_cached_gate_binds_c"
                "urrent_scan_ranked_trigger"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_contradictory_recei"
                "ver_supplied_candidate_slot_refuses"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[consistent-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[consistent-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[different_retained_minute-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[different_retained_minute-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[different_retained_primary-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[different_retained_primary-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[timeframe_scoped_outer_target_bar_neste"
                "d-False]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_r5_p1_2_receiver_held_targe"
                "t_references_validated_before_projection[timeframe_scoped_outer_target_bar_neste"
                "d-True]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_short_sell_qualified_entry_"
                "positive_and_wrong_side_calibration_abstain"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_strict_schema_symbol_identi"
                "ty_scan_binding_and_isolated_root_checks"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[LICENSED_LOCAL-acq1]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[LICENSED_LOCAL-acq2]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[LICENSED_LOCAL-acq3]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[LICENSED_LOCAL-acq4]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[LICENSED_LOCAL-acq5]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[ORIGINAL_SYNTHETIC-acq6]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[ORIGINAL_SYNTHETIC-acq7]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[ORIGINAL_SYNTHETIC-acq8]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_unentitled_tradingview_scra"
                "pe_or_options_only_source_fails_closed[TRADINGVIEW_SCRAPE-acq0]"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_wave1b_bridge_cli_duplicate"
                "_recovery_refuses_expired_envelope"
            ),
            (
                "tests/test_stage400_decision11_local_intake.py::test_wave1b_bridge_cli_ingest_de"
                "cision11_diagnostic_entry_and_fail_closed"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_field_names_types_and_nullab"
                "ility[live_meta_trend_manifest.v1.schema.json-MetaManifest]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_field_names_types_and_nullab"
                "ility[tv_alert_publication.v1.schema.json-AlertManifest]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_field_names_types_and_nullab"
                "ility[tv_publication_receipt.v1.schema.json-PublicationReceipt]"
            ),
            (
                "tests/test_tv_publisher_contracts.py::test_governed_field_names_types_and_nullab"
                "ility[tv_watchlist_sync_payload.v2.schema.json-DisplayPayload]"
            ),
            (
                "tests/test_tv_publisher_integration.py::test_wave1b_duplicate_recovery_refuses_e"
                "xpired_and_recovers_interrupted_commit_window"
            ),
            (
                "tests/test_tv_publisher_integration.py::test_wave1b_publisher_decision11_post_ho"
                "ok_stages_and_is_idempotent"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_ab_engine_uses_pinned_upstreams_zero_h"
                "androlled_stats_and_zero_asserts"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_abstention_accounting_and_naive_as_of_"
                "rejection"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_borrow_and_spread_costs_can_flip_custo"
                "m_gross_edge_to_prune"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_cluster_floor_20_blocks_intraday_infla"
                "tion_and_uses_nyse_calendar"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_extreme_5e9_delta_self_verifies_and_bo"
                "otstrap_work_cap_fails_closed"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_duplicate_pair_id_"
                "and_duplicate_causal_keys"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[bar_close_after_decision-<lambda>-bar_close_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[bool_as_return-<lambda>-bool]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[chase_trap_positive_net-<lambda>-CHASE_TRAP]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[decision_in_future-<lambda>-future]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[early_ignition_negative_net_rejected-<lambda>-EARLY_IGNIT"
                "ION]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[early_ignition_negative_return-<lambda>-EARLY_IGNITION]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[excessive_scale_decimal-<lambda>-precision exceeds]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[false_alarm_positive_net_rejected-<lambda>-FALSE_ALARM]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[float_return_rejected-<lambda>-cannot be float]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[mature_missing_outcome_ts-<lambda>-outcome_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[mature_status_conflict-<lambda>-conflicts]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[missing_bar_close_ts-<lambda>-bar_close_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[missing_decision_ts-<lambda>-decision_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[missing_outcome_due_ts-<lambda>-outcome_due_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[naive_decision_ts-<lambda>-timezone-aware]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[nan_return-<lambda>-finite]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[negative_borrow-<lambda>-borrow_bps]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[negative_spread-<lambda>-spread_bps]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[non_causal_outcome_le_decision-<lambda>-strictly after]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[outcome_before_due_horizon_truncation-<lambda>-outcome_du"
                "e_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[outcome_due_le_decision-<lambda>-outcome_due_ts_utc]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[outcome_in_future-<lambda>-future]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[pending_with_outcome_ts-<lambda>-PENDING]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[stale_30d_bar_rejected-<lambda>-MAX_BAR_DECISION_LAG_SEC]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[swapped_arm_tags-<lambda>-ARM_A_PURE_UPSTREAM]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[synthetic_duplicate_flag-<lambda>-synthetic duplicate]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[underscore_decimal-<lambda>-canonical decimal]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_non_causal_synthet"
                "ic_or_malformed_record[untriggered_nonzero_return-<lambda>-untriggered]"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_fail_closed_rejects_stale_pending_prem"
                "ature_expired_overlap_nested_and_future_wall"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_manifest_fail_closed_hmac_strip_defens"
                "e_replay_verification_and_risk_lock"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_paired_and_clustered_bootstrap_ci_95_d"
                "eterminism_and_cluster_floor"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_pure_upstream_pine_builtins_against_pi"
                "nescript_mcp_catalog"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_pure_upstream_pine_delegates_rule612_m"
                "ath_to_immutable_risk_kernel"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_pure_upstream_pine_v6_companion_contra"
                "ct_loc_plots_and_alerts"
            ),
            (
                "tests/test_upstream_vs_custom_ab.py::test_verdict_coverage_gate_with_fresh_pendi"
                "ng_and_historical_expired_unresolved"
            ),
            "tests/test_upstream_vs_custom_ab.py::test_verdict_insufficient_sample_below_30_mature",
            (
                "tests/test_upstream_vs_custom_ab.py::test_verdict_keep_custom_tracks_isolated_ca"
                "nonical_decimals_and_context_independence"
            ),
            "tests/test_upstream_vs_custom_ab.py::test_verdict_prune_when_ci_low_non_positive",
            (
                "tests/test_upstream_vs_custom_ab.py::test_verdict_prune_when_custom_increases_ch"
                "ase_trap_rate_despite_positive_ci"
            ),
            "tests/test_upstream_vs_custom_ab.py::test_wilson_ci_95_exact_bounds_and_edge_cases",
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_direct_google_unbl"
                "ocked_and_enforces_key_and_endpoint_isolation"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_endpoint_reachable"
                "_supports_loopback_omniroute_and_never_probes_broker_ports"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[anthropic/claude-haiku-5-5-anthropic"
                "-anthropic/claude-haiku-5-5-openai/anthropic/claude-haiku-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[anthropic/claude-opus-5-5-anthropic-"
                "anthropic/claude-opus-5-5-openai/anthropic/claude-opus-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[anthropic/claude-sonnet-5-5-anthropi"
                "c-anthropic/claude-sonnet-5-5-openai/anthropic/claude-sonnet-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[gemini/gemini-4-carbon-google-gemini"
                "/gemini-4-carbon-openai/gemini/gemini-4-carbon]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[gemini/gemini-4-hydrogen-google-gemi"
                "ni/gemini-4-hydrogen-openai/gemini/gemini-4-hydrogen]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[gemini/gemini-4-neon-google-gemini/g"
                "emini-4-neon-openai/gemini/gemini-4-neon]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[google/gemini-4-hydrogen-google-gemi"
                "ni/gemini-4-hydrogen-openai/gemini/gemini-4-hydrogen]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_direct_a"
                "dmits_all_3_live_paid_families_zero_litellm[openai/gpt-6.3-astra-openai-openai/g"
                "pt-6.3-astra-openai/openai/gpt-6.3-astra]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[anthropic-anthropic/clau"
                "de-haiku-5-5-3765-2182-expected_usd6]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[anthropic-anthropic/clau"
                "de-opus-5-5-1000-500-expected_usd4]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[anthropic-anthropic/clau"
                "de-sonnet-5-5-1000-500-expected_usd5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[google-gemini/gemini-4-c"
                "arbon-1000-500-expected_usd2]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[google-gemini/gemini-4-h"
                "ydrogen-3092-4011-expected_usd0]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[google-gemini/gemini-4-n"
                "eon-1000-500-expected_usd1]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_all_7_allowlisted_frontier_models_exact_decimal[openai-openai/gpt-6.3-as"
                "tra-1000-500-expected_usd3]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_spend_cap_callback"
                "_meters_astra_explicit_zero_cache_writes_exact_decimal"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_direct_googl"
                "e_unblocked_and_fail_closed_guards"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_bi"
                "nds_key_env_var_and_rejects_base_url_env_drift"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_di"
                "rect_admits_all_3_paid_families[anthropic-anthropic/claude-opus-5-5-anthropic/cl"
                "aude-opus-5-5-openai-api/omniroute/anthropic/claude-opus-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_di"
                "rect_admits_all_3_paid_families[anthropic-claude-haiku-5-5-anthropic/claude-haik"
                "u-5-5-openai-api/omniroute/anthropic/claude-haiku-5-5]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_di"
                "rect_admits_all_3_paid_families[google-gemini-4-neon-gemini/gemini-4-neon-openai"
                "-api/omniroute/gemini/gemini-4-neon]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_di"
                "rect_admits_all_3_paid_families[google-gemini/gemini-4-hydrogen-gemini/gemini-4-"
                "hydrogen-openai-api/omniroute/gemini/gemini-4-hydrogen]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_di"
                "rect_admits_all_3_paid_families[openai-openai/gpt-6.3-astra-openai/gpt-6.3-astra"
                "-openai-api/omniroute/openai/gpt-6.3-astra]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[anthropic-anthropic/claude-fable"
                "-5-2-high-PermissionError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[anthropic-claude-3-5-haiku-lates"
                "t-ValueError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[anthropic-claude-fable-5-2-Permi"
                "ssionError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[anthropic-claude-fable5-2-Permis"
                "sionError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[anthropic-claude-sonnet-4-6-Valu"
                "eError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[google-combo/best-PermissionErro"
                "r]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[google-gemini-3.5-flash-lite-Val"
                "ueError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[google-gemini-3.8-flash-ValueErr"
                "or]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[google-gemini/AIzaFakeGoogleKey-"
                "ValueError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[openai-gemini/gemini-4-hydrogen-"
                "ValueError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[openai-gpt-5-mini-ValueError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[openai-gpt-6.2-sol-ValueError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[openai-openai/auto/best-reasonin"
                "g-PermissionError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_omniroute_re"
                "jects_forbidden_virtual_fable_and_legacy_models[openai-openai/sk-secret-key-Valu"
                "eError]"
            ),
            (
                "tests/test_w38_omniroute_13key_framework_wiring.py::test_inspect_ai_rejects_sub_"
                "4096_nonloopback_fallback_and_card_fallback"
            ),
            (
                "tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::test_legacy_backwards"
                "_compatibility_preserves_api_base_and_iterable_models"
            ),
            (
                "tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::test_reflection_and_o"
                "perator_three_family_omniroute_direct_mocked_live"
            ),
            (
                "tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::test_three_family_pai"
                "d_key_catalog_config_and_lm15_builders"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_astra_p1_1_low_precision_decimal_con"
                "text_cannot_bypass_caps"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_astra_p1_2_single_pass_author_snapsh"
                "ot_for_generators_and_stateful_iterables"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_astra_p1_3_meter_entry_does_not_supp"
                "ress_key_after_compute_exception"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_cap_rejects_non_decimal_flo"
                "at_bool_out_of_range_and_channel_drift"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[None-projected_pct8-False-consumer_fable_usage_unknown_fail_c"
                "losed]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct0-projected_pct0-True-within_consumer_fable_50pct_ca"
                "p]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct1-projected_pct1-True-within_consumer_fable_50pct_ca"
                "p]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct2-projected_pct2-True-within_consumer_fable_50pct_ca"
                "p]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct3-projected_pct3-True-within_consumer_fable_50pct_ca"
                "p]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct4-projected_pct4-False-consumer_fable_projected_cap_"
                "exceeded]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct5-projected_pct5-False-consumer_fable_cap_reached]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct6-projected_pct6-False-consumer_fable_cap_reached]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_consumer_fable_50pct_cap_auto_spills"
                "_to_opus_decoupled[usage_pct7-projected_pct7-False-consumer_fable_cap_reached]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_dspy_and_inspect_paid_api_fable_opt_"
                "in_and_runtime_per_call_metering"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_gemini_4_carbon_8192_output_floor_ac"
                "ross_policy_dspy_and_inspect"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_invalid_authors_virtual_namespaces_l"
                "egacy_and_secrets_fail_closed"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[anthropic-anthropic-openai/gpt-6.3-astra-gemini/gemini-4-neo"
                "n]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[anthropic/claude-opus-5-5-anthropic-openai/gpt-6.3-astra-gem"
                "ini/gemini-4-neon]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[claude-anthropic-openai/gpt-6.3-astra-gemini/gemini-4-neon]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[claude-fable-5-2-anthropic-openai/gpt-6.3-astra-gemini/gemin"
                "i-4-neon]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[claude-haiku-5-5-anthropic-openai/gpt-6.3-astra-gemini/gemin"
                "i-4-neon]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[claude-sonnet-5-5-anthropic-openai/gpt-6.3-astra-gemini/gemi"
                "ni-4-neon]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[codex-openai-anthropic/claude-fable-5-2-gemini/gemini-4-neon"
                "]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[gemini-4-carbon-google-openai/gpt-6.3-astra-anthropic/claude"
                "-fable-5-2]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[gemini-google-openai/gpt-6.3-astra-anthropic/claude-fable-5-"
                "2]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[gemini/gemini-4-neon-google-openai/gpt-6.3-astra-anthropic/c"
                "laude-fable-5-2]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[google-google-openai/gpt-6.3-astra-anthropic/claude-fable-5-"
                "2]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[google/gemini-4-hydrogen-google-openai/gpt-6.3-astra-anthrop"
                "ic/claude-fable-5-2]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[openai-openai-anthropic/claude-fable-5-2-gemini/gemini-4-neo"
                "n]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_one_family_author_tier_s_opposite_fa"
                "mily_routing_matrix[openai/gpt-6.3-astra-openai-anthropic/claude-fable-5-2-gemin"
                "i/gemini-4-neon]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_three_family_author_and_same_family_"
                "review_fail_closed"
            ),
            "tests/test_w42_tiers_review_policy.py::test_tier_s_catalog_aa_scores_and_ast_hygiene",
            (
                "tests/test_w42_tiers_review_policy.py::test_tier_s_dspy_and_inspect_opposite_fam"
                "ily_builders"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_two_family_author_selects_only_disjo"
                "int_third_family[authors0-expected_authors0-openai/gpt-6.3-astra-openai]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_two_family_author_selects_only_disjo"
                "int_third_family[authors1-expected_authors1-openai/gpt-6.3-astra-openai]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_two_family_author_selects_only_disjo"
                "int_third_family[authors2-expected_authors2-anthropic/claude-fable-5-2-anthropic"
                "]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_two_family_author_selects_only_disjo"
                "int_third_family[authors3-expected_authors3-gemini/gemini-4-neon-google]"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w42_tiers_review_policy_all_guards_h"
                "old_under_python_dash_o"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w4_sentinel_3_final_edge_cases_tocto"
                "u_ttl_rank_and_json_string_framing"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w4_sentinel_4_serialization_and_acco"
                "unting_gaps_tooldef_pydantic_cache_scalars"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w4_sentinel_adversarial_6_counterexa"
                "mples_dspy_inspect_ledger_cache_ttl"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w4_sentinel_paid_fable_cumulative_ru"
                "ntime_budget_guard_inspect_and_dspy"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w4_sentinel_residual_3_counterexampl"
                "es_extrabody_smuggling_and_whole_object_estimator"
            ),
            (
                "tests/test_w42_tiers_review_policy.py::test_w4_sentinel_tier_s_effort_forwarded_"
                "to_inspect_and_dspy_execution_kwargs"
            ),
            (
                "tests/test_w50_p1_residuals_and_live_catalog.py::test_gap_omni_1_fable_max_maps_"
                "to_live_xhigh_wire_slug_across_policy_dspy_and_inspect"
            ),
            (
                "tests/test_w50_p1_residuals_and_live_catalog.py::test_gap_omni_1_power_router_se"
                "parates_ide_effort_aliases_from_omniroute_wire_slugs"
            ),
            (
                "tests/test_w58_cache_floor_promptfoo_and_dspy_guards.py::test_w58_google_omnirou"
                "te_dspy_pre_call_worst_case_guard_blocks_burst_overshoot"
            ),
            (
                "tests/test_wave16_native_cli_and_review_parity.py::test_wave16_three_family_ci_w"
                "orkflow_contract"
            ),
            (
                "tests/test_wave16_native_cli_and_review_parity.py::test_wave17_gemini_ci_negativ"
                "e_controls_and_isolated_trust"
            ),
            (
                "tests/test_wave24_b29a_regressions.py::test_f4_promptfoo_boundary_straddle_and_s"
                "ingle_settlement_clock"
            ),
            (
                "tests/test_wave24_frontier_metering_edgar_rag.py::test_both_jobs_refuse_at_the_s"
                "hared_limit_before_any_invocation"
            ),
            (
                "tests/test_wave24_frontier_metering_edgar_rag.py::test_frontier_text_rates_and_a"
                "dmission[anthropic-claude-fable-5-2-8-40-0.20]"
            ),
            (
                "tests/test_wave24_frontier_metering_edgar_rag.py::test_meter_receipt_round_trip_"
                "preserves_provider_and_model[anthropic-claude-fable-5-2-5m-anthropic]"
            ),
            (
                "tests/test_wave27_banked_api_sota_workloads.py::test_fable_weekly_50_percent_cap"
                "_enforced_fail_closed"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_deterministic_see"
                "ded_reproducibility"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_fail_closed_insuf"
                "ficient_oos_negative_expectancy_and_drawdown_breach"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_fail_closed_looka"
                "head_overlapping_unsorted_and_future_rejected"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_optuna_walk_forwa"
                "rd_beats_static_defaults_and_emits_receipt"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_p1_reproducers_bo"
                "unds_consensus_pbo_and_future_clocks"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_p2_short_side_sto"
                "p_first_ordering_and_wrong_side_stop"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_r1_to_r4_fail_clo"
                "sed_bar_bounds_partial_pbo_and_receipt_keys"
            ),
            (
                "tests/test_wave27_tv_alert_after_and_tiered_optimizer.py::test_w48c_hardening_ca"
                "nonical_post_alert_grader_and_fail_closed_gates"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_causal_lookahead_rejec"
                "ted_fail_closed"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_classification_taxonom"
                "y_early_extended_winner_chase_noise_and_pending"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_cli_end_to_end_multi_m"
                "anifest_fixture"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_deterministic_sha256_s"
                "eal_and_safety_invariants"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_fail_closed_validation"
                "_naive_ts_nan_inf_inverted_stop_and_ohlc"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_forward_snapshots_file"
                "_and_archived_parquet_dedup_vs_collision"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_four_tier_lossless_lad"
                "der_progression_and_stop_lockout"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_mixed_lookahead_and_ca"
                "usal_bars_drops_only_lookahead_and_preserves_alert_identity"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_movers_manifest_dedupl"
                "icates_symbol_and_blocks_post_alert_context"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p0_1_post_alert_mover_"
                "context_never_leaks_lookahead"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_10_cloud_alert_id_c"
                "ollision_and_skipped_malformed_rows_audited"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_2_stop_aware_aggreg"
                "ates_and_gap_through_stop_fills"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_3_same_bar_arm_and_"
                "reverse_exact_boundaries_and_t1_floor"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_4_profitable_extend"
                "ed_entry_distinguished_from_chase_trap"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_5_horizon_window_mi"
                "n_max_and_future_clock_enforcement"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_6_unstamped_mover_p"
                "rices_and_bad_mover_rows_fail_closed"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_7_straddling_and_un"
                "bounded_ohlc_bars_clipped_to_close_only"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_8_fail_closed_missi"
                "ng_side_invalid_stop_and_cloud_per_config_side"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p1_9_classify_track_ho"
                "nors_explicit_track1_and_track2_opportunity_track"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_p2_duckdb_archive_tied"
                "_timestamps_and_optuna_min_sample_size"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_ratchet_stop_locks_pro"
                "fit_after_t2_reversal_and_widen_noise_signal"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit2_p1_1_overlap_"
                "hit_open_stop_restores_exact_mfe_and_tier"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit2_p1_2_grand_ra"
                "nk_post_alert_wrapper_fields_gated_causally"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit2_p1_3_tri_stat"
                "e_track_booleans_and_native_over_mover_merge"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit2_p2_hold_basel"
                "ine_bounds_and_forward_container_drift"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p1_1_overlap_"
                "state_restore_without_stop_change_long_short_and_tier"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[confirm_delay_sec-95-confirm_delay_sec-95]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[daily_change_pct-55.0-daily_change_pct-55.000"
                "0]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[dollar_vol-80000000.0-track-TRACK_1_TECHNICAL"
                "_SECTOR_MID_LARGE]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[early_ignition_detected-True-early_ignition_d"
                "etected-True]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[early_momentum_rocket-True-track-TRACK_2_SMAL"
                "L_CAP_EARLY_EXTREME]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[is_flagship_liquid-True-track-TRACK_1_TECHNIC"
                "AL_SECTOR_MID_LARGE]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[liquidity_tier-SMALLCAP_EARLY_1_TO_10-track-T"
                "RACK_2_SMALL_CAP_EARLY_EXTREME]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[list_memberships-wrapper_value10-track-TRACK_"
                "1_TECHNICAL_SECTOR_MID_LARGE]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[peak_confirmed-True-peak_confirmed-True]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[price_tier-SMALLCAP_EARLY_1_TO_10-track-TRACK"
                "_2_SMALL_CAP_EARLY_EXTREME]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_all_11_gra"
                "nd_rank_wrapper_gates_parametrized[stage-PARABOLIC_CLIMAX_SURGE-stage-PARABOLIC_"
                "CLIMAX_SURGE]"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit3_p2_bounds_geo"
                "metry_cloud_tokens_and_oversized_interval"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit4_p1_aggregate_"
                "bar_preserves_finer_bar_lock_long_and_short"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit4_p2_extreme_ti"
                "mestamps_and_active_session_gate"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit5_p1_1_aggregat"
                "e_old_low_and_gapped_sibling_long_and_short"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit5_p1_2_straddli"
                "ng_aggregate_never_preempts_finer_sibling_long_and_short"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit5_p2_huge_epoch"
                "_huge_decimal_and_outer_opportunity_track_gate"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit6_p1_1_gapped_f"
                "iner_series_aggregate_defers_to_nested_sibling_long_and_short"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit6_p2_decimal_ov"
                "erflow_micro_risk_and_same_instant_t1_lock"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit7_p1_1_aggregat"
                "e_open_proves_breach_blocks_sibling_deferral_long_and_short"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit8_p1_1_bar_open"
                "_event_preempts_earlier_closing_bars_and_quotes"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit_p1_1_overlappi"
                "ng_bar_quote_and_shared_close_extremes"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit_p1_2_cloud_sid"
                "e_never_leaks_from_unrelated_symbol_config"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit_p1_3_exact_ded"
                "up_merges_track_and_chase_and_flags_conflicts"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit_p1_4_exact_2r_"
                "division_free_trigger_and_path_independent_t1_floor"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_reaudit_p2_hardening_s"
                "tale_ctx_whitespace_id_strict_bool_and_drift"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_track1_vs_track2_segme"
                "ntation_and_optuna_tuning_signals"
            ),
            (
                "tests/test_wave30_post_alert_performance_monitor.py::test_usable_denominator_str"
                "ictly_separate_from_missing_horizon"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_active_positions_track_consis"
                "tency_and_fail_closed_missing_floors"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_empty_missing_and_corrupt_man"
                "ifests_fail_closed_gracefully"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_full_cockpit_snapshot_tracks_"
                "safety_optuna_and_tv_blueprint"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_promotion_gate_nyse_calendar_"
                "zero_preservation_and_fallbacks"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_rule612_subpenny_and_penny_de"
                "legation_plus_redaction_and_risk_tamper"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_side_normalization_buy_sell_s"
                "hort_stop_and_fail_closed_unknown"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_tab5_midpoint_shadow_fail_clo"
                "sed_unavailable_and_w39e_scoreboard"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_tab5_midpoint_shadow_json_duc"
                "kdb_and_corrupt_fail_closed"
            ),
            (
                "tests/test_wave36_post_alert_sota_cockpit.py::test_zero_asserts_ast_hygiene_and_"
                "marimo_notebook_contract"
            ),
            (
                "tests/test_wave38_tv_ta14_and_layout_manifest.py::test_actual_admitted_vs_gated_"
                "target_admission_separation"
            ),
            (
                "tests/test_wave38_tv_ta14_and_layout_manifest.py::test_auditor_catches_pine_regr"
                "essions_fail_closed"
            ),
            (
                "tests/test_wave38_tv_ta14_and_layout_manifest.py::test_pinescript_mcp_077_static"
                "_parse_on_v2_pine"
            ),
            (
                "tests/test_wave38_tv_ta14_and_layout_manifest.py::test_risk_kernel_tamper_blocks"
                "_manifest_and_zero_asserts_in_src"
            ),
            (
                "tests/test_wave38_tv_ta14_and_layout_manifest.py::test_track1_and_track2_layouts"
                "_zero_custom_indicators_and_screener_parity"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_adr0026_cold_import_stays_fre"
                "e_of_hftbacktest_and_pandera"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_causality_plus_1ns_pre_alert_"
                "post_ttl_and_unsorted_rejection"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_duckdb_lockdown_sql_check_con"
                "straints_and_polars_roundtrip"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_hftbacktest_rust_queue_latenc"
                "y_and_subpenny_reconciliation"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_pandera_polars_schema_validat"
                "ion_fail_closed"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_polars_adverse_selection_and_"
                "queue_illusion_summary"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_risk_kernel_sha256_tamper_blo"
                "ck_and_zero_asserts_in_src"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_sealed_holdout_utc_and_americ"
                "a_new_york_boundaries"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_sip_excluded_conditions_and_p"
                "olars_ingestion"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_strict_through_vs_at_or_throu"
                "gh_and_rivn_subpenny_regression"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_track1_passive_blocked_fail_c"
                "losed_and_config_locks"
            ),
            (
                "tests/test_wave39_midpoint_passive_shadow.py::test_track2_rule612_penny_and_subp"
                "enny_midpoint_quantization_and_stops"
            ),
            (
                "tests/test_wave3_cv_e2e_verifier.py::test_cv_e2e_verifier_pass_fail_blocked_and_"
                "zero_cdp"
            ),
            (
                "tests/test_wave3_cv_e2e_verifier.py::test_cv_e2e_verifier_zero_banned_imports_an"
                "d_risk_kernel_immutable"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_append_only_duckdb_led"
                "ger_and_compounding_tuner_promotion_lock"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_compounding_tuner_mono"
                "tonic_objective_no_sign_inversion"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_compounding_tuner_prom"
                "otion_gate_fail_closed_matrix"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_early_rth_time_of_day_"
                "track_routing_and_adv_handling"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_lee_ready_strict_pit_a"
                "nd_bad_quote_rejection"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_post_alert_grader_asof"
                "_horizons_exact_decimal_and_attribution"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_post_alert_grader_temp"
                "oral_wall_and_sealed_holdout_refusal"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_skchange_explicit_back"
                "end_status_no_silent_import_swallow"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_subsecond_ignition_tra"
                "ck_split_chase_reject_nonblocking_mtf_and_rank_parity"
            ),
            (
                "tests/test_wave3_subsecond_and_post_alert_grader.py::test_subsecond_river_adwin_"
                "and_skchange_regime_changepoints"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_audit_paper_tca_quote_covera"
                "ge_duckdb_reproduces_dec16_contract"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_audit_wsl_24x5_alert_ledger_"
                "detects_exact_dec16_pre398_regression"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_audit_wsl_24x5_alert_ledger_"
                "passes_healthy_post398_and_flags_lag_or_holdout"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_build_track2_early_ignition_"
                "shadow_presets_enforces_safety_and_track1_exclusion"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_build_track2_shadow_presets_"
                "rejects_sealed_holdout"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_duckdb_session_lockdown_bloc"
                "ks_external_access_re_enable"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_normalize_tca_causal_quote_p"
                "rovenance_exact_contract"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_p0_1_sealed_holdout_ny_timez"
                "one_overnight_boundary_blocked"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_p0_2_exact_integer_nanosecon"
                "d_no_float53_lookahead_drift"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_p1_1_sqlite_parsed_utc_max_n"
                "egative_lag_and_corrupt_timestamp"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_p1_2_shadow_record_rejects_n"
                "an_inf_impossible_fill_and_track1_cost"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_p1_3_rejects_bool_as_numeric"
                "_and_malformed_scanner_strings"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_reserve_track2_early_ignitio"
                "n_slots_prevents_track1_crowdout"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_scanner_wired_track2_reserva"
                "tion_preserves_smallcap_under_track1_pressure"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_staged_preset_shadow_sidecar"
                "_store_causality_lockdown_and_join"
            ),
            (
                "tests/test_wave41_dec16_live_capture_fixes.py::test_verify_risk_kernel_sha256_ma"
                "tches_immutable_kernel"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_3tier_429_529_402_failover_releas"
                "es_reservations_with_zero_overshoot"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_ambiguous_billed_timeout_settles_"
                "worst_case_and_prevents_budget_overshoot"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_decoupled_fable50_blocks_fable_ab"
                "ove_50_but_allows_opus55_and_fable_below_50"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_direct_key_resolution_names_only_"
                "and_secret_scrubber"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[anthropic/claude-3-7-sonnet]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[anthropic/claude-4-opus]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[anthropic/claude-fable-5-2]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[auto/best-reasoning]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[auto]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[combo/sota-workhorse-auto]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[dva/claude-opus-5-high]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[gemini/gemini-3.8-flash]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[openai/gpt-5.1]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[openai/gpt-6.2-astra]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[sota-adversary-cross-family]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[sota-fast-eval-auto]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_combo_auto_legacy_and"
                "_banked_fable[sota-workhorse-auto]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_hard_blocks_unguarded_neon_headro"
                "om_and_omniroute_policy_breaches"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_malformed_provider_result_settles"
                "_worst_case_with_zero_reservation_leak[bad_result0]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_malformed_provider_result_settles"
                "_worst_case_with_zero_reservation_leak[bad_result1]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_malformed_provider_result_settles"
                "_worst_case_with_zero_reservation_leak[bad_result2]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_malformed_provider_result_settles"
                "_worst_case_with_zero_reservation_leak[not-a-result]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_redacts_query_key_auth_header_and"
                "_custom_configured_env_secrets"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_rejects_silent_gateway_downgrade_"
                "in_model_returned_after_settlement[anthropic/claude-fable-5-2]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_rejects_silent_gateway_downgrade_"
                "in_model_returned_after_settlement[combo/sota-workhorse-auto]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_rejects_silent_gateway_downgrade_"
                "in_model_returned_after_settlement[gemini-3.8-flash]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_rejects_silent_gateway_downgrade_"
                "in_model_returned_after_settlement[sota-workhorse-auto]"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_sparse_direct_keys_preserve_canon"
                "ical_pool_slot_numbers"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_w44b_catalyst_research_eval_zero_"
                "auto_slugs"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_w44b_neon_budget3072_and_anthropi"
                "c_4096_and_flash38_retired"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_w44b_promptfoo_omniroute_direct_e"
                "nv_and_auto_fable_rejection"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_w45c_edgar_neon_5120_thinking_bud"
                "get_and_promptfoo_live_configs_hardened"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_w4_sentinel_standalone_carbon_pr_"
                "review_requires_8192_floor"
            ),
            (
                "tests/test_wave43_banked_api_failover.py::test_zero_asserts_in_failover_module_a"
                "nd_risk_sha_immutable"
            ),
            (
                "tests/test_wave48_turning_point_meta_trend_manifest.py::test_adr0026_cold_import"
                "_and_zero_src_asserts"
            ),
            (
                "tests/test_wave48_turning_point_meta_trend_manifest.py::test_build_turning_point"
                "_manifest_scenarios_regimes_and_rule612_parity"
            ),
            (
                "tests/test_wave48_turning_point_meta_trend_manifest.py::test_exhaustion_reversal"
                "_warn_and_neutral_regimes_never_stage_orders"
            ),
            (
                "tests/test_wave48_turning_point_meta_trend_manifest.py::test_sealed_holdout_utc_"
                "and_et_and_pandera_fail_closed"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_01_forged_summ"
                "ary_same_day_negative_returns_rejected"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_02_model_copy_"
                "config_bypass_and_tampered_pbo_receipt_rejected"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_03_single_45m_"
                "bar_on_60m_horizon_returns_none"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_04_historical_"
                "alert_with_caller_now_utc_refuses_live_get_asset"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_05_entry_sip_q"
                "uote_rejects_non_bool_coercion[easy_to_borrow-true]"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_05_entry_sip_q"
                "uote_rejects_non_bool_coercion[shortable-1_0]"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_05_entry_sip_q"
                "uote_rejects_non_bool_coercion[shortable-1_1]"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_05_entry_sip_q"
                "uote_rejects_non_bool_coercion[ssr_active-0]"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_06_missing_or_"
                "premature_graded_at_and_retrospective_quarantine_blocked"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_07_mixed_class"
                "ification_preserves_chase_and_quarantines_unclassified_losses"
            ),
            (
                "tests/test_wave5_sentinel_r2_adversarial_hardening.py::test_r2_p1_08_duckdb_lega"
                "cy_table_migrates_classification_column_idempotently"
            ),
            (
                "tests/test_wave5_sentinel_tv_jev_pit_hardening.py::test_p1_02_post_alert_perform"
                "ance_monitor_excludes_sealed_holdout_from_optuna_ready"
            ),
            (
                "tests/test_wave5_sentinel_tv_jev_pit_hardening.py::test_p1_03_and_04_grader_empt"
                "y_records_and_hard_threshold_floors"
            ),
            (
                "tests/test_wave5_sentinel_tv_jev_pit_hardening.py::test_p1_05_06_07_optimizer_ca"
                "usal_receipt_no_future_chase_leak_and_full_horizon"
            ),
            (
                "tests/test_wave5_sentinel_tv_jev_pit_hardening.py::test_p1_08_to_13_sip_capture_"
                "simulator_ssr_borrow_bools_cutoff_and_classification"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_01_catalyst_exact_ns_p"
                "it_rejects_plus_1ns_lookahead"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_02_catalyst_sealed_hol"
                "dout_excluded_before_materialization"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_03_rw_withdrawal_requi"
                "res_exact_matching_file_number"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_05_allow_network_false"
                "_never_touches_eightk_items_or_html"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_09_monitor_strips_seal"
                "ed_holdout_market_fields"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_10_and_11_turning_poin"
                "t_clock_and_cross_symbol_isolation"
            ),
            (
                "tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_p1_11_midpoint_shadow_rej"
                "ects_foreign_symbol_prints"
            ),
        ],
        "command": (
            "uv run --frozen --group off-hot-path-llm python -m pytest -p no:xdist -p no:cach"
            "eprovider -q --tb=short --junitxml=.github/test-durations-delta.xml tests/e2e_ca"
            "talyst/test_tier1_happy_path.py::test_t1_f2_04_sec_filing_dates_are_observed_onl"
            "y tests/test_architecture_manifest.py::test_retired_pine_digest_cannot_supply_th"
            "e_new_script tests/test_ast_grep_evals_upstream_guard.py::test_evals_ast_grep_al"
            "lows_pinned_upstreams_and_httpx2 tests/test_ast_grep_evals_upstream_guard.py::te"
            "st_evals_ast_grep_detects_forbidden_patterns tests/test_ast_grep_evals_upstream_"
            "guard.py::test_live_evals_pass_ast_grep_scan tests/test_backtest_node_and_h110.p"
            "y::test_lake_reflection_lock_refuses_second_run_and_releases_on_failure tests/te"
            "st_backtest_node_and_h110.py::test_offline_reflection_atomic_summary_ignores_pre"
            "created_tmp_symlink tests/test_backtest_node_and_h110.py::test_offline_reflectio"
            "n_refuses_shared_state tests/test_backtest_node_and_h110.py::test_reflection_bla"
            "nk_ledger_lines_and_size_change tests/test_catalyst_multi_model_rag.py::test_liv"
            "e_xerj_upsert_384d_refusal_http_404_vs_500_and_bound_recall tests/test_catalyst_"
            "multi_model_rag.py::test_synthesis_adopts_only_safe_positive_score_reflection_an"
            "d_protects_checkpoint tests/test_catalyst_multi_model_rag.py::test_xerj_768d_bou"
            "nd_recall_and_384d_reindex_alias_migration tests/test_catalyst_schedule.py::test"
            "_discovery_extensions_and_unreadable_filing_counts tests/test_catalyst_schedule."
            "py::test_feed_bad_input_is_loud tests/test_catalyst_schedule.py::test_feed_calle"
            "r_errors tests/test_catalyst_schedule.py::test_feed_count_contract tests/test_ca"
            "talyst_schedule.py::test_feed_daily_bar_wall tests/test_catalyst_schedule.py::te"
            "st_feed_filing_clocks_and_items tests/test_catalyst_schedule.py::test_feed_optio"
            "nal_acceptance_and_vintage tests/test_catalyst_schedule.py::test_feed_plan_and_b"
            "ar_instants tests/test_catalyst_schedule.py::test_feed_seal_before_count tests/t"
            "est_catalyst_schedule.py::test_schedule_seal_before_collect tests/test_dual_mach"
            "ine_remote.py::test_remote_profiles_exclude_openclaw_from_default_grants tests/t"
            "est_e2e_1000rpm_ecosystem_resolution.py::test_tier1_f6_mcp_smoke_cli_returns_11_"
            "tools_and_fail_closed tests/test_execution_pyramid_protection.py::test_exit_sdk_"
            "transport_outcomes 'tests/test_execution_pyramid_protection.py::test_partial_ioc"
            "_double_refusal_exits_only_free_inventory[False-False-throttled]' 'tests/test_ex"
            "ecution_pyramid_protection.py::test_partial_ioc_double_refusal_exits_only_free_i"
            "nventory[False-True-throttled]' 'tests/test_execution_pyramid_protection.py::tes"
            "t_partial_ioc_double_refusal_exits_only_free_inventory[True-False-throttled]' 't"
            "ests/test_execution_pyramid_protection.py::test_partial_ioc_double_refusal_exits"
            "_only_free_inventory[True-True-throttled]' tests/test_formal_and_evals.py::test_"
            "catalyst_structured_output tests/test_formal_and_evals.py::test_deterministic_in"
            "spect_scores_require_literal_bound_pass tests/test_hypothesis_stateful_invariant"
            "s.py::TestBankedApiPoolLedgerStateMachine::runTest tests/test_hypothesis_statefu"
            "l_invariants.py::TestDetPreGateAndTvAlertStateMachine::runTest tests/test_hypoth"
            "esis_stateful_invariants.py::TestImmutableRiskKernelStateMachine::runTest tests/"
            "test_item1184_scan_generation.py::test_live_add_evidence tests/test_item1184_sca"
            "n_generation.py::test_live_add_final_check tests/test_item1184_scan_generation.p"
            "y::test_live_cta_resume tests/test_item1184_scan_generation.py::test_live_entry_"
            "status tests/test_item1184_scan_generation.py::test_live_queue_survives_rebuild "
            "tests/test_item1184_scan_generation.py::test_live_restart_claimed_reverse tests/"
            "test_item1184_scan_generation.py::test_live_restart_drops_reverse tests/test_ite"
            "m1184_scan_generation.py::test_live_restart_in_supervisor tests/test_item1184_sc"
            "an_generation.py::test_live_restart_opened_reverse tests/test_item1184_scan_gene"
            "ration.py::test_live_reverse_evidence tests/test_item1184_scan_generation.py::te"
            "st_live_reverse_final_check tests/test_item1184_scan_generation.py::test_live_re"
            "verse_lineage_handoff tests/test_item1184_scan_generation.py::test_live_row_repl"
            "aced_during_sync tests/test_item1184_scan_generation.py::test_live_running_rever"
            "se tests/test_item1184_scan_generation.py::test_live_signal_print tests/test_ite"
            "m1184_scan_generation.py::test_live_startup_needs_both_reads tests/test_item425_"
            "option_a_observability_and_clean_install.py::test_edgar_testmodel_counts_one_req"
            "uest_and_skips_provider_receipt tests/test_item425_option_a_observability_and_cl"
            "ean_install.py::test_promptfoo_mixed_usage_round_trips_and_goes_stale tests/test"
            "_item425_option_a_observability_and_clean_install.py::test_promptfoo_mlflow_fail"
            "ure_reaches_journal_with_suite_counts tests/test_item425_option_a_observability_"
            "and_clean_install.py::test_promptfoo_preflight_refuses_unfunded_runs_and_offline"
            "_never_publishes tests/test_item827_google_meter_and_jobs.py::test_promptfoo_job"
            "_refuses_before_the_google_provider_or_ledger tests/test_item827_promptfoo_googl"
            "e_pool.py::test_google_promptfoo_refuses_proxy_even_with_fallback_disabled tests"
            "/test_item827_promptfoo_google_pool.py::test_thinking_tokens_are_counted_as_outp"
            "ut tests/test_item827_promptfoo_google_pool.py::test_unknown_usage_is_not_zero t"
            "ests/test_item835_exit_ladder_reads.py::test_supervise_rest_keepalive_fallback_o"
            "pt_in_drives_guard_deterministically tests/test_item851_trim_close.py::test_fund"
            "ed_restart_above_peak_trigger tests/test_item851_trim_close.py::test_funded_rest"
            "art_closed_reverse tests/test_item851_trim_close.py::test_funded_restart_new_fli"
            "p tests/test_item851_trim_close.py::test_funded_restart_rebuild tests/test_item8"
            "51_trim_close.py::test_funded_reverse_origin_on_handoff tests/test_item851_trim_"
            "close.py::test_funded_reverse_rebuild tests/test_item851_trim_close.py::test_fun"
            "ded_unreadable_reverse_state tests/test_item851_trim_close.py::test_live_restart"
            "_after_read_fault tests/test_item851_trim_close.py::test_live_restart_boundaries"
            " tests/test_item851_trim_close.py::test_live_restart_print_after_recovery tests/"
            "test_item960_pending_entry.py::test_another_sale_waits_for_the_lost_one tests/te"
            "st_item960_pending_entry.py::test_answers_in_time_change_nothing tests/test_item"
            "960_pending_entry.py::test_any_single_request_may_run_into_its_limit tests/test_"
            "item960_pending_entry.py::test_cancel_of_a_late_order_takes_a_slot tests/test_it"
            "em960_pending_entry.py::test_cancel_of_a_leg_that_is_not_carried_out tests/test_"
            "item960_pending_entry.py::test_cancel_of_a_stop_leg_that_gets_no_slot tests/test"
            "_item960_pending_entry.py::test_cancel_that_fails_ends_nothing_else tests/test_i"
            "tem960_pending_entry.py::test_cancel_that_is_not_carried_out_yet tests/test_item"
            "960_pending_entry.py::test_candidate_in_a_blocked_name_costs_no_request tests/te"
            "st_item960_pending_entry.py::test_clock_of_the_next_position_begins_anew tests/t"
            "est_item960_pending_entry.py::test_closed_entry_is_looked_up_each_minute_and_the"
            "n_more_rarely tests/test_item960_pending_entry.py::test_closed_guard_explains_no"
            "thing tests/test_item960_pending_entry.py::test_closing_order_that_arrives_after"
            "_the_position tests/test_item960_pending_entry.py::test_earlier_replacement_does"
            "_not_answer_another_request tests/test_item960_pending_entry.py::test_ended_stop"
            "_with_a_random_id_is_not_sent_again tests/test_item960_pending_entry.py::test_en"
            "try_from_the_open_orders_is_read_by_its_number tests/test_item960_pending_entry."
            "py::test_entry_is_watched_for_its_time_in_force tests/test_item960_pending_entry"
            ".py::test_entry_of_a_process_that_ended_while_it_waited tests/test_item960_pendi"
            "ng_entry.py::test_entry_that_closes_a_position_exactly tests/test_item960_pendin"
            "g_entry.py::test_entry_that_filled_and_was_sold_between_two_passes tests/test_it"
            "em960_pending_entry.py::test_entry_that_is_found_beside_shares_of_somebody_else "
            "tests/test_item960_pending_entry.py::test_entry_that_is_in_the_open_orders_later"
            " tests/test_item960_pending_entry.py::test_entry_that_is_still_open_frees_no_nam"
            "e tests/test_item960_pending_entry.py::test_entry_that_never_filled_beside_a_pos"
            "ition_opened_by_hand tests/test_item960_pending_entry.py::test_entry_that_never_"
            "filled_hands_the_shares_over tests/test_item960_pending_entry.py::test_entry_tha"
            "t_the_broker_does_not_have tests/test_item960_pending_entry.py::test_entry_that_"
            "turns_up_after_all tests/test_item960_pending_entry.py::test_entry_that_waits_wi"
            "thout_shares tests/test_item960_pending_entry.py::test_every_client_has_the_limi"
            "ts tests/test_item960_pending_entry.py::test_every_order_has_an_id_of_our_own te"
            "sts/test_item960_pending_entry.py::test_every_way_to_save_a_row_keeps_its_lost_o"
            "rders tests/test_item960_pending_entry.py::test_exit_after_a_lost_partial_sale t"
            "ests/test_item960_pending_entry.py::test_exit_after_a_restart_waits_for_a_lost_p"
            "artial_sale tests/test_item960_pending_entry.py::test_exit_does_not_wait_for_a_l"
            "ost_stop tests/test_item960_pending_entry.py::test_exit_looks_at_the_position_it"
            "_sells tests/test_item960_pending_entry.py::test_exit_of_a_row_from_an_older_pro"
            "gram tests/test_item960_pending_entry.py::test_exit_that_arrived_is_not_sent_aga"
            "in tests/test_item960_pending_entry.py::test_exit_that_did_not_arrive_goes_again"
            "_under_its_id tests/test_item960_pending_entry.py::test_exit_that_the_broker_ref"
            "uses_for_an_order_in_its_way tests/test_item960_pending_entry.py::test_exit_wait"
            "s_a_second_at_most_for_a_read_that_was_not_sent tests/test_item960_pending_entry"
            ".py::test_fault_ends_with_its_position tests/test_item960_pending_entry.py::test"
            "_first_stop_after_a_restart_that_has_to_wait tests/test_item960_pending_entry.py"
            "::test_first_stop_after_a_restart_when_the_id_is_taken tests/test_item960_pendin"
            "g_entry.py::test_full_sale_after_a_lost_partial_one tests/test_item960_pending_e"
            "ntry.py::test_job_with_its_own_limits_keeps_them tests/test_item960_pending_entr"
            "y.py::test_late_fill_is_an_alert_in_the_status tests/test_item960_pending_entry."
            "py::test_late_fill_seen_long_before_its_shares_have_a_guard tests/test_item960_p"
            "ending_entry.py::test_late_fill_that_one_read_shows_before_the_other tests/test_"
            "item960_pending_entry.py::test_late_fill_waits_for_a_position_that_can_be_read t"
            "ests/test_item960_pending_entry.py::test_late_fill_whose_shares_never_get_a_guar"
            "d tests/test_item960_pending_entry.py::test_late_orders_in_a_name_that_is_held_a"
            "gain tests/test_item960_pending_entry.py::test_late_sale_that_works_for_its_own_"
            "position tests/test_item960_pending_entry.py::test_late_stop_of_held_shares_stay"
            "s_without_a_guard tests/test_item960_pending_entry.py::test_late_write_goes_to_t"
            "he_row_of_the_order tests/test_item960_pending_entry.py::test_ledger_error_ends_"
            "nothing_else tests/test_item960_pending_entry.py::test_ledger_error_holds_no_can"
            "cel_back tests/test_item960_pending_entry.py::test_ledger_error_is_no_silence te"
            "sts/test_item960_pending_entry.py::test_ledger_that_is_held_for_a_minute tests/t"
            "est_item960_pending_entry.py::test_leg_counts_towards_the_three_of_a_pass tests/"
            "test_item960_pending_entry.py::test_leg_on_its_way_out_is_not_cancelled_again te"
            "sts/test_item960_pending_entry.py::test_leg_that_the_open_orders_leave_out tests"
            "/test_item960_pending_entry.py::test_level_of_a_short_beside_a_late_buy_is_watch"
            "ed tests/test_item960_pending_entry.py::test_listed_entry_is_not_given_up tests/"
            "test_item960_pending_entry.py::test_live_opens_no_row_again tests/test_item960_p"
            "ending_entry.py::test_live_sends_no_entry_in_that_name_for_a_day tests/test_item"
            "960_pending_entry.py::test_look_up_after_a_lost_order_is_always_sent tests/test_"
            "item960_pending_entry.py::test_look_up_that_is_refused_lets_the_others_pass test"
            "s/test_item960_pending_entry.py::test_look_up_without_a_slot_is_no_answer tests/"
            "test_item960_pending_entry.py::test_look_ups_for_a_position_of_somebody_else tes"
            "ts/test_item960_pending_entry.py::test_look_ups_of_a_lost_order tests/test_item9"
            "60_pending_entry.py::test_look_ups_of_one_pass_have_a_limit tests/test_item960_p"
            "ending_entry.py::test_lost_cancel_is_read_back tests/test_item960_pending_entry."
            "py::test_lost_cancel_of_the_stop_before_an_exit tests/test_item960_pending_entry"
            ".py::test_lost_entry tests/test_item960_pending_entry.py::test_lost_entry_arrive"
            "s_beside_a_position_opened_by_hand tests/test_item960_pending_entry.py::test_los"
            "t_entry_that_fills_into_a_later_position tests/test_item960_pending_entry.py::te"
            "st_lost_entry_without_a_record tests/test_item960_pending_entry.py::test_lost_fi"
            "rst_stop tests/test_item960_pending_entry.py::test_lost_full_sale_and_the_next_p"
            "rice tests/test_item960_pending_entry.py::test_lost_full_sale_at_the_close tests"
            "/test_item960_pending_entry.py::test_lost_full_sale_goes_again_for_what_is_still"
            "_held tests/test_item960_pending_entry.py::test_lost_partial_sale_and_the_next_p"
            "asses tests/test_item960_pending_entry.py::test_lost_raise_of_a_stop tests/test_"
            "item960_pending_entry.py::test_lost_replacement_is_looked_up_under_both_ids test"
            "s/test_item960_pending_entry.py::test_lost_replacement_of_a_waiting_entry tests/"
            "test_item960_pending_entry.py::test_lost_resize_of_a_trailing_stop tests/test_it"
            "em960_pending_entry.py::test_lost_stop_blocks_no_name_for_a_day tests/test_item9"
            "60_pending_entry.py::test_name_is_blocked_until_the_first_clear_answer tests/tes"
            "t_item960_pending_entry.py::test_new_guard_of_a_row_takes_no_shares_of_somebody_"
            "else tests/test_item960_pending_entry.py::test_next_try_of_an_exit_has_the_curre"
            "nt_price tests/test_item960_pending_entry.py::test_no_end_of_day_sale_of_a_posit"
            "ion_that_is_not_the_entrys tests/test_item960_pending_entry.py::test_no_other_sa"
            "le_while_a_full_one_gets_no_answer tests/test_item960_pending_entry.py::test_not"
            "hing_is_asked_in_normal_running tests/test_item960_pending_entry.py::test_number"
            "_that_the_broker_forgets_holds_no_exit_back tests/test_item960_pending_entry.py:"
            ":test_old_fill_is_not_said_of_the_next_position tests/test_item960_pending_entry"
            ".py::test_one_broken_lane_ends_only_its_own_step tests/test_item960_pending_entr"
            "y.py::test_one_exit_keeps_its_ids tests/test_item960_pending_entry.py::test_only"
            "_a_failed_connect_is_a_clear_not_sent tests/test_item960_pending_entry.py::test_"
            "only_a_missing_one_opens_again tests/test_item960_pending_entry.py::test_open_or"
            "der_of_the_owner_keeps_a_stop_away tests/test_item960_pending_entry.py::test_ord"
            "er_that_a_refusal_names tests/test_item960_pending_entry.py::test_outage_does_no"
            "t_shorten_the_minute tests/test_item960_pending_entry.py::test_position_of_anoth"
            "er_account_is_left_alone tests/test_item960_pending_entry.py::test_position_of_s"
            "omebody_else_is_not_the_lost_entry tests/test_item960_pending_entry.py::test_pos"
            "ition_opened_by_hand_beside_a_lost_entry tests/test_item960_pending_entry.py::te"
            "st_position_that_cannot_be_read_is_not_a_flat_one tests/test_item960_pending_ent"
            "ry.py::test_position_that_cannot_be_the_lost_entry tests/test_item960_pending_en"
            "try.py::test_position_that_grew_beyond_the_entry tests/test_item960_pending_entr"
            "y.py::test_positions_behind_the_look_up tests/test_item960_pending_entry.py::tes"
            "t_price_of_another_name_waits_for_one_limit tests/test_item960_pending_entry.py:"
            ":test_process_that_ends_while_it_waits_for_a_first_stop tests/test_item960_pendi"
            "ng_entry.py::test_quote_client_of_the_scanner_gets_the_limits tests/test_item960"
            "_pending_entry.py::test_quote_client_of_the_scanner_sends_a_request_once tests/t"
            "est_item960_pending_entry.py::test_reads_after_a_silent_one_fail_at_once tests/t"
            "est_item960_pending_entry.py::test_rebuild_keeps_the_id_of_the_first_stop_used t"
            "ests/test_item960_pending_entry.py::test_record_without_its_time_of_sending_bloc"
            "ks_too tests/test_item960_pending_entry.py::test_refused_duplicate_is_the_order_"
            "itself tests/test_item960_pending_entry.py::test_replaced_leg_has_ended tests/te"
            "st_item960_pending_entry.py::test_request_that_sets_no_limit_gets_one tests/test"
            "_item960_pending_entry.py::test_request_with_its_own_limit_is_left_alone tests/t"
            "est_item960_pending_entry.py::test_request_without_an_answer_is_followed_by_none"
            "_for_ten_seconds tests/test_item960_pending_entry.py::test_restart_in_the_middle"
            "_of_an_exit tests/test_item960_pending_entry.py::test_restart_while_an_exit_is_u"
            "nknown tests/test_item960_pending_entry.py::test_row_that_opened_again_ends_with"
            "_its_exit tests/test_item960_pending_entry.py::test_row_that_opens_again_has_a_m"
            "inute tests/test_item960_pending_entry.py::test_sale_that_arrives_as_the_stop_en"
            "ds_the_position tests/test_item960_pending_entry.py::test_scan_of_a_blocked_name"
            "_ends_at_its_lock tests/test_item960_pending_entry.py::test_settled_order_does_n"
            "ot_hold_back_the_next_position tests/test_item960_pending_entry.py::test_shares_"
            "of_a_row_that_was_never_closed_stay_its_own tests/test_item960_pending_entry.py:"
            ":test_shares_of_an_entry_that_is_not_shown_can_be_sold tests/test_item960_pendin"
            "g_entry.py::test_shares_of_such_an_entry_are_not_read_at_every_price tests/test_"
            "item960_pending_entry.py::test_shares_of_the_entry_that_are_gone_were_sold tests"
            "/test_item960_pending_entry.py::test_shares_start_the_sixty_seconds_again tests/"
            "test_item960_pending_entry.py::test_shares_that_appear_beyond_their_stop tests/t"
            "est_item960_pending_entry.py::test_shares_that_are_sold_before_a_pass_saw_them t"
            "ests/test_item960_pending_entry.py::test_shares_without_cover_are_asked_for_firs"
            "t tests/test_item960_pending_entry.py::test_silence_about_a_partial_sale_ends_af"
            "ter_ten_seconds tests/test_item960_pending_entry.py::test_silent_request_of_one_"
            "account_ends_only_its_own_step tests/test_item960_pending_entry.py::test_single_"
            "read_waits_for_its_turn tests/test_item960_pending_entry.py::test_sixty_seconds_"
            "of_clear_readings tests/test_item960_pending_entry.py::test_start_looks_up_what_"
            "the_last_process_gave_up tests/test_item960_pending_entry.py::test_start_with_a_"
            "lost_order_of_last_year tests/test_item960_pending_entry.py::test_stop_comes_soo"
            "n_after_the_broker_shows_the_entry tests/test_item960_pending_entry.py::test_sto"
            "p_fills_while_its_replacement_is_unknown tests/test_item960_pending_entry.py::te"
            "st_stop_leg_without_a_position tests/test_item960_pending_entry.py::test_stop_of"
            "_such_an_entry_goes_and_the_price_runs_through tests/test_item960_pending_entry."
            "py::test_stop_that_fills_just_after_the_position_ended tests/test_item960_pendin"
            "g_entry.py::test_ten_seconds_begin_when_the_request_has_run_into_its_limit tests"
            "/test_item960_pending_entry.py::test_ten_seconds_of_the_test_clock_are_ten_secon"
            "ds tests/test_item960_pending_entry.py::test_throttled_entry_frees_its_name test"
            "s/test_item960_pending_entry.py::test_throttled_entry_waits_for_the_next_scan te"
            "sts/test_item960_pending_entry.py::test_throttled_stop_is_not_sent_again_in_the_"
            "same_pass tests/test_item960_pending_entry.py::test_ticket_asks_the_ledger_for_a"
            "_blocked_name tests/test_item960_pending_entry.py::test_time_counts_from_the_las"
            "t_try_of_the_library tests/test_item960_pending_entry.py::test_trade_needs_both_"
            "fills tests/test_item960_pending_entry.py::test_trim_after_a_lost_smaller_stop t"
            "ests/test_item960_pending_entry.py::test_two_lost_legs_of_a_reverse tests/test_i"
            "tem960_pending_entry.py::test_two_stops_are_left_alone tests/test_item960_pendin"
            "g_entry.py::test_two_stops_come_to_one_price tests/test_item960_pending_entry.py"
            "::test_waiting_entry_does_not_step_back tests/test_item960_pending_entry.py::tes"
            "t_what_can_be_the_shares_of_an_entry tests/test_mcp_server.py::test_fastmcp_regi"
            "stry_all_11_tools_and_dispatch tests/test_mcp_server.py::test_manifests_ranking "
            "tests/test_mcp_server.py::test_mcp_watchlist_tv_sync tests/test_mcp_server.py::t"
            "est_read_only_stdio_omits_the_stager_server_side tests/test_mcp_server.py::test_"
            "readonly_entry_registers_exactly_two_tools_and_keeps_eleven_stdio tests/test_pro"
            "mpt_cache_bank.py::test_dspy_gepa_bounded_sources_and_operational_timestamps tes"
            "ts/test_prompt_cache_bank.py::test_paid_dspy_builder_absent_and_fable_plan_refus"
            "ed tests/test_promptfoo_live.py::test_promptfoo_refuses_live_anthropic_and_check"
            "s_offline_budget_and_mlflow tests/test_promptfoo_live.py::test_w44b_catalyst_res"
            "earch_eval_zero_auto_slugs tests/test_promptfoo_live.py::test_w44b_neon_budget30"
            "72_and_anthropic_4096_and_flash38_retired tests/test_promptfoo_live.py::test_w44"
            "b_promptfoo_omniroute_direct_env_and_auto_fable_rejection tests/test_promptfoo_l"
            "ive.py::test_w45c_edgar_neon_5120_thinking_budget_and_promptfoo_live_configs_har"
            "dened tests/test_provenance_and_ducklake.py::test_lake_rescores_after_another_st"
            "udy_appends tests/test_tv_pine_v6_and_bridge.py::test_pure_upstream_pine_delegat"
            "es_rule612_math_to_immutable_risk_kernel tests/test_tv_pine_v6_and_bridge.py::te"
            "st_pure_upstream_pine_v6_companion_contract_loc_plots_and_alerts tests/test_tv_p"
            "ublisher_contracts.py::test_fixture_payloads_validate_and_fail_closed_under_json"
            "schema tests/test_tv_publisher_contracts.py::test_governed_schemas_are_valid_dra"
            "ft_2020_12_with_model_parity tests/test_tv_publisher_contracts.py::test_nested_n"
            "ullability_drift_is_rejected_by_shape_parity tests/test_tv_publisher_integration"
            ".py::test_publisher_has_no_decision11_intake tests/test_w38_omniroute_13key_fram"
            "ework_wiring.py::test_dspy_direct_google_plan_enforces_key_and_endpoint_isolatio"
            "n tests/test_w38_omniroute_13key_framework_wiring.py::test_dspy_omniroute_offlin"
            "e_plan_validates_three_families tests/test_w38_omniroute_13key_framework_wiring."
            "py::test_dspy_refuses_live_endpoints_without_probing_any_port tests/test_w40_pos"
            "t429_catalyst_omniroute_and_neon8192.py::test_catalyst_refuses_live_reflection_a"
            "nd_reports_offline_evidence_for_three_families tests/test_w40_post429_catalyst_o"
            "mniroute_and_neon8192.py::test_legacy_transport_refused_and_offline_iterable_mod"
            "els_keep_api_base tests/test_w40_post429_catalyst_omniroute_and_neon8192.py::tes"
            "t_three_family_catalog_validates_plans_without_paid_lm_builders tests/test_w42_t"
            "iers_review_policy.py::test_dspy_cache_ttl_rejects_opaque_nested_and_cyclic_sett"
            "ings tests/test_w42_tiers_review_policy.py::test_dspy_review_limits_and_effort t"
            "ests/test_w42_tiers_review_policy.py::test_retained_decimal_meter_token_guards_a"
            "nd_ast_hygiene tests/test_w50_p1_residuals_and_live_catalog.py::test_gap_omni_1_"
            "fable_max_is_refused_without_a_paid_builder tests/test_w58_cache_floor_promptfoo"
            "_and_dspy_guards.py::test_google_dspy_has_no_live_builder_or_budget_callback tes"
            "ts/test_w61_pine_isticks_guard.py::test_display_alerts_require_confirmed_bars te"
            "sts/test_w61_pine_isticks_guard.py::test_w61_pine_isticks_guards_request_volume_"
            "delta_and_request_security tests/test_w61_pine_isticks_guard.py::test_w61_timefr"
            "ame_matrix_1t_1s_1m_5m_1d_and_tick_htf_inputs tests/test_w63_zero_self_invention"
            "_provenance_gate.py::test_w63_constitutional_agents_md_and_review_md_codify_prov"
            "enance_law tests/test_w63_zero_self_invention_provenance_gate.py::test_w63_live_"
            "repo_zero_self_invention_provenance_gate_passes tests/test_w63_zero_self_inventi"
            "on_provenance_gate.py::test_w63_negative_debt_register_cap_overflow_and_new_unma"
            "pped_runner_fail_gate tests/test_w63_zero_self_invention_provenance_gate.py::tes"
            "t_w63_negative_firewalled_pr_review_frameworks_blocked_in_deps tests/test_w63_ze"
            "ro_self_invention_provenance_gate.py::test_w63_negative_invalid_how_own_logic_an"
            "d_missing_adr_fail_gate tests/test_w63_zero_self_invention_provenance_gate.py::t"
            "est_w63_negative_unmapped_synthetic_file_fails_gate tests/test_w63_zero_self_inv"
            "ention_provenance_gate.py::test_w7_r6_p1_5_executable_init_py_rhs_and_annotation"
            "_cannot_bypass_provenance tests/test_w63_zero_self_invention_provenance_gate.py:"
            ":test_w7_r6_p1_6_non_ascii_and_quoted_tracked_paths_discovered_via_nul_delimited"
            "_git tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r6_p1_7_pr_r"
            "eview_firewall_blocks_build_system_requires_and_workflow_run_steps tests/test_w6"
            "3_zero_self_invention_provenance_gate.py::test_w7_r6_p2_5_base_debt_register_ret"
            "rieval_failure_fails_closed tests/test_w63_zero_self_invention_provenance_gate.p"
            "y::test_w7_r7_p1_d_boilerplate_init_blocks_arbitrary_subscripts_and_shadowed_typ"
            "ing tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r7_p1_e_workf"
            "low_run_firewall_does_not_truncate_at_quoted_hash tests/test_w63_zero_self_inven"
            "tion_provenance_gate.py::test_w7_r7_p2_c_git_ls_files_raw_bytes_preserves_cr_vs_"
            "lf_paths tests/test_w63_zero_self_invention_provenance_gate.py::test_w7_r8_p1_03"
            "_unquoted_cmdsub_hash_suffix_does_not_hide_pr_agent tests/test_w89_upstream_disc"
            "overy_and_promotion_sota.py::TestLivePromotionStateMachine::runTest tests/test_w"
            "89_upstream_discovery_and_promotion_sota.py::test_compute_causal_market_regime_p"
            "refix_non_lookahead tests/test_w89_upstream_discovery_and_promotion_sota.py::tes"
            "t_detect_skchange_regime_anomalies_rejects_bad_inputs tests/test_w89_upstream_di"
            "scovery_and_promotion_sota.py::test_detect_skchange_regime_anomalies_stationary_"
            "and_shift tests/test_w89_upstream_discovery_and_promotion_sota.py::test_discover"
            "y_bar_schema_and_causal_validation_pass tests/test_w89_upstream_discovery_and_pr"
            "omotion_sota.py::test_discovery_validate_causal_bars_rejects_invalid_frames test"
            "s/test_w89_upstream_discovery_and_promotion_sota.py::test_live_promotion_paper_t"
            "o_promoted_to_demoted_liveness tests/test_w89_upstream_discovery_and_promotion_s"
            "ota.py::test_river_adwin_detects_step_shift_and_ignores_stationary tests/test_w8"
            "9_upstream_discovery_and_promotion_sota.py::test_ruptures_pelt_threshold_parity_"
            "short_and_shifted tests/test_wave24_b29a_regressions.py::test_f2_legacy_funded_r"
            "eplay_refuses_missing_run_id tests/test_wave24_b29a_regressions.py::test_f4_prom"
            "ptfoo_dry_run_prices_boundary_without_dispatch tests/test_wave24_frontier_meteri"
            "ng_edgar_rag.py::test_edgar_daily_limit_and_promptfoo_http_guard_prevent_dispatc"
            "h tests/test_wave24_frontier_metering_edgar_rag.py::test_pinned_pricing_cannot_b"
            "e_overridden tests/test_wave24_frontier_metering_edgar_rag.py::test_projected_sp"
            "end_rejects_invalid_token_counts tests/test_wave27_banked_api_sota_workloads.py:"
            ":test_fable_is_prohibited_regardless_of_utilization tests/test_wave27_banked_api"
            "_sota_workloads.py::test_launch_template_must_bind_its_target_and_required_argum"
            "ents tests/test_wave27_banked_api_sota_workloads.py::test_w115_p2_shared_credit_"
            "ceiling_fails_closed_in_both_orders tests/test_wave27_lane_upstream_wiring.py::t"
            "est_lane_upstream_contract_jsonschema_rejects_governance_drift tests/test_wave27"
            "_lane_upstream_wiring.py::test_lane_upstream_contract_passes_draft_2020_12_jsons"
            "chema tests/test_wave37_unified_diff_eval_corpus.py::test_w4_sentinel_standalone"
            "_carbon_pr_review_requires_8192_floor tests/test_wave38_tv_ta14_and_layout_manif"
            "est.py::test_retired_tv_surfaces_are_absent tests/test_wave3_subsecond_and_post_"
            "alert_grader.py::test_rule_612_stops_and_risk_kernel_digest tests/test_wave6_sen"
            "tinel_r1_12_p1_closure.py::test_w6_r2_p1_01_schedule_and_space_iso_preserve_exac"
            "t_ns tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r2_p1_02_pushdown_bl"
            "ocks_oct6_acceptance_and_schedule_before_collect tests/test_wave6_sentinel_r1_12"
            "_p1_closure.py::test_w6_r2_p1_04_shared_accession_dilution_veto_is_order_invaria"
            "nt tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r2_p1_08_convergence_g"
            "ate_blocks_annassign_annotation_bypass tests/test_wave6_sentinel_r1_12_p1_closur"
            "e.py::test_w6_r3_iso_comma_fractional_ns_and_lowercase_t_reject_lookahead tests/"
            "test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r3_pushdown_blocks_lowercase_t_"
            "and_unparseable_nonempty_before_collect tests/test_wave6_sentinel_r1_12_p1_closu"
            "re.py::test_w6_r4_p1_04_and_p2_01_malformed_double_colon_and_whitespace_never_co"
            "llect tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w6_r4_p2_02_hour_only_"
            "iso_offset_parses_exact_ns_python_and_polars tests/test_wave6_sentinel_r1_12_p1_"
            "closure.py::test_w7_r10_p2_01_load_sec_catalyst_schedule_preserves_exact_ns_acce"
            "ptance tests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r5_p1_02_polars_te"
            "n_digit_trailing_zero_s3_still_blocks tests/test_wave6_sentinel_r1_12_p1_closure"
            ".py::test_w7_r5_p1_03_minute_precision_iso_parses_in_python_and_blocks_s3 tests/"
            "test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r5_p1_04_non_ascii_unicode_digi"
            "ts_rejected_python_and_polars tests/test_wave6_sentinel_r1_12_p1_closure.py::tes"
            "t_w7_r5_p1_05_and_06_polars_rejects_leap_second_and_ns_overflow_years tests/test"
            "_wave6_sentinel_r1_12_p1_closure.py::test_w7_r6_p1_01_sec14_dst_gap_and_ambiguou"
            "s_fallback_fail_closed_python_and_polars tests/test_wave6_sentinel_r1_12_p1_clos"
            "ure.py::test_w7_r6_p2_01_polars_clamps_typed_datetime_and_pre_epoch_utc_window t"
            "ests/test_wave6_sentinel_r1_12_p1_closure.py::test_w7_r8_p2_01_uint64_oversized_"
            "known_at_ns_parquet_does_not_crash"
        ),
        "junit_xml_path": ".github/test-durations-delta.xml",
        "junit_xml_sha256": "f153355fdcd417fd243cbf596d6701cf911b2335154883198e0ffa8d0f9a1a95",
        "delta_pairs_sha256": "d47be8958d882f8a22edeb5ee5ac9a9272bfb7424742a1fd27aef69d79e0b771",
    },
    "pair_count": 12028,
    "pairs_sha256": "810b63d6f2d2a48f12945ece197c077c6c5dd90e44b08181a0579dffe10e9362",
    "provenance_sha256": "ea6fc18921a83200c9805076c808c447c14fedd8d3b95dad33dc7c1eeb8f01df",
}


def _canonicalize_duration_float(value: object, label: str) -> float:
    """Validate finite non-negative duration with canonical <=6-decimal float precision."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Invalid duration type for {label}: expected float, got {type(value).__name__}"
        )
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(
            f"Invalid duration value for {label}: expected finite non-negative, got {value!r}"
        )
    if fval == 0.0:
        fval = 0.0
    if fval != round(fval, 6):
        raise ValueError(
            f"Non-canonical sub-microsecond precision rejected for {label}: "
            f"{fval!r} != {round(fval, 6)!r}"
        )
    return fval


def _validate_test_durations_schema(raw: object) -> dict[str, float]:
    """Validate .test_durations is a non-empty dict[full_node_id, canonical_6dp_float]."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(".test_durations must be a non-empty JSON object")
    validated: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key or key != key.strip():
            raise ValueError(f"Invalid .test_durations key (must be non-empty str): {key!r}")
        file_part, sep, test_part = key.partition("::")
        if not sep or not file_part.startswith("tests/") or not file_part.endswith(".py"):
            raise ValueError(f"Invalid .test_durations full node_id key: {key!r}")
        if not test_part.strip():
            raise ValueError(f"Invalid .test_durations node_id missing test target: {key!r}")
        validated[key] = _canonicalize_duration_float(value, repr(key))
    return validated


def _compute_test_durations_pairs_sha256(durations: dict[str, float]) -> str:
    """Compute canonical SHA-256 over sorted (node_id, exact repr(float)) pairs."""
    digest = hashlib.sha256()
    for node_id in sorted(durations):
        fval = float(durations[node_id])
        if fval == 0.0:
            fval = 0.0
        digest.update(f"{node_id}\0{fval!r}\n".encode())
    return digest.hexdigest()


def _resolve_repo_relative_xml_path(repo_root: Path, raw_path: object) -> Path:
    """Resolve a Mode B repo-relative JUnit XML path strictly inside repo_root."""
    if not isinstance(raw_path, str) or not raw_path.strip() or raw_path != raw_path.strip():
        raise ValueError(f"Invalid Mode B junit_xml_path: {raw_path!r}")
    if "\\" in raw_path or raw_path.startswith("/") or not raw_path.endswith(".xml"):
        raise ValueError(
            f"Mode B junit_xml_path must be a relative POSIX .xml path, got {raw_path!r}"
        )
    rel = Path(raw_path)
    if rel.is_absolute() or ".." in rel.parts or any(part in ("", ".") for part in rel.parts):
        raise ValueError(f"Unsafe Mode B junit_xml_path traversal rejected: {raw_path!r}")
    root_resolved = repo_root.resolve()
    candidate = repo_root / rel
    if candidate.is_symlink():
        raise ValueError(f"Symlink Mode B junit_xml_path rejected: {raw_path!r}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise ValueError(f"Mode B junit_xml_path escapes repo_root: {raw_path!r}")
    return resolved


def _compute_provenance_sha256(provenance: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over a provenance receipt excluding provenance_sha256."""
    body = {k: v for k, v in provenance.items() if k != "provenance_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _seal_provenance_receipt(provenance: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of provenance with provenance_sha256 recomputed."""
    sealed = copy.deepcopy(provenance)
    sealed["provenance_sha256"] = _compute_provenance_sha256(sealed)
    return sealed


def _parse_utc_timestamp(raw: object, field_name: str, *, now_utc: datetime) -> datetime:
    """Parse strict ISO-8601 UTC timestamp and enforce freshness and non-future bounds."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid {field_name}: expected ISO-8601 UTC string, got {raw!r}")
    text = raw.strip()
    if not (text.endswith("Z") or text.endswith("+00:00")):
        raise ValueError(f"Invalid {field_name}: must be UTC (Z or +00:00), got {raw!r}")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Unparseable {field_name}: {raw!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"Timezone-naive {field_name}: {raw!r}")
    parsed_utc = parsed.astimezone(UTC)
    max_future = now_utc + timedelta(seconds=TEST_DURATIONS_MAX_FUTURE_SKEW_SECONDS)
    if parsed_utc > max_future:
        raise ValueError(
            f"Future {field_name} rejected: {parsed_utc.isoformat()} > {max_future.isoformat()}"
        )
    min_fresh = now_utc - timedelta(days=TEST_DURATIONS_MAX_AGE_DAYS)
    if parsed_utc < min_fresh:
        raise ValueError(
            f"Stale {field_name} rejected: {parsed_utc.isoformat()} < {min_fresh.isoformat()}"
        )
    return parsed_utc


def _build_junit_node_id_map(node_ids: set[str]) -> dict[tuple[str, str], str]:
    """Map JUnit (classname, name) pairs to exact full pytest node_ids."""
    mapping: dict[tuple[str, str], str] = {}
    for nid in sorted(node_ids):
        parts = nid.split("::")
        mod = parts[0].removesuffix(".py").replace("/", ".")
        key = (mod, parts[1]) if len(parts) == 2 else (f"{mod}.{'.'.join(parts[1:-1])}", parts[-1])
        if key in mapping:
            raise ValueError(f"Ambiguous JUnit (classname, name) collision for {key!r}")
        mapping[key] = nid
    return mapping


def _extract_durations_from_junit_xml(
    xml_bytes: bytes,
    node_ids: set[str],
    *,
    require_all_passed: bool = False,
) -> dict[str, float]:
    """Extract full-node_id durations from a JUnit XML document with XXE rejection."""
    if not xml_bytes or not xml_bytes.strip():
        raise ValueError("Empty JUnit XML document rejected")
    if b"<!DOCTYPE" in xml_bytes or b"<!ENTITY" in xml_bytes:
        raise ValueError("Unsafe DTD/ENTITY declaration rejected in JUnit XML")
    root = ET.fromstring(xml_bytes)  # noqa: S314
    if require_all_passed:
        suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
        if not suites:
            raise ValueError("Mode B delta JUnit XML missing <testsuite> element")
        for suite in suites:
            for attr in ("failures", "errors"):
                raw_cnt = suite.attrib.get(attr, "0")
                if int(raw_cnt) != 0:
                    raise ValueError(f"Mode B delta JUnit XML requires {attr}==0, got {raw_cnt!r}")
    key_map = _build_junit_node_id_map(node_ids)
    extracted: dict[str, float] = {}
    for tc in root.iter("testcase"):
        cls = tc.attrib.get("classname", "")
        name = tc.attrib.get("name", "")
        if cls == "":
            if require_all_passed:
                raise ValueError(f"Mode B delta JUnit XML contains unclassed testcase {name!r}")
            continue
        key = (cls, name)
        if key not in key_map:
            raise ValueError(f"Unmatched JUnit testcase identity: classname={cls!r} name={name!r}")
        nid = key_map[key]
        if nid in extracted:
            raise ValueError(f"Duplicate JUnit testcase identity: {nid!r}")
        if require_all_passed:
            for bad_tag in ("failure", "error", "skipped"):
                if tc.find(bad_tag) is not None:
                    raise ValueError(
                        f"Mode B delta JUnit testcase {nid!r} must pass (found <{bad_tag}>)"
                    )
        raw_time = tc.attrib.get("time")
        if raw_time is None:
            raise ValueError(f"Missing time attribute for JUnit testcase {nid!r}")
        extracted[nid] = _canonicalize_duration_float(float(raw_time), f"JUnit {nid!r}")
    return extracted


def _git_blob_oid(data: bytes) -> str:
    """Compute canonical Git blob SHA-1 OID for byte-identical comparison against GitHub trees."""
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def _eval_static_ast(node: ast.AST, constants: dict[str, Any]) -> Any:
    """Safely evaluate literal/dict/list/constant AST expressions without executing code."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in constants:
            raise ValueError(f"Unsupported non-constant name in provenance AST: {node.id!r}")
        return constants[node.id]
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for key_node, val_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                raise ValueError("Dict unpacking not allowed in provenance AST")
            out[_eval_static_ast(key_node, constants)] = _eval_static_ast(val_node, constants)
        return out
    if isinstance(node, ast.List):
        return [_eval_static_ast(elt, constants) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_static_ast(elt, constants) for elt in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval_static_ast(node.operand, constants)
        if isinstance(operand, bool) or not isinstance(operand, (int, float)):
            raise ValueError("Unary operator only permitted on numbers in provenance AST")
        return -operand if isinstance(node.op, ast.USub) else +operand
    raise ValueError(f"Unsupported AST node in provenance literal: {type(node).__name__}")


def _extract_provenance_from_source(py_text: str) -> dict[str, Any] | None:
    """Safely extract TEST_DURATIONS_PROVENANCE from governance module source via AST."""
    tree = ast.parse(py_text)
    constants: dict[str, Any] = {}
    prov_node: ast.AST | None = None
    for stmt in tree.body:
        target_name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                target_name = stmt.targets[0].id
                value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name = stmt.target.id
            value_node = stmt.value
        if target_name is None or value_node is None:
            continue
        if target_name == "TEST_DURATIONS_PROVENANCE":
            prov_node = value_node
        elif isinstance(value_node, ast.Constant) and isinstance(
            value_node.value, (str, int, float, bool)
        ):
            constants[target_name] = value_node.value
    if prov_node is None:
        return None
    evaluated = _eval_static_ast(prov_node, constants)
    if not isinstance(evaluated, dict):
        raise ValueError("TEST_DURATIONS_PROVENANCE must evaluate to a dict")
    return evaluated


class _StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when GitHub redirects artifact downloads to blob storage."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"Unsafe redirect target rejected: {parsed.scheme}://{parsed.netloc}")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        orig_host = urllib.parse.urlsplit(req.full_url).netloc
        if parsed.netloc != orig_host:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _make_github_api_fetchers(
    token: str,
) -> tuple[Callable[[str], Any], Callable[[str], bytes]]:
    """Build stdlib HTTPS-only GitHub REST API JSON and binary artifact fetchers."""
    if not token or not token.strip():
        raise ValueError("Non-empty GitHub token is required")
    opener = urllib.request.build_opener(_StripAuthOnCrossHostRedirect())
    base_headers = {
        "Authorization": f"Bearer {token.strip()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "noesis-tier0-ci-provenance",
    }

    def _validate_api_url(url: str) -> None:
        if not url.startswith("https://api.github.com/"):
            raise ValueError(f"Refusing non-GitHub-API URL: {url!r}")

    def _fetch_json(url: str) -> Any:
        _validate_api_url(url)
        req = urllib.request.Request(url, headers=base_headers)  # noqa: S310
        try:
            with opener.open(req, timeout=30) as resp:  # noqa: S310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ValueError(f"GitHub API HTTP {exc.code} for {url}") from None
        except urllib.error.URLError as exc:
            raise ValueError(f"GitHub API transport error for {url}: {exc.reason}") from None

    def _fetch_bytes(url: str) -> bytes:
        _validate_api_url(url)
        req = urllib.request.Request(url, headers=base_headers)  # noqa: S310
        try:
            with opener.open(req, timeout=60) as resp:  # noqa: S310
                return bytes(resp.read())
        except urllib.error.HTTPError as exc:
            raise ValueError(f"GitHub API artifact HTTP {exc.code} for {url}") from None
        except urllib.error.URLError as exc:
            raise ValueError(f"GitHub API artifact error for {url}: {exc.reason}") from None

    return _fetch_json, _fetch_bytes


def _validate_main_push_green_anchor(
    anchor: dict[str, Any],
    *,
    expected_durations: dict[str, float] | None,
    now_utc: datetime,
    repo_root: Path | None = None,
    verified_commit_tree_sha: str | None = None,
    base_anchor_min_run_id: int | None = None,
    junit_zips: Mapping[str, Path | bytes] | None = None,
    junit_node_universe: set[str] | None = None,
) -> dict[str, float] | None:
    """Validate a Mode A (main_push_green) provenance anchor independently of local digests."""
    if not isinstance(anchor, dict):
        raise ValueError("Provenance anchor must be a mapping")
    if anchor.get("schema_version") != TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION:
        raise ValueError(f"Invalid schema_version: {anchor.get('schema_version')!r}")
    if anchor.get("source_mode") != "main_push_green":
        raise ValueError(
            f"Anchor source_mode must be 'main_push_green', got {anchor.get('source_mode')!r}"
        )
    if anchor.get("workflow_file") != ".github/workflows/ci.yml":
        raise ValueError(f"Invalid workflow_file: {anchor.get('workflow_file')!r}")
    if anchor.get("event") != "push":
        raise ValueError(
            "Main anchor requires event='push' (PR/non-push runs rejected), "
            f"got {anchor.get('event')!r}"
        )
    if anchor.get("head_branch") != "main":
        raise ValueError(
            f"Main anchor requires head_branch='main', got {anchor.get('head_branch')!r}"
        )
    if anchor.get("conclusion") != "success":
        raise ValueError(
            f"Main anchor requires conclusion='success' (cancelled/failed runs rejected), "
            f"got {anchor.get('conclusion')!r}"
        )
    run_id = anchor.get("run_id")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
        raise ValueError(f"Invalid provenance run_id: {run_id!r}")
    if base_anchor_min_run_id is not None and run_id < base_anchor_min_run_id:
        raise ValueError(
            f"Provenance run_id replay rejected: {run_id} < base floor {base_anchor_min_run_id}"
        )
    run_attempt = anchor.get("run_attempt")
    if isinstance(run_attempt, bool) or not isinstance(run_attempt, int) or run_attempt < 1:
        raise ValueError(f"Invalid provenance run_attempt: {run_attempt!r}")
    head_sha = str(anchor.get("head_sha", ""))
    checkout_sha = str(anchor.get("checkout_sha", ""))
    tree_sha = str(anchor.get("tree_sha", ""))
    if not FULL_SHA.fullmatch(head_sha):
        raise ValueError(f"Invalid provenance head_sha: {head_sha!r}")
    if checkout_sha != head_sha:
        raise ValueError(f"Provenance checkout_sha ({checkout_sha!r}) != head_sha ({head_sha!r})")
    if not FULL_SHA.fullmatch(tree_sha):
        raise ValueError(f"Invalid provenance tree_sha: {tree_sha!r}")

    if verified_commit_tree_sha is not None:
        if verified_commit_tree_sha != tree_sha:
            raise ValueError(
                f"Provenance tree_sha ({tree_sha}) disagrees with trusted commit tree "
                f"for {head_sha} ({verified_commit_tree_sha})"
            )
    elif repo_root is not None:
        git = shutil.which("git")
        if git is None:
            raise ValueError("git binary unavailable to verify provenance head_sha/tree_sha")
        probe = subprocess.run(
            [git, "rev-parse", "--verify", "--quiet", f"{head_sha}^{{tree}}"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            raise ValueError(
                f"Unavailable base commit {head_sha} in local git checkout "
                "(shallow or unknown commit rejected without trusted GitHub tree proof)"
            )
        if probe.stdout.strip() != tree_sha:
            raise ValueError(
                f"Provenance tree_sha ({tree_sha}) disagrees with local git tree "
                f"for {head_sha} ({probe.stdout.strip()})"
            )

    _parse_utc_timestamp(anchor.get("completed_at"), "completed_at", now_utc=now_utc)

    shard_count = anchor.get("expected_shard_count")
    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 4:
        raise ValueError(f"Invalid provenance expected_shard_count: {shard_count!r}")
    artifacts = anchor.get("junit_artifacts")
    expected_art_keys = [f"junit-shard-{idx}" for idx in range(1, shard_count + 1)]
    if not isinstance(artifacts, dict) or sorted(artifacts.keys()) != sorted(expected_art_keys):
        raise ValueError(
            f"Provenance junit_artifacts must contain exact contiguous shards {expected_art_keys}"
        )

    seen_job_ids: set[int] = set()
    seen_art_ids: set[int] = set()
    seen_zip_shas: set[str] = set()
    seen_xml_shas: set[str] = set()
    seen_shard_pair_shas: set[str] = set()
    total_classed = 0
    for idx in range(1, shard_count + 1):
        art_name = f"junit-shard-{idx}"
        entry = artifacts[art_name]
        if not isinstance(entry, dict):
            raise ValueError(f"Provenance entry {art_name} must be a mapping")
        if entry.get("source_run_id") != run_id:
            raise ValueError(
                f"Mixed-run artifact rejected on {art_name}: "
                f"source_run_id={entry.get('source_run_id')!r} != run_id={run_id}"
            )
        if entry.get("shard_index") != idx:
            raise ValueError(f"Invalid shard_index for {art_name}: {entry.get('shard_index')!r}")
        if entry.get("job_conclusion") != "success":
            raise ValueError(
                f"Non-success shard rejected on {art_name}: "
                f"job_conclusion={entry.get('job_conclusion')!r}"
            )
        for id_field, seen_set in (("job_id", seen_job_ids), ("artifact_id", seen_art_ids)):
            val = entry.get(id_field)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Invalid {id_field} for {art_name}: {val!r}")
            if val in seen_set:
                raise ValueError(f"Duplicate {id_field} across shards: {val}")
            seen_set.add(val)
        for sha_field, seen_set in (
            ("zip_sha256", seen_zip_shas),
            ("xml_sha256", seen_xml_shas),
            ("shard_pairs_sha256", seen_shard_pair_shas),
        ):
            sval = str(entry.get(sha_field, ""))
            if not SHA256_HEX.fullmatch(sval):
                raise ValueError(f"Invalid {sha_field} for {art_name}: {sval!r}")
            if sval in seen_set:
                raise ValueError(f"Duplicate {sha_field} across shards: {sval}")
            seen_set.add(sval)
        classed_cnt = entry.get("classed_node_count")
        if isinstance(classed_cnt, bool) or not isinstance(classed_cnt, int) or classed_cnt <= 0:
            raise ValueError(f"Invalid classed_node_count for {art_name}: {classed_cnt!r}")
        total_classed += classed_cnt

    pair_count = anchor.get("pair_count")
    if isinstance(pair_count, bool) or not isinstance(pair_count, int) or pair_count <= 0:
        raise ValueError(f"Invalid provenance pair_count: {pair_count!r}")
    if total_classed != pair_count:
        raise ValueError(
            f"Provenance shard classed_node_count sum ({total_classed}) != "
            f"pair_count ({pair_count})"
        )
    expected_pairs_sha = str(anchor.get("pairs_sha256", ""))
    if not SHA256_HEX.fullmatch(expected_pairs_sha):
        raise ValueError(f"Invalid provenance pairs_sha256: {expected_pairs_sha!r}")

    expected_prov_sha = str(anchor.get("provenance_sha256", ""))
    if not SHA256_HEX.fullmatch(expected_prov_sha):
        raise ValueError(f"Invalid provenance_sha256: {expected_prov_sha!r}")
    actual_prov_sha = _compute_provenance_sha256(anchor)
    if actual_prov_sha != expected_prov_sha:
        raise ValueError(
            f"provenance_sha256 mismatch: actual={actual_prov_sha} expected={expected_prov_sha}"
        )

    if expected_durations is not None:
        if len(expected_durations) != pair_count:
            raise ValueError(
                f".test_durations pair_count mismatch: actual={len(expected_durations)} "
                f"expected={pair_count}"
            )
        actual_pairs_sha = _compute_test_durations_pairs_sha256(expected_durations)
        if actual_pairs_sha != expected_pairs_sha:
            raise ValueError(
                f".test_durations pairs_sha256 mismatch: actual={actual_pairs_sha} "
                f"expected={expected_pairs_sha}"
            )

    if junit_zips is None:
        return None

    node_universe = (
        junit_node_universe
        if junit_node_universe is not None
        else (set(expected_durations) if expected_durations is not None else None)
    )
    if node_universe is None:
        raise ValueError(
            "junit_zips verification requires expected_durations or junit_node_universe"
        )
    if sorted(junit_zips.keys()) != sorted(expected_art_keys):
        raise ValueError(
            f"junit_zips keys {sorted(junit_zips.keys())} != expected {expected_art_keys}"
        )
    recomputed: dict[str, float] = {}
    for art_name in expected_art_keys:
        entry = artifacts[art_name]
        zip_src = junit_zips[art_name]
        zip_bytes = zip_src if isinstance(zip_src, bytes) else zip_src.read_bytes()
        actual_zip_sha = hashlib.sha256(zip_bytes).hexdigest()
        if actual_zip_sha != entry["zip_sha256"]:
            raise ValueError(
                f"{art_name} zip_sha256 mismatch: actual={actual_zip_sha} "
                f"expected={entry['zip_sha256']}"
            )
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
            if len(xml_names) != 1:
                raise ValueError(f"{art_name} ZIP must contain 1 XML, got {xml_names}")
            xml_bytes = zf.read(xml_names[0])
        actual_xml_sha = hashlib.sha256(xml_bytes).hexdigest()
        if actual_xml_sha != entry["xml_sha256"]:
            raise ValueError(
                f"{art_name} xml_sha256 mismatch: actual={actual_xml_sha} "
                f"expected={entry['xml_sha256']}"
            )
        shard_durs = _extract_durations_from_junit_xml(xml_bytes, node_universe)
        if len(shard_durs) != entry["classed_node_count"]:
            raise ValueError(
                f"{art_name} classed_node_count mismatch: actual={len(shard_durs)} "
                f"expected={entry['classed_node_count']}"
            )
        actual_shard_sha = _compute_test_durations_pairs_sha256(shard_durs)
        if actual_shard_sha != entry["shard_pairs_sha256"]:
            raise ValueError(
                f"{art_name} shard_pairs_sha256 mismatch: actual={actual_shard_sha} "
                f"expected={entry['shard_pairs_sha256']}"
            )
        overlap = set(recomputed) & set(shard_durs)
        if overlap:
            raise ValueError(f"Duplicate node_ids across shard XMLs: {sorted(overlap)[:10]}")
        recomputed.update(shard_durs)
    recomputed_sha = _compute_test_durations_pairs_sha256(recomputed)
    if recomputed_sha != expected_pairs_sha:
        raise ValueError(
            f"XML-recomputed pairs_sha256 ({recomputed_sha}) != expected ({expected_pairs_sha})"
        )
    if expected_durations is not None:
        if set(recomputed) != set(expected_durations):
            raise ValueError("XML-recomputed node_id set disagrees with .test_durations")
        for nid in sorted(recomputed):
            if float(expected_durations[nid]) != float(recomputed[nid]):
                raise ValueError(
                    f"Exact duration float mismatch for {nid!r}: "
                    f".test_durations={expected_durations[nid]!r} != xml={recomputed[nid]!r}"
                )
    return recomputed


def _validate_test_durations_provenance(
    durations: dict[str, float],
    provenance: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    repo_root: Path | None = None,
    verified_commit_tree_sha: str | None = None,
    base_anchor_min_run_id: int | None = None,
    junit_zips: Mapping[str, Path | bytes] | None = None,
    delta_junit_xml: bytes | None = None,
) -> None:
    """Validate Mode A (main_push_green) or Mode B (main_push_green_plus_local_delta) receipt."""
    ref_now = now_utc if now_utc is not None else datetime.now(UTC)
    durations = _validate_test_durations_schema(durations)
    if not isinstance(provenance, dict):
        raise ValueError("Provenance receipt must be a mapping")
    if provenance.get("schema_version") != TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION:
        raise ValueError(f"Invalid schema_version: {provenance.get('schema_version')!r}")
    mode = provenance.get("source_mode")
    if mode == "main_push_green":
        if "local_delta" in provenance or "junit_xml_path" in provenance:
            raise ValueError("Mode A main_push_green receipt must not contain local_delta fields")
        if repo_root is not None and (repo_root / MODE_B_DEFAULT_DELTA_XML_REL).exists():
            raise ValueError(
                f"Leftover Mode B delta XML {MODE_B_DEFAULT_DELTA_XML_REL!r} "
                "must be removed in Mode A main_push_green"
            )
        _validate_main_push_green_anchor(
            provenance,
            expected_durations=durations,
            now_utc=ref_now,
            repo_root=repo_root,
            verified_commit_tree_sha=verified_commit_tree_sha,
            base_anchor_min_run_id=base_anchor_min_run_id,
            junit_zips=junit_zips,
        )
        return
    if mode != "main_push_green_plus_local_delta":
        raise ValueError(f"Unsupported provenance source_mode: {mode!r}")

    # Mode B: verified green main push base anchor + honestly attributed local single-process delta.
    base_anchor = provenance.get("base_anchor")
    if not isinstance(base_anchor, dict):
        raise ValueError("Mode B receipt requires valid base_anchor mapping")
    delta = provenance.get("local_delta")
    if not isinstance(delta, dict):
        raise ValueError("Mode B receipt requires local_delta mapping")
    if delta.get("attribution") != "local_single_process_pytest_junit":
        raise ValueError(
            "Mode B local_delta must carry honest attribution='local_single_process_pytest_junit'"
            f", got {delta.get('attribution')!r}"
        )
    cmd = str(delta.get("command", ""))
    if "pytest" not in cmd or "-p no:xdist" not in cmd or "--junitxml" not in cmd:
        raise ValueError(
            f"Mode B local_delta command must use single-process pytest --junitxml: {cmd!r}"
        )
    if delta.get("conclusion") != "success":
        raise ValueError(
            f"Mode B local_delta requires conclusion='success', got {delta.get('conclusion')!r}"
        )
    measured_dt = _parse_utc_timestamp(
        delta.get("measured_at"), "local_delta.measured_at", now_utc=ref_now
    )
    if delta.get("base_pair_count") != base_anchor.get("pair_count"):
        raise ValueError("Mode B local_delta.base_pair_count != base_anchor.pair_count")
    if delta.get("base_pairs_sha256") != base_anchor.get("pairs_sha256"):
        raise ValueError("Mode B local_delta.base_pairs_sha256 != base_anchor.pairs_sha256")

    added = delta.get("added_node_ids")
    removed = delta.get("removed_node_ids")
    if not isinstance(added, list) or not isinstance(removed, list):
        raise ValueError("Mode B local_delta requires added_node_ids and removed_node_ids lists")
    if added != sorted(set(added)) or removed != sorted(set(removed)):
        raise ValueError("Mode B added_node_ids and removed_node_ids must be sorted unique lists")
    if not added and not removed:
        raise ValueError("Mode B local_delta must declare at least one added or removed node_id")
    if set(added) & set(removed):
        raise ValueError("Mode B added_node_ids and removed_node_ids must be disjoint")
    for nid in added:
        if nid not in durations:
            raise ValueError(f"Mode B added node_id missing from .test_durations: {nid!r}")
    for nid in removed:
        if nid in durations:
            raise ValueError(f"Mode B removed node_id still present in .test_durations: {nid!r}")

    base_universe = (set(durations) - set(added)) | set(removed) if junit_zips is not None else None
    recomputed_base = _validate_main_push_green_anchor(
        base_anchor,
        expected_durations=None,
        now_utc=ref_now,
        repo_root=repo_root,
        verified_commit_tree_sha=verified_commit_tree_sha,
        base_anchor_min_run_id=base_anchor_min_run_id,
        junit_zips=junit_zips,
        junit_node_universe=base_universe,
    )

    expected_unchanged = base_anchor["pair_count"] - len(removed)
    actual_unchanged = len(durations) - len(added)
    if (
        delta.get("unchanged_pair_count") != expected_unchanged
        or actual_unchanged != expected_unchanged
    ):
        raise ValueError(
            f"Mode B unchanged_pair_count mismatch: actual={actual_unchanged} "
            f"expected={expected_unchanged} declared={delta.get('unchanged_pair_count')!r}"
        )

    if recomputed_base is not None:
        if not set(removed).issubset(set(recomputed_base)):
            raise ValueError(
                "Mode B removed_node_ids not present in authentic base_anchor XMLs: "
                f"{sorted(set(removed) - set(recomputed_base))[:10]}"
            )
        if set(added) & set(recomputed_base):
            raise ValueError(
                "Mode B added_node_ids already present in authentic base_anchor XMLs: "
                f"{sorted(set(added) & set(recomputed_base))[:10]}"
            )
        unchanged_keys = sorted(set(recomputed_base) - set(removed))
        for nid in unchanged_keys:
            if float(durations[nid]) != float(recomputed_base[nid]):
                raise ValueError(
                    f"Mode B unchanged base timing float mismatch for {nid!r}: "
                    f".test_durations={durations[nid]!r} != xml={recomputed_base[nid]!r}"
                )
        expected_unchanged_sha = _compute_test_durations_pairs_sha256(
            {k: recomputed_base[k] for k in unchanged_keys}
        )
        actual_unchanged_sha = _compute_test_durations_pairs_sha256(
            {k: durations[k] for k in unchanged_keys}
        )
        if actual_unchanged_sha != expected_unchanged_sha:
            raise ValueError(
                "Mode B unchanged base timings diverge from authentic GitHub base_anchor XMLs: "
                f"actual={actual_unchanged_sha} expected={expected_unchanged_sha}"
            )

    if added:
        xml_sha = str(delta.get("junit_xml_sha256", ""))
        if not SHA256_HEX.fullmatch(xml_sha) or xml_sha == "0" * 64:
            raise ValueError(
                f"Mode B local_delta requires valid non-zero junit_xml_sha256, got {xml_sha!r}"
            )
        raw_xml_path = delta.get("junit_xml_path")
        if delta_junit_xml is not None:
            if repo_root is not None:
                _resolve_repo_relative_xml_path(repo_root, raw_xml_path)
            xml_bytes = delta_junit_xml
        else:
            if repo_root is None:
                raise ValueError(
                    "Mode B added tests require repo_root or delta_junit_xml for XML verification"
                )
            xml_path = _resolve_repo_relative_xml_path(repo_root, raw_xml_path)
            if not xml_path.is_file():
                raise ValueError(f"Mode B revision-bound JUnit XML file missing: {raw_xml_path!r}")
            xml_bytes = xml_path.read_bytes()
        if not xml_bytes or not xml_bytes.strip():
            raise ValueError(f"Mode B JUnit XML file is empty: {raw_xml_path!r}")

        actual_xml_sha = hashlib.sha256(xml_bytes).hexdigest()
        if actual_xml_sha != xml_sha:
            raise ValueError(
                f"Mode B delta JUnit XML sha256 mismatch: actual={actual_xml_sha} "
                f"expected={xml_sha}"
            )
        xml_durs = _extract_durations_from_junit_xml(xml_bytes, set(added), require_all_passed=True)
        cmd_tokens = shlex.split(cmd)
        if not any(tok in {"tests", "tests/"} for tok in cmd_tokens):
            missing_cmd_files = sorted(
                {
                    nid.split("::", 1)[0]
                    for nid in added
                    if "::" in nid
                    and not any(
                        tok == nid.split("::", 1)[0] or tok.startswith(nid.split("::", 1)[0] + "::")
                        for tok in cmd_tokens
                    )
                }
            )
            if missing_cmd_files:
                raise ValueError(
                    f"Mode B local_delta.command omits added test files "
                    f"{missing_cmd_files}: {cmd!r}"
                )
        xml_root = ET.fromstring(xml_bytes)  # noqa: S314 - SHA-256 verified pytest JUnit XML
        suite_nodes = (
            [xml_root] if xml_root.tag == "testsuite" else list(xml_root.findall(".//testsuite"))
        )
        for suite_el in suite_nodes:
            ts_attr = (suite_el.attrib.get("timestamp") or "").strip()
            if not ts_attr:
                continue
            try:
                suite_dt = datetime.fromisoformat(ts_attr.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(
                    f"Mode B JUnit XML has unparseable testsuite timestamp: {ts_attr!r}"
                ) from exc
            if suite_dt.tzinfo is None:
                suite_dt = suite_dt.replace(tzinfo=UTC)
            else:
                suite_dt = suite_dt.astimezone(UTC)
            if measured_dt < suite_dt - timedelta(seconds=5):
                raise ValueError(
                    f"Mode B local_delta.measured_at ({measured_dt.isoformat()}) predates "
                    f"JUnit XML testsuite timestamp ({suite_dt.isoformat()})"
                )
        if set(xml_durs) != set(added):
            raise ValueError(
                f"Mode B delta JUnit XML missing measured node_ids: "
                f"{sorted(set(added) - set(xml_durs))}"
            )
        added_durations = {nid: durations[nid] for nid in added}
        for nid in added:
            if float(added_durations[nid]) != float(xml_durs[nid]):
                raise ValueError(
                    f"Mode B added timing float mismatch for {nid!r}: "
                    f".test_durations={added_durations[nid]!r} != xml={xml_durs[nid]!r}"
                )
        expected_delta_sha = str(delta.get("delta_pairs_sha256", ""))
        actual_delta_sha = _compute_test_durations_pairs_sha256(added_durations)
        if actual_delta_sha != expected_delta_sha:
            raise ValueError(
                f"Mode B delta_pairs_sha256 mismatch: actual={actual_delta_sha} "
                f"expected={expected_delta_sha}"
            )
        xml_delta_sha = _compute_test_durations_pairs_sha256(xml_durs)
        if xml_delta_sha != expected_delta_sha:
            raise ValueError(
                f"Mode B delta XML-recomputed pairs_sha256 ({xml_delta_sha}) != "
                f"expected ({expected_delta_sha})"
            )

    if provenance.get("pair_count") != len(durations):
        raise ValueError(
            f"Mode B pair_count mismatch: actual={len(durations)} "
            f"expected={provenance.get('pair_count')!r}"
        )
    expected_pairs_sha = str(provenance.get("pairs_sha256", ""))
    actual_pairs_sha = _compute_test_durations_pairs_sha256(durations)
    if actual_pairs_sha != expected_pairs_sha:
        raise ValueError(
            f"Mode B pairs_sha256 mismatch: actual={actual_pairs_sha} expected={expected_pairs_sha}"
        )
    expected_prov_sha = str(provenance.get("provenance_sha256", ""))
    actual_prov_sha = _compute_provenance_sha256(provenance)
    if actual_prov_sha != expected_prov_sha:
        raise ValueError(
            "Mode B provenance_sha256 mismatch: "
            f"actual={actual_prov_sha} expected={expected_prov_sha}"
        )


def _fetch_paginated_github_items(
    fetch_json: Callable[[str], Any],
    base_url: str,
    list_key: str,
) -> list[dict[str, Any]]:
    """Fetch all pages of a GitHub Actions list endpoint without silent truncation."""
    items: list[dict[str, Any]] = []
    page = 1
    while True:
        sep = "&" if "?" in base_url else "?"
        payload = fetch_json(f"{base_url}{sep}per_page=100&page={page}")
        if not isinstance(payload, dict) or not isinstance(payload.get(list_key), list):
            raise ValueError(f"Unexpected GitHub API payload for {base_url} (missing {list_key!r})")
        batch = payload[list_key]
        items.extend(batch)
        total_count = payload.get("total_count", len(items))
        if not batch or len(items) >= int(total_count):
            break
        page += 1
    return items


def _fetch_base_durations_and_provenance(
    fetch_json: Callable[[str], Any],
    repo_slug: str,
    base_sha: str,
) -> tuple[str | None, dict[str, Any] | None]:
    """Read base commit .test_durations git blob OID and TEST_DURATIONS_PROVENANCE via Git Data."""
    base_commit = fetch_json(f"https://api.github.com/repos/{repo_slug}/commits/{base_sha}")
    base_tree_sha = str(base_commit.get("commit", {}).get("tree", {}).get("sha", ""))
    if not FULL_SHA.fullmatch(base_tree_sha):
        raise ValueError(f"Invalid base commit tree SHA for {base_sha}: {base_tree_sha!r}")
    root_tree = fetch_json(f"https://api.github.com/repos/{repo_slug}/git/trees/{base_tree_sha}")
    root_entries = {e["path"]: e for e in root_tree.get("tree", []) if isinstance(e, dict)}
    base_durations_oid = (
        str(root_entries[".test_durations"]["sha"]) if ".test_durations" in root_entries else None
    )
    if "tests" not in root_entries:
        return base_durations_oid, None
    tests_tree_sha = str(root_entries["tests"]["sha"])
    tests_tree = fetch_json(f"https://api.github.com/repos/{repo_slug}/git/trees/{tests_tree_sha}")
    tests_entries = {e["path"]: e for e in tests_tree.get("tree", []) if isinstance(e, dict)}
    if "test_github_landing_governance.py" not in tests_entries:
        return base_durations_oid, None
    gov_blob_sha = str(tests_entries["test_github_landing_governance.py"]["sha"])
    gov_blob = fetch_json(f"https://api.github.com/repos/{repo_slug}/git/blobs/{gov_blob_sha}")
    raw_content = str(gov_blob.get("content", ""))
    encoding = str(gov_blob.get("encoding", "base64"))
    if encoding != "base64":
        raise ValueError(f"Unsupported Git blob encoding for base governance file: {encoding!r}")
    gov_text = base64.b64decode(raw_content).decode("utf-8")
    return base_durations_oid, _extract_provenance_from_source(gov_text)


def _verify_test_durations_with_github_evidence(
    *,
    repo_root: Path,
    repo_slug: str,
    fetch_json: Callable[[str], Any],
    fetch_bytes: Callable[[str], bytes],
    base_sha: str | None = None,
    event_name: str | None = None,
    github_ref: str | None = None,
    github_sha: str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Verify checked-in .test_durations & provenance against trusted GitHub Actions REST API."""
    ref_now = now_utc if now_utc is not None else datetime.now(UTC)
    durations_path = repo_root / ".test_durations"
    durations_bytes = durations_path.read_bytes()
    durations = _validate_test_durations_schema(json.loads(durations_bytes.decode("utf-8")))
    gov_path = repo_root / "tests" / "test_github_landing_governance.py"
    provenance = _extract_provenance_from_source(gov_path.read_text(encoding="utf-8"))
    if provenance is None:
        raise ValueError("Missing TEST_DURATIONS_PROVENANCE in test_github_landing_governance.py")

    mode = provenance.get("source_mode")
    if mode == "main_push_green":
        anchor = provenance
    elif mode == "main_push_green_plus_local_delta":
        raw_anchor = provenance.get("base_anchor")
        if not isinstance(raw_anchor, dict):
            raise ValueError("Mode B provenance missing base_anchor mapping")
        anchor = raw_anchor
    else:
        raise ValueError(f"Unsupported provenance source_mode: {mode!r}")

    run_id = anchor.get("run_id")
    run_attempt = anchor.get("run_attempt")
    head_sha = str(anchor.get("head_sha", ""))
    tree_sha = str(anchor.get("tree_sha", ""))
    shard_count = anchor.get("expected_shard_count")
    artifacts_meta = anchor.get("junit_artifacts")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
        raise ValueError(f"Invalid anchor run_id: {run_id!r}")
    if isinstance(run_attempt, bool) or not isinstance(run_attempt, int) or run_attempt < 1:
        raise ValueError(f"Invalid anchor run_attempt: {run_attempt!r}")
    if not FULL_SHA.fullmatch(head_sha) or not FULL_SHA.fullmatch(tree_sha):
        raise ValueError(f"Invalid anchor head_sha/tree_sha: {head_sha!r} / {tree_sha!r}")
    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 4:
        raise ValueError(f"Invalid anchor expected_shard_count: {shard_count!r}")
    expected_art_keys = [f"junit-shard-{idx}" for idx in range(1, shard_count + 1)]
    if not isinstance(artifacts_meta, dict) or sorted(artifacts_meta) != sorted(expected_art_keys):
        raise ValueError(
            f"Anchor junit_artifacts must contain exact contiguous shards {expected_art_keys}"
        )

    # 1. Trusted GitHub workflow run attempt metadata + live-UTC freshness.
    run_url = (
        f"https://api.github.com/repos/{repo_slug}/actions/runs/{run_id}/attempts/{run_attempt}"
    )
    run_data = fetch_json(run_url)
    if run_data.get("id") != run_id:
        raise ValueError(f"GitHub run id mismatch: api={run_data.get('id')!r} receipt={run_id}")
    if run_data.get("run_attempt") != run_attempt:
        raise ValueError(
            f"GitHub run_attempt mismatch: api={run_data.get('run_attempt')!r} "
            f"receipt={run_attempt}"
        )
    if run_data.get("event") != "push":
        raise ValueError(f"GitHub run event must be 'push', got {run_data.get('event')!r}")
    if run_data.get("head_branch") != "main":
        raise ValueError(
            f"GitHub run head_branch must be 'main', got {run_data.get('head_branch')!r}"
        )
    if run_data.get("status") != "completed" or run_data.get("conclusion") != "success":
        raise ValueError(
            f"GitHub run must be completed/success, got "
            f"status={run_data.get('status')!r} conclusion={run_data.get('conclusion')!r}"
        )
    if run_data.get("head_sha") != head_sha:
        raise ValueError(
            f"GitHub run head_sha ({run_data.get('head_sha')!r}) != receipt ({head_sha!r})"
        )
    if run_data.get("path") not in (None, anchor.get("workflow_file")):
        raise ValueError(
            f"GitHub run workflow path ({run_data.get('path')!r}) != "
            f"receipt ({anchor.get('workflow_file')!r})"
        )
    api_created_at = _parse_utc_timestamp(
        run_data.get("created_at"), "github_run.created_at", now_utc=ref_now
    )
    api_updated_at = _parse_utc_timestamp(
        run_data.get("updated_at"), "github_run.updated_at", now_utc=ref_now
    )
    receipt_completed_at = _parse_utc_timestamp(
        anchor.get("completed_at"), "completed_at", now_utc=ref_now
    )
    if receipt_completed_at < api_created_at or receipt_completed_at > (
        max(api_updated_at, api_created_at) + timedelta(minutes=60)
    ):
        raise ValueError(
            f"Receipt completed_at ({receipt_completed_at.isoformat()}) outside GitHub run window "
            f"[{api_created_at.isoformat()}, {api_updated_at.isoformat()}]"
        )

    # 2. Trusted GitHub commit -> tree SHA check (works in fetch-depth: 1 shallow checkouts).
    commit_data = fetch_json(f"https://api.github.com/repos/{repo_slug}/commits/{head_sha}")
    if commit_data.get("sha") != head_sha:
        raise ValueError(
            f"GitHub commit sha ({commit_data.get('sha')!r}) != receipt ({head_sha!r})"
        )
    api_tree_sha = str(commit_data.get("commit", {}).get("tree", {}).get("sha", ""))
    if not FULL_SHA.fullmatch(api_tree_sha) or api_tree_sha != tree_sha:
        raise ValueError(
            f"GitHub commit tree sha ({api_tree_sha!r}) != receipt tree_sha ({tree_sha!r})"
        )

    # 3. Trusted GitHub shard jobs verification (every shard 1..N concluded success).
    jobs_url = (
        f"https://api.github.com/repos/{repo_slug}/actions/runs/{run_id}"
        f"/attempts/{run_attempt}/jobs"
    )
    api_jobs = _fetch_paginated_github_items(fetch_json, jobs_url, "jobs")
    jobs_by_id = {j.get("id"): j for j in api_jobs if isinstance(j, dict)}
    for idx in range(1, shard_count + 1):
        art_name = f"junit-shard-{idx}"
        entry = artifacts_meta[art_name]
        job_id = entry.get("job_id")
        api_job = jobs_by_id.get(job_id)
        if api_job is None:
            raise ValueError(f"Shard job {art_name} (job_id={job_id}) not found in run {run_id}")
        if api_job.get("status") != "completed" or api_job.get("conclusion") != "success":
            raise ValueError(
                f"Shard job {art_name} (job_id={job_id}) did not succeed: "
                f"status={api_job.get('status')!r} conclusion={api_job.get('conclusion')!r}"
            )
        # Match the source run's full denominator (e.g. 5 must not match 50).
        expected_shard_label = f"(Shard {idx}/{shard_count})"
        if expected_shard_label not in str(api_job.get("name", "")):
            raise ValueError(
                f"Shard job {job_id} name {api_job.get('name')!r} missing {expected_shard_label!r}"
            )

    # 4. Trusted GitHub artifacts listing (exact contiguous junit-shard-1..N + API digests).
    arts_url = f"https://api.github.com/repos/{repo_slug}/actions/runs/{run_id}/artifacts"
    api_artifacts_list = _fetch_paginated_github_items(fetch_json, arts_url, "artifacts")
    api_junit_arts = {
        str(a.get("name")): a
        for a in api_artifacts_list
        if isinstance(a, dict) and str(a.get("name", "")).startswith("junit-shard-")
    }
    if sorted(api_junit_arts.keys()) != sorted(expected_art_keys):
        raise ValueError(
            f"GitHub run {run_id} junit artifacts {sorted(api_junit_arts)} != "
            f"expected contiguous {expected_art_keys}"
        )
    for art_name in expected_art_keys:
        entry = artifacts_meta[art_name]
        api_art = api_junit_arts[art_name]
        if api_art.get("id") != entry.get("artifact_id"):
            raise ValueError(
                f"{art_name} artifact_id mismatch: api={api_art.get('id')!r} "
                f"receipt={entry.get('artifact_id')!r}"
            )
        wf_run = api_art.get("workflow_run")
        if isinstance(wf_run, dict) and wf_run.get("id") != run_id:
            raise ValueError(
                f"{art_name} workflow_run.id ({wf_run.get('id')!r}) != run_id ({run_id})"
            )
        expected_digest = f"sha256:{entry.get('zip_sha256', '')}"
        if api_art.get("digest") != expected_digest:
            raise ValueError(
                f"{art_name} GitHub artifact digest mismatch: "
                f"api={api_art.get('digest')!r} receipt={expected_digest!r}"
            )

    # 5. Monotonic non-replay + changed-vs-base detection against base commit (or verified
    # refs/heads/main tip for schedule/workflow_dispatch without a comparison base).
    base_anchor_min_run_id: int | None = None
    changed = True
    verified_unchanged_main_tip = False
    if base_sha:
        base_durations_oid, base_provenance = _fetch_base_durations_and_provenance(
            fetch_json, repo_slug, base_sha
        )
        if base_provenance is not None:
            base_anchor_obj = (
                base_provenance
                if base_provenance.get("source_mode") == "main_push_green"
                else base_provenance.get("base_anchor")
            )
            if isinstance(base_anchor_obj, dict) and isinstance(base_anchor_obj.get("run_id"), int):
                base_anchor_min_run_id = int(base_anchor_obj["run_id"])
            local_durations_oid = _git_blob_oid(durations_bytes)
            changed = (local_durations_oid != base_durations_oid) or (provenance != base_provenance)
    elif (
        event_name in {"schedule", "workflow_dispatch"}
        and mode == "main_push_green"
        and github_ref == "refs/heads/main"
        and github_sha is not None
        and FULL_SHA.fullmatch(github_sha)
    ):
        main_ref = fetch_json(f"https://api.github.com/repos/{repo_slug}/git/ref/heads/main")
        main_tip_sha = str(main_ref.get("object", {}).get("sha", ""))
        if main_ref.get("ref") == "refs/heads/main" and main_tip_sha == github_sha:
            main_durations_oid, main_provenance = _fetch_base_durations_and_provenance(
                fetch_json, repo_slug, main_tip_sha
            )
            local_durations_oid = _git_blob_oid(durations_bytes)
            if (
                main_provenance is not None
                and local_durations_oid == main_durations_oid
                and provenance == main_provenance
            ):
                changed = False
                verified_unchanged_main_tip = True

    # 6. Artifact expiry policy + authentic ZIP download & XML-to-pairs recomputation.
    expired_shards = [
        name for name in expected_art_keys if bool(api_junit_arts[name].get("expired"))
    ]
    junit_zips: dict[str, Path | bytes] | None = None
    if expired_shards:
        if changed:
            raise ValueError(
                "Expired GitHub Actions JUnit artifact(s) rejected because .test_durations or "
                f"TEST_DURATIONS_PROVENANCE changed vs base: {expired_shards}"
            )
        if verified_unchanged_main_tip:
            print(
                "::warning::Skipping expired JUnit ZIP download on verified unchanged "
                f"refs/heads/main ({event_name}, run_id={run_id}): {expired_shards}"
            )
            zip_download = "skipped_expired_unchanged_main"
        else:
            zip_download = "skipped_expired_unchanged"
    else:
        junit_zips = {}
        for art_name in expected_art_keys:
            art_id = int(artifacts_meta[art_name]["artifact_id"])
            zip_url = f"https://api.github.com/repos/{repo_slug}/actions/artifacts/{art_id}/zip"
            junit_zips[art_name] = fetch_bytes(zip_url)
        zip_download = "verified_xml_recomputed"

    # 7. Run shared provenance & XML-to-pairs recomputation validator.
    _validate_test_durations_provenance(
        durations,
        provenance,
        now_utc=ref_now,
        repo_root=repo_root,
        verified_commit_tree_sha=api_tree_sha,
        base_anchor_min_run_id=base_anchor_min_run_id,
        junit_zips=junit_zips,
    )
    return {
        "source_mode": mode,
        "run_id": run_id,
        "head_sha": head_sha,
        "tree_sha": api_tree_sha,
        "changed": changed,
        "zip_download": zip_download,
        "pair_count": len(durations),
        "base_anchor_min_run_id": base_anchor_min_run_id,
        "event_name": event_name or "",
    }


def _validate_test_durations_bijection(
    durations: dict[str, float],
    collected_node_ids: set[str],
) -> None:
    """Enforce strict 0-drift bijection between .test_durations keys and collected node_ids."""
    duration_keys = set(durations)
    missing_node_ids = sorted(collected_node_ids - duration_keys)
    obsolete_keys = sorted(duration_keys - collected_node_ids)
    if missing_node_ids or obsolete_keys:
        raise ValueError(
            ".test_durations strict 0-drift node_id bijection failed: "
            f"missing_node_ids({len(missing_node_ids)})={missing_node_ids} "
            f"obsolete_keys({len(obsolete_keys)})={obsolete_keys}"
        )


def _collect_pytest_node_ids(target_root: Path) -> set[str]:
    """Collect the exact full pytest node_id set under target_root via --collect-only."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "INSPECT_LOG_DIR",
            "PYTEST_CURRENT_TEST",
            "PYTEST_XDIST_WORKER",
            "PYTEST_XDIST_TESTRUNUID",
            "PYTEST_XDIST_WORKER_COUNT",
        }
    }
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "POLARS_MAX_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        }
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            "--collect-only",
            "-q",
            "--no-header",
        ],
        cwd=target_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    node_ids = {
        line.strip()
        for line in proc.stdout.splitlines()
        if line.strip().startswith("tests/") and "::" in line
    }
    assert node_ids, f"pytest --collect-only returned zero node_ids under {target_root}"
    return node_ids


def _write_mini_provenance_repo(
    repo_dir: Path,
    durations: dict[str, float],
    provenance: dict[str, Any],
) -> None:
    """Write .test_durations and a minimal governance module holding TEST_DURATIONS_PROVENANCE."""
    (repo_dir / ".test_durations").write_text(
        json.dumps(durations, sort_keys=True, indent=4) + "\n", encoding="utf-8"
    )
    gov_path = repo_dir / "tests" / "test_github_landing_governance.py"
    gov_src = (
        f"TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION = "
        f"{TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION!r}\n"
        f"TEST_DURATIONS_PROVENANCE = {provenance!r}\n"
    )
    gov_path.write_text(gov_src, encoding="utf-8")


def _assert_test_durations_governance(tmp_path: Path) -> None:
    """Enforce .test_durations schema, strict 0-drift bijection, and bound provenance integrity."""
    raw = json.loads(TEST_DURATIONS_PATH.read_text(encoding="utf-8"))
    durations = _validate_test_durations_schema(raw)

    # 1. Schema negative controls MUST fail closed.
    for bad_payload in (
        {},
        {"tests/test_sample.py::test_neg": -0.001},
        {"tests/test_sample.py::test_nan": float("nan")},
        {"tests/test_sample.py::test_inf": float("inf")},
        {"tests/test_sample.py::test_str": "0.100"},
        {"tests/test_sample.py::test_bool": True},
        {"tests/test_sample.py": 0.100},
    ):
        with pytest.raises(ValueError):
            _validate_test_durations_schema(bad_payload)

    # 2. Strict 0-drift full node_id bijection on live repository collection (zero warnings).
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
    shard_wf = _load_workflows()["_pytest-shard.yml"]["jobs"]["pytest-shard"]
    (shard_pytest_step,) = [s for s in shard_wf["steps"] if "pytest " in str(s.get("run", ""))]
    assert "--ignore" not in str(shard_pytest_step["run"])
    assert "test_github_landing_governance" not in str(shard_pytest_step["run"])

    collected_node_ids = _collect_pytest_node_ids(REPO_ROOT)
    _validate_test_durations_bijection(durations, collected_node_ids)

    # 3. Normal-path live provenance validation under LIVE UTC (works for Mode A OR Mode B and any
    # future refreshed run_id — zero frozen clock, zero hardcoded historical run_id assumptions).
    _validate_test_durations_provenance(
        durations,
        TEST_DURATIONS_PROVENANCE,
        repo_root=REPO_ROOT,
    )

    # Live value-swap negative control (works identically for Mode A & Mode B because both bind
    # top-level pairs_sha256); restoring original order passes cleanly under live UTC.
    added_in_mode_b = set(
        TEST_DURATIONS_PROVENANCE.get("local_delta", {}).get("added_node_ids", ())
    )
    swap_pool = {k: v for k, v in durations.items() if k not in added_in_mode_b} or durations
    zero_keys = [k for k, v in sorted(swap_pool.items()) if v == 0.0]
    assert zero_keys, "Expected at least one 0.000s test for value-swap negative control"
    zero_key = zero_keys[0]
    slow_key = max(swap_pool, key=lambda k: swap_pool[k])
    assert durations[slow_key] > 1.0, (slow_key, durations[slow_key])
    swapped = dict(durations)
    swapped[zero_key], swapped[slow_key] = durations[slow_key], durations[zero_key]
    assert set(swapped.keys()) == set(durations.keys())
    assert sorted(swapped.values()) == sorted(durations.values())
    assert math.isclose(
        sum(swapped.values()), sum(durations.values()), rel_tol=1e-12, abs_tol=1e-12
    )
    with pytest.raises(ValueError, match="pairs_sha256 mismatch"):
        _validate_test_durations_provenance(swapped, TEST_DURATIONS_PROVENANCE, repo_root=REPO_ROOT)
    swapped[zero_key], swapped[slow_key] = swapped[slow_key], swapped[zero_key]
    _validate_test_durations_provenance(swapped, TEST_DURATIONS_PROVENANCE, repo_root=REPO_ROOT)

    # 4. Isolated historical Run 49460894997 (5241fdb4) +31 drift fixture (decoupled from live
    # wave1a counts so future edits to wave1a tests cannot break this historical regression check).
    hist_base = {f"tests/test_hist_base.py::test_case_{idx}": 0.01 for idx in range(50)}
    hist_31_added = {
        *(f"tests/test_hist_wave1a.py::test_wave1a_{idx}" for idx in range(30)),
        "tests/test_hist_gov.py::test_pr405_standalone",
    }
    assert len(hist_31_added) == 31
    with pytest.raises(ValueError) as hist_exc:
        _validate_test_durations_bijection(hist_base, set(hist_base) | hist_31_added)
    hist_msg = str(hist_exc.value)
    assert "missing_node_ids(31)" in hist_msg
    assert "tests/test_hist_gov.py::test_pr405_standalone" in hist_msg
    assert "tests/test_hist_wave1a.py::test_wave1a_0" in hist_msg
    assert "obsolete_keys(0)=[]" in hist_msg

    # 5. Self-contained synthetic repository with real git history + genuine git clone --depth=1
    # shallow checkout + real 10-shard JUnit ZIPs (completely decoupled from live provenance!).
    git = shutil.which("git")
    assert git is not None, "git binary required for shallow-checkout provenance controls"
    live_now = datetime.now(UTC)
    fresh_created_iso = (live_now - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fresh_completed_iso = (live_now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")

    mini_repo = tmp_path / "mini_durations_repo"
    mini_tests = mini_repo / "tests"
    mini_tests.mkdir(parents=True)
    (mini_repo / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n', encoding="utf-8"
    )
    base_file = mini_tests / "test_base.py"
    base_src = "\n".join(
        f"def test_base_{idx:02d}() -> None:\n    assert True\n" for idx in range(16)
    )
    base_file.write_text(base_src, encoding="utf-8")

    base_collected = _collect_pytest_node_ids(mini_repo)
    assert len(base_collected) == 16
    base_sorted = sorted(base_collected)
    mini_zips: dict[str, Path] = {}
    mini_zip_bytes: dict[str, bytes] = {}
    mini_art_meta: dict[str, dict[str, Any]] = {}
    base_durations: dict[str, float] = {}
    mini_run_id = 990001
    for shard_idx in CI_SHARDS:
        shard_nodes = base_sorted[shard_idx - 1 :: len(CI_SHARDS)]
        xml_path = tmp_path / f"mini-shard-{shard_idx}.xml"
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:xdist",
                "-p",
                "no:cacheprovider",
                "-q",
                f"--junitxml={xml_path}",
                *shard_nodes,
            ],
            cwd=mini_repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        xml_bytes = xml_path.read_bytes()
        shard_durs = _extract_durations_from_junit_xml(xml_bytes, set(shard_nodes))
        base_durations.update(shard_durs)
        zp = tmp_path / f"mini-shard-{shard_idx}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"junit-shard-{shard_idx}.xml", xml_bytes)
        zb = zp.read_bytes()
        mini_zips[f"junit-shard-{shard_idx}"] = zp
        mini_zip_bytes[f"junit-shard-{shard_idx}"] = zb
        mini_art_meta[f"junit-shard-{shard_idx}"] = {
            "source_run_id": mini_run_id,
            "shard_index": shard_idx,
            "job_id": 880000 + shard_idx,
            "job_conclusion": "success",
            "artifact_id": 770000 + shard_idx,
            "zip_sha256": hashlib.sha256(zb).hexdigest(),
            "xml_sha256": hashlib.sha256(xml_bytes).hexdigest(),
            "classed_node_count": len(shard_durs),
            "shard_pairs_sha256": _compute_test_durations_pairs_sha256(shard_durs),
        }

    # Initialize real git history in mini_repo: commit 1 = anchor commit, commit 2 = follow-on HEAD.
    def _run_git(cwd: Path, *args: str) -> str:
        proc = subprocess.run(
            [git, *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stdout + proc.stderr}"
        return proc.stdout.strip()

    _run_git(mini_repo, "init", "-b", "main")
    _run_git(mini_repo, "add", ".")
    _run_git(
        mini_repo,
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.name=Tier0 Test",
        "-c",
        "user.email=tier0@example.invalid",
        "commit",
        "-m",
        "anchor commit",
    )
    anchor_head_sha = _run_git(mini_repo, "rev-parse", "HEAD")
    anchor_tree_sha = _run_git(mini_repo, "rev-parse", "HEAD^{tree}")

    mini_anchor = _seal_provenance_receipt(
        {
            "schema_version": TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION,
            "source_mode": "main_push_green",
            "workflow_file": ".github/workflows/ci.yml",
            "event": "push",
            "head_branch": "main",
            "conclusion": "success",
            "run_id": mini_run_id,
            "run_attempt": 1,
            "head_sha": anchor_head_sha,
            "checkout_sha": anchor_head_sha,
            "tree_sha": anchor_tree_sha,
            "completed_at": fresh_completed_iso,
            "expected_shard_count": len(CI_SHARDS),
            "pair_count": len(base_durations),
            "pairs_sha256": _compute_test_durations_pairs_sha256(base_durations),
            "junit_artifacts": mini_art_meta,
        }
    )
    _write_mini_provenance_repo(mini_repo, base_durations, mini_anchor)
    _run_git(mini_repo, "add", ".")
    _run_git(
        mini_repo,
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.name=Tier0 Test",
        "-c",
        "user.email=tier0@example.invalid",
        "commit",
        "-m",
        "second commit on main",
    )
    base_branch_sha = _run_git(mini_repo, "rev-parse", "HEAD")
    base_branch_tree_sha = _run_git(mini_repo, "rev-parse", "HEAD^{tree}")
    base_durations_blob_oid = _git_blob_oid((mini_repo / ".test_durations").read_bytes())
    base_gov_bytes = (mini_repo / "tests" / "test_github_landing_governance.py").read_bytes()

    # Genuine git clone --depth=1 shallow checkout omitting anchor_head_sha from .git/objects!
    shallow_repo = tmp_path / "shallow_clone"
    _run_git(tmp_path, "clone", "--depth=1", "--no-local", str(mini_repo), str(shallow_repo))
    assert _run_git(shallow_repo, "rev-parse", "--is-shallow-repository") == "true"
    shallow_probe = subprocess.run(
        [git, "rev-parse", "--verify", "--quiet", f"{anchor_head_sha}^{{tree}}"],
        cwd=shallow_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert shallow_probe.returncode != 0, "Expected depth-1 shallow clone to omit ancestor commit"

    # Offline unknownbase control: shallow clone WITHOUT trusted GitHub tree proof MUST fail closed!
    with pytest.raises(ValueError, match="Unavailable base commit"):
        _validate_test_durations_provenance(base_durations, mini_anchor, repo_root=shallow_repo)
    # Full checkout with anchor_head_sha present locally passes cleanly under live UTC.
    _validate_test_durations_bijection(base_durations, base_collected)
    _validate_test_durations_provenance(
        base_durations, mini_anchor, repo_root=mini_repo, junit_zips=mini_zips
    )

    # Self-contained offline anti-tamper controls (zero coupling to live TEST_DURATIONS_PROVENANCE).
    cancelled_main = copy.deepcopy(mini_anchor)
    cancelled_main["run_id"] = 49462900411
    cancelled_main["conclusion"] = "cancelled"
    for art in cancelled_main["junit_artifacts"].values():
        art["source_run_id"] = 49462900411
    cancelled_main["junit_artifacts"]["junit-shard-2"]["job_conclusion"] = "cancelled"
    for candidate in (cancelled_main, _seal_provenance_receipt(cancelled_main)):
        with pytest.raises(ValueError, match="conclusion='success'"):
            _validate_test_durations_provenance(base_durations, candidate)

    mixed_shard = copy.deepcopy(mini_anchor)
    mixed_shard["junit_artifacts"]["junit-shard-1"] = {
        "source_run_id": 49463698403,
        "shard_index": 1,
        "job_id": 152266964195,
        "job_conclusion": "success",
        "artifact_id": 16844566858,
        "zip_sha256": "b76f58d78608a3214b265da1acbb6c11f5a24d6d3a6a45d54ea5902bc03fdc51",
        "xml_sha256": "b67fb3d2d880a71af1e5a9effa7dab778ae95df8f1307e4e212008330fa9bd55",
        "classed_node_count": 3,
        "shard_pairs_sha256": "1" * 64,
    }
    for candidate in (mixed_shard, _seal_provenance_receipt(mixed_shard)):
        with pytest.raises(ValueError, match="Mixed-run artifact"):
            _validate_test_durations_provenance(base_durations, candidate)
    mixed_forged = copy.deepcopy(mixed_shard)
    mixed_forged["junit_artifacts"]["junit-shard-1"]["source_run_id"] = mini_run_id
    with pytest.raises(ValueError, match="classed_node_count sum"):
        _validate_test_durations_provenance(base_durations, _seal_provenance_receipt(mixed_forged))

    partial_art = copy.deepcopy(mini_anchor)
    partial_art["junit_artifacts"].pop("junit-shard-10")
    for candidate in (partial_art, _seal_provenance_receipt(partial_art)):
        with pytest.raises(ValueError, match="contiguous shards"):
            _validate_test_durations_provenance(base_durations, candidate)

    pr_run = copy.deepcopy(mini_anchor)
    pr_run["event"] = "pull_request"
    pr_run["head_branch"] = "fix/item939-5-shard-ci-rebalance"
    pr_run["run_id"] = 49460894997
    for art in pr_run["junit_artifacts"].values():
        art["source_run_id"] = 49460894997
    for candidate in (pr_run, _seal_provenance_receipt(pr_run)):
        with pytest.raises(ValueError, match="event='push'"):
            _validate_test_durations_provenance(base_durations, candidate)

    stale_ts = _seal_provenance_receipt(
        {
            **mini_anchor,
            "completed_at": (live_now - timedelta(days=91)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    with pytest.raises(ValueError, match="Stale completed_at"):
        _validate_test_durations_provenance(base_durations, stale_ts)
    future_ts = _seal_provenance_receipt(
        {
            **mini_anchor,
            "completed_at": (live_now + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    with pytest.raises(ValueError, match="Future completed_at"):
        _validate_test_durations_provenance(base_durations, future_ts)

    bad_seal = {**mini_anchor, "provenance_sha256": "0" * 64}
    with pytest.raises(ValueError, match="provenance_sha256 mismatch"):
        _validate_test_durations_provenance(base_durations, bad_seal)

    with pytest.raises(ValueError, match="zip_sha256 mismatch"):
        _validate_test_durations_provenance(
            base_durations,
            mini_anchor,
            junit_zips={**mini_zips, "junit-shard-1": mini_zips["junit-shard-2"]},
        )

    # 6. Mandatory ordinary CI GitHub API verification entry:
    # Helper builds realistic offline GitHub REST API responses matching the real Actions schema.
    repo_slug = "seathatflowsinourveins/noesis"
    tests_tree_oid = "c" * 40
    gov_blob_oid = "d" * 40

    def _make_mock_gh(
        *,
        run_id: int = mini_run_id,
        head_sha: str = anchor_head_sha,
        tree_sha: str = anchor_tree_sha,
        run_conclusion: str = "success",
        run_created_at: str = fresh_created_iso,
        run_updated_at: str = fresh_completed_iso,
        art_meta: dict[str, dict[str, Any]] | None = None,
        zip_map: dict[str, bytes] | None = None,
        expired: bool = False,
        drop_shard: str | None = None,
        unknown_commit: bool = False,
        base_dur_oid: str = base_durations_blob_oid,
        base_gov_raw: bytes = base_gov_bytes,
    ) -> tuple[Callable[[str], Any], Callable[[str], bytes]]:
        arts_src = art_meta if art_meta is not None else mini_art_meta
        zips_src = zip_map if zip_map is not None else mini_zip_bytes
        shard_total = len(arts_src)
        jobs_list = [
            {
                "id": entry["job_id"],
                "name": (
                    f"Parallel Pytest (Shard {entry['shard_index']}/{shard_total}) "
                    "/ Run Pytest Shard"
                ),
                "status": "completed",
                "conclusion": entry["job_conclusion"],
            }
            for entry in arts_src.values()
        ]
        arts_list = [
            {
                "id": entry["artifact_id"],
                "name": name,
                "expired": expired,
                "digest": f"sha256:{entry['zip_sha256']}",
                "workflow_run": {"id": entry["source_run_id"]},
            }
            for name, entry in arts_src.items()
            if name != drop_shard
        ]
        bytes_by_art_id = {
            int(arts_src[name]["artifact_id"]): zips_src[name]
            for name in arts_src
            if name != drop_shard and name in zips_src
        }

        def _fetch_json(url: str) -> Any:
            prefix = f"https://api.github.com/repos/{repo_slug}"
            if url == f"{prefix}/actions/runs/{run_id}/attempts/1":
                return {
                    "id": run_id,
                    "run_attempt": 1,
                    "event": "push",
                    "head_branch": "main",
                    "head_sha": head_sha,
                    "path": ".github/workflows/ci.yml",
                    "status": "completed",
                    "conclusion": run_conclusion,
                    "created_at": run_created_at,
                    "updated_at": run_updated_at,
                }
            if url == f"{prefix}/commits/{head_sha}":
                if unknown_commit:
                    raise ValueError(f"GitHub API HTTP 422 for {url}")
                return {"sha": head_sha, "commit": {"tree": {"sha": tree_sha}}}
            if url.startswith(f"{prefix}/actions/runs/{run_id}/attempts/1/jobs"):
                return {"total_count": len(jobs_list), "jobs": jobs_list}
            if url.startswith(f"{prefix}/actions/runs/{run_id}/artifacts"):
                return {"total_count": len(arts_list), "artifacts": arts_list}
            if url == f"{prefix}/git/ref/heads/main":
                return {"ref": "refs/heads/main", "object": {"sha": base_branch_sha}}
            if url == f"{prefix}/commits/{base_branch_sha}":
                return {
                    "sha": base_branch_sha,
                    "commit": {"tree": {"sha": base_branch_tree_sha}},
                }
            if url == f"{prefix}/git/trees/{base_branch_tree_sha}":
                return {
                    "tree": [
                        {"path": ".test_durations", "sha": base_dur_oid},
                        {"path": "tests", "sha": tests_tree_oid},
                    ]
                }
            if url == f"{prefix}/git/trees/{tests_tree_oid}":
                return {
                    "tree": [
                        {"path": "test_github_landing_governance.py", "sha": gov_blob_oid},
                    ]
                }
            if url == f"{prefix}/git/blobs/{gov_blob_oid}":
                return {
                    "encoding": "base64",
                    "content": base64.b64encode(base_gov_raw).decode("ascii"),
                }
            raise ValueError(f"Unexpected mock GitHub API URL: {url}")

        def _fetch_bytes(url: str) -> bytes:
            for art_id, payload in bytes_by_art_id.items():
                if (
                    url
                    == f"https://api.github.com/repos/{repo_slug}/actions/artifacts/{art_id}/zip"
                ):
                    return payload
            raise ValueError(f"Unexpected mock artifact download URL: {url}")

        return _fetch_json, _fetch_bytes

    # Positive (1): Authentic Mode A on genuine git clone --depth=1 shallow checkout PASSES!
    fj_ok, fb_ok = _make_mock_gh()
    shallow_summary = _verify_test_durations_with_github_evidence(
        repo_root=shallow_repo,
        repo_slug=repo_slug,
        fetch_json=fj_ok,
        fetch_bytes=fb_ok,
        base_sha=base_branch_sha,
        event_name="pull_request",
    )
    assert shallow_summary["zip_download"] == "verified_xml_recomputed"
    assert shallow_summary["changed"] is False

    # Positive (5): Unchanged unrelated PR AFTER source artifact expiry (expired=True on
    # base-identical .test_durations + provenance) PASSES skipping ONLY ZIP download!
    fj_exp_ok, fb_exp_ok = _make_mock_gh(expired=True)
    expired_unchanged_summary = _verify_test_durations_with_github_evidence(
        repo_root=shallow_repo,
        repo_slug=repo_slug,
        fetch_json=fj_exp_ok,
        fetch_bytes=fb_exp_ok,
        base_sha=base_branch_sha,
        event_name="pull_request",
    )
    assert expired_unchanged_summary["changed"] is False
    assert expired_unchanged_summary["zip_download"] == "skipped_expired_unchanged"

    # P2-1 Positive: schedule & workflow_dispatch on verified refs/heads/main with expired=True
    # PASS skipping ONLY ZIP download, while non-main ref or mismatched SHA FAILS CLOSED!
    for sched_ev in ("schedule", "workflow_dispatch"):
        sched_summary = _verify_test_durations_with_github_evidence(
            repo_root=shallow_repo,
            repo_slug=repo_slug,
            fetch_json=fj_exp_ok,
            fetch_bytes=fb_exp_ok,
            base_sha=None,
            event_name=sched_ev,
            github_ref="refs/heads/main",
            github_sha=base_branch_sha,
        )
        assert sched_summary["changed"] is False
        assert sched_summary["zip_download"] == "skipped_expired_unchanged_main"
    with pytest.raises(ValueError, match="Expired GitHub Actions JUnit artifact"):
        _verify_test_durations_with_github_evidence(
            repo_root=shallow_repo,
            repo_slug=repo_slug,
            fetch_json=fj_exp_ok,
            fetch_bytes=fb_exp_ok,
            base_sha=None,
            event_name="workflow_dispatch",
            github_ref="refs/heads/feature-branch",
            github_sha=base_branch_sha,
        )
    with pytest.raises(ValueError, match="Expired GitHub Actions JUnit artifact"):
        _verify_test_durations_with_github_evidence(
            repo_root=shallow_repo,
            repo_slug=repo_slug,
            fetch_json=fj_exp_ok,
            fetch_bytes=fb_exp_ok,
            base_sha=None,
            event_name="workflow_dispatch",
            github_ref="refs/heads/main",
            github_sha="f" * 40,
        )

    # P1-3b Negative: sub-microsecond mutation (122.633 -> 122.63300009999999) fails closed on
    # BOTH O (ordinary pytest validator) AND F (Fast Quality Gate GitHub API verifier)!
    subus_durs = dict(base_durations)
    subus_durs[base_sorted[0]] = 122.63300009999999
    subus_prov = _seal_provenance_receipt(
        {
            **copy.deepcopy(mini_anchor),
            "pairs_sha256": _compute_test_durations_pairs_sha256(subus_durs),
        }
    )
    with pytest.raises(ValueError, match="Non-canonical sub-microsecond precision"):
        _validate_test_durations_provenance(subus_durs, subus_prov, repo_root=mini_repo)
    subus_repo = tmp_path / "subus_repo"
    (subus_repo / "tests").mkdir(parents=True)
    _write_mini_provenance_repo(subus_repo, subus_durs, subus_prov)
    with pytest.raises(ValueError, match="Non-canonical sub-microsecond precision"):
        _verify_test_durations_with_github_evidence(
            repo_root=subus_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )
    assert _canonicalize_duration_float(122.633, "canonical") == 122.633

    # Negative R2 controls through the EXACT SAME ordinary CI verification entry (ALL resealed!):
    neg_repo = tmp_path / "neg_gh_repo"
    (neg_repo / "tests").mkdir(parents=True)

    # (R2-1) reswap: swap two timings AND reseal pairs_sha256 + shard_pairs_sha256 + provenance!
    reswap_durs = dict(base_durations)
    k_a, k_b = base_sorted[0], base_sorted[-1]
    reswap_durs[k_a] = base_durations[k_b] + 1.25
    reswap_durs[k_b] = base_durations[k_a] + 0.75
    reswap_prov = copy.deepcopy(mini_anchor)
    reswap_prov["pairs_sha256"] = _compute_test_durations_pairs_sha256(reswap_durs)
    reswap_prov = _seal_provenance_receipt(reswap_prov)
    _write_mini_provenance_repo(neg_repo, reswap_durs, reswap_prov)
    with pytest.raises(ValueError, match="XML-recomputed pairs_sha256"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # (R2-2) forged: forge shard 1 zip_sha256 + reseal provenance!
    forged_prov = copy.deepcopy(mini_anchor)
    forged_prov["junit_artifacts"]["junit-shard-1"]["zip_sha256"] = "f" * 64
    forged_prov = _seal_provenance_receipt(forged_prov)
    _write_mini_provenance_repo(neg_repo, base_durations, forged_prov)
    with pytest.raises(ValueError, match="GitHub artifact digest mismatch"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # (R2-3) sharddigest: forge shard 1 shard_pairs_sha256 + reseal provenance!
    sharddig_prov = copy.deepcopy(mini_anchor)
    sharddig_prov["junit_artifacts"]["junit-shard-1"]["shard_pairs_sha256"] = "e" * 64
    sharddig_prov = _seal_provenance_receipt(sharddig_prov)
    _write_mini_provenance_repo(neg_repo, base_durations, sharddig_prov)
    with pytest.raises(ValueError, match="shard_pairs_sha256 mismatch"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # (R2-4) age: >90d old GitHub run rejected EVEN IF receipt completed_at forged fresh & resealed!
    _write_mini_provenance_repo(neg_repo, base_durations, mini_anchor)
    old_iso = (live_now - timedelta(days=95)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fj_old, fb_old = _make_mock_gh(run_created_at=old_iso, run_updated_at=old_iso)
    with pytest.raises(ValueError, match="Stale github_run.created_at"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_old,
            fetch_bytes=fb_old,
            base_sha=base_branch_sha,
        )

    # (R2-5) replay: older run_id < base_anchor.run_id resealed -> rejected!
    replay_run_id = mini_run_id - 10
    replay_prov = copy.deepcopy(mini_anchor)
    replay_prov["run_id"] = replay_run_id
    for art in replay_prov["junit_artifacts"].values():
        art["source_run_id"] = replay_run_id
    replay_prov = _seal_provenance_receipt(replay_prov)
    _write_mini_provenance_repo(neg_repo, base_durations, replay_prov)
    fj_rep, fb_rep = _make_mock_gh(run_id=replay_run_id, art_meta=replay_prov["junit_artifacts"])
    with pytest.raises(ValueError, match="run_id replay rejected"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_rep,
            fetch_bytes=fb_rep,
            base_sha=base_branch_sha,
        )

    # (R2-6) unknownbase: unknown/unavailable commit on GitHub API -> rejected!
    _write_mini_provenance_repo(neg_repo, base_durations, mini_anchor)
    fj_unk, fb_unk = _make_mock_gh(unknown_commit=True)
    with pytest.raises(ValueError, match="GitHub API HTTP 422"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_unk,
            fetch_bytes=fb_unk,
            base_sha=base_branch_sha,
        )

    # (R2-7) cancel: cancelled GitHub run 49462900411 EVEN IF receipt claims conclusion='success'!
    fj_can, fb_can = _make_mock_gh(run_conclusion="cancelled")
    with pytest.raises(ValueError, match="completed/success"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_can,
            fetch_bytes=fb_can,
            base_sha=base_branch_sha,
        )

    # (R2-8) partial: missing shard 4 artifact on GitHub API -> rejected!
    fj_part, fb_part = _make_mock_gh(drop_shard="junit-shard-4")
    with pytest.raises(ValueError, match="expected contiguous"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_part,
            fetch_bytes=fb_part,
            base_sha=base_branch_sha,
        )

    # (R2-9) expired-artifact-on-changed-durations: changed .test_durations with expired=True fails!
    changed_durs = {**base_durations, k_a: round(base_durations[k_a] + 0.001, 6)}
    changed_prov = _seal_provenance_receipt(
        {**mini_anchor, "pairs_sha256": _compute_test_durations_pairs_sha256(changed_durs)}
    )
    _write_mini_provenance_repo(neg_repo, changed_durs, changed_prov)
    with pytest.raises(ValueError, match="Expired GitHub Actions JUnit artifact"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_exp_ok,
            fetch_bytes=fb_exp_ok,
            base_sha=base_branch_sha,
        )

    # Positive (4): Next-main Mode A refresh with new future run_id (99999999999 >= base) PASSES!
    next_run_id = 99999999999
    next_prov = copy.deepcopy(mini_anchor)
    next_prov["run_id"] = next_run_id
    for art in next_prov["junit_artifacts"].values():
        art["source_run_id"] = next_run_id
    next_prov = _seal_provenance_receipt(next_prov)
    _write_mini_provenance_repo(neg_repo, base_durations, next_prov)
    fj_next, fb_next = _make_mock_gh(run_id=next_run_id, art_meta=next_prov["junit_artifacts"])
    next_summary = _verify_test_durations_with_github_evidence(
        repo_root=neg_repo,
        repo_slug=repo_slug,
        fetch_json=fj_next,
        fetch_bytes=fb_next,
        base_sha=base_branch_sha,
    )
    assert next_summary["run_id"] == next_run_id
    assert next_summary["zip_download"] == "verified_xml_recomputed"

    # 7. Genuine repo-mutation controls (+1 add, -1 remove, 1 rename, +26 add / -11 remove) AND
    # Mode B rename + bulk refresh through BOTH offline AND trusted GitHub API verification!
    # Remove helper governance file from mini_repo so pytest --collect-only sees only test_base.py.
    (mini_repo / "tests" / "test_github_landing_governance.py").unlink()

    # Genuine repo mutation (a): +1 addition fails closed by exact node_id name.
    base_file.write_text(
        base_src + "def test_added_one() -> None:\n    assert True\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as add1_exc:
        _validate_test_durations_bijection(base_durations, _collect_pytest_node_ids(mini_repo))
    assert "missing_node_ids(1)" in str(add1_exc.value)
    assert "tests/test_base.py::test_added_one" in str(add1_exc.value)

    # Genuine repo mutation (b): -1 removal fails closed by exact node_id name.
    base_file.write_text(
        "\n".join(f"def test_base_{idx:02d}() -> None:\n    assert True\n" for idx in range(15)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as rem1_exc:
        _validate_test_durations_bijection(base_durations, _collect_pytest_node_ids(mini_repo))
    assert "obsolete_keys(1)" in str(rem1_exc.value)
    assert "tests/test_base.py::test_base_15" in str(rem1_exc.value)

    # Genuine repo mutation (c): 1 rename fails closed naming BOTH new & old IDs, then Mode B
    # rename refresh PASSES through BOTH offline AND trusted GitHub API verification!
    base_file.write_text(
        base_src.replace("def test_base_15()", "def test_base_15_renamed()"), encoding="utf-8"
    )
    ren_collected = _collect_pytest_node_ids(mini_repo)
    with pytest.raises(ValueError) as ren1_exc:
        _validate_test_durations_bijection(base_durations, ren_collected)
    assert "tests/test_base.py::test_base_15_renamed" in str(ren1_exc.value)
    assert "tests/test_base.py::test_base_15" in str(ren1_exc.value)

    ren_xml_rel = MODE_B_DEFAULT_DELTA_XML_REL
    ren_xml_path = mini_repo / ren_xml_rel
    ren_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ren_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            "-q",
            f"--junitxml={ren_xml_path}",
            "tests/test_base.py::test_base_15_renamed",
        ],
        cwd=mini_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ren_proc.returncode == 0, ren_proc.stdout + ren_proc.stderr
    ren_measured_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    ren_xml_bytes = ren_xml_path.read_bytes()
    ren_added_id = "tests/test_base.py::test_base_15_renamed"
    ren_removed_id = "tests/test_base.py::test_base_15"
    ren_added_durs = _extract_durations_from_junit_xml(
        ren_xml_bytes, {ren_added_id}, require_all_passed=True
    )
    ren_durations = {
        **{k: v for k, v in base_durations.items() if k != ren_removed_id},
        **ren_added_durs,
    }
    ren_mode_b = _seal_provenance_receipt(
        {
            "schema_version": TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION,
            "source_mode": "main_push_green_plus_local_delta",
            "base_anchor": mini_anchor,
            "local_delta": {
                "attribution": "local_single_process_pytest_junit",
                "command": (
                    f"pytest -p no:xdist --junitxml={ren_xml_rel} "
                    "tests/test_base.py::test_base_15_renamed"
                ),
                "conclusion": "success",
                "measured_at": ren_measured_iso,
                "base_pair_count": mini_anchor["pair_count"],
                "base_pairs_sha256": mini_anchor["pairs_sha256"],
                "unchanged_pair_count": 15,
                "added_node_ids": [ren_added_id],
                "removed_node_ids": [ren_removed_id],
                "junit_xml_path": ren_xml_rel,
                "junit_xml_sha256": hashlib.sha256(ren_xml_bytes).hexdigest(),
                "delta_pairs_sha256": _compute_test_durations_pairs_sha256(ren_added_durs),
            },
            "pair_count": len(ren_durations),
            "pairs_sha256": _compute_test_durations_pairs_sha256(ren_durations),
        }
    )
    _validate_test_durations_bijection(ren_durations, ren_collected)
    # Both O (delta_junit_xml=None -> reads junit_xml_path from repo_root) AND F pass cleanly!
    _validate_test_durations_provenance(ren_durations, ren_mode_b, repo_root=mini_repo)
    _write_mini_provenance_repo(neg_repo, ren_durations, ren_mode_b)
    (neg_repo / ren_xml_rel).parent.mkdir(parents=True, exist_ok=True)
    (neg_repo / ren_xml_rel).write_bytes(ren_xml_bytes)
    ren_gh_summary = _verify_test_durations_with_github_evidence(
        repo_root=neg_repo,
        repo_slug=repo_slug,
        fetch_json=fj_ok,
        fetch_bytes=fb_ok,
        base_sha=base_branch_sha,
    )
    assert ren_gh_summary["source_mode"] == "main_push_green_plus_local_delta"
    assert ren_gh_summary["zip_download"] == "verified_xml_recomputed"

    # Genuine repo mutation (d): +26 additions and -11 removals fail closed by name before refresh,
    # then pass strict 0-drift + Mode B provenance (BOTH O and F) after revision-bound XML refresh!
    kept_src = "\n".join(
        f"def test_base_{idx:02d}() -> None:\n    assert True\n" for idx in range(5)
    )
    base_file.write_text(kept_src, encoding="utf-8")
    added_file = mini_tests / "test_added_feature.py"
    added_file.write_text(
        "\n".join(f"def test_feat_{idx:02d}() -> None:\n    assert True\n" for idx in range(26)),
        encoding="utf-8",
    )
    mutated_collected = _collect_pytest_node_ids(mini_repo)
    assert len(mutated_collected) == 16 - 11 + 26
    with pytest.raises(ValueError) as drift_26_11_exc:
        _validate_test_durations_bijection(base_durations, mutated_collected)
    drift_26_11_msg = str(drift_26_11_exc.value)
    assert "missing_node_ids(26)" in drift_26_11_msg
    assert "obsolete_keys(11)" in drift_26_11_msg
    assert "tests/test_added_feature.py::test_feat_00" in drift_26_11_msg
    assert "tests/test_base.py::test_base_15" in drift_26_11_msg

    delta_xml_rel = MODE_B_DEFAULT_DELTA_XML_REL
    delta_xml_path = mini_repo / delta_xml_rel
    delta_xml_path.parent.mkdir(parents=True, exist_ok=True)
    delta_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            "-q",
            f"--junitxml={delta_xml_path}",
            "tests/test_added_feature.py",
        ],
        cwd=mini_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert delta_proc.returncode == 0, delta_proc.stdout + delta_proc.stderr
    delta_measured_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    delta_xml_bytes = delta_xml_path.read_bytes()
    added_ids = sorted(
        n for n in mutated_collected if n.startswith("tests/test_added_feature.py::")
    )
    removed_ids = sorted(set(base_durations) - mutated_collected)
    assert len(added_ids) == 26 and len(removed_ids) == 11
    added_durs = _extract_durations_from_junit_xml(
        delta_xml_bytes, set(added_ids), require_all_passed=True
    )
    refreshed_mode_b_durations = {
        **{k: v for k, v in base_durations.items() if k not in set(removed_ids)},
        **added_durs,
    }
    mode_b_receipt = _seal_provenance_receipt(
        {
            "schema_version": TEST_DURATIONS_PROVENANCE_SCHEMA_VERSION,
            "source_mode": "main_push_green_plus_local_delta",
            "base_anchor": mini_anchor,
            "local_delta": {
                "attribution": "local_single_process_pytest_junit",
                "command": (
                    f"pytest -p no:xdist --junitxml={delta_xml_rel} tests/test_added_feature.py"
                ),
                "conclusion": "success",
                "measured_at": delta_measured_iso,
                "base_pair_count": mini_anchor["pair_count"],
                "base_pairs_sha256": mini_anchor["pairs_sha256"],
                "unchanged_pair_count": 5,
                "added_node_ids": added_ids,
                "removed_node_ids": removed_ids,
                "junit_xml_path": delta_xml_rel,
                "junit_xml_sha256": hashlib.sha256(delta_xml_bytes).hexdigest(),
                "delta_pairs_sha256": _compute_test_durations_pairs_sha256(added_durs),
            },
            "pair_count": len(refreshed_mode_b_durations),
            "pairs_sha256": _compute_test_durations_pairs_sha256(refreshed_mode_b_durations),
        }
    )
    _validate_test_durations_bijection(refreshed_mode_b_durations, mutated_collected)
    _validate_test_durations_provenance(
        refreshed_mode_b_durations, mode_b_receipt, repo_root=mini_repo
    )
    _write_mini_provenance_repo(neg_repo, refreshed_mode_b_durations, mode_b_receipt)
    (neg_repo / delta_xml_rel).write_bytes(delta_xml_bytes)
    bulk_gh_summary = _verify_test_durations_with_github_evidence(
        repo_root=neg_repo,
        repo_slug=repo_slug,
        fetch_json=fj_ok,
        fetch_bytes=fb_ok,
        base_sha=base_branch_sha,
    )
    assert bulk_gh_summary["source_mode"] == "main_push_green_plus_local_delta"
    assert bulk_gh_summary["zip_download"] == "verified_xml_recomputed"

    # P1-3a Negative Controls on BOTH O (delta_junit_xml=None) AND F:
    # (1) Tampering an added test duration (e.g. -> 123.002s) + resealing all hashes MUST fail!
    tampered_added_durs = dict(refreshed_mode_b_durations)
    tampered_added_durs[added_ids[0]] = 123.002
    tampered_added_prov = copy.deepcopy(mode_b_receipt)
    tampered_added_prov["local_delta"]["delta_pairs_sha256"] = _compute_test_durations_pairs_sha256(
        {nid: tampered_added_durs[nid] for nid in added_ids}
    )
    tampered_added_prov["pairs_sha256"] = _compute_test_durations_pairs_sha256(tampered_added_durs)
    tampered_added_prov = _seal_provenance_receipt(tampered_added_prov)
    with pytest.raises(ValueError, match="Mode B added timing float mismatch"):
        _validate_test_durations_provenance(
            tampered_added_durs, tampered_added_prov, repo_root=mini_repo
        )
    _write_mini_provenance_repo(neg_repo, tampered_added_durs, tampered_added_prov)
    with pytest.raises(ValueError, match="Mode B added timing float mismatch"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # (2) All-zero junit_xml_sha256 + resealed hashes MUST fail on BOTH O and F!
    zero_sha_prov = copy.deepcopy(mode_b_receipt)
    zero_sha_prov["local_delta"]["junit_xml_sha256"] = "0" * 64
    zero_sha_prov = _seal_provenance_receipt(zero_sha_prov)
    with pytest.raises(ValueError, match="non-zero junit_xml_sha256"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations, zero_sha_prov, repo_root=mini_repo
        )
    _write_mini_provenance_repo(neg_repo, refreshed_mode_b_durations, zero_sha_prov)
    with pytest.raises(ValueError, match="non-zero junit_xml_sha256"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # (3) Missing revision-bound JUnit XML file MUST fail on BOTH O and F!
    delta_xml_path.unlink()
    (neg_repo / delta_xml_rel).unlink()
    _write_mini_provenance_repo(neg_repo, refreshed_mode_b_durations, mode_b_receipt)
    with pytest.raises(ValueError, match="JUnit XML file missing"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations, mode_b_receipt, repo_root=mini_repo
        )
    with pytest.raises(ValueError, match="JUnit XML file missing"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # (4) Failed XML testcase (failures=1) MUST fail on BOTH O and F even if SHA-256 matches!
    failed_xml_bytes = delta_xml_bytes.replace(b'failures="0"', b'failures="1"', 1).replace(
        b"/>", b'><failure message="boom"/></testcase>', 1
    )
    failed_xml_prov = copy.deepcopy(mode_b_receipt)
    failed_xml_prov["local_delta"]["junit_xml_sha256"] = hashlib.sha256(
        failed_xml_bytes
    ).hexdigest()
    failed_xml_prov = _seal_provenance_receipt(failed_xml_prov)
    delta_xml_path.write_bytes(failed_xml_bytes)
    (neg_repo / delta_xml_rel).write_bytes(failed_xml_bytes)
    _write_mini_provenance_repo(neg_repo, refreshed_mode_b_durations, failed_xml_prov)
    with pytest.raises(ValueError, match="requires failures==0"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations, failed_xml_prov, repo_root=mini_repo
        )
    with pytest.raises(ValueError, match="requires failures==0"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )
    delta_xml_path.write_bytes(delta_xml_bytes)

    # (5) Path traversal in Mode B junit_xml_path MUST fail closed!
    trav_prov = copy.deepcopy(mode_b_receipt)
    trav_prov["local_delta"]["junit_xml_path"] = "../escape.xml"
    trav_prov = _seal_provenance_receipt(trav_prov)
    with pytest.raises(ValueError, match="traversal rejected"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations, trav_prov, repo_root=mini_repo
        )

    # (6) Mode B sub-microsecond tamper (122.63300009999999) fails closed on BOTH O and F!
    (neg_repo / delta_xml_rel).write_bytes(delta_xml_bytes)
    subus_b_durs = dict(refreshed_mode_b_durations)
    subus_b_durs["tests/test_base.py::test_base_00"] = 122.63300009999999
    subus_b_prov = _seal_provenance_receipt(
        {
            **copy.deepcopy(mode_b_receipt),
            "pairs_sha256": _compute_test_durations_pairs_sha256(subus_b_durs),
        }
    )
    with pytest.raises(ValueError, match="Non-canonical sub-microsecond precision"):
        _validate_test_durations_provenance(subus_b_durs, subus_b_prov, repo_root=mini_repo)
    _write_mini_provenance_repo(neg_repo, subus_b_durs, subus_b_prov)
    with pytest.raises(ValueError, match="Non-canonical sub-microsecond precision"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # Mode B negative control: tampering with an unchanged base timing + resealing MUST fail closed
    # under GitHub XML verification!
    tampered_unchanged = dict(refreshed_mode_b_durations)
    tampered_unchanged["tests/test_base.py::test_base_00"] = round(
        tampered_unchanged["tests/test_base.py::test_base_00"] + 5.0, 6
    )
    tampered_mode_b = _seal_provenance_receipt(
        {
            **mode_b_receipt,
            "pairs_sha256": _compute_test_durations_pairs_sha256(tampered_unchanged),
        }
    )
    _write_mini_provenance_repo(neg_repo, tampered_unchanged, tampered_mode_b)
    with pytest.raises(ValueError, match="unchanged base timing float mismatch"):
        _verify_test_durations_with_github_evidence(
            repo_root=neg_repo,
            repo_slug=repo_slug,
            fetch_json=fj_ok,
            fetch_bytes=fb_ok,
            base_sha=base_branch_sha,
        )

    # Mode B offline negative controls: cancelled local delta, dishonest attribution, tampered XML.
    bad_delta_cancelled = copy.deepcopy(mode_b_receipt)
    bad_delta_cancelled["local_delta"]["conclusion"] = "cancelled"
    with pytest.raises(ValueError, match="conclusion='success'"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations,
            _seal_provenance_receipt(bad_delta_cancelled),
            repo_root=mini_repo,
        )
    bad_delta_attr = copy.deepcopy(mode_b_receipt)
    bad_delta_attr["local_delta"]["attribution"] = "main_push_green"
    with pytest.raises(ValueError, match="honest attribution"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations,
            _seal_provenance_receipt(bad_delta_attr),
            repo_root=mini_repo,
        )
    with pytest.raises(ValueError, match="delta JUnit XML sha256 mismatch"):
        _validate_test_durations_provenance(
            refreshed_mode_b_durations,
            mode_b_receipt,
            repo_root=mini_repo,
            delta_junit_xml=delta_xml_bytes + b" ",
        )

    # Mode A MUST reject leftover .github/test-durations-delta.xml, and pass once removed!
    with pytest.raises(ValueError, match="Leftover Mode B delta XML"):
        _validate_test_durations_provenance(
            base_durations, mini_anchor, repo_root=mini_repo, junit_zips=mini_zips
        )
    delta_xml_path.unlink()
    added_file.unlink()
    base_file.write_text(base_src, encoding="utf-8")
    _validate_test_durations_bijection(base_durations, _collect_pytest_node_ids(mini_repo))
    _validate_test_durations_provenance(
        base_durations, mini_anchor, repo_root=mini_repo, junit_zips=mini_zips
    )
