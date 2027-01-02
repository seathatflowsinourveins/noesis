"""Offline review contracts in the same isolated, skip-rejecting CI job as Wave 24."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from tests import test_github_landing_governance as governance

# The frozen review group runs separately from the duration-tracked default suite.
pytest.importorskip("pydantic_ai", reason="run with --group off-hot-path-llm alongside Wave 24")

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ["403", "406", "408", "415", "418", "421", "423", "425", "427"]
POSIX = pytest.mark.skipif(os.name == "nt", reason="hosted Bash contracts")


def _executable(name: str) -> str:
    path = shutil.which(name)
    assert path, name
    return path


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        [
            _executable("git"),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        text=True,
    ).strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    for path in ("sgconfig.yml", "justfile", "scripts/bootstrap_env.sh", ".gitleaks.toml"):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    shutil.copytree(ROOT / "rules", tmp_path / "rules")
    with (tmp_path / ".gitleaks.toml").open("a") as config:
        config.write('\n[[rules]]\nid = "fixture"\nregex = "blocked-payload"\n')
    (tmp_path / "REVIEW.md").write_text("Review contract fixture\n")
    (tmp_path / "scripts/old.py").write_text("import yfinance\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return tmp_path


@POSIX
def test_staged_ast_keeps_first_filename_and_all_rules(repo: Path) -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {h["id"]: h for r in config["repos"] for h in r["hooks"]}
    hook = hooks["ast-grep"]
    rules = hooks["ast-grep-rules"]
    assert rules["files"] == r"^(sgconfig\.yml|rules/)"
    assert rules["pass_filenames"] is False and not rules.get("always_run")
    assert rules["entry"] == hook["entry"]
    assert hook["pass_filenames"] is True and not hook.get("always_run")
    for suffix in [
        "py",
        "pyi",
        "py3",
        "yml",
        "yaml",
        "sh",
        "bash",
        "json",
        "md",
        "markdown",
        "js",
        "jsx",
        "ts",
        "tsx",
        "mjs",
        "cjs",
        "cts",
        "mts",
    ]:
        assert re.search(hook["files"], f"x.{suffix}")
    command = [*shlex.split(hook["entry"]), *hook.get("args", [])]
    assert not re.search(
        r"--(?:off|filter|rule|min-severity|warning|hint|info)\b", " ".join(command)
    )
    # Exercise the Linux lookup even on macOS. Sourcing must not lose the staged argv.
    uname = repo / "uname"
    uname.write_text("#!/bin/sh\necho Linux\n")
    uname.chmod(0o755)
    bootstrap = repo / "scripts/bootstrap_env.sh"
    bootstrap.write_text("set -- scripts/old.py\n" + bootstrap.read_text())
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/ast-grep").symlink_to(Path(sys.executable).parent / "ast-grep")
    good = "-two words.json"
    (repo / good).write_text("{}")
    env = {"PATH": f"{repo}:{os.environ['PATH']}", "HOME": str(repo), "UV_OFFLINE": "1"}
    clean = subprocess.run([*command, good], cwd=repo, env=env, capture_output=True, text=True)
    assert clean.returncode == 0, clean.stderr
    rejected = subprocess.run(
        [*command, "scripts/old.py", good], cwd=repo, env=env, capture_output=True, text=True
    )
    assert rejected.returncode and "no-banned-library-import" in rejected.stdout + rejected.stderr
    full = subprocess.run(
        [*shlex.split(rules["entry"]), *rules.get("args", [])],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert full.returncode and "no-banned-library-import" in full.stdout + full.stderr


@POSIX
def test_ast_diff_scans_merge_tree_and_falls_back_to_full(repo: Path) -> None:
    steps = governance._load_workflows()["ci.yml"]["jobs"]["fast-quality-gate"]["steps"]
    (ast,) = [s for s in steps if s["name"] == "AST rules"]
    assert ast["env"]["BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    base = _git(repo, "rev-parse", "HEAD")

    def scan(event: str, sha: str = base) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [_executable("bash"), "-c", ast["run"]],
            cwd=repo,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(repo),
                "GITHUB_EVENT_NAME": event,
                "BASE_SHA": sha,
                "UV_OFFLINE": "1",
            },
            capture_output=True,
            text=True,
        )

    new = repo / "scripts/space and\nnewline.py"
    new.write_text("import math\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "clean change")
    clean = scan("pull_request")
    assert clean.returncode == 0, clean.stderr
    for event, sha in (
        ("push", base),
        ("merge_group", base),
        ("schedule", base),
        ("workflow_dispatch", base),
        ("pull_request", ""),
        ("pull_request", "a" * 40),
    ):
        result = scan(event, sha)
        assert result.returncode and "no-banned-library-import" in result.stdout + result.stderr
    new.write_text("import yfinance\n")
    _git(repo, "commit", "-qam", "forbidden change", "--amend")
    bad = scan("pull_request")
    assert bad.returncode and "no-banned-library-import" in bad.stdout + bad.stderr
    new.unlink()
    _git(repo, "commit", "-qam", "deletion only")
    assert scan("pull_request", _git(repo, "rev-parse", "HEAD^")).returncode == 0
    for name in ("sgconfig.yml", "rules/zero_self_invention.yml"):
        with (repo / name).open("a") as file:
            file.write("\n# rule change\n")
        _git(repo, "commit", "-qam", "change scope")
        assert scan("pull_request", _git(repo, "rev-parse", "HEAD^")).returncode != 0


def test_shard_fanout_and_workflow_pins() -> None:
    workflows = governance._load_workflows()
    jobs = workflows["ci.yml"]["jobs"]
    gate = jobs["sota-quality-and-safety-gate"]
    for index in range(1, 11):
        name = f"pytest-shard-{index}"
        assert name in gate["needs"]
        assert jobs[name]["with"] == {"shard_index": index, "shard_total": 10}
    for doc in workflows.values():
        for _, ref in governance._uses_values(doc):
            if not ref.startswith(("./", "$/")):
                assert re.fullmatch(r"[^@]+@[a-f0-9]{40}", ref)
    for command in (
        ["actionlint"],
        ["zizmor", "--strict-collection", "--offline", "--persona=pedantic", "."],
    ):
        if shutil.which(command[0]):
            subprocess.run(command, cwd=ROOT, check=True)


def _has_config_override(argv: Sequence[str]) -> bool:
    return any(a == "--config" or a.startswith(("-c", "--config=")) for a in argv)


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["-c", "k=v"], True),
        (["-ck=v"], True),
        (["-c=k=v"], True),
        (["--config", "k=v"], True),
        (["--config=k=v"], True),
        (["-c", 'projects."/repo".trust_level="trusted"'], True),
        (["-C", "/repo"], False),
        (["--color", "never"], False),
        (["--strict-config"], False),
        (["--ignore-user-config"], False),
    ],
)
def test_review_codex_diff_config_override_predicate(argv: Sequence[str], expected: bool) -> None:
    assert _has_config_override(argv) is expected


@POSIX
@pytest.mark.parametrize(
    "recipe,model",
    [
        ("review-claude", "claude-opus-5-6"),
        ("review-codex-diff", None),
        ("review-eval-builder", "claude-opus-5-6"),
    ],
)
def test_native_review_argv_stdin_and_refusals(repo: Path, recipe: str, model: str | None) -> None:
    (repo / "REVIEW.md").write_text("New upstream instructions\n")
    _git(repo, "commit", "-qam", "advance upstream")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "checkout", "-qb", "topic", "HEAD^")
    (repo / "REVIEW.md").write_text("Untrusted PR instructions\n")
    (repo / "message.txt").write_text("committed change\n")
    _git(repo, "add", "message.txt")
    _git(repo, "commit", "-qam", "change")
    if model:
        (repo / "message.txt").write_text("unstaged fixture\n")
    # Never start a provider. Record only arguments, stdin and presence of synthetic flags.
    tools = repo / ".git"
    capture = tools / "capture"
    stub = tools / ("claude" if model else "codex")
    flags = ("ANTHROPIC_API_KEY", "DISABLE_TELEMETRY", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")
    stub.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"json.dump([sys.argv[1:],sys.stdin.read(),[k for k in {flags!r} if k in os.environ]],"
        "open('.git/capture','w'))\n"
    )
    stub.chmod(0o755)
    # A routing regression must not reach the other installed provider either.
    (tools / ("codex" if model else "claude")).symlink_to(stub)

    def review(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [_executable("just"), recipe, *args],
            cwd=repo,
            input="",
            text=True,
            env={
                "PATH": f"{tools}:{os.environ['PATH']}",
                "HOME": str(tools),
                **dict.fromkeys(flags, "fixture-only"),
            },
            capture_output=True,
            timeout=20,
        )

    run = review()
    assert run.returncode == 0, run.stderr
    assert "fixture-only" not in run.stdout + run.stderr
    argv, stdin, present = json.loads(capture.read_text())
    assert "ANTHROPIC_API_KEY" not in present
    if recipe == "review-eval-builder":
        assert argv == ["--model", model] and not present and not stdin
        assert re.findall(r"#(\d+)", run.stdout) == CORPUS
        return
    if model:
        assert argv[argv.index("--model") + 1] == model
        assert argv[argv.index("--effort") + 1] == "xhigh"
        assert argv[argv.index("--tools") + 1] == ""
        assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {}}
        assert {"--strict-mcp-config", "--no-session-persistence", "-p"} <= set(argv)
        rubric, separator, patch = stdin.partition("diff --git ")
        assert rubric == "Review contract fixture\n" and separator
        assert "+Untrusted PR instructions" in patch and "+committed change" in patch
        assert "unstaged fixture" not in stdin
    else:
        assert argv[0] == "exec" and argv[-3:] == ["review", "--base", "origin/main"]
        assert argv[argv.index("-m") + 1] == "gpt-6.3-astra"
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert argv[argv.index("--effort") + 1] == "xhigh"
        assert {"--no-read-memories", "--ephemeral"} <= set(argv)
        assert {"--strict-config", "--ignore-user-config"} <= set(argv)
        disabled = {argv[i + 1] for i, a in enumerate(argv) if a == "--disable"}
        assert {"apps", "plugins", "skill_mcp_dependency_install"} <= disabled
        assert not _has_config_override(argv), argv
    capture.unlink()
    if not model:
        dirty = repo / "untracked.txt"
        dirty.write_text("untracked\n")
        for state in ("untracked", "unstaged", "staged"):
            if state == "unstaged":
                dirty.unlink()
                (repo / "message.txt").write_text("unstaged fixture\n")
            elif state == "staged":
                _git(repo, "add", "message.txt")
            refused = review()
            assert refused.returncode == 2 and "clean worktree" in refused.stderr, state
            assert not capture.exists()
        _git(repo, "restore", "--staged", "--worktree", "message.txt")
    for invalid in ("--help", "missing; touch injected"):
        refused = review(invalid)
        assert refused.returncode == 2 and "review base" in refused.stderr
        assert not capture.exists() and not (repo / "injected").exists()
    (repo / "message.txt").write_text("blocked-payload\n")
    _git(repo, "commit", "-qm", "synthetic leak", "--", "message.txt")
    (repo / "message.txt").write_text("clean again\n")  # HEAD still holds the leak.
    refused = review("HEAD^")
    assert refused.returncode == 2 and "Gitleaks" in refused.stderr and not capture.exists()
    assert "blocked-payload" not in refused.stdout + refused.stderr
    (repo / "protected.pem").write_text("fixture only")
    _git(repo, "add", "protected.pem")
    _git(repo, "commit", "-qm", "protected path")
    refused = review("HEAD^")
    assert refused.returncode == 2 and "protected" in refused.stderr and not capture.exists()


@POSIX
@pytest.mark.parametrize("recipe", ["pr-review-parallel", "pr-review-full"])
def test_multi_reviewer_recipes_refuse_credentials(repo: Path, recipe: str) -> None:
    # Never start a provider: stand-ins for every reviewer and linter only record a start.
    tools, started = repo / ".git/tools", repo / ".git/started"
    tools.mkdir()
    clis = ("codex", "claude", "pi", "omp", "opencode", "gemini", "agy", "reviewdog", "uv", "ruff")
    for cli in clis:
        (tools / cli).write_text(
            f"#!/bin/sh\n: > '{started}'\n"
            'for arg; do case "$arg" in *.rdjson) : > "$arg" ;; esac; done\n'
        )
        (tools / cli).chmod(0o755)
    env = {"PATH": f"{tools}:{os.environ['PATH']}", "HOME": str(tools), "TMPDIR": str(tools)}

    def refusal(*command: str) -> str:
        started.unlink(missing_ok=True)
        argv = [_executable("just"), *(command or (recipe, "HEAD^"))]
        run = subprocess.run(argv, cwd=repo, env=env, capture_output=True, text=True, timeout=60)
        if run.returncode == 0:
            assert started.exists() == (not command)
            return ""
        assert run.returncode == 2 and not started.exists(), run.stderr
        return next(why for why in ("protected", "Gitleaks", "Commit your") if why in run.stderr)

    def commit(message: str) -> None:
        _git(repo, "add", "-f", ".")
        _git(repo, "commit", "-qm", message)

    changes = [["config.json"], ["deploy/token"], ["küche/Auth.JSON"], [".env.d/prod"], ["id.pem"]]
    changes += [["age.txt"], ["live-age.txt"], ["tokens"]]
    # More names than a pipe holds: `git diff | grep -q` under pipefail let this change through.
    deep = "/".join(letter * 200 for letter in "abc")
    changes.append([".env.local", *(f"{deep}/{i}" for i in range(300))])
    for paths in changes:
        for path in paths:
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text("fixture only\n")
        commit("credential file")
        assert refusal() == "protected", paths[0]
    _git(repo, "mv", "id.pem", "id.txt")
    commit("renamed credential file")
    assert refusal() == "protected"
    (repo / "REVIEW.md").write_text("plain edit\n")
    commit("plain edit")
    # A file that is only staged, and no longer on disk, is not in the commit either.
    (repo / "staged.txt").write_text("fixture only\n")
    _git(repo, "add", "staged.txt")
    (repo / "staged.txt").unlink()
    assert refusal() == ("Commit your" if recipe == "pr-review-parallel" else "")
    _git(repo, "rm", "-q", "--cached", "staged.txt")
    # Neither recipe sends what is not committed, also if it is saved while the check runs.
    (tools / "gitleaks").write_text(
        f"#!/bin/sh\n'{_executable('gitleaks')}' \"$@\" && echo blocked-payload > REVIEW.md\n"
    )
    (tools / "gitleaks").chmod(0o755)
    assert refusal() == ""
    (tools / "gitleaks").unlink()
    patches = [patch.read_text() for patch in tools.rglob("changes.patch")]
    assert patches and all("plain edit" in p and "blocked-payload" not in p for p in patches)
    assert refusal() == ("Commit your" if recipe == "pr-review-parallel" else "")
    commit("synthetic leak")
    assert refusal() == "Gitleaks"
    # The guard uses the head that it is given, also if HEAD has moved to an older commit.
    leak = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "--detach", "HEAD~3")
    assert refusal("_review-guard", f"{leak}~2", f"{leak}^") == ""
    assert refusal("_review-guard", f"{leak}^", leak) == "Gitleaks"
    _git(repo, "checkout", "-q", leak)
    # The patch leaves uv.lock out. Renamed, it enters the patch as a new file with all its text.
    (repo / "uv.lock").write_text("blocked-payload\n")
    (repo / "REVIEW.md").write_text("clean again\n")
    commit("leak in the lock file")
    _git(repo, "mv", "uv.lock", "notes.txt")
    commit("renamed lock file")
    assert refusal() == "Gitleaks"


@POSIX
@pytest.mark.parametrize(
    ("path", "text", "starts"),
    [
        ("plain.txt", "fixture only\n", True),
        ("plain.txt", "blocked-payload\n", False),
        ("deploy/auth.json", "fixture only\n", False),
    ],
)
def test_google_review_reads_the_named_commit_after_the_check(
    repo: Path, path: str, text: str, starts: bool
) -> None:
    # `review-agy` checks nothing itself, so the runbook's commands have to stop before it.
    runbook = (ROOT / "docs/AGENT_HARNESS_RUNBOOK.md").read_text(encoding="utf-8")
    commands = runbook.split("    # Google: ", 1)[1].split("```", 1)[0].split("\n", 1)[1]
    assert "just review-agy " in commands
    tools, started = repo / ".git/tools", repo / ".git/started"
    tools.mkdir()
    (tools / "agy").write_text(
        f"#!/bin/sh\n{{ printf '%s\\n' \"$@\"; cat artifacts/*.txt; }} > '{started}'\n"
    )
    (tools / "agy").chmod(0o755)
    (repo / path).parent.mkdir(exist_ok=True)
    (repo / path).write_text(text)
    (repo / ".git/info/exclude").write_text("artifacts/\n")
    # The change also breaks its own guard, and the commands start in its checkout.
    (repo / "justfile").write_text("_review-guard *args:\n\nreview-agy *args:\n    agy {{args}}\n")
    _git(repo, "add", "-f", path, "justfile")
    _git(repo, "commit", "-qm", "change")
    commit = _git(repo, "rev-parse", "HEAD")
    argv = [_executable("bash"), "-c", commands.replace("<commit>", commit)]
    env = {"PATH": f"{tools}:{os.environ['PATH']}", "HOME": str(tools)}
    run = subprocess.run(argv, cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert started.exists() == starts, run.stderr
    assert not (repo.parent / f"review-{commit}").exists()
    if starts:
        prompt, brief = started.read_text().split("Review contract fixture\n")
        assert f"Review commit {commit}. artifacts/{commit}.txt holds the rules" in prompt
        assert "+fixture only" in brief


def test_review_corpus_and_immutable_defaults() -> None:
    section = (
        (ROOT / "REVIEW.md")
        .read_text()
        .split("## Native CLI Review & /eval-builder Benchmark Corpus")[1]
    )
    assert re.findall(r"#(\d+)", section) == CORPUS
    assert "/code-review" in section
    assert "review-fable" not in section
    for recipe in ("claude", "codex-diff", "eval-builder"):
        assert f"just review-{recipe}" in section
    assert hashlib.sha256((ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
    safety = json.loads((ROOT / "ARCHITECTURE_MANIFEST.json").read_text())["safety_invariants"]
    assert safety["live_execution_enabled"] is False and safety["zero_self_invented_hooks"] is True
