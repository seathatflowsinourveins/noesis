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
    (tmp_path / "REVIEW.md").write_text("Review contract fixture\n")
    (tmp_path / "scripts/old.py").write_text("import yfinance\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return tmp_path


@POSIX
def test_staged_ast_keeps_first_filename_and_all_rules(repo: Path) -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    (hook,) = [h for r in config["repos"] for h in r["hooks"] if h["id"] == "ast-grep"]
    assert hook["pass_filenames"] is True and not hook.get("always_run")
    for suffix in [
        "py",
        "pyi",
        "py3",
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
    # On Linux the hook deliberately looks up local venv executables before PATH.
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/ast-grep").symlink_to(Path(sys.executable).parent / "ast-grep")
    good = "-two words.json"
    (repo / good).write_text("{}")
    env = {"PATH": os.environ["PATH"], "HOME": str(repo), "UV_OFFLINE": "1"}
    clean = subprocess.run([*command, good], cwd=repo, env=env, capture_output=True, text=True)
    assert clean.returncode == 0, clean.stderr
    rejected = subprocess.run(
        [*command, "scripts/old.py", good], cwd=repo, env=env, capture_output=True, text=True
    )
    assert rejected.returncode and "no-banned-library-import" in rejected.stdout + rejected.stderr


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


@POSIX
@pytest.mark.parametrize(
    "recipe,model",
    [
        ("review-claude", "claude-opus-5-5"),
        ("review-fable", "claude-fable-5-2"),
        ("review-codex", None),
        ("review-eval-builder", "claude-opus-5-5"),
    ],
)
def test_native_review_argv_stdin_and_refusals(repo: Path, recipe: str, model: str | None) -> None:
    (repo / "message.txt").write_text("committed change\n")
    _git(repo, "add", "message.txt")
    _git(repo, "commit", "-qm", "change")
    (repo / "message.txt").write_text("unstaged fixture\n")
    # Never start a provider. Record only arguments, stdin and presence of synthetic flags.
    capture = repo / "capture"
    stub = repo / ("claude" if model else "codex")
    flags = ("ANTHROPIC_API_KEY", "DISABLE_TELEMETRY", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")
    stub.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"json.dump([sys.argv[1:],sys.stdin.read(),[k for k in {flags!r} if k in os.environ]],"
        "open('capture','w'))\n"
    )
    stub.chmod(0o755)
    # A routing regression must not reach the other installed provider either.
    (repo / ("codex" if model else "claude")).symlink_to(stub)

    def review(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [_executable("just"), recipe, *args],
            cwd=repo,
            input="",
            text=True,
            env={
                "PATH": f"{repo}:{os.environ['PATH']}",
                "HOME": str(repo),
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
        assert argv[argv.index("--effort") + 1] == "medium"
        assert argv[argv.index("--tools") + 1] == ""
        assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {}}
        assert {"--strict-mcp-config", "--no-session-persistence", "-p"} <= set(argv)
        assert "Review contract fixture" in stdin and "+committed change" in stdin
        assert "unstaged fixture" not in stdin
    else:
        assert argv[:3] == ["review", "--base", "origin/main"]
        assert {
            "--strict-config",
            "sandbox_mode=read-only",
            "mcp_servers.edgartools.enabled=false",
        } <= set(argv)
    capture.unlink()
    for invalid in ("--help", "missing; touch injected"):
        assert (
            review(invalid).returncode and not capture.exists() and not (repo / "injected").exists()
        )
    with (repo / ".gitleaks.toml").open("a") as config:
        config.write('\n[[rules]]\nid = "fixture"\nregex = "blocked-payload"\n')
    (repo / "message.txt").write_text("blocked-payload\n")
    _git(repo, "commit", "-qm", "synthetic leak", "--", "message.txt")
    refused = review("HEAD^")
    assert refused.returncode and not capture.exists()
    assert "blocked-payload" not in refused.stdout + refused.stderr
    (repo / "protected.pem").write_text("fixture only")
    _git(repo, "add", "protected.pem")
    _git(repo, "commit", "-qm", "protected path")
    assert review("HEAD^").returncode and not capture.exists()


def test_review_corpus_and_immutable_defaults() -> None:
    section = (
        (ROOT / "REVIEW.md")
        .read_text()
        .split("## Native CLI Review & /eval-builder Benchmark Corpus")[1]
    )
    assert re.findall(r"#(\d+)", section) == CORPUS
    assert "<= 50%" in section and "/code-review" in section
    for recipe in ("claude", "fable", "codex", "eval-builder"):
        assert f"just review-{recipe}" in section
    assert hashlib.sha256((ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
    safety = json.loads((ROOT / "ARCHITECTURE_MANIFEST.json").read_text())["safety_invariants"]
    assert safety["live_execution_enabled"] is False and safety["zero_self_invented_hooks"] is True
