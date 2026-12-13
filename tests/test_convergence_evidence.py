"""Exercise the two service stages with synthetic Git, Orca, host and service inputs."""

import hashlib
import json
import shlex
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts import build_sota_tracking_manifest as tracking
from scripts import run_multi_runtime_convergence as audit

ROOT = Path(__file__).resolve().parents[1]
HEAD = "a" * 40
OLD = "b" * 40
TAB = "AGY-EXT4-CONV"
PR_B = pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Item 899 PR B runtime/model scope"
)


@pytest.fixture
def station(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "repo"
    (repo / ".codex").mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src", target_is_directory=True)
    (repo / ".codex/config.toml").write_text(
        'model="gpt-6.2-astra"\nmodel_reasoning_effort="xhigh"\nservice_tier="default"\n'
        "[features]\nfast_mode=false\nultrafast_mode=false\n"
    )
    monkeypatch.setenv("TIER0_STATE_ROOT", str(tmp_path))
    (tmp_path / "prod_sync_last_applied_sha").write_text(OLD + "\n")
    monkeypatch.setattr(tracking, "_inspect_live_execution_flags", lambda *_: (False, []))
    monkeypatch.setattr(tracking, "_collect_repo_manifests", lambda *_: [])
    monkeypatch.setattr(tracking, "_audit_github_automation", lambda *a, **kw: ({}, []))
    monkeypatch.setattr(tracking, "_is_git_worktree", lambda *_: True)
    for name in (
        "probe_xerj_version_parity",
        "probe_pi_project_trust",
        "probe_omp_mcp_portability",
        "probe_agy_cli_parity",
        "probe_omniroute_health",
        "_probe_cli_version",
        "_probe_user_scope_harnesses",
    ):
        monkeypatch.setattr(audit, name, lambda *a, **kw: {})
    machine = SimpleNamespace(
        repo=repo, state="ready", calls=[], git=[], head=HEAD, count=0, fail=0
    )

    def parity(*args, **kwargs):
        machine.count += 1
        ok = machine.count != machine.fail
        return {
            "ok": ok,
            "errors": [] if ok else ["fixture_drift"],
            "checks": {
                "ssot_and_byte_budget": {"agents_md_bytes": 42},
                "mcp_parity_6x6": {"parity_count": "6/6"},
            },
        }

    def run(args, **kwargs):
        if Path(args[0]).name == "git":
            machine.git.append(args)
            if "status" in args:
                result = f"# branch.oid {machine.head}\0# branch.head main\0? dirty\nname\0? new\0"
                machine.head = OLD  # fast-forward between the status and immutable tree lookup
            elif "rev-parse" in args and args[-1] == HEAD + "^{tree}":
                result = "c" * 40
            else:
                assert args[-1] == "HEAD"
                result = machine.head
            return SimpleNamespace(
                returncode=0, stdout=result if kwargs.get("text") else result.encode()
            )
        assert args[0] == "fixture-orca"
        machine.calls.append(args[1])
        reachable = machine.state in {"ready", "graph_not_ready"}
        payload = (
            {"worktrees": []}
            if args[1] == "worktree"
            else {
                "runtime": {
                    "state": machine.state,
                    "reachable": reachable,
                    "appVersion": "1.4.304",
                    "runtimeId": "fixture",
                    "capabilities": ["test"],
                },
                "app": {"desktopWindowStatus": "synthetic", "running": reachable},
                "graph": {"state": "ready" if machine.state == "ready" else "not_running"},
            }
        )
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "result": payload}))

    monkeypatch.setattr(audit, "run_repo_parity_audit", parity)
    for module in (tracking, audit):
        monkeypatch.setattr(module, "_resolve_orca_executable", lambda: "fixture-orca")
        monkeypatch.setattr(
            module, "subprocess", SimpleNamespace(run=run, SubprocessError=RuntimeError)
        )
    return machine


def write_tab(repo: Path, case: str) -> Path:
    now = datetime.now(UTC)
    stamp = now.isoformat()
    path = repo / "tabs.json"
    artifact = repo / "output.json"
    revision = OLD if case == "historical" else HEAD
    inner: dict[str, Any] = dict(
        ok=True,
        status="completed",
        generated_at_utc=stamp,
        exit_code=0,
        git_head_sha=revision,
        worktree=str(repo),
        tab_id="fixture",
    )
    if case in {
        "historical",
        "execution",
        "rewrite",
        "stale",
        "inconsistent",
        "missing_command",
        "missing_start",
        "missing_end",
        "missing_hash",
        "missing_exit",
    }:
        inner.update(
            tab_id=TAB,
            producer="fixture-run",
            checks={"parity": True},
            execution={
                "producer": "fixture-run",
                "revision": revision,
                "command": "fixture check",
                "exit_code": 0,
                "started_at_utc": (now - timedelta(seconds=2)).isoformat(),
                "ended_at_utc": stamp,
                "output_sha256": hashlib.sha256(b"output").hexdigest(),
            },
        )
        if case == "rewrite":
            inner.update(
                git_head_sha=OLD,
                generated_at_utc=(now - timedelta(days=1)).isoformat(),
                producer="old-run",
            )
            del inner["execution"]
            artifact.write_text(json.dumps(inner))
            inner = json.loads(artifact.read_bytes())
            inner.update(git_head_sha=HEAD, generated_at_utc=stamp)
        if case == "inconsistent":
            inner["execution"]["revision"] = OLD
        for suffix, key in {
            "command": "command",
            "start": "started_at_utc",
            "end": "ended_at_utc",
            "hash": "output_sha256",
            "exit": "exit_code",
        }.items():
            if case == "missing_" + suffix:
                del inner["execution"][key]
    inner.update(
        {
            "negative": {"ok": False},
            "zero": {"ok": 0},
            "string": {"ok": "false"},
            "cancelled": {"status": "cancelled"},
            "nonzero": {"exit_code": 1},
            "old_inner": {"git_head_sha": OLD},
        }.get(case, {})
    )
    if case in {"outer_only", "no_outcome"}:
        del inner["ok"]
    raw = json.dumps(inner)
    if case == "two_outcomes":
        raw = '{"ok":false,' + raw[1:]
    if case == "two_revisions":
        raw = '{"git_head_sha":"' + OLD + '",' + raw[1:]
    if case.startswith("blank"):
        raw = ""
    artifact.write_text(raw)
    outer: dict[str, Any] = dict(
        id=inner["tab_id"],
        title="test",
        terminal_handle="test",
        framework="claude",
        model="fixture",
        sandbox="read-only",
        effort="high",
        worktree=str(repo),
        output_artifact=str(artifact),
        output_artifact_sha256="f" * 64
        if case == "digest"
        else hashlib.sha256(raw.encode()).hexdigest(),
        output_artifact_generated_at_utc=stamp,
        output_artifact_commit_sha=OLD if case in {"old_outer", "stale"} else revision,
        output_artifact_ok=1 if case == "blank_ok" else True,
        output_artifact_allow_empty={
            "blank_str": "true",
            "blank_number": 1,
            "blank_denied": "false",
        }.get(case, not raw),
        status=case if case in {"failed", "queued"} else "completed",
    )
    if case == "no_outcome":
        del outer["output_artifact_ok"]
    if case == "no_model":
        del outer["model"]
    data = json.dumps({"generated_at_utc": stamp, "tabs": [outer]})
    if case == "two_tabs":
        data = '{"tabs":[],' + data[1:]
    if case != "absent":
        path.write_text(
            {"null": "null", "list": "[]", "no_tabs": "{}", "corrupt": "{", "empty": ""}.get(
                case, data
            )
        )
    return path


def dedicated(station, capsys, case, *flags):
    rc = tracking.main(
        [
            "--strict",
            "--json",
            "--no-output",
            "--tab-manifest",
            str(write_tab(station.repo, case)),
            "--repo-root",
            str(station.repo),
            *flags,
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is (rc == 0) and doc["risk_kernel_ok"] and not doc["live_execution_enabled"]
    assert all(v.startswith("orca_tab_manifest_error:") for v in doc["sota_policy_violations"])
    return rc, doc["orca_fleet"]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("null", "not_mapping"),
        ("two_tabs", "duplicate_key:tabs"),
        ("two_revisions", "duplicate_key:git_head_sha"),
        ("two_outcomes", "duplicate_key:ok"),
        ("string", "ok_not_boolean"),
        ("zero", "ok_not_boolean"),
        ("blank_str", "output_artifact_allow_empty"),
        ("blank_number", "output_artifact_allow_empty"),
        ("blank_ok", "output_artifact_ok"),
        ("cancelled", "cancelled"),
        ("rewrite", "execution_unverified"),
        ("historical", "commit_sha_mismatch"),
    ],
)
def test_refusal_reason(station, capsys, case, reason):
    rc, fleet = dedicated(station, capsys, case)
    assert rc == 1 and fleet["tab_manifest_ok"] is False
    assert reason in " ".join(fleet["tab_errors"])


@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "empty",
        "corrupt",
        "list",
        "no_tabs",
        "no_outcome",
        "failed",
        "old_outer",
        "old_inner",
        "negative",
        "nonzero",
        "digest",
        "blank_denied",
    ],
)
def test_existing_refusals(station, capsys, case):
    rc, fleet = dedicated(station, capsys, case)
    assert rc == 1 and fleet["tab_manifest_ok"] is False and fleet["tab_errors"]


@pytest.mark.parametrize("case", ["good", "outer_only", "blank_valid", "queued"])
def test_valid_shapes(station, capsys, case):
    rc, fleet = dedicated(station, capsys, case)
    assert rc == 0 and fleet["tab_manifest_ok"] and fleet["tabs_count"] == 1
    assert fleet["tabs"][0]["status"] == ("queued" if case == "queued" else "completed")


def test_offline_isolated(station, capsys):
    assert dedicated(station, capsys, "null", "--offline") == (0, {"skipped": True})
    assert not station.calls


@PR_B
def test_unknown_model(station, capsys):
    rc, fleet = dedicated(station, capsys, "no_model")
    assert rc or fleet["tabs"][0].get("model") in {None, "", "unknown", "UNKNOWN"}


@pytest.mark.parametrize(
    "state",
    [
        "ready",
        *(
            pytest.param(s, marks=PR_B)
            for s in ("not_running", "stale_bootstrap", "graph_not_ready")
        ),
    ],
)
def test_runtime_readiness(station, state):
    station.state = state
    assert audit._probe_orca_runtime()["healthy"] is (state == "ready")


@pytest.mark.parametrize(
    "state",
    [
        "graph_not_ready",
        *(pytest.param(s, marks=PR_B) for s in ("not_running", "stale_bootstrap", "ready")),
    ],
)
def test_runtime_projection(station, capsys, state):
    station.state = state
    _, fleet = dedicated(station, capsys, "good")
    status = fleet["status"]
    assert status["reachable"] is (state in {"ready", "graph_not_ready"})
    if state == "ready":
        assert [
            status.get(k)
            for k in ("appVersion", "runtimeId", "desktopWindowStatus", "capabilities")
        ] == ["1.4.304", "fixture", "synthetic", ["test"]]


def scheduled(station, case):
    repo = station.repo
    unit = (ROOT / "docker/systemd/tier0-multi-runtime-convergence.service").read_text()
    command = unit.split(
        "scripts/run_multi_runtime_convergence.py && uv run --no-sync python "
        "scripts/build_sota_tracking_manifest.py "
    )[1].split("'")[0]
    return tracking.main(
        [
            *shlex.split(command),
            "--repo-root",
            str(repo),
            "--output",
            str(repo / tracking.DEFAULT_OUTPUT_PATH.name),
            "--tab-manifest",
            str(write_tab(repo, case)),
        ]
    )


@pytest.mark.parametrize(
    ("case", "state"),
    [
        ("execution", "verified"),
        ("historical", "verified"),
        ("rewrite", "unverified"),
        ("inconsistent", "unverified"),
        ("missing_start", "unverified"),
        ("missing_end", "unverified"),
        ("missing_command", "unverified"),
        ("missing_exit", "unverified"),
        ("missing_hash", "unverified"),
        ("absent", "unavailable"),
    ],
)
def test_scheduled_release_fields(station, case, state, monkeypatch):
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    assert scheduled(station, case) == 0
    doc = json.loads((station.repo / tracking.DEFAULT_OUTPUT_PATH.name).read_bytes())
    assert doc["verdict"] == "PASS" and doc["exit_code"] == 0 and doc["tab_enforced"] is False
    assert len(doc["invocation_id"]) == 32
    snapshot = doc["live_checkout"]
    assert snapshot["head_sha"] == doc["git_head_sha"] == HEAD
    assert (
        snapshot["tree_sha"] == "c" * 40 and snapshot["branch"] == "main" and snapshot["dirty"] == 2
    )
    assert datetime.fromisoformat(snapshot["read_at_utc"]) <= datetime.fromisoformat(
        doc["generated_at_utc"]
    )
    assert len(station.git) == 2 and station.head == OLD
    assert doc["applied_marker"] == OLD and doc["applied_marker_matches_head"] is False
    tab = doc["tab_evidence"]
    assert tab["verdict"] == state and tab["execution_bound"] is (state == "verified")
    if case != "absent":
        assert tab["producer"] == ("old-run" if case == "rewrite" else "fixture-run")
        assert tab["recorded_revision"] == (OLD if case == "historical" else HEAD)
        assert tab["matches_live_head"] is (case != "historical")
    assert len(doc["sota_policy_violations"]) == 0


@pytest.mark.parametrize(
    ("fault", "exits", "observed", "stages", "verdict"),
    [
        ("good", (0, 0), 0, ("PASS", "PASS"), "PASS"),
        ("stale", (0, 0), 0, ("PASS", "PASS"), "PASS"),
        ("first", (1, None), 1, ("FAIL", "unavailable"), "FAIL"),
        ("second", (0, 1), 1, ("PASS", "FAIL"), "FAIL"),
        ("publish", (0, "raised"), 1, ("PASS", "unavailable"), "FAIL"),
        ("cold", (1, None), 1, ("FAIL", "unavailable"), "FAIL"),
        ("mismatch", (0, 0), 1, ("PASS", "PASS"), "FAIL"),
        ("precheck", (None, None), 0, ("unavailable", "unavailable"), "unavailable"),
    ],
)
def test_service_attempt(station, monkeypatch, fault, exits, observed, stages, verdict):
    repo = station.repo
    first = repo / audit.DEFAULT_OUTPUT_PATH.name
    last = repo / tracking.DEFAULT_OUTPUT_PATH.name
    args = ["--repo-root", str(repo), "--output", str(first)]
    if fault != "cold":
        monkeypatch.setenv("INVOCATION_ID", "1" * 32)
        assert audit.main(args) == scheduled(station, "execution") == 0
    prior = last.read_bytes() if last.exists() else None
    monkeypatch.setenv("INVOCATION_ID", "2" * 32)
    station.head = HEAD
    station.count = 0
    station.fail = {"first": 1, "cold": 1, "second": 2}.get(fault, 0)
    x = None if fault == "precheck" else audit.main(args)
    y = None
    if x == 0:
        if fault == "publish":

            def refuse(src, dest):
                assert dest == last and src.is_file()
                raise OSError("refused")

            monkeypatch.setattr(tracking.os, "replace", refuse)
            with pytest.raises(OSError, match="refused"):
                scheduled(station, "execution")
            y = "raised"
        else:
            y = scheduled(station, "stale" if fault == "stale" else "execution")
    assert (x, y) == exits and station.count == (0 if x is None else 1 if x else 2)
    if y is None or y == "raised":
        assert (last.read_bytes() if last.exists() else None) == prior
    if fault == "stale":
        assert json.loads(last.read_bytes())["tab_evidence"]["verdict"] == "unverified"
    assert not list(repo.glob("*.tmp.*"))
    props = (
        f"InvocationID={'2' * 32}\nActiveState=inactive\n"
        f"Result={'exit-code' if observed else 'success'}\n"
        f"ExecMainCode=1\nExecMainStatus={observed}"
    )
    bash = shutil.which("bash")
    assert bash
    result = subprocess.run(
        [
            bash,
            "-c",
            'source "$1"; convergence_attempt "$2" "$3"',
            "fixture",
            str(ROOT / "scripts/preflight_resume.sh"),
            str(repo),
            props,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    readback = json.loads(result.stdout)
    assert (readback["audit"], readback["tracking"]) == stages
    assert readback["observed_exit_code"] == observed and readback["verdict"] == verdict
    assert readback["declared_exit_code"] == (y if isinstance(y, int) else None)


def test_native_snapshot(tmp_path):
    git = shutil.which("git")
    assert git

    def invoke(*args):
        return subprocess.check_output(
            [
                git,
                "-C",
                str(tmp_path),
                "-c",
                "user.name=fixture",
                "-c",
                "user.email=a@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            env=tracking._clean_git_env(),
            text=True,
        ).strip()

    invoke("init", "--template=", "-q", "-b", "synthetic")
    invoke("commit", "-q", "--allow-empty", "-m", "fixture")
    (tmp_path / "a\nb").write_text("fixture")
    (tmp_path / "second").write_text("fixture")
    snapshot = tracking._live_checkout(tmp_path)
    assert snapshot["head_sha"] == invoke("rev-parse", "HEAD")
    assert snapshot["tree_sha"] == invoke("rev-parse", "HEAD^{tree}")
    assert snapshot["dirty"] == 2 and snapshot["branch"] == "synthetic"
