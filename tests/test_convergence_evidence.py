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


@pytest.fixture
def station(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "repo"
    (repo / ".codex").mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src", target_is_directory=True)
    (repo / ".codex/config.toml").write_text(
        'model="gpt-6.3-astra"\nmodel_reasoning_effort="xhigh"\nservice_tier="default"\n'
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
        if args[1] == "worktree":
            machine.worktree_args = args[2:]
            if hasattr(machine, "page"):
                return SimpleNamespace(returncode=0, stdout=json.dumps(machine.page))
        if args[1] == "status" and hasattr(machine, "rpc"):
            return SimpleNamespace(returncode=0, stdout=json.dumps(machine.rpc))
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


def test_unknown_model(station, capsys):
    rc, fleet = dedicated(station, capsys, "no_model")
    assert rc == 0 and fleet["tabs"][0]["model"] is None


@pytest.mark.parametrize("state", ["ready", "not_running", "stale_bootstrap", "graph_not_ready"])
def test_runtime_readiness(station, state):
    station.state = state
    assert audit._probe_orca_runtime()["healthy"] is (state == "ready")


@pytest.mark.parametrize("state", ["ready", "not_running", "stale_bootstrap", "graph_not_ready"])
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
        ("execution", "self-attested"),
        ("historical", "self-attested"),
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
    assert tab["verdict"] == state and tab["execution_bound"] is False
    if case != "absent":
        assert tab["producer"] == ("old-run" if case == "rewrite" else "fixture-run")
        assert tab["recorded_revision"] == (OLD if case == "historical" else HEAD)
        assert tab["matches_live_head"] is (case != "historical")
    assert len(doc["sota_policy_violations"]) == 0


@pytest.mark.parametrize(
    ("model", "expected_rc", "expected_verdict"),
    [
        ("gpt-6.3-astra", 0, "PASS"),
        ("gpt-6.2-astra", 1, "FAIL"),
    ],
)
def test_scheduled_codex_model_sota_gate(
    station, monkeypatch, model: str, expected_rc: int, expected_verdict: str
) -> None:
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    (station.repo / ".codex/config.toml").write_text(
        f'model="{model}"\nmodel_reasoning_effort="xhigh"\nservice_tier="default"\n'
        "[features]\nfast_mode=false\nultrafast_mode=false\n",
        encoding="utf-8",
    )
    assert scheduled(station, "execution") == expected_rc
    doc = json.loads((station.repo / tracking.DEFAULT_OUTPUT_PATH.name).read_bytes())
    assert doc["ok"] is (expected_rc == 0)
    assert doc["verdict"] == expected_verdict
    assert doc["exit_code"] == expected_rc
    if expected_rc == 0:
        assert doc["sota_policy_violations"] == []
    else:
        assert doc["sota_policy_violations"] == [f"codex_model_not_sota:{model!r}"]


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
    readback = guard_attempt(repo, "2" * 32, observed)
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


@pytest.mark.parametrize(
    "fault", ["rpc_failed", "string_ok", "unreachable", "graph_missing", "graph_starting", "stale"]
)
def test_status_requires_ready_graph_and_runtime(station, capsys, fault):
    result: dict[str, Any] = {
        "runtime": {"state": "ready", "reachable": True},
        "graph": {"state": "ready"},
    }
    rpc: dict[str, Any] = {"ok": True, "result": result}
    station.rpc = rpc
    if fault == "rpc_failed":
        station.rpc["ok"] = False
    elif fault == "string_ok":
        station.rpc["ok"] = "false"
    elif fault == "unreachable":
        result["runtime"] = {"state": "ready", "reachable": 1}
    elif fault == "graph_missing":
        del result["graph"]
    elif fault == "graph_starting":
        result["graph"]["state"] = "starting"
    else:
        result["runtime"]["state"] = "stale_bootstrap"
    rc, fleet = dedicated(station, capsys, "good")
    assert rc == 0
    for status in (audit._probe_orca_runtime(), fleet["status"]):
        assert status["rpc_ok"] is (fault not in {"rpc_failed", "string_ok"})
        assert status["healthy"] is False and status["error"]


@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "truncated",
        "omitted",
        "empty_omitted",
        "unknown",
        "bad_count",
        "failed_rpc",
        "unknown_host",
    ],
)
def test_repo_worktree_coverage(station, capsys, case):
    row = {"name": "fixture", "hostId": "host-private", "comment": "do not publish"}
    page: dict[str, Any] = {
        "worktrees": [row],
        "totalCount": 1,
        "truncated": False,
        "hostScope": {"hostIds": ["host-private"], "omittedHostIds": []},
    }
    if case == "truncated":
        page.update(totalCount=3, truncated=True)
    elif case == "omitted":
        page["hostScope"]["omittedHostIds"] = ["hidden-host"]
    elif case == "empty_omitted":
        page.update(
            worktrees=[], totalCount=0, hostScope={"hostIds": [], "omittedHostIds": ["hidden-host"]}
        )
    elif case == "unknown":
        page = {"worktrees": [row]}
    elif case == "bad_count":
        page["totalCount"] = 2
    elif case == "unknown_host":
        row["hostId"] = "other"
    station.page = {"ok": case != "failed_rpc", "result": page}
    rc, fleet = dedicated(station, capsys, "good")
    assert rc == 0 and fleet["tab_manifest_ok"]
    assert station.worktree_args == ["list", "--repo", f"path:{station.repo}", "--json"]
    assert fleet["worktrees_ok"] is (case == "complete")
    assert bool(fleet["worktrees_error"]) is (case != "complete")
    assert fleet["worktrees_count"] == int(case not in {"failed_rpc", "empty_omitted"})
    scope = fleet["worktrees_scope"]
    if case != "failed_rpc":
        assert scope["total_count"] == page.get("totalCount")
        assert scope["truncated"] is page.get("truncated")
        if case != "unknown":
            assert scope["omitted_hosts"] == int(case in {"omitted", "empty_omitted"})
            assert scope["covered_hosts"] == int(case != "empty_omitted")
    assert not any(
        value in json.dumps(fleet) for value in ("host-private", "hidden-host", "do not publish")
    )


def timed_tab(station, capsys, case, scheduled_mode):
    path = write_tab(station.repo, "historical" if case == "prior" else "execution")
    envelope = json.loads(path.read_bytes())
    row = envelope["tabs"][0]
    artifact = Path(row["output_artifact"])
    doc = json.loads(artifact.read_bytes())
    run = doc["execution"]
    now = datetime.fromisoformat(doc["generated_at_utc"])
    skew = timedelta(seconds=tracking.TAB_MANIFEST_MAX_FUTURE_SKEW_SECONDS)
    if case in {"before_end", "at_skew", "outside_skew", "old_package", "before_artifact"}:
        lag = {
            "before_end": timedelta(hours=12),
            "at_skew": skew,
            "outside_skew": skew + timedelta(microseconds=1),
            "old_package": timedelta(hours=169),
            "before_artifact": timedelta(hours=2),
        }[case]
        envelope["generated_at_utc"] = (now - lag).isoformat()
    if case in {"delay_1", "delay_172", "before_artifact"}:
        age = {"delay_1": 1, "delay_172": 172, "before_artifact": 3}[case]
        run["ended_at_utc"] = (now - timedelta(hours=age)).isoformat()
        run["started_at_utc"] = (now - timedelta(hours=age + 1)).isoformat()
    elif case == "long_run":
        run["started_at_utc"] = (now - timedelta(hours=173)).isoformat()
    elif case == "inverted":
        run["started_at_utc"] = (now + timedelta(hours=1)).isoformat()
    elif case == "late_finish":
        run["ended_at_utc"] = (now + timedelta(hours=1)).isoformat()
    elif case == "exit":
        run["exit_code"] = 1
    elif case == "adverse":
        doc["checks"] = {"parity": False}
    raw = json.dumps(doc).encode()
    artifact.write_bytes(raw)
    row["output_artifact_sha256"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(envelope))
    rc = tracking.main(
        [
            "--strict",
            "--json",
            "--no-output",
            "--tab-manifest",
            str(path),
            "--repo-root",
            str(station.repo),
            *(["--scheduled"] if scheduled_mode else []),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["tab_enforced"] is (not scheduled_mode)
    assert (
        report["ok"] is (rc == 0)
        and report["risk_kernel_ok"]
        and not report["live_execution_enabled"]
    )
    if scheduled_mode:
        assert rc == 0 and report["verdict"] == "PASS"
    return rc, report, run["ended_at_utc"]


@pytest.mark.parametrize("mode", [False, True], ids=["dedicated", "scheduled"])
@pytest.mark.parametrize("case", ["before_end", "outside_skew", "before_artifact"])
def test_inconsistent_package(station, capsys, case, mode):
    rc, report, _ = timed_tab(station, capsys, case, mode)
    assert rc == int(not mode)
    assert report["tab_evidence"]["verdict"] == "unverified"
    assert not report["orca_fleet"]["tab_manifest_ok"]
    assert "manifest_predates_artifact" in " ".join(report["orca_fleet"]["tab_errors"])


@pytest.mark.parametrize("mode", [False, True], ids=["dedicated", "scheduled"])
@pytest.mark.parametrize("case", ["forged", "delay_1", "delay_172", "adverse"])
def test_self_attested_event(station, capsys, case, mode):
    rc, report, end = timed_tab(station, capsys, case, mode)
    tab = report["tab_evidence"]
    assert rc == 0 and report["orca_fleet"]["tab_manifest_ok"]
    assert tab["verdict"] == "self-attested" and tab["execution_bound"] is False
    assert tab["ended_at_utc"] == end and tab["producer_completed"] is True
    assert tab["reported_checks_passed"] is (case != "adverse")


@pytest.mark.parametrize("mode", [False, True], ids=["dedicated", "scheduled"])
@pytest.mark.parametrize(
    "case",
    ["ordinary", "long_run", "at_skew", "prior", "inverted", "late_finish", "old_package", "exit"],
)
def test_event_controls(station, capsys, case, mode):
    rc, report, _ = timed_tab(station, capsys, case, mode)
    accepted = case in {"ordinary", "long_run", "at_skew"} or (mode and case == "prior")
    assert rc == int(not mode and not accepted)
    assert report["orca_fleet"]["tab_manifest_ok"] is accepted
    assert report["tab_evidence"]["matches_live_head"] is (case != "prior")
    if not accepted:
        assert report["tab_evidence"]["verdict"] == "unverified"


def guard_attempt(repo: Path, identity: str, observed: int = 0) -> dict[str, Any]:
    props = (
        f"InvocationID={identity}\nActiveState=inactive\n"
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
        env={"HOME": str(repo), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    readback = json.loads(result.stdout)
    assert readback["observed_exit_code"] == observed
    return readback


CYCLE = "7" * 32


def stage_pair(station, monkeypatch, case="execution") -> tuple[Path, Path]:
    """Use actual CLI outputs, including offline variants sharing the same unit cycle."""
    monkeypatch.setenv("INVOCATION_ID", CYCLE)
    repo = station.repo
    audit_path = repo / audit.DEFAULT_OUTPUT_PATH.name
    tracking_path = repo / tracking.DEFAULT_OUTPUT_PATH.name
    args = ["--repo-root", str(repo), "--output"]
    assert (
        audit.main([*args, str(audit_path), *(["--offline"] if case == "audit_offline" else [])])
        == 0
    )
    if case == "tracking_offline":
        assert tracking.main([*args, str(tracking_path), "--offline", "--strict"]) == 0
    else:
        assert scheduled(station, "execution" if case == "audit_offline" else case) == 0
    a, b = (json.loads(p.read_bytes()) for p in (audit_path, tracking_path))
    assert a["invocation_id"] == b["invocation_id"] == CYCLE
    assert a["schema_version"] == "tier0.multi-runtime-convergence.v1"
    assert a["offline"] is (case == "audit_offline")
    assert b["schema_version"] == "tier0.sota-multi-runtime-tracking.v1"
    assert b["mode"] == ("offline" if case == "tracking_offline" else "live")
    assert b["tab_enforced"] is False
    return audit_path, tracking_path


@pytest.mark.parametrize("options", [[], ["--json"], ["--offline"]])
def test_audit_output_names_its_run(station, monkeypatch, capsys, options):
    monkeypatch.setenv("INVOCATION_ID", CYCLE)
    path = station.repo / "audit.json"
    assert audit.main(["--repo-root", str(station.repo), "--output", str(path), *options]) == 0
    shown, report = capsys.readouterr().out, json.loads(path.read_bytes())
    assert CYCLE in shown and report["generated_at_utc"] in shown
    assert "omniroute" not in shown and "omniroute" not in report["host_probes"]


@pytest.mark.parametrize(
    ("case", "audit_error", "tracking_error"),
    [
        ("swapped", "audit_schema", "tracking_schema"),
        ("audit_twice", None, "tracking_schema"),
        ("tracking_twice", "audit_schema", None),
        ("audit_offline", "audit_mode", None),
        ("tracking_offline", None, "tracking_mode"),
        ("audit_no_type", "audit_schema", None),
        ("tracking_no_type", None, "tracking_schema"),
        ("audit_zero_not_false", "audit_mode", None),
        ("tracking_zero_not_false", None, "tracking_mode"),
        ("tracking_dedicated", None, "tracking_mode"),
        ("tracking_no_mode", None, "tracking_mode"),
        ("audit_missing_flag", "audit_mode", None),
        ("tracking_missing_flag", None, "tracking_mode"),
    ],
)
def test_stage_roles(station, monkeypatch, case, audit_error, tracking_error):
    a, b = stage_pair(station, monkeypatch, case if case.endswith("_offline") else "execution")
    x, y = a.read_bytes(), b.read_bytes()
    if case in {"swapped", "tracking_twice"}:
        a.write_bytes(y)
    if case in {"swapped", "audit_twice"}:
        b.write_bytes(x)
    if case not in {
        "swapped",
        "audit_twice",
        "tracking_twice",
        "audit_offline",
        "tracking_offline",
    }:
        path, flag = (a, "offline") if case.startswith("audit_") else (b, "tab_enforced")
        doc = json.loads(path.read_bytes())
        if case.endswith("_no_type"):
            del doc["schema_version"]
        elif case.endswith("_zero_not_false"):
            doc[flag] = 0
        elif case.endswith("_missing_flag"):
            del doc[flag]
        elif case == "tracking_dedicated":
            doc[flag] = True
        else:
            del doc["mode"]
        path.write_text(json.dumps(doc))
    result = guard_attempt(station.repo, CYCLE)
    assert result["verdict"] == "unavailable", result
    assert result["reason"] == (audit_error or tracking_error)
    assert result["audit_error"] == audit_error and result["tracking_error"] == tracking_error
    assert result["audit"] == ("unavailable" if audit_error else "PASS")
    assert result["tracking"] == ("unavailable" if tracking_error else "PASS")
    assert result["declared_exit_code"] == (None if tracking_error else 0)
    assert result["tab"] == ("unavailable" if tracking_error else "self-attested")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("execution_bound", True, "tab_execution_bound"),
        ("execution_bound", 1, "tab_execution_bound"),
        ("execution_bound", 0, "tab_execution_bound"),
        ("execution_bound", None, "tab_execution_bound"),
        ("producer", "  ", "tab_producer"),
        ("producer", None, "tab_producer"),
        ("recorded_revision", None, "tab_revision"),
        ("recorded_revision", "x" * 40, "tab_revision"),
        ("producer_completed", False, "tab_completion"),
        ("producer_completed", 1, "tab_completion"),
        ("ended_at_utc", "invalid", "tab_end_time"),
        ("ended_at_utc", None, "tab_end_time"),
        ("verdict", "verified", "tab_legacy_verified"),
    ],
)
def test_tab_contradictions(station, monkeypatch, field, value, error):
    _, b = stage_pair(station, monkeypatch)
    doc = json.loads(b.read_bytes())
    tab = doc["tab_evidence"]
    assert tab["producer"] == "fixture-run" and tab["recorded_revision"] == HEAD
    # Main predates the self-attested projection. Use the synthetic producer end,
    # never the envelope time, when testing that reader against the new contract.
    if "producer_completed" not in tab:
        run = json.loads((station.repo / "output.json").read_bytes())["execution"]
        tab.update(
            verdict="self-attested",
            execution_bound=False,
            producer_completed=True,
            ended_at_utc=run["ended_at_utc"],
        )
    assert tab["verdict"] == "self-attested" and tab["execution_bound"] is False
    if value is None:
        del tab[field]
    else:
        tab[field] = value
    b.write_text(json.dumps(doc))
    result = guard_attempt(station.repo, CYCLE)
    assert (
        result["audit"],
        result["tracking"],
        result["verdict"],
        result["declared_exit_code"],
    ) == ("PASS", "PASS", "PASS", 0)
    assert result["tab"] == "unverified" and result.get("tab_error") == error, result


@pytest.mark.parametrize(
    ("case", "observed"),
    [
        ("execution", 0),
        ("historical", 0),
        ("rewrite", 0),
        ("absent", 0),
        ("execution", 1),
        ("other_id", 0),
        ("duplicate_key", 0),
        ("boolean_exit", 0),
        ("missing", 0),
        ("observed_failure", 1),
    ],
)
def test_stage_controls(station, monkeypatch, case, observed):
    a, b = stage_pair(
        station, monkeypatch, case if case in {"historical", "rewrite", "absent"} else "execution"
    )
    doc = json.loads(b.read_bytes())
    if case == "historical":
        assert doc["tab_evidence"]["matches_live_head"] is False
    if case == "other_id":
        doc["invocation_id"] = "8" * 32
        b.write_text(json.dumps(doc))
    elif case == "duplicate_key":
        b.write_text('{"ok":true,' + b.read_text().lstrip()[1:])
    elif case == "boolean_exit":
        doc["exit_code"] = False
        b.write_text(json.dumps(doc))
    elif case == "missing":
        b.unlink()
    elif case == "observed_failure":
        b.write_bytes(a.read_bytes())
    result = guard_attempt(station.repo, CYCLE, observed)
    assert result["audit"] == "PASS"
    if case == "observed_failure":
        assert result["verdict"] == "FAIL"
    elif case in {"other_id", "duplicate_key", "boolean_exit", "missing"}:
        assert result["verdict"] == result["tracking"] == result["tab"] == "unavailable"
        assert result["declared_exit_code"] is None
    else:
        assert result["verdict"] == ("FAIL" if observed else "PASS")
        assert result["tracking"] == "PASS" and result["declared_exit_code"] == 0
        assert result["tab"] == doc["tab_evidence"]["verdict"]


def test_wrong_role_preserves_known_failure(station, monkeypatch):
    _, b = stage_pair(station, monkeypatch)
    doc = json.loads(b.read_bytes())
    del doc["schema_version"]
    doc.update(verdict="FAIL", exit_code=1, ok=False)
    b.write_text(json.dumps(doc))
    result = guard_attempt(station.repo, CYCLE)
    assert result["verdict"] == "FAIL" and result["audit"] == "PASS"
    assert result["tracking"] == result["tab"] == "unavailable"
    assert result["tracking_error"] == "tracking_schema"
    assert result["declared_exit_code"] is None
