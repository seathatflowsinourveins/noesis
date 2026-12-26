"""Exercise the shipped workstation entry points without a host bus, network or Docker socket."""

import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux workstation guard")


def _fresh_paper_farm_manifest(checked_at: str | None = None, **overrides: object) -> str:
    doc: dict[str, object] = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_live_deployed": True,
        "paper_live_deployed_blockers": [],
        "execution_status": "SUPERVISING",
        "paper_only": True,
        "live_execution_enabled": False,
        "publication_generation_id": "pub-synthetic",
        "per_lane": {
            f"ALPACA_PA{n}": {
                "publication_generation_id": "pub-synthetic",
                "inventory_checked_at_utc": checked_at,
                "inventory_parity_ok": True,
                "inventory_parity_reason": "ok",
                "reconcile_faults": 0,
                "reconcile_parked_fills_count": 0,
            }
            for n in (1, 2, 3)
        },
    }
    doc.update(overrides)
    return json.dumps(doc)


def _write_healthy_lanes(directory: Path) -> str:
    checked_at = datetime.now(UTC).isoformat()
    for number in range(1, 4):
        (directory / f"alpaca_pa{number}_live_automation_status.json").write_text(
            json.dumps(
                {
                    "account_alias": f"ALPACA_PA{number}",
                    "publication_generation_id": "pub-synthetic",
                    "reconcile_status": "OK",
                    "reconcile_faults": 0,
                    "reconcile_caught_up": True,
                    "reconcile_cycle_backlog_remaining": False,
                    "reconcile_parked_fills_count": 0,
                    "inventory_parity_ok": True,
                    "inventory_parity_reason": "ok",
                    "inventory_checked_at_utc": checked_at,
                }
            )
        )
    return checked_at


GUARD_PATH = (
    "$HOME/.local/share/mise/shims:$HOME/.local/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)


def test_guard_unit_path_order() -> None:
    unit = (ROOT / "docker/systemd/tier0-workstation-sota-guard.service").read_text()
    start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    assert "WorkingDirectory=~" in unit.splitlines()
    assert 'cd -- "${TIER0_REPO_ROOT:-$HOME/noesis}";' in start.replace("$$", "$")
    assert f'export PATH="{GUARD_PATH}";' in start.replace("$$", "$")


def _run_reconcile(home: Path, path: str, reason: str = "OPEN") -> subprocess.CompletedProcess[str]:
    # ExecStart changes from ~ into the checkout before invoking preflight.
    checkout = home / "noesis"
    checkout.mkdir(exist_ok=True)
    return subprocess.run(
        [
            "/bin/bash",
            "-euo",
            "pipefail",
            "-c",
            'source "$1"; check_paper_farm_reconcile_health "$HOME" "$2"',
            "_",
            str(ROOT / "scripts/preflight_resume.sh"),
            reason,
        ],
        cwd=checkout,
        env={"HOME": str(home), "PATH": path},
        capture_output=True,
        text=True,
        timeout=45,
    )


@pytest.mark.parametrize("reason", ["OPEN", "weekend"])
def test_reconcile_bypasses_mise_shims_under_memory_cap(tmp_path: Path, reason: str) -> None:
    shims = tmp_path / ".local/share/mise/shims"
    shims.mkdir(parents=True)
    mise = tmp_path / ".local/bin/mise"
    mise.parent.mkdir()
    # Like mise, the dispatcher cannot start under the cap. Simulate SIGSEGV's exit status.
    mise.write_text(
        "#!/bin/bash\n"
        'if [[ $(ulimit -v) == 131072 ]]; then echo crash >> "$HOME/calls"; exit 139; fi\n'
        '[[ $1 == which && $PWD == "$HOME/noesis" ]] || exit 1\n'
        'echo "which $2" >> "$HOME/calls"\n'
        'echo "$HOME/$2"\n'
    )
    mise.chmod(0o755)
    for tool in ("jq", "python3"):
        (shims / tool).symlink_to(mise)
        binary = tmp_path / tool
        binary.write_text(
            "#!/bin/bash\n"
            "[[ $(ulimit -v) == 131072 ]] || exit 1\n"
            f'echo "exec {tool}" >> "$HOME/calls"\n'
            f'exec /usr/bin/{tool} "$@"\n'
        )
        binary.chmod(0o755)

    checked_at = _write_healthy_lanes(tmp_path)
    closed = reason == "weekend"
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        _fresh_paper_farm_manifest(
            checked_at,
            execution_status="CLOSED" if closed else "SUPERVISING",
            paper_live_deployed=not closed,
            paper_live_deployed_blockers=["SUPERVISOR:CLOSED"] if closed else [],
        )
    )
    proc = _run_reconcile(tmp_path, GUARD_PATH.replace("$HOME", str(tmp_path)), reason)
    assert proc.returncode == (3 if closed else 0), proc.stdout + proc.stderr
    expected = "session=CLOSED reason=weekend" if closed else "reconcile_health=ok lanes_checked=3"
    assert expected in proc.stdout
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[:2] == ["which jq", "which python3"]
    assert sorted(calls[2:]) == ["exec jq", "exec python3"]


@pytest.mark.parametrize("missing", ["jq", "python3"])
def test_reconcile_unresolved_tool_fails_closed(tmp_path: Path, missing: str) -> None:
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        _fresh_paper_farm_manifest()
    )
    if missing == "python3":
        (tmp_path / "jq").symlink_to("/usr/bin/jq")
    proc = _run_reconcile(tmp_path, str(tmp_path))
    assert proc.returncode == 1
    assert f"DEGRADED reconcile=UNVERIFIED {missing}_unresolved" in proc.stdout


@pytest.mark.parametrize("inactive", ["jq", "python3"])
@pytest.mark.parametrize("resolver_rc", [1, 0])
def test_reconcile_rejects_inactive_mise_shim(
    tmp_path: Path, inactive: str, resolver_rc: int
) -> None:
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        _fresh_paper_farm_manifest()
    )
    # A symlink outside the default shims directory must also be recognized by identity.
    tools = tmp_path / ".local/bin"
    tools.mkdir(parents=True)
    downstream = tools / "downstream"
    downstream.write_text('#!/bin/bash\necho unexpected_exec >> "$HOME/calls"\nexit 1\n')
    downstream.chmod(0o755)
    mise = tools / "mise"
    mise.write_text(
        "#!/bin/bash\n"
        'echo "${0##*/} $1 $2" >> "$HOME/calls"\n'
        f"if [[ $1 == which && $2 == {inactive} ]]; then exit {resolver_rc}; fi\n"
        'echo "$HOME/.local/bin/downstream"\n'
    )
    mise.chmod(0o755)
    (tools / inactive).symlink_to(mise)
    proc = _run_reconcile(tmp_path, GUARD_PATH.replace("$HOME", str(tmp_path)))
    assert proc.returncode == 1
    assert f"DEGRADED reconcile=UNVERIFIED {inactive}_unresolved" in proc.stdout
    expected = ["mise which jq"]
    if inactive == "python3":
        expected.append("mise which python3")
    assert (tmp_path / "calls").read_text().splitlines() == expected


def test_reconcile_empty_mise_lookup_uses_real_path_tools(tmp_path: Path) -> None:
    checked_at = _write_healthy_lanes(tmp_path)
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        _fresh_paper_farm_manifest(checked_at)
    )
    mise = tmp_path / "mise"
    mise.write_text("#!/bin/bash\nexit 0\n")
    mise.chmod(0o755)
    proc = _run_reconcile(tmp_path, f"{tmp_path}:/usr/bin")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "reconcile_health=ok lanes_checked=3" in proc.stdout


def test_item1027_timeout_needs_new_matching_inventory_confirmation(tmp_path: Path) -> None:
    path = tmp_path / "paper_farm_live_performance_manifest.json"
    old = _write_healthy_lanes(tmp_path)
    path.write_text(_fresh_paper_farm_manifest(old))
    assert _run_reconcile(tmp_path, "/usr/bin").returncode == 0
    failures = tmp_path / "observer_failed_intervals.jsonl"
    failure = (
        json.dumps(
            {
                "status": "UNAVAILABLE",
                "error": "Timeout",
                "failed_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        + "\n"
    )
    failures.write_text(failure)
    stale = _run_reconcile(tmp_path, "/usr/bin")
    assert stale.returncode == 1 and "UNVERIFIED" in stale.stdout

    new = _write_healthy_lanes(tmp_path)
    assert _run_reconcile(tmp_path, "/usr/bin").returncode == 1
    doc = json.loads(_fresh_paper_farm_manifest(new))
    # An earlier PA3 check copied into an otherwise fresh report is still stale.
    doc["per_lane"]["ALPACA_PA3"]["inventory_checked_at_utc"] = old
    path.write_text(json.dumps(doc))
    mixed = _run_reconcile(tmp_path, "/usr/bin")
    assert mixed.returncode == 1 and "ALPACA_PA3(reconcile_status=UNVERIFIED" in mixed.stdout
    assert "ALPACA_PA1(" not in mixed.stdout and "ALPACA_PA2(" not in mixed.stdout

    doc["per_lane"]["ALPACA_PA3"]["inventory_checked_at_utc"] = new
    doc["per_lane"]["IBKR"] = {"inventory_parity_reason": "share_mismatch"}
    path.write_text(json.dumps(doc))
    assert _run_reconcile(tmp_path, "/usr/bin").returncode == 0
    assert failures.read_text() == failure


@pytest.mark.parametrize("tail", [b"{", b"{}\n", b"x" * 65536 + b"\n"])
def test_item1027_invalid_failure_record_is_unverified(tmp_path: Path, tail: bytes) -> None:
    stamp = _write_healthy_lanes(tmp_path)
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        _fresh_paper_farm_manifest(stamp)
    )
    path = tmp_path / "observer_failed_intervals.jsonl"
    path.write_bytes(tail)
    result = _run_reconcile(tmp_path, "/usr/bin")
    assert result.returncode == 1 and "UNVERIFIED" in result.stderr
    assert path.read_bytes() == tail


@pytest.mark.parametrize("source", ["status", "performance"])
@pytest.mark.parametrize("alias", ["ALPACA_PA1", "ALPACA_PA3"])
def test_item1027_mismatch_overrides_clean_reconcile_only_on_its_lane(
    tmp_path: Path, source: str, alias: str
) -> None:
    stamp = _write_healthy_lanes(tmp_path)
    path = tmp_path / "paper_farm_live_performance_manifest.json"
    path.write_text(_fresh_paper_farm_manifest(stamp))
    if source == "status":
        path = tmp_path / f"{alias.lower()}_live_automation_status.json"
    doc = json.loads(path.read_text())
    lane = doc if source == "status" else doc["per_lane"][alias]
    lane.update(inventory_parity_ok=False, inventory_parity_reason="share_mismatch")
    path.write_text(json.dumps(doc))
    result = _run_reconcile(tmp_path, "/usr/bin")
    assert result.returncode == 1 and f"{alias}(reconcile_status=FAILING" in result.stdout
    assert result.stdout.count("(reconcile_status=") == 1


@pytest.mark.parametrize("bad_stamp", [None, "invalid", "2026-12-14T12:00:00"])
def test_item1027_invalid_generation_never_confirms(tmp_path: Path, bad_stamp: str | None) -> None:
    stamp = _write_healthy_lanes(tmp_path)
    doc = json.loads(_fresh_paper_farm_manifest(stamp))
    doc["per_lane"]["ALPACA_PA2"]["inventory_checked_at_utc"] = bad_stamp
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(json.dumps(doc))
    path = tmp_path / "alpaca_pa2_live_automation_status.json"
    lane = json.loads(path.read_text())
    lane["inventory_checked_at_utc"] = bad_stamp
    path.write_text(json.dumps(lane))
    result = _run_reconcile(tmp_path, "/usr/bin")
    assert result.returncode == 1 and "ALPACA_PA2(reconcile_status=UNVERIFIED" in result.stdout


GATEWAY_UNITS = [
    f"tier0-sota-{job}.{kind}"
    for job in ("pydantic-dbos-edgar", "promptfoo-regression")
    for kind in ("timer", "service")
]
GATEWAY_BASH = r"""
if [[ "$*" != *"/dev/tcp/"* ]]; then exec /bin/bash "$@"; fi
case "$2" in
  "exec 3<>/dev/tcp/127.0.0.1/20128") host=127.0.0.1 ;;
  "exec 3<>/dev/tcp/::1/20128") host=::1 ;;
  *) exit 2 ;;
esac
echo "gateway-connect $host" >> "${CALLS_LOG:-/fixture/calls}"
echo "gateway-start $EPOCHREALTIME" >> "${CALLS_LOG:-/fixture/calls}"
if [[ $host == "${HANG_HOST:-}" ]]; then exec /bin/sleep 10; fi
if [[ $host == ::1 && ${NO_IPV6:-} == yes ]]; then
  echo "Address family not supported by protocol" >&2
  exit 1
fi
if [[ $host == "${ANSWER_HOST-${OMNI_SOCKETS:+127.0.0.1}}" ]]; then exit 0; fi
echo "bash: /dev/tcp/$host/20128: Connection refused" >&2
exit 1
"""
GATEWAY_SYSTEMCTL = r"""
if [[ "$1" == --user && "$2" == show && "${!#}" == tier0-sota-* ]]; then
  load=loaded active=inactive file=disabled
  [[ ${!#} == *.service ]] && file=static
  if [[ ${!#} == "${JOB_UNIT:-}" ]]; then
    case "$JOB_STATE" in
      enabled*) file=$JOB_STATE ;;
      active|activating) active=$JOB_STATE ;;
      masked) load=masked file=masked ;;
      missing) load=not-found file= ;;
      invalid) active=unknown ;;
      invalid-file) file=unknown ;;
      incomplete) echo LoadState=loaded; echo ActiveState=inactive; exit 0 ;;
      timeout) exec /bin/sleep 10 ;;
      unreadable) exit 1 ;;
    esac
  fi
  printf 'LoadState=%s\nActiveState=%s\nUnitFileState=%s\n' "$load" "$active" "$file"
  exit 0
fi
"""

# Only these simulated peers are visible inside the private mount/network namespace.
SYSTEMCTL = r"""
echo "systemctl $*" >> /fixture/calls
unit=${!#}
case "$*" in
  *is-enabled*)
    case "$unit" in
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer|tier0-multi-runtime-convergence.timer|tier0-workstation-sota-guard.timer)
        echo disabled; exit 1 ;;
    esac
    echo enabled ;;
  *is-active*)
    if [[ "$unit" == "$REPAIR_TIMER" && ! -e /fixture/started ]]; then echo inactive; exit 3; fi
    case "$unit" in
      tier0-openbb-docker-bridge|tier0-openbb-docker-bridge.service|tier0-openbb-odp-docker-bridge|tier0-openbb-odp-docker-bridge.service)
        if [[ "$ACTIVE_RETIRED" == yes ]]; then echo active; else echo inactive; exit 3; fi ;;
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer|tier0-workstation-sota-guard.timer|tier0-multi-runtime-convergence.timer)
        if [[ "$unit" == "$ACTIVE_FROZEN" ]]; then echo active; else echo inactive; exit 3; fi ;;
      tier0-duckdb-ui|tier0-marimo-workbench.service|orca-serve.service)
        if [[ "$HOLD_UI" == yes ]]; then echo inactive; exit 3; else echo active; fi ;;
      *) echo active ;;
    esac ;;
  *"show -p ActiveState"*) echo inactive ;;
  *"show -p Result"*) echo success ;;
  *"show -p ConditionResult"*) echo no ;;
  *"show -p LoadState"*) echo loaded ;;
  *"show -p ExecMainStartTimestampMonotonic"*) echo 0 ;;
  *"start "*) [[ "$unit" == "$REPAIR_TIMER" ]] && touch /fixture/started ;;
  *list-unit-files*) echo tier0-marimo-workbench.service ;;
esac
"""
CURL = r"""
url=${!#}
case "$url" in
  */widgets.json) echo '{"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7,"h":8,"i":9,"j":10}'; exit ;;
  *20128*)
    echo gateway-curl >> "${CALLS_LOG:-/fixture/calls}"
    echo "{\"status\":\"${OMNI_STATUS:-ok}\"}"
    exit "${OMNI_RC:-0}" ;;
esac
while (($#)); do
  case "$1" in
    -D) printf 'Server: Caddy\r\n' > "$2"; shift ;;
    -o) printf 'noesis\notelcol_up 1\n{"success":true}\n' > "$2"; shift ;;
  esac
  shift
done
if [[ "$HOLD_UI" == yes && "$url" == *:4213/* ]]; then echo 503; else echo 200; fi
"""


@pytest.fixture
def workstation(tmp_path):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        pytest.skip("bubblewrap required for isolated systemd/Compose fixtures")
    ns = [bwrap, "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr"]
    for name in ("bin", "sbin", "lib", "lib64"):
        if Path(f"/{name}").exists():
            ns.extend(["--symlink", f"usr/{name}", f"/{name}"])
    ns += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]  # noqa: S108
    probe = subprocess.run([*ns, "--", "/bin/true"], capture_output=True)
    if probe.returncode:
        pytest.skip("unprivileged mount namespaces unavailable")
    just = shutil.which("just")
    if not just:
        pytest.skip("just is required for the workstation recipe fixtures")
    if Path(just).resolve().name == "mise":
        just = subprocess.check_output(
            [str(Path(just).resolve()), "which", "just"], text=True
        ).strip()
    ns += ["--ro-bind", just, "/fixture-just"]
    git = shutil.which("git")
    assert git
    for directory, target in (("home", "/home/fixture"), ("disk", "/mnt/z"), ("etc", "/etc")):
        path = tmp_path / directory
        path.mkdir()
        ns.extend(["--bind", str(path), target])
    ns.extend(["--bind", str(tmp_path), "/fixture"])
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Debian alternatives live under /etc, which the fixture intentionally replaces.
    (bin_dir / "awk").symlink_to(Path("/usr/bin/awk").resolve())

    def executable(path, body):
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o755)

    for cmd, body in {
        "bash": GATEWAY_BASH,
        "systemctl": GATEWAY_SYSTEMCTL + SYSTEMCTL,
        "curl": CURL,
        "ss": '[[ "$*" != *-lntH* ]] || echo "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*"',
        "sleep": "exit 0",
        "sudo": 'echo "sudo $*" >> /fixture/calls; [[ "$1 $2" == "-n systemctl" ]] || exit 1; '
        'shift; exec "$@"',
        "docker": 'echo "docker $*" >> /fixture/calls; case " $* " in '
        '*" config --services "*) printf "portal%s\\n" {1..12}; echo tearsheets ;; '
        '*" ps "*) for n in {1..12}; do echo "portal$n|running|healthy"; done; '
        'if [[ "$HOLD_UI" != yes ]]; then echo "tearsheets|running|healthy"; fi ;; esac',
        "findmnt": 'case "${!#}" in /mnt/z/*) echo 9p ;; /tmp) echo tmpfs ;; *) echo ext4 ;; esac',
        "sha256sum": 'case "$1" in "$HOME"/.*/*.md) echo '
        '"06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2  $1" ;; '
        '*) exec /usr/bin/sha256sum "$@" ;; esac',
        "orca-fixture": 'if [[ "$1" == status ]]; then echo '
        '\'{"ok":true,"result":{"runtime":{"state":"ready",'
        '"capabilities":["browser.headless.v1"]}}}\'; '
        'else /usr/bin/jq -n --arg root "$TIER0_REPO_ROOT" --arg base "$TIER0_WORKSPACES_DIR" '
        "'{ok:true,result:{setups:[{path:$root,worktreeBasePath:$base}]}}'; fi",
    }.items():
        executable(bin_dir / cmd, body)
    home = tmp_path / "home"
    (home / ".local").mkdir()
    (home / ".local/bin").symlink_to("/fixture/bin")
    for file in (
        ".claude/CLAUDE.md",
        ".codex/AGENTS.md",
        ".gemini/GEMINI.md",
        ".config/opencode/AGENTS.md",
        ".omp/agent/AGENTS.md",
        ".pi/agent/AGENTS.md",
        ".config/systemd/user/orca-serve.service",
        ".claude/settings.json",
    ):
        path = home / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    mcp = home / ".gemini/config/mcp_config.json"
    mcp.parent.mkdir()
    mcp.write_text(
        json.dumps(
            {
                "project": "noesis",
                "mcpServers": dict.fromkeys(
                    ("codebase-memory", "edgartools", "nautilus-engine", "xerj"), {}
                ),
            }
        )
    )
    for base in (home, tmp_path / "disk"):
        repo = base / "noesis"
        data = base / "sota-data"
        (repo / "scripts").mkdir(parents=True)
        for file in ("justfile", "scripts/bootstrap_env.sh", "scripts/preflight_resume.sh"):
            shutil.copyfile(ROOT / file, repo / file)
        (repo / "src/tier0_sota").mkdir(parents=True)
        shutil.copyfile(ROOT / "src/tier0_sota/risk.py", repo / "src/tier0_sota/risk.py")
        (repo / ".venv/bin").mkdir(parents=True)
        executable(repo / ".venv/bin/python", 'echo "PREFLIGHT_OK session=${CLOCK_STATE:-OPEN}"')
        (data / "manifests").mkdir(parents=True)
        checked_at = _write_healthy_lanes(data / "manifests")
        (data / "manifests/paper_farm_live_performance_manifest.json").write_text(
            _fresh_paper_farm_manifest(checked_at), encoding="utf-8"
        )
        (base / "workspaces").mkdir()
        subprocess.run([git, "init", "--template=", "-q", str(repo)], check=True)
        subprocess.run(
            [
                git,
                "-C",
                str(repo),
                "remote",
                "add",
                "origin",
                "https://github.com/seathatflowsinourveins/noesis.git",
            ],
            check=True,
        )
        subprocess.run(
            [
                git,
                "-C",
                str(repo),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "fixture",
            ],
            check=True,
        )

    def run(base, reconcile, *, unit=False, **overrides):
        log = tmp_path / "calls"
        log.write_text("")
        env = dict(
            PATH="/fixture/bin:/usr/bin",
            HOME="/home/fixture",
            WSL_DISTRO_NAME="Noesis-SOTA",
            TIER0_REPO_ROOT=f"{base}/noesis",
            TIER0_DATA_ROOT=f"{base}/sota-data",
            TIER0_WORKSPACES_DIR=f"{base}/workspaces",
            ORCA_CLI_COMMAND="/fixture/bin/orca-fixture",
            ACTIVE_FROZEN="",
            ACTIVE_RETIRED="no",
            HOLD_UI="no",
            REPAIR_TIMER="",
            TIER0_RESTIC_BACKUP_GATE="disabled",
        )
        env.update(overrides)
        recipe = "resume" if reconcile else "preflight"
        receipt = tmp_path / "receipt.json"
        receipt.unlink(missing_ok=True)
        if unit:
            # systemd passes literal $ to the shell for $$; verified independently with
            # systemd-analyze verify. Exercise these commands with the real unit defaults.
            service = (ROOT / "docker/systemd/tier0-workstation-sota-guard.service").read_text()
            directives = dict(line.split("=", 1) for line in service.splitlines() if "=" in line)
            cwd = (
                env["HOME"]
                if directives["WorkingDirectory"] == "~"
                else directives["WorkingDirectory"]
            )
            for directive in ("ExecStartPre", "ExecStart"):
                command = shlex.split(directives[directive].replace("$$", "$"))
                proc = subprocess.run(
                    [*ns, "--chdir", cwd, "--", *command],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=40,
                )
                if proc.returncode:
                    break
            disk = tmp_path / ("disk" if base == "/mnt/z" else "home")
            receipt = disk / "sota-data/manifests/workstation_preflight_resume_manifest.json"
        else:
            proc = subprocess.run(
                [
                    *ns,
                    "--chdir",
                    f"{base}/noesis",
                    "--",
                    "/fixture-just",
                    recipe,
                    "--json",
                    "--manifest",
                    "/fixture/receipt.json",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=40,
            )
        manifest = json.loads(receipt.read_text()) if receipt.exists() else {}
        return proc, manifest, log.read_text().splitlines()

    return run


@pytest.mark.parametrize("base", ["/mnt/z", "/home/fixture"])
@pytest.mark.parametrize("reconcile", [False, True])
def test_guard_respects_layout_and_timer_holds(workstation, base, reconcile):
    proc, receipt, calls = workstation(base, reconcile)
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    assert receipt["repo_root"] == f"{base}/noesis" and receipt["data_root"] == f"{base}/sota-data"
    assert "tier0-compounding-loop.timer" in receipt["gates"]["wsl_systemd_timers"]["detail"]
    assert not any(" enable " in cmd or " start " in cmd or " up " in cmd for cmd in calls)


def test_guard_reports_held_listener_without_claiming_it(workstation):
    proc, receipt, calls = workstation("/home/fixture", True, HOLD_UI="yes")
    assert proc.returncode == 1
    assert not receipt["gates"]["local_portals_15"]["ok"]
    assert not receipt["gates"]["wsl_systemd_services"]["ok"]
    assert not receipt["gates"]["docker_compose_stack"]["ok"]
    assert not any(" start " in cmd or " enable " in cmd or " up " in cmd for cmd in calls)


def test_guard_rejects_active_research_during_freeze(workstation):
    proc, receipt, _ = workstation(
        "/home/fixture", True, ACTIVE_FROZEN="tier0-compounding-loop.timer"
    )
    assert proc.returncode == 1
    assert not receipt["gates"]["wsl_systemd_timers"]["ok"]
    assert "tier0-compounding-loop.timer" in receipt["gates"]["wsl_systemd_timers"]["detail"]


@pytest.mark.parametrize(
    "override", [{"TIER0_DATA_ROOT": "/mnt/z/sota-data"}, {"TIER0_REPO_ROOT": "/mnt/z/noesis"}]
)
def test_guard_rejects_mixed_layout_before_reconcile(workstation, override):
    proc, _, calls = workstation("/home/fixture", True, **override)
    assert proc.returncode == 1 and "FAIL disk_z_env" in proc.stderr
    assert not any(" start " in cmd or " enable " in cmd or " up " in cmd for cmd in calls)


@pytest.mark.parametrize("base", ["/mnt/z", "/home/fixture"])
def test_guard_unit_uses_selected_root(workstation, base):
    proc, receipt, _ = workstation(base, False, unit=True)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert receipt["repo_root"] == f"{base}/noesis"
    assert receipt["passed"] and not receipt["reconcile_requested"]


def test_guard_repairs_only_an_enabled_operational_timer(workstation):
    timer = "tier0-paper-farm-observe.timer"
    proc, receipt, calls = workstation("/home/fixture", False, REPAIR_TIMER=timer)
    assert proc.returncode == 1 and not receipt["gates"]["wsl_systemd_timers"]["ok"]
    assert not any(" start " in cmd for cmd in calls)
    proc, receipt, calls = workstation("/home/fixture", True, REPAIR_TIMER=timer)
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert [cmd for cmd in calls if cmd.startswith("systemctl start ")] == [
        f"systemctl start {timer}"
    ]


DIRECT_SYSTEMCTL = r"""
echo "systemctl $*" >> "$CALLS_LOG"
unit=${!#}
case "$*" in
  *"show -p InvocationID"*) printf "%s\n" "$CONVERGENCE_PROPERTIES" ;;
  *is-enabled*)
    if [[ -n "${TIMER_ENABLED_OVERRIDE:-}" ]]; then
      IFS=':' read -r ov_unit ov_state ov_rc <<<"$TIMER_ENABLED_OVERRIDE"
      if [[ "$unit" == "$ov_unit" ]]; then
        [[ -n "$ov_state" ]] && echo "$ov_state"
        exit "${ov_rc:-0}"
      fi
    fi
    case "$unit" in
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer)
        if [[ "${D5_TIMERS_ACTIVE:-no}" == "yes" ]]; then
          echo enabled; exit 0
        fi
        if [[ ! -f /etc/noesis/item111-d5-research-authorized ]]; then
          echo disabled; exit 1
        fi ;;
      tier0-multi-runtime-convergence.timer|tier0-workstation-sota-guard.timer)
        echo disabled; exit 1 ;;
    esac
    echo enabled ;;
  *is-active*)
    if [[ -n "${IS_ACTIVE_ERR_UNIT:-}" && "$unit" == "$IS_ACTIVE_ERR_UNIT" ]]; then
      [[ -n "${IS_ACTIVE_ERR_OUT:-}" ]] && echo "$IS_ACTIVE_ERR_OUT"
      exit "${IS_ACTIVE_ERR_RC:-1}"
    fi
    if [[ -n "${REPAIR_TIMER:-}" && "$unit" == "$REPAIR_TIMER" && ! -e "$STARTED_FILE" ]]; then
      echo inactive; exit 3
    fi
    if [[ -n "${STOPPED_UNIT:-}" && "$unit" == "$STOPPED_UNIT" ]]; then
      echo inactive; exit 3
    fi
    case "$unit" in
      tier0-openbb-docker-bridge|tier0-openbb-docker-bridge.service|tier0-openbb-odp-docker-bridge|tier0-openbb-odp-docker-bridge.service)
        if [[ "${BRIDGE_STATE:-inactive}" == "active" ]]; then
          echo active
        else
          echo "${BRIDGE_STATE:-inactive}"; exit 3
        fi ;;
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer)
        if [[ "${D5_TIMERS_ACTIVE:-no}" == "yes" ]]; then
          echo active; exit 0
        fi
        if [[ ! -f /etc/noesis/item111-d5-research-authorized ]]; then
          echo inactive; exit 3
        fi
        echo active ;;
      tier0-multi-runtime-convergence.timer|tier0-workstation-sota-guard.timer)
        echo inactive; exit 3 ;;
      *) echo active ;;
    esac ;;
  *"show -p ActiveState"*)
    if [[ -n "${SVC_ACTIVE_OVERRIDE:-}" ]]; then
      IFS=':' read -r ov_unit ov_state ov_rc <<<"$SVC_ACTIVE_OVERRIDE"
      if [[ "$unit" == "$ov_unit" ]]; then
        [[ -n "$ov_state" ]] && echo "$ov_state"
        exit "${ov_rc:-0}"
      fi
    fi
    echo inactive ;;
  *"show -p Result"*)
    if [[ -n "${SVC_RESULT_OVERRIDE:-}" ]]; then
      IFS=':' read -r ov_unit ov_state ov_rc <<<"$SVC_RESULT_OVERRIDE"
      if [[ "$unit" == "$ov_unit" ]]; then
        [[ -n "$ov_state" ]] && echo "$ov_state"
        exit "${ov_rc:-0}"
      fi
    fi
    echo success ;;
  *"show -p ConditionResult"*)
    if [[ -n "${SVC_COND_RESULT_OVERRIDE:-}" ]]; then
      IFS=':' read -r ov_unit ov_state ov_rc <<<"$SVC_COND_RESULT_OVERRIDE"
      if [[ "$unit" == "$ov_unit" ]]; then
        [[ -n "$ov_state" ]] && echo "$ov_state"
        exit "${ov_rc:-0}"
      fi
    fi
    echo "${SVC_COND_RESULT_DEFAULT:-no}" ;;
  *"show -p LoadState"*)
    if [[ -n "${SVC_LOAD_OVERRIDE:-}" ]]; then
      IFS=':' read -r ov_unit ov_state ov_rc <<<"$SVC_LOAD_OVERRIDE"
      if [[ "$unit" == "$ov_unit" ]]; then
        [[ -n "$ov_state" ]] && echo "$ov_state"
        exit "${ov_rc:-0}"
      fi
    fi
    if [[ -n "${MISSING_LOAD_SVC:-}" && "$unit" == "$MISSING_LOAD_SVC" ]]; then
      echo not-found
    else
      echo loaded
    fi ;;
  *"show -p RefuseManualStart"*)
    case "$unit" in
      tier0-openbb-docker-bridge|tier0-openbb-docker-bridge.service|\
      tier0-openbb-odp-docker-bridge|tier0-openbb-odp-docker-bridge.service)
        echo yes ;;
      *) echo no ;;
    esac ;;
  *"show -p ExecMainStartTimestampMonotonic"*) echo 0 ;;
  *"show -p Environment"*) echo "" ;;
  *"start "*|*"enable "*)
    case "$unit" in
      tier0-openbb-docker-bridge*|tier0-openbb-odp-docker-bridge*)
        echo "RefuseManualStart=yes: cannot start $unit" >&2
        exit 1 ;;
    esac
    if [[ -n "${REPAIR_TIMER:-}" && "$unit" == "$REPAIR_TIMER" ]]; then
      touch "$STARTED_FILE"
    fi ;;
esac
"""

DIRECT_SS = r"""
if [[ "$*" == *"sport = :20128"* ]]; then
  echo gateway-ss >> "$CALLS_LOG"
  [[ "$1" == -Hltn ]] || exit 2
  if [[ -n "${OMNI_WARNING:-}" ]]; then echo "incomplete socket dump" >&2; fi
  echo "${OMNI_SOCKETS:-}"
  exit "${OMNI_SS_RC:-0}"
fi
if [[ "$*" == *-lntH* ]]; then
  if [[ -n "${SS_ORCA_OUTPUT:-}" ]]; then
    printf '%s\n' "$SS_ORCA_OUTPUT"
  else
    echo "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*"
  fi
  exit 0
fi
if [[ -n "${SS_BROKER_OUTPUT:-}" ]]; then
  printf '%s\n' "$SS_BROKER_OUTPUT"
fi
exit "${SS_BROKER_EXIT:-0}"
"""

DIRECT_BUSCTL = r"""
echo "busctl $*" >> "$CALLS_LOG"
if [[ "${BUSCTL_EXIT:-0}" -ne 0 ]]; then
  exit "$BUSCTL_EXIT"
fi
get_unit_pat=" call org.freedesktop.systemd1 /org/freedesktop/systemd1"
get_unit_pat+=" org.freedesktop.systemd1.Manager GetUnit s "
if [[ "$*" == *"$get_unit_pat"* ]]; then
  if [[ "${BUSCTL_GET_UNIT_EXIT:-0}" -ne 0 ]]; then
    exit "$BUSCTL_GET_UNIT_EXIT"
  fi
  svc="${!#}"
  if [[ -z "${BUSCTL_CONDITIONS_FILE:-}" || ! -f "$BUSCTL_CONDITIONS_FILE" ]]; then
    exit 1
  fi
  if ! /usr/bin/jq -e --arg svc "$svc" 'has($svc)' "$BUSCTL_CONDITIONS_FILE" >/dev/null 2>&1; then
    exit 1
  fi
  escaped="${svc//-/_2d}"
  escaped="${escaped//./_2e}"
  /usr/bin/jq -nc --arg obj "/org/freedesktop/systemd1/unit/${escaped}" '{type:"o",data:[$obj]}'
  exit 0
fi
get_prop_prefix=" get-property org.freedesktop.systemd1 /org/freedesktop/systemd1/unit/"
get_prop_suffix=" org.freedesktop.systemd1.Unit Conditions"
if [[ "$*" == *"$get_prop_prefix"*"$get_prop_suffix" ]]; then
  if [[ "${BUSCTL_GET_PROP_EXIT:-0}" -ne 0 ]]; then
    exit "$BUSCTL_GET_PROP_EXIT"
  fi
  if [[ -n "${BUSCTL_RAW_CONDITIONS_JSON:-}" ]]; then
    printf '%s\n' "$BUSCTL_RAW_CONDITIONS_JSON"
    exit 0
  fi
  if [[ -z "${BUSCTL_CONDITIONS_FILE:-}" || ! -f "$BUSCTL_CONDITIONS_FILE" ]]; then
    exit 1
  fi
  obj=""
  prev=""
  for arg in "$@"; do
    if [[ "$prev" == "org.freedesktop.systemd1" ]]; then
      obj="$arg"
      break
    fi
    prev="$arg"
  done
  svc="${obj#/org/freedesktop/systemd1/unit/}"
  svc="${svc//_2e/.}"
  svc="${svc//_2d/-}"
  /usr/bin/jq -c --arg svc "$svc" '{type:"a(sbbsi)",data:(.[$svc] // [])}' "$BUSCTL_CONDITIONS_FILE"
  exit 0
fi
exit 1
"""


def _compile_systemd_unit_conditions(
    unit_files: list[str],
    *,
    state: int = -1,
) -> list[list[object]]:
    """Compile systemd [Unit] Condition*= directives across base unit + drop-ins.

    Models systemd.unit(5) semantics:
    - An empty assignment to ANY Condition*= option resets the entire condition list.
    - Leading '|' sets triggering=True; leading '!' sets negated=True.
    - Returns D-Bus org.freedesktop.systemd1.Unit.Conditions a(sbbsi) 5-tuples:
      [name, triggering, negated, parameter, state].
    """
    conditions: list[list[object]] = []
    for content in unit_files:
        in_unit = False
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("[") and line.endswith("]"):
                in_unit = line == "[Unit]"
                continue
            if not in_unit or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key.startswith("Condition"):
                continue
            if val == "":
                conditions.clear()
                continue
            triggering = False
            negated = False
            while val and val[0] in ("|", "!"):
                if val[0] == "|":
                    triggering = True
                elif val[0] == "!":
                    negated = True
                val = val[1:]
            conditions.append([key, triggering, negated, val, state])
    return conditions


@pytest.fixture
def preflight_entry(tmp_path: Path):
    """Execute scripts/preflight_resume.sh directly with stubbed PATH tools (no bwrap required)."""
    root = tmp_path.resolve()
    home = root / "home"
    bin_dir = root / "bin"
    bin_dir.mkdir()
    git = shutil.which("git")
    assert git is not None
    bash = shutil.which("bash")
    assert bash is not None

    def executable(path: Path, body: str) -> None:
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        path.chmod(0o755)

    for cmd, body in {
        "bash": GATEWAY_BASH,
        "systemctl": GATEWAY_SYSTEMCTL + DIRECT_SYSTEMCTL,
        "busctl": DIRECT_BUSCTL,
        "curl": CURL,
        "ss": DIRECT_SS,
        "sleep": "exit 0",
        "mountpoint": "exit 1",
        "nvidia-smi": "exit 1",
        "swapon": 'echo "swapon $*" >> "$CALLS_LOG"; exit 0',
        "sudo": 'echo "sudo $*" >> "$CALLS_LOG"; shift; exec "$@"',
        "docker": 'echo "docker $*" >> "$CALLS_LOG"; case " $* " in '
        '*" config --services "*) printf "portal%s\\n" {1..12}; echo tearsheets ;; '
        '*" ps "*) for n in {1..12}; do echo "portal$n|running|healthy"; done; '
        'echo "tearsheets|running|healthy" ;; esac',
        "findmnt": 'case "${!#}" in /mnt/z|/mnt/z/*) echo 9p ;; /tmp) echo tmpfs ;; '
        '*) if [[ -n "${FINDMNT_9P_PATH:-}" && "${!#}" == "$FINDMNT_9P_PATH" ]]; '
        "then echo 9p; else echo ext4; fi ;; esac",
        "sha256sum": 'case "$1" in "$HOME"/.*/*.md) echo '
        '"06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2  $1" ;; '
        '*) exec /usr/bin/sha256sum "$@" ;; esac',
        "orca-fixture": 'if [[ "$1" == status ]]; then echo '
        '\'{"ok":true,"result":{"runtime":{"state":"ready",'
        '"capabilities":["browser.headless.v1"]}}}\'; '
        'elif [[ -n "${ORCA_SETUPS_JSON_OVERRIDE:-}" ]]; then '
        'printf "%s\\n" "$ORCA_SETUPS_JSON_OVERRIDE"; '
        'else /usr/bin/jq -n --arg root "$TIER0_REPO_ROOT" --arg base "$TIER0_WORKSPACES_DIR" '
        "'{ok:true,result:{setups:[{path:$root,worktreeBasePath:$base}]}}'; fi",
    }.items():
        executable(bin_dir / cmd, body)

    for rel in (
        ".claude/CLAUDE.md",
        ".codex/AGENTS.md",
        ".gemini/GEMINI.md",
        ".config/opencode/AGENTS.md",
        ".omp/agent/AGENTS.md",
        ".pi/agent/AGENTS.md",
        ".config/systemd/user/orca-serve.service",
        ".claude/settings.json",
    ):
        path = home / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")

    mcp = home / ".gemini/config/mcp_config.json"
    mcp.parent.mkdir(parents=True, exist_ok=True)
    mcp.write_text(
        json.dumps(
            {
                "project": "noesis",
                "mcpServers": dict.fromkeys(
                    ("codebase-memory", "edgartools", "nautilus-engine", "xerj"), {}
                ),
            }
        ),
        encoding="utf-8",
    )

    repo = home / "noesis"
    data = home / "sota-data"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/preflight_resume.sh", repo / "scripts/preflight_resume.sh")
    (repo / "src/tier0_sota").mkdir(parents=True)
    shutil.copyfile(ROOT / "src/tier0_sota/risk.py", repo / "src/tier0_sota/risk.py")
    (repo / ".venv/bin").mkdir(parents=True)
    executable(repo / ".venv/bin/python", 'echo "PREFLIGHT_OK session=${CLOCK_STATE:-OPEN}"')
    (data / "manifests").mkdir(parents=True)
    checked_at = _write_healthy_lanes(data / "manifests")
    perf_manifest_path = data / "manifests/paper_farm_live_performance_manifest.json"
    perf_manifest_path.write_text(_fresh_paper_farm_manifest(checked_at), encoding="utf-8")
    (home / "workspaces").mkdir()
    subprocess.run([git, "init", "--template=", "-q", str(repo)], check=True)
    subprocess.run(
        [
            git,
            "-C",
            str(repo),
            "remote",
            "add",
            "origin",
            "https://github.com/seathatflowsinourveins/noesis.git",
        ],
        check=True,
    )
    subprocess.run(
        [
            git,
            "-C",
            str(repo),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "fixture",
        ],
        check=True,
    )

    class _PreflightEntry:
        def __init__(self, home_dir: Path) -> None:
            self.home = home_dir
            self.checked_at = checked_at

        def __call__(
            self,
            *,
            reconcile: bool = False,
            perf_manifest: str | None = None,
            dbus_conditions: dict[str, list[list[object]]] | None = None,
            origin_url: str | None = None,
            **overrides: str,
        ):
            calls_log = root / "calls.log"
            calls_log.write_text("", encoding="utf-8")
            started_file = root / "started.flag"
            started_file.unlink(missing_ok=True)
            receipt = root / "receipt.json"
            if "INVOCATION_ID" not in overrides:
                receipt.unlink(missing_ok=True)
            conditions_file = root / "busctl_conditions.json"
            if dbus_conditions is None:
                conditions_file.unlink(missing_ok=True)
            else:
                conditions_file.write_text(json.dumps(dbus_conditions), encoding="utf-8")
            target_origin = (
                "https://github.com/seathatflowsinourveins/noesis.git"
                if origin_url is None
                else origin_url
            )
            subprocess.run(
                [git, "-C", str(repo), "remote", "set-url", "origin", target_origin],
                check=True,
            )
            perf_manifest_path.write_text(
                _fresh_paper_farm_manifest(checked_at) if perf_manifest is None else perf_manifest,
                encoding="utf-8",
            )
            env = {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "HOME": str(home),
                "WSL_DISTRO_NAME": "Noesis-SOTA",
                "TIER0_REPO_ROOT": str(repo),
                "TIER0_DATA_ROOT": str(data),
                "TIER0_WORKSPACES_DIR": str(home / "workspaces"),
                "ORCA_CLI_COMMAND": str(bin_dir / "orca-fixture"),
                "ORCA_SETUPS_JSON_OVERRIDE": "",
                "FINDMNT_9P_PATH": "",
                "CALLS_LOG": str(calls_log),
                "STARTED_FILE": str(started_file),
                "HOLD_UI": "no",
                "BRIDGE_STATE": "inactive",
                "STOPPED_UNIT": "",
                "MISSING_LOAD_SVC": "",
                "REPAIR_TIMER": "",
                "TIER0_RESTIC_BACKUP_GATE": "disabled",
                "D5_TIMERS_ACTIVE": "no",
                "TIMER_ENABLED_OVERRIDE": "",
                "IS_ACTIVE_ERR_UNIT": "",
                "IS_ACTIVE_ERR_OUT": "",
                "IS_ACTIVE_ERR_RC": "1",
                "SVC_ACTIVE_OVERRIDE": "",
                "SVC_LOAD_OVERRIDE": "",
                "SVC_RESULT_OVERRIDE": "",
                "SVC_COND_RESULT_OVERRIDE": "",
                "SVC_COND_RESULT_DEFAULT": "no",
                "BUSCTL_CONDITIONS_FILE": str(conditions_file)
                if dbus_conditions is not None
                else "",
                "BUSCTL_EXIT": "0",
                "BUSCTL_GET_UNIT_EXIT": "0",
                "BUSCTL_GET_PROP_EXIT": "0",
                "BUSCTL_RAW_CONDITIONS_JSON": "",
                "SS_BROKER_EXIT": "0",
                "SS_BROKER_OUTPUT": "",
            }
            env.update(overrides)
            cmd = [bash, str(repo / "scripts/preflight_resume.sh")]
            if reconcile:
                cmd.append("--reconcile")
            if "INVOCATION_ID" not in overrides:
                cmd.append("--json")
            cmd.extend(["--manifest", str(receipt)])
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=40,
                check=False,
            )
            manifest = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {}
            return proc, manifest, calls_log.read_text(encoding="utf-8").splitlines()

    return _PreflightEntry(home)


def _check_gateway_loopback(preflight_entry, subtests: pytest.Subtests) -> None:
    for host in ("127.0.0.1", "::1"):
        address = f"[{host}]" if host == "::1" else host
        for needed in (False, True):
            for case, detail in (
                ("outside", "answers on :20128 but no WSL listener"),
                ("closed", "unreachable or unhealthy" if needed else "off, no enabled job"),
                ("listed", "unreachable or unhealthy" if needed else "unexpected listener"),
                ("hang", "unreachable or unhealthy" if needed else "off, no enabled job"),
            ):
                with subtests.test(host=host, needed=needed, case=case):
                    proc, receipt, calls = preflight_entry(
                        JOB_UNIT=GATEWAY_UNITS[0],
                        JOB_STATE="enabled" if needed else "disabled",
                        OMNI_SOCKETS=f"LISTEN 0 128 {address}:20128 *:*"
                        if case == "listed"
                        else "",
                        ANSWER_HOST=host if case == "outside" else "",
                        HANG_HOST=host if case == "hang" else "",
                        OMNI_RC="7",
                    )
                    gate = receipt["gates"]["omniroute_local_router"]
                    expected = case in {"closed", "hang"} and not needed
                    assert gate["ok"] is expected and detail in gate["detail"], gate
                    assert proc.returncode == int(not expected)
                    if not expected:
                        assert "20128" in gate["detail"]
                    assert f"gateway-connect {host}" in calls
                    assert "gateway-curl" not in calls

    # Mirrored IPv4 can time out while an outside IPv6 responder is reachable.
    for needed in (False, True):
        with subtests.test(outside_ipv6=True, needed=needed):
            proc, receipt, calls = preflight_entry(
                JOB_UNIT=GATEWAY_UNITS[0],
                JOB_STATE="enabled" if needed else "disabled",
                HANG_HOST="127.0.0.1",
                ANSWER_HOST="::1",
            )
            gate = receipt["gates"]["omniroute_local_router"]
            assert proc.returncode == 1 and gate["ok"] is False
            assert "::1 answers on :20128 but no WSL listener" in gate["detail"]
            starts = [float(c.split()[1]) for c in calls if c.startswith("gateway-start ")]
            assert len(starts) == 2 and abs(starts[1] - starts[0]) < 1.9, starts
            assert "gateway-curl" not in calls

    with subtests.test(no_ipv6=True):
        proc, receipt, calls = preflight_entry(
            JOB_UNIT=GATEWAY_UNITS[0],
            JOB_STATE="enabled",
            OMNI_SOCKETS="LISTEN 0 128 127.0.0.1:20128 *:*",
            NO_IPV6="yes",
        )
        gate = receipt["gates"]["omniroute_local_router"]
        assert proc.returncode == 0 and gate["ok"] is True, gate
        assert "health=ok" in gate["detail"] and "gateway-curl" in calls


def _check_gateway_cases(preflight_entry, subtests: pytest.Subtests) -> None:
    cases = [
        ("enabled", True, "ok", True, "health=ok"),
        ("active", True, "ok", True, "health=ok"),
        ("enabled-runtime", False, "down", False, "20128"),
        ("activating", True, "bad", False, "20128"),
        ("active", True, "partial", False, "20128"),
        ("disabled", False, "down", True, "off, no enabled job needs it"),
        ("disabled", True, "ok", False, "unexpected listener"),
        ("masked", False, "down", True, "off, no enabled job needs it"),
        ("missing", False, "down", True, "off, no enabled job needs it"),
        ("unreadable", False, "ok", False, "cannot read"),
        ("invalid", False, "ok", False, "cannot read"),
        ("invalid-file", False, "ok", False, "cannot read"),
        ("incomplete", False, "ok", False, "cannot read"),
        ("timeout", False, "ok", False, "cannot read"),
    ]
    for unit in GATEWAY_UNITS:
        for state, listener, health, expected, detail in cases:
            with subtests.test(unit=unit, state=state, listener=listener, health=health):
                proc, receipt, calls = preflight_entry(
                    JOB_UNIT=unit,
                    JOB_STATE=state,
                    OMNI_SOCKETS="LISTEN 0 128 [::]:20128 [::]:*" if listener else "",
                    OMNI_STATUS="bad" if health == "bad" else "ok",
                    OMNI_RC="28" if health in {"down", "partial"} else "0",
                )
                gate = receipt["gates"]["omniroute_local_router"]
                assert gate["ok"] is expected and detail in gate["detail"], gate
                assert proc.returncode == int(not expected), receipt["failures"]
                if detail.startswith("off"):
                    assert all(name in gate["detail"] for name in GATEWAY_UNITS)
                    assert "healthy" not in gate["detail"]
                if detail == "cannot read":
                    assert unit in gate["detail"]
                if detail == "cannot read" or state in {"disabled", "masked", "missing"}:
                    assert "gateway-curl" not in calls
                else:
                    assert "gateway-ss" in calls

        for state in ("enabled", "disabled"):
            for fault in ("error", "warning"):
                with subtests.test(unit=unit, state=state, fault=fault):
                    proc, receipt, calls = preflight_entry(
                        JOB_UNIT=unit,
                        JOB_STATE=state,
                        OMNI_SS_RC="1" if fault == "error" else "0",
                        OMNI_WARNING="1" if fault == "warning" else "",
                    )
                    gate = receipt["gates"]["omniroute_local_router"]
                    assert proc.returncode == 1 and gate["ok"] is False
                    assert "cannot read" in gate["detail"] and "20128" in gate["detail"]
                    assert "gateway-curl" not in calls


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"inventory_checked_at_utc": None}, "lane_inventory_timestamp_absent_or_invalid"),
        ({"inventory_checked_at_utc": "invalid"}, "lane_inventory_timestamp_absent_or_invalid"),
        (
            {
                "inventory_checked_at_utc": None,
                "inventory_parity_ok": False,
                "inventory_parity_reason": "not_checked",
            },
            "inventory_confirmation_pending",
        ),
        ({"reconcile_caught_up": False}, "inventory_confirmation_pending"),
    ],
)
def test_b26_lane_publication(tmp_path: Path, change: dict[str, object], reason: str) -> None:
    stamp = _write_healthy_lanes(tmp_path)
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        _fresh_paper_farm_manifest(stamp)
    )
    path = tmp_path / "alpaca_pa2_live_automation_status.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    during = _run_reconcile(tmp_path, "/usr/bin")
    assert during.returncode == 1 and "ALPACA_PA2(reconcile_status=UNVERIFIED" in during.stdout
    assert reason in during.stdout and "inventory_confirmation_missing" not in during.stdout


def _guard_run(stdout: str) -> dict:
    (record,) = [line for line in stdout.splitlines() if line.startswith("guard_run=")]
    return json.loads(record.removeprefix("guard_run="))


@pytest.mark.parametrize("replacement", ["same", "held", "healthy"])
def test_b26_publication_retry(preflight_entry, replacement: str) -> None:
    repo = preflight_entry.home / "noesis"
    # Execute the real endpoint and calendar preflight against the checkout at a fixed open time.
    (repo / ".venv/bin/python").write_text(
        f"#!/bin/bash\nexport PYTHONPATH={shlex.quote(str(ROOT / 'src'))}\n"
        f'exec {shlex.quote(sys.executable)} "$1" "$2" "$3" 2026-12-10T11:00:00-05:00\n'
    )
    git = shutil.which("git")
    assert git is not None
    head = subprocess.check_output([git, "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    guard_digest = hashlib.sha256((repo / "scripts/preflight_resume.sh").read_bytes()).hexdigest()
    held = {
        "execution_status": "ENTRY_HELD",
        "paper_live_deployed": False,
        "paper_live_deployed_blockers": [
            "SUPERVISOR:ENTRY_HELD",
            *[f"ALPACA_PA{n}:worker_fills=5" for n in (1, 2, 3)],
        ],
    }
    old = _fresh_paper_farm_manifest(preflight_entry.checked_at, **held)
    # The lane writes have finished but the observer has yet to replace performance.
    current = _write_healthy_lanes(preflight_entry.home / "sota-data/manifests")
    invocation = "1" * 32
    first, initial, _ = preflight_entry(perf_manifest=old, INVOCATION_ID=invocation)
    assert first.returncode == 1 and initial["verdict"] == "FAIL"
    detail = initial["gates"]["paper_farm_preflight"]["detail"]
    assert "PREFLIGHT_OK" in detail and "SUPERVISOR:ENTRY_HELD" in detail
    assert detail.count("reconcile_status=UNVERIFIED") == 3
    assert detail.count("inventory_timestamp_not_matched") == 3
    assert "guard_run=" not in first.stdout

    new = old
    if replacement != "same":
        new = _fresh_paper_farm_manifest(current, **(held if replacement == "held" else {}))
    retry, result, _ = preflight_entry(reconcile=True, perf_manifest=new, INVOCATION_ID=invocation)
    healthy = replacement == "healthy"
    assert retry.returncode == (0 if healthy else 1)
    assert result["passed"] is healthy
    if replacement == "held":
        detail = result["gates"]["paper_farm_preflight"]["detail"]
        assert "ENTRY_HELD" in detail and "worker_fills=5" in detail and "UNVERIFIED" not in detail
    run = _guard_run(retry.stdout)
    assert run == result["guard_run"]
    assert run["final_verdict"] == result["verdict"]
    assert run["invocation_id"] == invocation and run["failed_readings"] == 1
    assert run["distinct_paper_snapshots"] == (1 if replacement == "same" else 2)
    assert [a["verdict"] for a in run["attempts"]] == ["FAIL", "PASS" if healthy else "FAIL"]
    assert [a["paper_generated_at_utc"] for a in run["attempts"]] == [
        json.loads(doc)["generated_at_utc"] for doc in (old, new)
    ]
    for attempt in run["attempts"]:
        assert attempt["guard_checkout_sha"] == head
        assert attempt["guard_script_sha256"] == guard_digest
        assert attempt["paper_release"] is None


def test_b26_separate_runs(preflight_entry) -> None:
    records = []
    for digit in ("1", "2"):
        stale = _fresh_paper_farm_manifest("2026-01-01T00:00:00Z")
        for reconcile in (False, True):
            proc, receipt, _ = preflight_entry(
                reconcile=reconcile, perf_manifest=stale, INVOCATION_ID=digit * 32
            )
            assert proc.returncode == 1 and receipt["verdict"] == "FAIL"
            if reconcile:
                records.append(_guard_run(proc.stdout))
    later, receipt, _ = preflight_entry(INVOCATION_ID="3" * 32)
    assert later.returncode == 0 and receipt["verdict"] == "PASS"
    records.append(_guard_run(later.stdout))
    assert [r["invocation_id"] for r in records] == [digit * 32 for digit in "123"]
    assert [r["failed_readings"] for r in records] == [1, 1, 0]
    assert [len(r["attempts"]) for r in records] == [2, 2, 1]
    assert [r["distinct_paper_snapshots"] for r in records] == [1, 1, 1]

    # A retry cannot borrow a first pass from another invocation or count unknown inputs.
    failed, _, _ = preflight_entry(perf_manifest="{}", INVOCATION_ID="4" * 32)
    assert failed.returncode == 1
    unmatched, _, _ = preflight_entry(reconcile=True, INVOCATION_ID="5" * 32)
    isolated = _guard_run(unmatched.stdout)
    assert unmatched.returncode == 0 and isolated["initial_attempt_unavailable"]
    assert len(isolated["attempts"]) == 1 and isolated["failed_readings"] is None
    assert isolated["distinct_paper_snapshots"] is None


@pytest.mark.parametrize("reconcile", [False, True])
def test_preflight_entry_retired_openbb_bridge_inactive_passes_without_start(
    preflight_entry, reconcile: bool, subtests: pytest.Subtests
) -> None:
    proc, receipt, calls = preflight_entry(reconcile=reconcile, BRIDGE_STATE="inactive")
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    svc_gate = receipt["gates"]["wsl_systemd_services"]
    assert svc_gate["ok"] is True
    assert "active=5/5" in svc_gate["detail"]
    assert (
        "retired=tier0-openbb-docker-bridge=retired tier0-openbb-odp-docker-bridge=retired"
        in svc_gate["detail"]
    )
    assert not any(
        ("tier0-openbb-docker-bridge" in cmd or "tier0-openbb-odp-docker-bridge" in cmd)
        and (" start " in cmd or " enable " in cmd)
        for cmd in calls
    )
    assert not any(" enable " in cmd or " start " in cmd for cmd in calls)
    if not reconcile:
        _check_gateway_loopback(preflight_entry, subtests)
        _check_gateway_cases(preflight_entry, subtests)


@pytest.mark.parametrize("stopped_unit", ["tier0-paper-farm-execution", "tier0-openbb-backend"])
@pytest.mark.parametrize("reconcile", [False, True])
def test_preflight_entry_required_unit_stopped_fails_closed(
    preflight_entry, stopped_unit: str, reconcile: bool
) -> None:
    proc, receipt, calls = preflight_entry(
        reconcile=reconcile, BRIDGE_STATE="inactive", STOPPED_UNIT=stopped_unit
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    svc_gate = receipt["gates"]["wsl_systemd_services"]
    assert svc_gate["ok"] is False
    assert "active=4/5" in svc_gate["detail"]
    assert f"{stopped_unit}=inactive" in svc_gate["detail"]
    assert not any(" enable " in cmd or " start " in cmd for cmd in calls)


def test_preflight_entry_retired_bridge_active_fails_closed(preflight_entry) -> None:
    proc, receipt, _ = preflight_entry(reconcile=False, BRIDGE_STATE="active")
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    svc_gate = receipt["gates"]["wsl_systemd_services"]
    assert svc_gate["ok"] is False
    assert "tier0-openbb-docker-bridge=active(retired_must_be_inactive)" in svc_gate["detail"]
    assert "tier0-openbb-odp-docker-bridge=active(retired_must_be_inactive)" in svc_gate["detail"]


def test_preflight_entry_frozen_research_surfaces_load_state(preflight_entry) -> None:
    if Path("/etc/noesis/item111-d5-research-authorized").is_file():
        pytest.skip("host authorizes research timers; frozen branch inactive")
    proc, receipt, _ = preflight_entry(
        reconcile=False, MISSING_LOAD_SVC="tier0-compounding-loop.service"
    )
    assert proc.returncode == 1
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is False
    assert "load=not-found" in timer_gate["detail"]


def test_sync_hot_mirror_verifies_bytes_for_equal_size_and_mtime(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    assert bash is not None
    preflight = ROOT / "scripts/preflight_resume.sh"
    script = r"""
set -euo pipefail
source "$1"
findmnt() { echo ext4; }
src=$PWD/archive/baseline.parquet
dst=$PWD/cache/baseline.parquet
mkdir -p "$(dirname "$src")" "$(dirname "$dst")"
printf 'AAAA1111' > "$src"
cp -p -- "$src" "$dst"
[[ "$(stat -c '%s:%y' -- "$src")" == "$(stat -c '%s:%y' -- "$dst")" ]]

RECONCILE=false
[[ "$(sync_hot_mirror "$src" "$dst")" == current ]]
RECONCILE=true
[[ "$(sync_hot_mirror "$src" "$dst")" == current ]]

# Equal size and equal mtime, but differing bytes must not report current.
printf 'BBBB2222' > "$dst"
touch -r "$src" "$dst"
[[ "$(stat -c '%s:%y' -- "$src")" == "$(stat -c '%s:%y' -- "$dst")" ]]

RECONCILE=false
[[ "$(sync_hot_mirror "$src" "$dst")" == needs_sync ]]
[[ "$(cat "$dst")" == BBBB2222 ]]

RECONCILE=true
[[ "$(sync_hot_mirror "$src" "$dst")" == synced ]]
[[ "$(cat "$dst")" == AAAA1111 ]]
[[ "$(sync_hot_mirror "$src" "$dst")" == current ]]
"""
    proc = subprocess.run(
        [bash, "-c", script, "_", str(preflight)],
        cwd=str(tmp_path.resolve()),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)


# --- Finding 1 (P1): Reconcile timer eligibility, broker port gating & is-active read hygiene ---


def test_reconcile_refuses_static_inactive_paper_observer(preflight_entry) -> None:
    timer = "tier0-paper-farm-observe.timer"
    proc, receipt, calls = preflight_entry(
        reconcile=True,
        REPAIR_TIMER=timer,
        TIMER_ENABLED_OVERRIDE=f"{timer}:static:0",
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    assert receipt["gates"]["wsl_systemd_timers"]["ok"] is False
    assert not any(" start " in cmd for cmd in calls)
    reconcile_actions = [
        a for a in receipt["reconcile_actions"] if a["action"] == "wsl_systemd_reconcile"
    ]
    assert len(reconcile_actions) == 1 and reconcile_actions[0]["ok"] is False
    assert "skip_ineligible" in reconcile_actions[0]["detail"]


@pytest.mark.parametrize(
    ("ss_exit", "ss_output"),
    [
        ("17", ""),
        ("0", "LISTEN 0 128 127.0.0.1:4001 0.0.0.0:*"),
    ],
)
def test_reconcile_blocks_paper_observer_start_when_broker_ports_unverified_or_live(
    preflight_entry, ss_exit: str, ss_output: str
) -> None:
    timer = "tier0-paper-farm-observe.timer"
    proc, receipt, calls = preflight_entry(
        reconcile=True,
        REPAIR_TIMER=timer,
        SS_BROKER_EXIT=ss_exit,
        SS_BROKER_OUTPUT=ss_output,
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates"]["live_broker_ports_zero"]["ok"] is False
    assert not any(" start " in cmd for cmd in calls)
    reconcile_actions = [
        a for a in receipt["reconcile_actions"] if a["action"] == "wsl_systemd_reconcile"
    ]
    assert len(reconcile_actions) == 1 and reconcile_actions[0]["ok"] is False
    assert "blocked" in reconcile_actions[0]["detail"]


@pytest.mark.parametrize(
    ("err_out", "err_rc"),
    [
        ("", "1"),
        ("unknown", "4"),
    ],
)
def test_reconcile_refuses_start_on_is_active_read_error(
    preflight_entry, err_out: str, err_rc: str
) -> None:
    timer = "tier0-paper-farm-observe.timer"
    proc, receipt, calls = preflight_entry(
        reconcile=True,
        IS_ACTIVE_ERR_UNIT=timer,
        IS_ACTIVE_ERR_OUT=err_out,
        IS_ACTIVE_ERR_RC=err_rc,
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    assert receipt["gates"]["wsl_systemd_timers"]["ok"] is False
    assert not any(" start " in cmd for cmd in calls)
    reconcile_actions = [
        a for a in receipt["reconcile_actions"] if a["action"] == "wsl_systemd_reconcile"
    ]
    assert len(reconcile_actions) == 1 and reconcile_actions[0]["ok"] is False


@pytest.mark.parametrize(
    "timer",
    ["tier0-live-tier1-telemetry.timer", "tier0-paper-farm-observe.timer"],
)
def test_reconcile_starts_enabled_inactive_timer_with_clear_ports_and_skips_disabled_control(
    preflight_entry, timer: str
) -> None:
    # Positive control: enabled inactive eligible timer with clear ss (exit 0) -> single start.
    proc, receipt, calls = preflight_entry(
        reconcile=True,
        REPAIR_TIMER=timer,
        TIMER_ENABLED_OVERRIDE=f"{timer}:enabled:0",
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    assert [cmd for cmd in calls if cmd.startswith("systemctl start ")] == [
        f"systemctl start {timer}"
    ]
    reconcile_actions = [
        a for a in receipt["reconcile_actions"] if a["action"] == "wsl_systemd_reconcile"
    ]
    assert len(reconcile_actions) == 1 and reconcile_actions[0]["ok"] is True

    # Disabled control: issues no start and fails 15/16.
    proc_dis, receipt_dis, calls_dis = preflight_entry(
        reconcile=True,
        REPAIR_TIMER=timer,
        TIMER_ENABLED_OVERRIDE=f"{timer}:disabled:1",
    )
    assert proc_dis.returncode == 1
    assert receipt_dis["verdict"] == "FAIL"
    assert receipt_dis["gates_passed"] == 15 and receipt_dis["gates_total"] == 16
    assert not any(" start " in cmd for cmd in calls_dis)


# --- Finding 2 (P2-1): Operational timer branch requires LoadState=loaded & clean ActiveState ---


def test_operational_timer_rejects_not_found_load_and_unknown_active_with_cached_success(
    preflight_entry,
) -> None:
    svc = "tier0-paper-farm-observe.service"
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        SVC_LOAD_OVERRIDE=f"{svc}:not-found:0",
        SVC_ACTIVE_OVERRIDE=f"{svc}:unknown:0",
        SVC_RESULT_OVERRIDE=f"{svc}:success:0",
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is False
    assert "load=not-found" in timer_gate["detail"]
    assert "active=unknown" in timer_gate["detail"]


@pytest.mark.parametrize(
    "override_key",
    ["SVC_LOAD_OVERRIDE", "SVC_ACTIVE_OVERRIDE", "SVC_RESULT_OVERRIDE"],
)
def test_operational_timer_rejects_unsuccessful_systemctl_show_read(
    preflight_entry, override_key: str
) -> None:
    svc = "tier0-paper-farm-observe.service"
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        **{override_key: f"{svc}::1"},
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is False
    assert "show_read_error=true" in timer_gate["detail"]


@pytest.mark.parametrize("active_state", ["inactive", "active"])
def test_operational_timer_passes_with_loaded_service_and_clean_active_state(
    preflight_entry, active_state: str
) -> None:
    svc = "tier0-paper-farm-observe.service"
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        SVC_LOAD_OVERRIDE=f"{svc}:loaded:0",
        SVC_ACTIVE_OVERRIDE=f"{svc}:{active_state}:0",
        SVC_RESULT_OVERRIDE=f"{svc}:success:0",
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16


def test_parked_guard_self_observation_preserved_while_convergence_activating_rejected(
    preflight_entry,
) -> None:
    proc_ok, receipt_ok, _ = preflight_entry(
        reconcile=False,
        SVC_ACTIVE_OVERRIDE="tier0-workstation-sota-guard.service:activating:0",
    )
    assert proc_ok.returncode == 0, (receipt_ok.get("failures"), proc_ok.stderr)
    assert receipt_ok["gates_passed"] == receipt_ok["gates_total"] == 16

    proc_bad, receipt_bad, _ = preflight_entry(
        reconcile=False,
        SVC_ACTIVE_OVERRIDE="tier0-multi-runtime-convergence.service:activating:0",
    )
    assert proc_bad.returncode == 1
    assert receipt_bad["gates_passed"] == 15 and receipt_bad["gates_total"] == 16
    assert receipt_bad["gates"]["wsl_systemd_timers"]["ok"] is False


# --- Finding 3 (P2-2): Paper Farm readiness manifest producer identity & freshness ---


def test_paper_farm_manifest_rejects_bare_two_field_document(preflight_entry) -> None:
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        perf_manifest='{"paper_only": true, "live_execution_enabled": false}',
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    assert receipt["gates"]["paper_farm_preflight"]["ok"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": None},
        {"schema_version": "tier0.wrong-producer.v1"},
        {"paper_only": 1},
        {"live_execution_enabled": 0},
    ],
)
def test_paper_farm_manifest_rejects_missing_or_mismatched_identity_and_non_bool_flags(
    preflight_entry, overrides: dict[str, object]
) -> None:
    doc = json.loads(_fresh_paper_farm_manifest())
    for key, value in overrides.items():
        if value is None:
            doc.pop(key, None)
        else:
            doc[key] = value
    proc, receipt, _ = preflight_entry(reconcile=False, perf_manifest=json.dumps(doc))
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    assert receipt["gates"]["paper_farm_preflight"]["ok"] is False


@pytest.mark.parametrize(
    "timestamp_kind",
    ["stale", "future", "naive", "unparseable", "empty"],
)
def test_paper_farm_manifest_rejects_stale_future_naive_or_unparseable_timestamp(
    preflight_entry, timestamp_kind: str
) -> None:
    now = datetime.now(UTC)
    timestamps = {
        "stale": (now - timedelta(seconds=900)).isoformat(),
        "future": (now + timedelta(seconds=180)).isoformat(),
        "naive": now.replace(tzinfo=None).isoformat(),
        "unparseable": "not-a-timestamp",
        "empty": "",
    }
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        perf_manifest=_fresh_paper_farm_manifest(generated_at_utc=timestamps[timestamp_kind]),
        PAPER_FARM_MANIFEST_MAX_AGE_SECONDS="600",
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates_passed"] == 15 and receipt["gates_total"] == 16
    assert receipt["gates"]["paper_farm_preflight"]["ok"] is False


def test_paper_farm_manifest_passes_with_matching_producer_identity_and_fresh_utc_timestamp(
    preflight_entry,
) -> None:
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        perf_manifest=_fresh_paper_farm_manifest(preflight_entry.checked_at),
        PAPER_FARM_MANIFEST_MAX_AGE_SECONDS="600",
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    pf_gate = receipt["gates"]["paper_farm_preflight"]
    assert pf_gate["ok"] is True
    assert "schema=tier0.paper-farm-live-performance.v1" in pf_gate["detail"]


# --- Item 495 / 57 / 604: D5 typed D-Bus Unit.Conditions & Orca canonical projectId ---

_D5_AUTH_PATH = "/etc/noesis/item111-d5-research-authorized"
_D5_SERVICES = (
    "tier0-compounding-loop.service",
    "tier0-early-mover-compound.service",
)
_D5_BASE_UNIT = "[Unit]\nDescription=D5 research worker\n[Service]\nType=oneshot\n"
_D5_MANDATORY_DROPIN = f"[Unit]\nConditionPathExists={_D5_AUTH_PATH}\n"


def _d5_conditions_map(
    *,
    dropins: list[str],
    state: int = -1,
) -> dict[str, list[list[object]]]:
    compiled = _compile_systemd_unit_conditions([_D5_BASE_UNIT, *dropins], state=state)
    return {svc: list(compiled) for svc in _D5_SERVICES}


def test_compile_systemd_unit_conditions_models_empty_reset_and_modifiers() -> None:
    # Empty assignment to a different Condition*= option resets the entire condition list.
    assert (
        _compile_systemd_unit_conditions(
            [_D5_BASE_UNIT, _D5_MANDATORY_DROPIN, "[Unit]\nConditionVirtualization=\n"],
            state=-1,
        )
        == []
    )
    # Triggering ('|') and negated ('!') markers after '=' populate exact D-Bus boolean flags.
    assert _compile_systemd_unit_conditions(
        [f"[Unit]\nConditionPathExists=|{_D5_AUTH_PATH}\n"], state=0
    ) == [["ConditionPathExists", True, False, _D5_AUTH_PATH, 0]]
    assert _compile_systemd_unit_conditions(
        [f"[Unit]\nConditionPathExists=!{_D5_AUTH_PATH}\n"], state=-1
    ) == [["ConditionPathExists", False, True, _D5_AUTH_PATH, -1]]


@pytest.mark.parametrize("cond_state", [0, -1])
@pytest.mark.parametrize("reconcile", [False, True])
def test_d5_typed_dbus_conditions_positive_passes_with_frozen_condition_and_no_start(
    preflight_entry, cond_state: int, reconcile: bool
) -> None:
    if Path(_D5_AUTH_PATH).is_file():
        pytest.skip("host authorizes research timers; frozen branch inactive")
    proc, receipt, calls = preflight_entry(
        reconcile=reconcile,
        D5_TIMERS_ACTIVE="yes",
        SVC_COND_RESULT_DEFAULT="no",
        dbus_conditions=_d5_conditions_map(dropins=[_D5_MANDATORY_DROPIN], state=cond_state),
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is True
    assert "healthy=6/6" in timer_gate["detail"]
    assert "tier0-compounding-loop.timer(frozen-condition)" in timer_gate["detail"]
    assert "tier0-early-mover-compound.timer(frozen-condition)" in timer_gate["detail"]
    assert any("busctl --json=short get-property" in cmd for cmd in calls)
    assert not any(
        (" start " in cmd or " enable " in cmd)
        and ("tier0-compounding-loop" in cmd or "tier0-early-mover-compound" in cmd)
        for cmd in calls
    )


def test_d5_typed_dbus_rejects_empty_different_condition_reset_dropin(preflight_entry) -> None:
    if Path(_D5_AUTH_PATH).is_file():
        pytest.skip("host authorizes research timers; frozen branch inactive")
    conds = _d5_conditions_map(
        dropins=[_D5_MANDATORY_DROPIN, "[Unit]\nConditionVirtualization=\n"],
        state=-1,
    )
    assert conds[_D5_SERVICES[0]] == []
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        D5_TIMERS_ACTIVE="yes",
        dbus_conditions=conds,
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is False
    assert "cond_dbus=dbus_condition_missing_or_met" in timer_gate["detail"]


@pytest.mark.parametrize(
    ("dropin_line", "expected_tuple"),
    [
        (
            f"ConditionPathExists=|{_D5_AUTH_PATH}",
            ["ConditionPathExists", True, False, _D5_AUTH_PATH, -1],
        ),
        (
            f"ConditionPathExists=!{_D5_AUTH_PATH}",
            ["ConditionPathExists", False, True, _D5_AUTH_PATH, -1],
        ),
    ],
)
def test_d5_typed_dbus_rejects_triggering_or_negated_condition_markers(
    preflight_entry, dropin_line: str, expected_tuple: list[object]
) -> None:
    if Path(_D5_AUTH_PATH).is_file():
        pytest.skip("host authorizes research timers; frozen branch inactive")
    conds = _d5_conditions_map(dropins=[f"[Unit]\n{dropin_line}\n"], state=-1)
    assert conds[_D5_SERVICES[0]] == [expected_tuple]
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        D5_TIMERS_ACTIVE="yes",
        dbus_conditions=conds,
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is False
    assert "cond_dbus=dbus_condition_missing_or_met" in timer_gate["detail"]


@pytest.mark.parametrize(
    ("cond_state", "overrides", "expected_diag"),
    [
        (1, {}, "cond_dbus=dbus_condition_missing_or_met"),
        (
            -1,
            {"SVC_COND_RESULT_OVERRIDE": "tier0-compounding-loop.service:yes:0"},
            "cond_dbus=condition_result_invalid",
        ),
        (
            -1,
            {"SVC_COND_RESULT_OVERRIDE": "tier0-compounding-loop.service::1"},
            "cond_dbus=condition_result_invalid",
        ),
        (
            -1,
            {"SVC_ACTIVE_OVERRIDE": "tier0-compounding-loop.service:active:0"},
            "cond_dbus=svc_state_or_load_invalid",
        ),
        (
            -1,
            {"SVC_RESULT_OVERRIDE": "tier0-compounding-loop.service:exit-code:0"},
            "cond_dbus=svc_result_invalid",
        ),
        (-1, {"BUSCTL_EXIT": "1"}, "cond_dbus=busctl_get_unit_failed"),
        (-1, {"BUSCTL_GET_PROP_EXIT": "1"}, "cond_dbus=busctl_get_conditions_failed"),
        (
            -1,
            {"BUSCTL_RAW_CONDITIONS_JSON": '{"type":"as","data":[]}'},
            "cond_dbus=dbus_condition_missing_or_met",
        ),
        (
            -1,
            {"BUSCTL_RAW_CONDITIONS_JSON": "not-json"},
            "cond_dbus=dbus_condition_missing_or_met",
        ),
    ],
)
def test_d5_typed_dbus_rejects_met_condition_bad_service_state_or_busctl_error(
    preflight_entry, cond_state: int, overrides: dict[str, str], expected_diag: str
) -> None:
    if Path(_D5_AUTH_PATH).is_file():
        pytest.skip("host authorizes research timers; frozen branch inactive")
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        D5_TIMERS_ACTIVE="yes",
        dbus_conditions=_d5_conditions_map(dropins=[_D5_MANDATORY_DROPIN], state=cond_state),
        **overrides,
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is False
    assert expected_diag in timer_gate["detail"]


@pytest.mark.parametrize(
    "origin_url",
    [
        "https://github.com/seathatflowsinourveins/noesis.git",
        "https://github.com/seathatflowsinourveins/noesis",
        "git@github.com:seathatflowsinourveins/noesis.git",
        "git@github.com:seathatflowsinourveins/noesis",
    ],
)
def test_orca_canonical_local_project_id_resolves_native_worktree_base(
    preflight_entry, origin_url: str
) -> None:
    orca_wt_base = preflight_entry.home / "orca" / "workspaces"
    orca_wt_base.mkdir(parents=True, exist_ok=True)
    native_repo = preflight_entry.home / "noesis"
    setups_doc = {
        "ok": True,
        "result": {
            "setups": [
                {
                    "id": "8b26296f-canonical",
                    "hostId": "local",
                    "projectId": "github:seathatflowsinourveins/noesis",
                    "path": "/mnt/z/noesis",
                    "worktreeBasePath": str(orca_wt_base),
                },
                {
                    "id": "native-child-null",
                    "hostId": "local",
                    "projectId": "github:seathatflowsinourveins/noesis",
                    "path": str(native_repo),
                    "worktreeBasePath": None,
                },
                {
                    "id": "worktree-child-null",
                    "hostId": "local",
                    "projectId": "github:seathatflowsinourveins/noesis",
                    "path": str(orca_wt_base / "noesis" / "child-wt"),
                    "worktreeBasePath": None,
                },
                {
                    "id": "remote-ignored",
                    "hostId": "remote-host-1",
                    "projectId": "github:seathatflowsinourveins/noesis",
                    "path": "/remote/noesis",
                    "worktreeBasePath": "/remote/workspaces",
                },
                {
                    "id": "unrelated-project-ignored",
                    "hostId": "local",
                    "projectId": "github:other-org/other-repo",
                    "path": "/srv/other-repo",
                    "worktreeBasePath": "/srv/other-workspaces",
                },
            ]
        },
    }
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        origin_url=origin_url,
        TIER0_WORKSPACES_DIR="",
        ORCA_SETUPS_JSON_OVERRIDE=json.dumps(setups_doc),
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    assert receipt["gates"]["orca_wsl_runtime_readiness"]["ok"] is True
    ws_gate = receipt["gates"]["workspace_storage"]
    assert ws_gate["ok"] is True
    assert f"base={orca_wt_base}" in ws_gate["detail"]
    assert "status=native_ext4" in ws_gate["detail"]


@pytest.mark.parametrize(
    ("case_name", "expected_status"),
    [
        ("conflicting_exact_local", "conflicting"),
        ("conflicting_local", "conflicting"),
        ("remote_only", "unconfigured"),
        ("unrelated_project_only", "unconfigured"),
        ("empty_setups", "unconfigured"),
    ],
)
def test_orca_canonical_project_id_fails_closed_on_conflict_remote_or_unrelated(
    preflight_entry, case_name: str, expected_status: str
) -> None:
    wt_a = preflight_entry.home / "orca" / "workspaces-a"
    wt_b = preflight_entry.home / "orca" / "workspaces-b"
    wt_a.mkdir(parents=True, exist_ok=True)
    wt_b.mkdir(parents=True, exist_ok=True)
    fallback_dir = preflight_entry.home / "workspaces"
    assert fallback_dir.is_dir()
    cases: dict[str, list[dict[str, object]]] = {
        "conflicting_exact_local": [
            {
                "hostId": "local",
                "projectId": "github:seathatflowsinourveins/noesis",
                "path": str(preflight_entry.home / "noesis"),
                "worktreeBasePath": str(wt_a),
            },
            {
                "hostId": "local",
                "projectId": "github:seathatflowsinourveins/noesis",
                "path": str(preflight_entry.home / "noesis"),
                "worktreeBasePath": str(wt_b),
            },
        ],
        "conflicting_local": [
            {
                "hostId": "local",
                "projectId": "github:seathatflowsinourveins/noesis",
                "path": "/mnt/z/noesis",
                "worktreeBasePath": str(wt_a),
            },
            {
                "hostId": "local",
                "projectId": "github:seathatflowsinourveins/noesis",
                "path": "/mnt/z/noesis-alt",
                "worktreeBasePath": str(wt_b),
            },
        ],
        "remote_only": [
            {
                "hostId": "remote-box",
                "projectId": "github:seathatflowsinourveins/noesis",
                "path": str(preflight_entry.home / "noesis"),
                "worktreeBasePath": str(wt_a),
            },
            {
                "hostId": "remote-box",
                "projectId": "github:seathatflowsinourveins/noesis",
                "path": "/mnt/z/noesis",
                "worktreeBasePath": str(wt_a),
            },
        ],
        "unrelated_project_only": [
            {
                "hostId": "local",
                "projectId": "github:unrelated/other",
                "path": "/mnt/z/other",
                "worktreeBasePath": str(wt_a),
            },
        ],
        "empty_setups": [],
    }
    setups_doc = {"ok": True, "result": {"setups": cases[case_name]}}
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        TIER0_WORKSPACES_DIR=str(fallback_dir),
        NOESIS_WORKSPACES_ROOT=str(fallback_dir),
        ORCA_SETUPS_JSON_OVERRIDE=json.dumps(setups_doc),
    )
    assert proc.returncode != 0
    assert receipt["verdict"] == "FAIL"
    assert receipt["gates"]["orca_wsl_runtime_readiness"]["ok"] is False
    ws_gate = receipt["gates"]["workspace_storage"]
    assert ws_gate["ok"] is False
    assert ws_gate["detail"] == f"base= status={expected_status}"
    assert "native_ext4" not in ws_gate["detail"]
    assert str(fallback_dir) not in ws_gate["detail"]


@pytest.mark.parametrize("fallback_var", ["TIER0_WORKSPACES_DIR", "NOESIS_WORKSPACES_ROOT"])
def test_orca_absent_preserves_configured_ext4_workspace_fallback(
    preflight_entry, fallback_var: str
) -> None:
    (preflight_entry.home / ".config/systemd/user/orca-serve.service").unlink()
    fallback_dir = preflight_entry.home / "workspaces"
    assert fallback_dir.is_dir()
    env_overrides = {
        "ORCA_CLI_COMMAND": "",
        "TIER0_WORKSPACES_DIR": "",
        "NOESIS_WORKSPACES_ROOT": "",
        fallback_var: str(fallback_dir),
    }
    proc, receipt, _ = preflight_entry(reconcile=False, **env_overrides)
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    orca_gate = receipt["gates"]["orca_wsl_runtime_readiness"]
    assert orca_gate["ok"] is True
    assert orca_gate["detail"] == "orca_not_installed_ci_skip"
    ws_gate = receipt["gates"]["workspace_storage"]
    assert ws_gate["ok"] is True
    assert ws_gate["detail"] == f"base={fallback_dir} status=native_ext4"


def test_orca_disk_z_worktree_base_on_native_layout_fails_workspace_storage(
    preflight_entry,
) -> None:
    setups_doc = {
        "ok": True,
        "result": {
            "setups": [
                {
                    "hostId": "local",
                    "projectId": "github:seathatflowsinourveins/noesis",
                    "path": "/mnt/z/noesis",
                    "worktreeBasePath": "/mnt/z/workspaces",
                }
            ]
        },
    }
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        TIER0_WORKSPACES_DIR="",
        ORCA_SETUPS_JSON_OVERRIDE=json.dumps(setups_doc),
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    ws_gate = receipt["gates"]["workspace_storage"]
    assert ws_gate["ok"] is False
    assert "base=/mnt/z/workspaces" in ws_gate["detail"]

    # Also prove deterministically that an existing 9p workspace directory fails on native layout.
    fake_9p_dir = preflight_entry.home / "simulated-9p-workspaces"
    fake_9p_dir.mkdir(parents=True, exist_ok=True)
    setups_9p = {
        "ok": True,
        "result": {
            "setups": [
                {
                    "hostId": "local",
                    "projectId": "github:seathatflowsinourveins/noesis",
                    "path": "/mnt/z/noesis",
                    "worktreeBasePath": str(fake_9p_dir),
                }
            ]
        },
    }
    proc_9p, receipt_9p, _ = preflight_entry(
        reconcile=False,
        TIER0_WORKSPACES_DIR="",
        FINDMNT_9P_PATH=str(fake_9p_dir),
        ORCA_SETUPS_JSON_OVERRIDE=json.dumps(setups_9p),
    )
    assert proc_9p.returncode == 1
    assert receipt_9p["verdict"] == "FAIL"
    ws_gate_9p = receipt_9p["gates"]["workspace_storage"]
    assert ws_gate_9p["ok"] is False
    assert "status=legacy_9p_migration_pending" in ws_gate_9p["detail"]


def test_orca_guard_requires_16768_loopback_and_rejects_6768_or_wildcard(
    preflight_entry,
) -> None:
    """Item 701: workstation guard requires Orca on 127.0.0.1:16768 and rejects :6768 / wildcard."""
    proc_ok, receipt_ok, _ = preflight_entry(
        reconcile=False,
        SS_ORCA_OUTPUT="LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*",
    )
    assert proc_ok.returncode == 0, (receipt_ok.get("failures"), proc_ok.stderr)
    assert receipt_ok["gates_passed"] == receipt_ok["gates_total"] == 16
    assert "port=127.0.0.1:16768" in receipt_ok["gates"]["orca_wsl_runtime_readiness"]["detail"]

    for label, bad_ss in (
        ("legacy_6768_only", "LISTEN 0 128 127.0.0.1:6768 0.0.0.0:*"),
        (
            "wildcard_16768",
            "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\nLISTEN 0 128 0.0.0.0:16768 0.0.0.0:*",
        ),
        (
            "wildcard_6768",
            "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\nLISTEN 0 128 0.0.0.0:6768 0.0.0.0:*",
        ),
    ):
        proc_bad, receipt_bad, _ = preflight_entry(reconcile=False, SS_ORCA_OUTPUT=bad_ss)
        assert proc_bad.returncode == 1, label
        assert receipt_bad["gates"]["orca_wsl_runtime_readiness"]["ok"] is False, label


# --- Item 736 Finding #13 + owner restic backup-age gate (end-to-end preflight) ---


@pytest.mark.parametrize("reconcile", [False, True])
def test_retired_cache_reclaim_timer_is_optional_and_never_started(
    preflight_entry, reconcile: bool
) -> None:
    timer = "tier0-wsl-cache-reclaim.timer"
    proc, receipt, calls = preflight_entry(
        reconcile=reconcile,
        REPAIR_TIMER=timer,
        TIMER_ENABLED_OVERRIDE=f"{timer}:disabled:1",
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    timer_gate = receipt["gates"]["wsl_systemd_timers"]
    assert timer_gate["ok"] is True
    assert "healthy=6/6" in timer_gate["detail"]
    assert f"optional={timer}(active=inactive,enabled=disabled)" in timer_gate["detail"]
    assert not any(timer in cmd for cmd in calls if " start " in f" {cmd} ")


def test_restic_gate_enforced_missing_receipt_fails_closed_with_zero_ready_lanes(
    preflight_entry, tmp_path: Path
) -> None:
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        TIER0_RESTIC_BACKUP_GATE="enforced",
        TIER0_RESTIC_BACKUP_RECEIPT=str(tmp_path / "absent-restic.json"),
    )
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL" and receipt["passed"] is False
    assert receipt["gates_passed"] == 16 and receipt["gates_total"] == 17
    assert receipt["gates"]["restic_backup_fresh"]["ok"] is False
    assert receipt["ready_lanes"] == []


def test_restic_gate_enforced_fresh_receipt_passes_with_all_ready_lanes(
    preflight_entry, tmp_path: Path
) -> None:
    receipt_path = tmp_path / "restic-backup-latest.json"
    finished = (datetime.now(tz=UTC) - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    receipt_path.write_text(
        json.dumps({"exit_code": 0, "verified_restore_ok": True, "finished_at_utc": finished}),
        encoding="utf-8",
    )
    proc, receipt, _ = preflight_entry(
        reconcile=False,
        TIER0_RESTIC_BACKUP_GATE="enforced",
        TIER0_RESTIC_BACKUP_RECEIPT=str(receipt_path),
    )
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 17
    assert receipt["gates"]["restic_backup_fresh"]["ok"] is True
    assert receipt["ready_lanes"] == ["sim-backtest", "paper", "half-auto-tv", "live"]


@pytest.mark.parametrize(
    ("when", "reason"),
    [
        ("2026-12-10T20:15:00-05:00", "nightly_pause"),
        ("2026-12-12T11:00:00-05:00", "weekend"),
        ("2026-12-25T10:00:00-05:00", "holiday"),
    ],
)
def test_guard_closed_window(preflight_entry, when: str, reason: str) -> None:
    clock = subprocess.run(
        [
            "/bin/bash",
            "-c",
            'source "$1"; paper_farm_preflight "$2" "$3" "$4" "$5"',
            "_",
            str(ROOT / "scripts/preflight_resume.sh"),
            sys.executable,
            str(ROOT),
            str(preflight_entry.home / "sota-data/manifests"),
            when,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"session={reason}" in clock.stdout
    proc, receipt, calls = preflight_entry(
        CLOCK_STATE=reason,
        perf_manifest=_fresh_paper_farm_manifest(
            preflight_entry.checked_at,
            execution_status="CLOSED",
            paper_live_deployed=False,
            paper_live_deployed_blockers=["SUPERVISOR:CLOSED", "ALPACA_PA1:worker_fills=5"],
        ),
    )
    assert proc.returncode == 0 and receipt["verdict"] == "CLOSED"
    assert not receipt["passed"] and not receipt["ready_lanes"] and not receipt["failures"]
    gate = receipt["gates"]["paper_farm_preflight"]
    assert gate["ok"] is None and reason in gate["detail"]
    assert not any(" start " in line or " enable " in line for line in calls)


@pytest.mark.parametrize(
    "blocker",
    [
        "IBKR_DU_4002:du_handshake_unverified",
        "ALPACA_PA2:reconcile_faults=1",
        "SUPERVISOR:reconcile_failing",
    ],
)
def test_guard_fault_during_closure(preflight_entry, blocker: str) -> None:
    proc, receipt, calls = preflight_entry(
        reconcile=True,
        CLOCK_STATE="weekend",
        perf_manifest=_fresh_paper_farm_manifest(
            preflight_entry.checked_at,
            execution_status="CLOSED",
            paper_live_deployed=False,
            paper_live_deployed_blockers=["SUPERVISOR:CLOSED", blocker],
        ),
    )
    assert proc.returncode == 1 and receipt["verdict"] == "FAIL"
    detail = receipt["gates"]["paper_farm_preflight"]["detail"]
    assert "session=CLOSED reason=weekend" in detail and blocker in detail
    assert "DEGRADED" in detail
    assert not any(
        "paper-farm-execution" in line and (" start " in line or " enable " in line)
        for line in calls
    )


@pytest.mark.parametrize(
    "answer",
    [
        None,
        "{",
        "{}",
        '{"reconcile_status":"UNVERIFIED"}',
        '{"reconcile_status":"OK","inventory_parity_ok":false}',
    ],
)
def test_guard_unverified_lane(preflight_entry, answer: str | None) -> None:
    path = preflight_entry.home / "sota-data/manifests/alpaca_pa2_live_automation_status.json"
    if answer is None:
        path.unlink()
    else:
        path.write_text(answer)
    proc, receipt, _ = preflight_entry()
    assert proc.returncode == 1 and receipt["verdict"] == "FAIL"
    detail = receipt["gates"]["paper_farm_preflight"]["detail"]
    assert "DEGRADED" in detail and "ALPACA_PA2" in detail and "UNVERIFIED" in detail


@pytest.mark.parametrize("service", ["tier0-workstation-sota-guard", "tier0-paper-farm-observe"])
def test_guard_failed_service(preflight_entry, service: str) -> None:
    proc, receipt, _ = preflight_entry(
        SVC_ACTIVE_OVERRIDE=f"{service}.service:failed:0",
        SVC_RESULT_OVERRIDE=f"{service}.service:exit-code:0",
    )
    own = service == "tier0-workstation-sota-guard"
    assert receipt["gates"]["wsl_systemd_timers"]["ok"] is own
    assert proc.returncode == (0 if own else 1)


def test_guard_restic_scope(tmp_path: Path) -> None:
    if not shutil.which("restic"):
        pytest.skip("restic required for local snapshot roundtrip")
    etc = tmp_path / "etc"
    targets = [
        "systemd/system/tier0-test.service",
        "systemd/system/sota-watch.timer",
        "systemd/system/tier0-test.service.d/10-hold.conf",
        "systemd/system/sota-watch.timer.d/20-delay.conf",
        "systemd/journald.conf.d/99-tier0-sota-journal.conf",
        "wsl.conf",
        "noesis/control",
    ]
    for name in [
        *targets,
        "systemd/system/other.service",
        "systemd/system/tier0-test.service.bak",
        "systemd/journald.conf.d/other.conf",
        "unrelated",
    ]:
        path = etc / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    subprocess.run(
        [
            "/bin/bash",
            "-euc",
            'grep -q "^select_system_config()" "$1"; source "$1"; select_system_config "$2"; '
            'export RESTIC_REPOSITORY="$3/repo"; '
            "restic init --insecure-no-password; "
            'restic backup --insecure-no-password "${SYSTEM_CONFIG[@]}"; '
            'restic restore --insecure-no-password latest --target "$3/out"',
            "_",
            str(ROOT / "scripts/tier0_ext4_restic_backup.sh"),
            "etc",
            str(tmp_path),
        ],
        check=True,
        cwd=tmp_path,
    )
    restored = tmp_path / "out" / "etc"
    assert {p.read_text() for p in restored.rglob("*") if p.is_file()} == set(targets)


def test_guard_active_timer_does_not_inherit_previous_result(preflight_entry) -> None:
    timer = "tier0-workstation-sota-guard.timer"
    service = "tier0-workstation-sota-guard.service"
    proc, receipt, _ = preflight_entry(
        IS_ACTIVE_ERR_UNIT=timer,
        IS_ACTIVE_ERR_OUT="active",
        IS_ACTIVE_ERR_RC="0",
        TIMER_ENABLED_OVERRIDE=f"{timer}:enabled:0",
        SVC_ACTIVE_OVERRIDE=f"{service}:activating:0",
        SVC_RESULT_OVERRIDE=f"{service}:exit-code:0",
    )
    assert proc.returncode == 0 and receipt["gates"]["wsl_systemd_timers"]["ok"]


@pytest.mark.parametrize("parity", [None, "live_positions_unreadable", "share_mismatch"])
def test_guard_requires_broker_answer(preflight_entry, parity: str | None) -> None:
    path = preflight_entry.home / "sota-data/manifests/alpaca_pa1_live_automation_status.json"
    lane = json.loads(path.read_text())
    lane.pop("inventory_parity_ok")
    if parity:
        lane.update(inventory_parity_ok=False, inventory_parity_reason=parity)
    path.write_text(json.dumps(lane))
    proc, receipt, _ = preflight_entry()
    expected = "FAILING" if parity == "share_mismatch" else "UNVERIFIED"
    assert proc.returncode == 1
    assert expected in receipt["gates"]["paper_farm_preflight"]["detail"]


@pytest.mark.parametrize("suffix", ["{", "{}", "null"])
def test_guard_rejects_trailing_performance_document(preflight_entry, suffix: str) -> None:
    proc, receipt, _ = preflight_entry(perf_manifest=_fresh_paper_farm_manifest() + suffix)
    assert proc.returncode == 1 and receipt["gates"]["paper_farm_preflight"]["ok"] is False


def _stage_role(name: str) -> dict[str, object]:
    if name == "multi_runtime_convergence_status":
        return {"schema_version": "tier0.multi-runtime-convergence.v1", "offline": False}
    assert name == "sota_multi_runtime_tracking_manifest"
    return {
        "schema_version": "tier0.sota-multi-runtime-tracking.v1",
        "mode": "live",
        "tab_enforced": False,
    }


@pytest.mark.parametrize(
    ("prior", "exit_code", "expected"),
    [(False, 0, "PASS"), (True, 0, "unavailable"), (False, 1, "FAIL")],
)
def test_guard_reports_current_attempt(preflight_entry, prior, exit_code, expected):
    manifests = preflight_entry.home / "sota-data/manifests"
    for name in ("multi_runtime_convergence_status", "sota_multi_runtime_tracking_manifest"):
        (manifests / f"{name}.json").write_text(
            json.dumps(
                {
                    **_stage_role(name),
                    "invocation_id": "1" * 32,
                    "verdict": "PASS",
                    "ok": True,
                    "exit_code": 0,
                    "tab_evidence": {"verdict": "unverified"},
                }
            )
        )
    timer = "tier0-multi-runtime-convergence.timer"
    props = (
        f"InvocationID={('2' if prior else '1') * 32}\nActiveState=inactive\n"
        f"Result=success\nExecMainCode=1\nExecMainStatus={exit_code}"
    )
    proc, doc, _ = preflight_entry(
        TIMER_ENABLED_OVERRIDE=f"{timer}:enabled:0",
        IS_ACTIVE_ERR_UNIT=timer,
        IS_ACTIVE_ERR_OUT="active",
        IS_ACTIVE_ERR_RC="0",
        CONVERGENCE_PROPERTIES=props,
    )
    gate = doc["gates"]["wsl_systemd_timers"]
    assert proc.returncode == int(expected == "FAIL")
    assert f'"verdict":"{expected}"' in gate["detail"]
    assert ('"tab":"unverified"' in gate["detail"]) is (not prior)


@pytest.mark.parametrize("case", ["resolved", "inactive", "alias", "failed", "empty"])
def test_convergence_interpreter(tmp_path: Path, case: str) -> None:
    """Mirror ExecStart after its cd, with only synthetic resolver and stage inputs."""
    home = tmp_path
    checkout = home / "noesis"
    checkout.mkdir()
    shims = home / ".local/share/mise/shims"
    shims.mkdir(parents=True)
    tools = home / ".local/bin"
    tools.mkdir()
    mise = tools / "mise"
    mise.write_text(
        "#!/bin/bash\n"
        'echo "${0##*/} $1 $2" >> "$HOME/calls"\n'
        '[[ $PWD == "$HOME/noesis" && $1 == which && $2 == python3 ]] || exit 70\n'
        'case "$CASE" in\n'
        " inactive) exit 1 ;;\n"
        ' alias) echo "$HOME/.local/bin/alias" ;;\n'
        ' *) echo "$HOME/interpreter" ;;\n'
        "esac\n"
    )
    mise.chmod(0o755)
    (tools / "alias").symlink_to(mise)
    (shims / "python3").symlink_to(mise)
    interpreter = home / "interpreter"
    interpreter.write_text(
        '#!/bin/bash\necho resolved >> "$HOME/calls"\n'
        "[[ $CASE == failed ]] && exit 73\n"
        '[[ $CASE == empty ]] && exit 0\nexec /usr/bin/python3 "$@"\n'
    )
    interpreter.chmod(0o755)
    for name in ("multi_runtime_convergence_status", "sota_multi_runtime_tracking_manifest"):
        (home / f"{name}.json").write_text(
            json.dumps(
                {
                    **_stage_role(name),
                    "invocation_id": "a" * 32,
                    "exit_code": 0,
                    "ok": True,
                    "verdict": "PASS",
                    "tab_evidence": {
                        "verdict": "self-attested",
                        "execution_bound": False,
                        "producer": "fixture",
                        "recorded_revision": "a" * 40,
                        "producer_completed": True,
                        "ended_at_utc": "2026-12-13T01:00:00+00:00",
                    },
                }
            )
        )
    properties = (
        f"InvocationID={'a' * 32}\nActiveState=inactive\n"
        "Result=success\nExecMainCode=1\nExecMainStatus=0"
    )
    proc = subprocess.run(
        [
            "/bin/bash",
            "-euo",
            "pipefail",
            "-c",
            'source "$1"; bin=$(command -v python3); test -x "$bin"; '
            'convergence_attempt "$HOME" "$2"',
            "_",
            str(ROOT / "scripts/preflight_resume.sh"),
            properties,
        ],
        cwd=checkout,
        env={"HOME": str(home), "PATH": GUARD_PATH.replace("$HOME", str(home)), "CASE": case},
        capture_output=True,
        text=True,
        timeout=15,
    )
    calls = (home / "calls").read_text().splitlines()
    assert calls == ["mise which python3"] + ([] if case in {"inactive", "alias"} else ["resolved"])
    doc = json.loads(proc.stdout)
    if case == "resolved":
        assert proc.returncode == 0 and doc["verdict"] == "PASS" and doc["tab"] == "self-attested"
    else:
        assert proc.returncode != 0 and doc["verdict"] == "unavailable"
        assert (
            doc["reason"]
            == {
                "inactive": "python3_unresolved",
                "alias": "python3_unresolved",
                "failed": "reader_failed",
                "empty": "reader_invalid_output",
            }[case]
        )


@pytest.mark.parametrize("case", ["missing_id", "missing", "stale", "invalid", "legacy"])
def test_convergence_readback_reason(tmp_path: Path, case: str) -> None:
    properties = "ActiveState=inactive\nResult=success\nExecMainCode=1\nExecMainStatus=0"
    if case != "missing_id":
        properties += "\nInvocationID=" + "a" * 32
    for name in ("multi_runtime_convergence_status", "sota_multi_runtime_tracking_manifest"):
        doc = {
            **_stage_role(name),
            "invocation_id": "a" * 32,
            "exit_code": 0,
            "ok": True,
            "verdict": "PASS",
            "tab_evidence": {"verdict": "verified"},
        }
        if name.startswith("sota"):
            if case == "missing":
                continue
            if case == "stale":
                doc["invocation_id"] = "b" * 32
        (tmp_path / f"{name}.json").write_text("null" if case == "invalid" else json.dumps(doc))
    proc = subprocess.run(
        [
            "/bin/bash",
            "-c",
            'source "$1"; convergence_attempt "$2" "$3"',
            "_",
            str(ROOT / "scripts/preflight_resume.sh"),
            str(tmp_path),
            properties,
        ],
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    result = json.loads(proc.stdout)
    if case == "legacy":
        assert result["verdict"] == "PASS" and result["tab"] == "unverified"
    else:
        assert (
            result["verdict"] == "unavailable"
            and result["reason"]
            == {
                "missing_id": "invocation_unavailable",
                "missing": "tracking_missing",
                "stale": "tracking_stale",
                "invalid": "audit_invalid",
            }[case]
        )
