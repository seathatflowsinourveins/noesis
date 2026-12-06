"""Exercise the shipped workstation entry points without a host bus, network or Docker socket."""

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux workstation guard")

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
      tier0-openbb-docker-bridge|tier0-openbb-docker-bridge.service)
        if [[ "$ACTIVE_RETIRED" == yes ]]; then echo active; else echo inactive; exit 3; fi ;;
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer|tier0-workstation-sota-guard.timer|tier0-multi-runtime-convergence.timer)
        if [[ "$unit" == "$ACTIVE_FROZEN" ]]; then echo active; else echo inactive; exit 3; fi ;;
      tier0-duckdb-ui|tier0-marimo-workbench.service|orca-serve.service)
        if [[ "$HOLD_UI" == yes ]]; then echo inactive; exit 3; else echo active; fi ;;
      *) echo active ;;
    esac ;;
  *"show -p ActiveState"*) echo inactive ;;
  *"show -p Result"*) echo success ;;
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
  *20128*) echo '{"status":"ok"}'; exit ;;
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
        "systemctl": SYSTEMCTL,
        "curl": CURL,
        "ss": '[[ "$*" != *-lntH* ]] || echo "LISTEN 0 128 127.0.0.1:6768 0.0.0.0:*"',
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
        executable(repo / ".venv/bin/python", "echo PREFLIGHT_OK")
        (data / "manifests").mkdir(parents=True)
        (data / "manifests/paper_farm_live_performance_manifest.json").write_text(
            '{"paper_only":true,"live_execution_enabled":false}'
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
    timer = "tier0-wsl-cache-reclaim.timer"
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
  *is-enabled*)
    case "$unit" in
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer)
        if [[ ! -f /etc/noesis/item111-d5-research-authorized ]]; then
          echo disabled; exit 1
        fi ;;
      tier0-multi-runtime-convergence.timer|tier0-workstation-sota-guard.timer)
        echo disabled; exit 1 ;;
    esac
    echo enabled ;;
  *is-active*)
    if [[ -n "${STOPPED_UNIT:-}" && "$unit" == "$STOPPED_UNIT" ]]; then
      echo inactive; exit 3
    fi
    case "$unit" in
      tier0-openbb-docker-bridge|tier0-openbb-docker-bridge.service)
        if [[ "${BRIDGE_STATE:-inactive}" == "active" ]]; then
          echo active
        else
          echo "${BRIDGE_STATE:-inactive}"; exit 3
        fi ;;
      tier0-compounding-loop.timer|tier0-early-mover-compound.timer)
        if [[ ! -f /etc/noesis/item111-d5-research-authorized ]]; then
          echo inactive; exit 3
        fi
        echo active ;;
      tier0-multi-runtime-convergence.timer|tier0-workstation-sota-guard.timer)
        echo inactive; exit 3 ;;
      *) echo active ;;
    esac ;;
  *"show -p ActiveState"*) echo inactive ;;
  *"show -p Result"*) echo success ;;
  *"show -p LoadState"*)
    if [[ -n "${MISSING_LOAD_SVC:-}" && "$unit" == "$MISSING_LOAD_SVC" ]]; then
      echo not-found
    else
      echo loaded
    fi ;;
  *"show -p RefuseManualStart"*)
    case "$unit" in
      tier0-openbb-docker-bridge|tier0-openbb-docker-bridge.service) echo yes ;;
      *) echo no ;;
    esac ;;
  *"show -p ExecMainStartTimestampMonotonic"*) echo 0 ;;
  *"show -p Environment"*) echo "" ;;
  *"start "*|*"enable "*)
    if [[ "$unit" == tier0-openbb-docker-bridge* ]]; then
      echo "RefuseManualStart=yes: cannot start $unit" >&2
      exit 1
    fi ;;
esac
"""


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
        "systemctl": DIRECT_SYSTEMCTL,
        "curl": CURL,
        "ss": '[[ "$*" != *-lntH* ]] || echo "LISTEN 0 128 127.0.0.1:6768 0.0.0.0:*"',
        "sleep": "exit 0",
        "mountpoint": "exit 1",
        "nvidia-smi": "exit 1",
        "swapon": 'echo "swapon $*" >> "$CALLS_LOG"; exit 0',
        "sudo": 'echo "sudo $*" >> "$CALLS_LOG"; shift; exec "$@"',
        "docker": 'echo "docker $*" >> "$CALLS_LOG"; case " $* " in '
        '*" config --services "*) printf "portal%s\\n" {1..12}; echo tearsheets ;; '
        '*" ps "*) for n in {1..12}; do echo "portal$n|running|healthy"; done; '
        'echo "tearsheets|running|healthy" ;; esac',
        "findmnt": 'case "${!#}" in /tmp) echo tmpfs ;; *) echo ext4 ;; esac',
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
    executable(repo / ".venv/bin/python", "echo PREFLIGHT_OK")
    (data / "manifests").mkdir(parents=True)
    (data / "manifests/paper_farm_live_performance_manifest.json").write_text(
        '{"paper_only":true,"live_execution_enabled":false}', encoding="utf-8"
    )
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

    def run(*, reconcile: bool = False, **overrides: str):
        calls_log = root / "calls.log"
        calls_log.write_text("", encoding="utf-8")
        receipt = root / "receipt.json"
        receipt.unlink(missing_ok=True)
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(home),
            "WSL_DISTRO_NAME": "Noesis-SOTA",
            "TIER0_REPO_ROOT": str(repo),
            "TIER0_DATA_ROOT": str(data),
            "TIER0_WORKSPACES_DIR": str(home / "workspaces"),
            "ORCA_CLI_COMMAND": str(bin_dir / "orca-fixture"),
            "CALLS_LOG": str(calls_log),
            "HOLD_UI": "no",
            "BRIDGE_STATE": "inactive",
            "STOPPED_UNIT": "",
            "MISSING_LOAD_SVC": "",
        }
        env.update(overrides)
        cmd = [bash, str(repo / "scripts/preflight_resume.sh")]
        if reconcile:
            cmd.append("--reconcile")
        cmd.extend(["--json", "--manifest", str(receipt)])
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

    return run


@pytest.mark.parametrize("reconcile", [False, True])
def test_preflight_entry_retired_openbb_bridge_inactive_passes_without_start(
    preflight_entry, reconcile: bool
) -> None:
    proc, receipt, calls = preflight_entry(reconcile=reconcile, BRIDGE_STATE="inactive")
    assert proc.returncode == 0, (receipt.get("failures"), proc.stderr)
    assert receipt["verdict"] == "PASS"
    assert receipt["gates_passed"] == receipt["gates_total"] == 16
    svc_gate = receipt["gates"]["wsl_systemd_services"]
    assert svc_gate["ok"] is True
    assert "active=6/6" in svc_gate["detail"]
    assert "retired=tier0-openbb-docker-bridge=retired" in svc_gate["detail"]
    assert not any(
        "tier0-openbb-docker-bridge" in cmd and (" start " in cmd or " enable " in cmd)
        for cmd in calls
    )
    assert not any(" enable " in cmd or " start " in cmd for cmd in calls)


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
    assert "active=5/6" in svc_gate["detail"]
    assert f"{stopped_unit}=inactive" in svc_gate["detail"]
    assert not any(" enable " in cmd or " start " in cmd for cmd in calls)


def test_preflight_entry_retired_bridge_active_fails_closed(preflight_entry) -> None:
    proc, receipt, _ = preflight_entry(reconcile=False, BRIDGE_STATE="active")
    assert proc.returncode == 1
    assert receipt["verdict"] == "FAIL"
    svc_gate = receipt["gates"]["wsl_systemd_services"]
    assert svc_gate["ok"] is False
    assert "tier0-openbb-docker-bridge=active(retired_must_be_inactive)" in svc_gate["detail"]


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
