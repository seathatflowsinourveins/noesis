"""Contract tests for ADR-0034 dual-machine remote scripts & Tailscale Serve invariants."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

if TYPE_CHECKING:
    from collections.abc import Generator

_FALLBACK_ROOT_LOCK = threading.Lock()
_FALLBACK_ROOT_CREATED: set[Path] = set()
_FALLBACK_ROOT_REFS: dict[Path, int] = {}

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_DIR = REPO_ROOT / "scripts" / "remote"
WSL_SETUP_SH = REMOTE_DIR / "setup_noesis_wsl_remote_host.sh"
WIN_SERVE_PS1 = REMOTE_DIR / "setup_noesis_windows_tailscale_serve.ps1"
DOCTOR_SH = REMOTE_DIR / "noesis_remote_doctor.sh"

EXPECTED_ORCA_VERSION = "1.4.288"
EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION = "1.4.308"
EXPECTED_ORCA_SHA256 = "a99094e13d24133f0957e1446ae64198d91a93575246da7b5f16bece497deaf6"
EXPECTED_ORCA_DESKTOP_DEB_SHA256 = (
    "95ae83e58aff9e8dafcebd10c3004b217efcd7a22500bb327aca3b1f60b7da7a"
)
# Windows installer digest: ADR-0034 records it; no script installs or verifies that installer.
EXPECTED_ORCA_WINDOWS_SETUP_SHA256 = (
    "413de2b88e4ead1a3c2783a1bdc98671d44b8c56545255d17d24cd7f59aa02fe"
)
# Previous release (v1.4.285), kept only in the ADR-0034 2026-12-03 addendum as the repository
# half of the rollback record. None of these may return to the setup script or to the live pin
# statements.
PREVIOUS_ORCA_RELEASE_SHA256 = {
    "server archive": "30dc50246643550d3a9c1790df678f22116a651d341eb75da44569c8e73a8326",
    "desktop package": "27552e3a2852c7663b7b174713e36a8a60d29d225e5b2b253b4c3aad394dcc4b",
    "Windows installer": "5bda93136193d1c607c9068ddb807e9afcd2fe4c10e9c4729af9cf627fb815ca",
}
# Superseded v1.4.287 pin (PR #252), kept only as historical attribution in the ADR-0034
# 2026-12-03 addendum. None of these may remain in the setup script or in the live pin statements.
SUPERSEDED_ORCA_14287_SHA256 = {
    "server archive": "a3a0240109ff4d968b5916eb83ae33b7bac2922179357e68fcfe3556b6ab1e15",
    "desktop package": "82c32d52a48053d8fa4f9e6572ffc7215ec5e686893d071c345f0b803fe8a99a",
    "Windows installer": "b9935a0f646a3e9ca6ccaaaa9b5f4d4aeb17f1d0ba0c0f76705e438a5a9dda9d",
}
EXPECTED_TCP_PORT_MAP = {
    2222: 12222,
    6768: 16768,
}
EXPECTED_TCP_PORTS = tuple(EXPECTED_TCP_PORT_MAP.keys())
EXPECTED_HTTPS_PORT_MAP = {
    8793: 18793,
    5000: 15000,
    8080: 18080,
    3000: 13000,
    3001: 13001,
    8010: 18010,
    2718: 12718,
    7575: 17575,
    6900: 16900,
    1420: 11420,
    9090: 19090,
    8090: 18090,
}
EXPECTED_HTTPS_PORTS = tuple(EXPECTED_HTTPS_PORT_MAP.keys())
FORBIDDEN_BROKER_PORTS = (4001, 4002, 7496, 7497, 8796, 8798)
FORBIDDEN_LIVE_PORTS = (4001, 7496, 8798, 8796)


@contextmanager
def _pinned_orca_socket_ctx(
    profile_dir: Path | str,
    pid: int,
    runtime_id: str,
    *,
    fallback_base: Path | None = None,
) -> Generator[Path]:
    """Yield the exact pinned Orca v1.4.285 sOg/knn/Mtr Unix socket path and clean up on exit.

    Never chmods an already-existing shared /tmp/.orca-daemon-<uid> root, tracks reference counts
    across overlapping fixtures that share a root created by tests, and removes the root once the
    last test fixture using it exits.
    """
    import hashlib
    import posixpath

    raw_pdir = profile_dir.as_posix() if isinstance(profile_dir, Path) else str(profile_dir)
    tag = re.sub(r"[^a-zA-Z0-9_-]", "", runtime_id)[:4] or "rt"
    sock_name = f"o-{pid}-{tag}.sock"
    direct = posixpath.normpath(posixpath.join(raw_pdir, sock_name))
    owns_root_ref = False
    created_sub = False
    root_dir: Path | None = None
    sub_dir: Path | None = None
    if len(direct.encode("utf-8")) <= 107:
        sock_path = Path(direct)
        sock_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        uid = os.geteuid()
        digest12 = hashlib.sha256(raw_pdir.encode("utf-8")).hexdigest()[:12]
        base_dir = fallback_base if fallback_base is not None else Path("/tmp")  # noqa: S108
        root_dir = base_dir / f".orca-daemon-{uid}"
        with _FALLBACK_ROOT_LOCK:
            if not root_dir.exists():
                root_dir.mkdir(mode=0o700)
                os.chmod(root_dir, 0o700)
                _FALLBACK_ROOT_CREATED.add(root_dir)
                _FALLBACK_ROOT_REFS[root_dir] = 1
                owns_root_ref = True
            elif root_dir in _FALLBACK_ROOT_CREATED:
                _FALLBACK_ROOT_REFS[root_dir] = _FALLBACK_ROOT_REFS.get(root_dir, 0) + 1
                owns_root_ref = True
            sub_dir = root_dir / digest12
            if not sub_dir.exists():
                sub_dir.mkdir(mode=0o700)
                os.chmod(sub_dir, 0o700)
                created_sub = True
        sock_path = sub_dir / sock_name
    if sock_path.exists() or sock_path.is_symlink():
        sock_path.unlink()
    try:
        yield sock_path
    finally:
        if sock_path.exists() or sock_path.is_symlink():
            sock_path.unlink()
        with _FALLBACK_ROOT_LOCK:
            if created_sub and sub_dir is not None:
                with suppress(OSError):
                    sub_dir.rmdir()
            if owns_root_ref and root_dir is not None:
                rem = _FALLBACK_ROOT_REFS.get(root_dir, 1) - 1
                if rem <= 0:
                    _FALLBACK_ROOT_REFS.pop(root_dir, None)
                    _FALLBACK_ROOT_CREATED.discard(root_dir)
                    with suppress(OSError):
                        root_dir.rmdir()
                else:
                    _FALLBACK_ROOT_REFS[root_dir] = rem


def _v14285_agent_launch_view(st: dict[str, object]) -> dict[str, object]:
    """Faithful pinned orcad-server.js kS/ZCa projection: emit typed agentPermission ONLY when
    top-level agentPermissionDefault is a valid vOe permission mode."""
    raw_default = st.get("agentPermissionDefault")
    if isinstance(raw_default, str) and raw_default in {
        "own",
        "ask",
        "accept-edits",
        "auto",
        "full-access",
    }:
        raw_ovr = st.get("agentPermissionOverrides")
        eff_ovr = dict(raw_ovr) if isinstance(raw_ovr, dict) else {}
        return {
            "agentPermission": {
                "default": raw_default,
                "overrides": eff_ovr,
            }
        }
    return {}


def test_caddyfile_and_compose_tailscale_https_loopback_invariants() -> None:
    """Verify Tailscale HTTPS readiness without breaking loopback-only or DuckDB CSRF posture."""
    caddy_text = (REPO_ROOT / "docker" / "Caddyfile").read_text(encoding="utf-8")
    assert "http://:18793 {" in caddy_text
    assert "http://127.0.0.1:8793" not in caddy_text
    for expected_host in (
        '"127.0.0.1:18793"',
        '"localhost:18793"',
        '"localhost:8793"',
        '"{$TIER0_TAILSCALE_HOST:localhost}:8793"',
        '"{$TIER0_TAILSCALE_HOST:localhost}"',
    ):
        assert expected_host in caddy_text, expected_host
    assert "http://127.0.0.1:4213, http://localhost:4213 {" in caddy_text
    assert "TIER0_TAILSCALE_HOST" not in caddy_text.split(":4213", 1)[1]

    compose_raw = (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_raw)
    assert compose.get("name") == "docker"
    assert compose["networks"]["default"]["ipam"]["config"] == [
        {"subnet": "172.18.0.0/16", "gateway": "172.18.0.1"}
    ]
    services = compose["services"]

    # Every published port across all services must stay strictly bound to 127.0.0.1.
    for svc_name, svc in services.items():
        for mapping in svc.get("ports", []):
            assert str(mapping).startswith("127.0.0.1:"), (
                f"Service {svc_name} has non-loopback port publish: {mapping}"
            )

    zensical_cmd = [str(item) for item in services["zensical"].get("command", [])]
    assert "https://${TIER0_TAILSCALE_HOST:-localhost}:8010" in zensical_cmd
    assert "http://${TIER0_TAILSCALE_HOST:-localhost}:8010" not in zensical_cmd

    grafana_env = [str(item) for item in services["grafana"].get("environment", [])]
    assert "GF_SERVER_ROOT_URL=https://${TIER0_TAILSCALE_HOST:-localhost}:3001" in grafana_env
    assert "GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer" in grafana_env
    assert "GF_AUTH_ANONYMOUS_ORG_ROLE=Admin" not in grafana_env

    tearsheets_env = [str(item) for item in services["tearsheets"].get("environment", [])]
    assert "TIER0_TAILSCALE_HOST=${TIER0_TAILSCALE_HOST:-localhost}" in tearsheets_env


def test_remote_profiles_exclude_openclaw_from_default_grants() -> None:
    """Every standalone validator uses the same grantable agent set."""
    registries = []
    for script, count in ((WSL_SETUP_SH, 4), (DOCTOR_SH, 1)):
        blocks = re.findall(
            r"REGISTERED_AGENTS = frozenset\((\{.*?\})\)", script.read_text("utf-8"), re.S
        )
        assert len(blocks) == count
        registries.extend(ast.literal_eval(block) for block in blocks)
    assert all(agents == registries[0] for agents in registries)
    assert "codex" in registries[0]
    assert "openclaw" not in registries[0]


def test_wsl_remote_host_setup_script_contracts_and_pin() -> None:
    """Verify WSL2 setup script pins Orca SHA-256, loopback sshd/orca, and passes --dry-run."""
    assert WSL_SETUP_SH.is_file(), f"Missing {WSL_SETUP_SH}"
    text = WSL_SETUP_SH.read_text(encoding="utf-8")

    assert not re.search(r"/home/[A-Za-z0-9._-]+", text), (
        "WSL remote setup script must never hardcode a Linux user home path"
    )
    assert "set -euo pipefail" in text
    assert f'ORCA_VERSION="{EXPECTED_ORCA_VERSION}"' in text
    assert f'ORCA_SHA256="{EXPECTED_ORCA_SHA256}"' in text
    assert f'ORCA_DESKTOP_SHA256="{EXPECTED_ORCA_DESKTOP_DEB_SHA256}"' in text
    assert "orca-server-linux-x64.tar.gz" in text
    assert "orca-ide_${ORCA_VERSION}_amd64.deb" in text
    assert "/opt/Orca/orca-ide" in text
    assert "xvfb" in text
    assert "05-orca-profile.conf" in text
    assert 'ORCA_SERVE_PROFILE="${TARGET_HOME}/.config/orca"' in text
    assert "Environment=ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE}" in text
    assert "20-browser-provider.conf" in text
    assert "Environment=DISPLAY=" in text
    assert "${TARGET_HOME}/workspaces" in text
    assert "TIER0_WORKSPACES_DIR" in text
    assert "--worktree-base-path" in text
    assert (
        'ORCA_AGENT_PERMISSION_DEFAULT="${NOESIS_ORCA_AGENT_PERMISSION_DEFAULT:-full-access}"'
        in text
    )
    assert "full-access" in text
    assert "--mobile --relay" in text
    assert ".local/share/mise/shims" in text
    assert ".local/npm-global/bin" in text
    assert "sha256sum -c" in text
    assert "/usr/bin/orca" in text, "Must explicitly refuse Linux GNOME /usr/bin/orca"
    assert "/mnt/z/noesis/.venv" not in text
    assert ".ts.net" not in text

    for directive in (
        "ListenAddress 127.0.0.1",
        "Port ${SSH_PORT}",
        "PermitRootLogin no",
        "PasswordAuthentication no",
        "KbdInteractiveAuthentication no",
        "PubkeyAuthentication yes",
        "AllowUsers ${TARGET_USER}",
        "AllowAgentForwarding no",
        "Subsystem sftp /usr/lib/openssh/sftp-server",
    ):
        assert directive in text, f"Missing sshd hardening directive: {directive}"

    assert "/etc/ssh/sshd_config.d/99-noesis-tailnet.conf" in text
    assert "loginctl enable-linger" in text
    assert "chmod 0700" in text and "chmod 0600" in text
    assert '--port "$ORCA_SERVE_PORT"' in text or '--port "$ORCA_SERVE_PORT"' in text
    assert "--bind 127.0.0.1" in text
    assert "--refuse-public" in text
    assert "ORCA_TERMINAL_MEMORY_MAX" in text
    assert "16G" in text

    for bad_port in FORBIDDEN_LIVE_PORTS:
        assert str(bad_port) in text, f"Must fail-closed guard live broker port {bad_port}"

    if os.name != "nt":
        assert os.access(WSL_SETUP_SH, os.X_OK), f"{WSL_SETUP_SH.name} must have executable bit"
        bash = shutil.which("bash")
        assert bash is not None
        syntax = subprocess.run(
            [bash, "-n", str(WSL_SETUP_SH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

        dry = subprocess.run(
            [bash, str(WSL_SETUP_SH), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, f"--dry-run failed: {dry.stderr}\n{dry.stdout}"
        assert "[DRY-RUN-OK]" in dry.stdout
        assert EXPECTED_ORCA_SHA256 in dry.stdout
        assert EXPECTED_ORCA_DESKTOP_DEB_SHA256 in dry.stdout
        assert "05-orca-profile.conf" in dry.stdout
        assert "20-browser-provider.conf" in dry.stdout
        assert "/workspaces" in dry.stdout
        assert "/orca/workspaces" not in dry.stdout
        assert "agentPermissionDefault=full-access" in dry.stdout
        assert "mise/shims" in dry.stdout
        assert "127.0.0.1" in dry.stdout
        assert "--mobile --relay" in dry.stdout
        assert "settings.workspaceDir" in dry.stdout
        assert "orca_profile_db" in dry.stdout
        assert "serve_path" in dry.stdout
        pairing = re.search(
            r"^\s*pairing\s+= ORCA_USER_DATA_PATH=(\S+) \S+/\.local/bin/orca-ide pair "
            r"--address \S+:6768 ",
            dry.stdout,
            re.MULTILINE,
        )
        assert pairing is not None, dry.stdout
        assert pairing.group(1).endswith("/.config/orca")

        # Live mode (non-dry-run) must fail closed on unset/placeholder Tailscale host.
        live_env = dict(os.environ)
        live_env.pop("TIER0_TAILSCALE_HOST", None)
        placeholder_live = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=live_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert placeholder_live.returncode == 2
        assert "FAIL-CLOSED" in placeholder_live.stderr
        assert "placeholder tailscale host" in placeholder_live.stderr

        # Sanitized PATH in --dry-run must strip /tmp/* and *stub-bin* segments.
        fake_home = Path("/opt/noesis-synthetic-home")
        dirty_path = (
            "/tmp/mac24-r2-test/stub-bin:/var/tmp/ephemeral:/opt/custom-stub-bin:"  # noqa: S108
            f"{os.environ.get('PATH', '')}"
        )
        sanitized_dry = subprocess.run(
            [bash, str(WSL_SETUP_SH), "--dry-run"],
            env=dict(
                os.environ,
                PATH=dirty_path,
                NOESIS_REMOTE_HOME=fake_home.as_posix(),
            ),
            capture_output=True,
            text=True,
            check=False,
        )
        assert sanitized_dry.returncode == 0, sanitized_dry.stderr
        serve_path_match = re.search(
            r"^\s*serve_path\s+= (\S+)", sanitized_dry.stdout, re.MULTILINE
        )
        assert serve_path_match is not None, sanitized_dry.stdout
        serve_segments = serve_path_match.group(1).split(":")
        assert not any(
            seg.startswith(("/tmp", "/var/tmp")) or "stub-bin" in seg  # noqa: S108
            for seg in serve_segments
        ), serve_segments
        assert serve_segments[:3] == [
            f"{fake_home.as_posix()}/.local/share/mise/shims",
            f"{fake_home.as_posix()}/.local/bin",
            f"{fake_home.as_posix()}/.local/npm-global/bin",
        ]
        assert "/usr/bin" in serve_segments and "/bin" in serve_segments

        # Fail closed on unsupported permission mode.
        bad_perm = subprocess.run(
            [bash, str(WSL_SETUP_SH), "--dry-run"],
            env=dict(os.environ, NOESIS_ORCA_AGENT_PERMISSION_DEFAULT="yolo-invalid"),
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_perm.returncode == 2
        assert "FAIL-CLOSED" in bad_perm.stderr


def test_wsl_setup_converges_settings_workspace_dir_and_guards_running_orca(
    tmp_path: Path,
) -> None:
    """Verify B1 settings.workspaceDir DB convergence (lock-safe) & B2 live-process guards."""
    if os.name == "nt":
        return
    import hashlib

    bash = shutil.which("bash")
    assert bash is not None

    script_text = WSL_SETUP_SH.read_text(encoding="utf-8")
    # Confirm live binary replacement guards exist in both Step 6 and Step 6b.
    assert 'is_user_service_active "orca-serve.service"' in script_text
    assert 'is_user_service_active "orca-wsl-gui.service"' in script_text
    assert 'is_process_matching "${ORCA_DESKTOP_BIN}"' in script_text
    assert "systemctl --user mask --runtime orca-serve.service" in script_text
    assert "systemctl --user mask orca-wsl-gui.service" in script_text
    assert 'converge_orca_workspace_dir "$ORCA_PROFILE_DB" "$ORCA_LOCK_FILE"' in script_text

    # Extract function definitions (build_sanitized_serve_path .. converge_orca_workspace_dir).
    start_idx = script_text.index("build_sanitized_serve_path() {")
    end_idx = script_text.index('if [[ "$DRY_RUN" == "true" ]]; then')
    helpers = script_text[start_idx:end_idx]

    fake_home = tmp_path / "home"
    (fake_home / ".config" / "orca" / "profiles" / "local-default").mkdir(parents=True)
    (fake_home / "noesis" / ".venv" / "bin").mkdir(parents=True)
    db_path = fake_home / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
    lock_path = fake_home / ".config" / "orca" / "orcad.lock"
    target_ws = (fake_home / "workspaces").as_posix()
    old_ws = (fake_home / "legacy-workspaces").as_posix()

    init_payload = json.dumps(
        {"workspaceDir": old_ws, "nestWorkspaces": True, "agentPermissionDefault": "full-access"},
        separators=(",", ":"),
    )
    init_hash = hashlib.sha256(init_payload.encode("utf-8")).hexdigest()
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA user_version = 3")
        con.execute(
            "CREATE TABLE profile_state_meta (key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
        )
        con.execute(
            "CREATE TABLE profile_state_documents ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
        )
        con.execute(
            "CREATE TABLE profile_state_automation_runs_meta ("
            "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
        )
        con.execute(
            "CREATE TABLE profile_state_automation_runs ("
            "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
            "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
            "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
        )
        con.execute(
            "INSERT INTO profile_state_meta (key, value) VALUES ('profile_id', 'local-default')"
        )
        con.execute("INSERT INTO profile_state_meta (key, value) VALUES ('revision', '10')")
        con.execute(
            "INSERT INTO profile_state_documents "
            "(domain, payload, domain_version, revision, updated_at, content_hash) "
            "VALUES ('settings', ?, 1, 8, 1700000000000, ?)",
            (init_payload, init_hash),
        )
        con.commit()
    finally:
        con.close()

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_systemctl = fake_bin / "systemctl"
    fake_systemctl.write_text("#!/usr/bin/env bash\nexit 3\n", encoding="utf-8")
    fake_systemctl.chmod(0o755)
    fake_ss = fake_bin / "ss"
    fake_ss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_ss.chmod(0o755)

    harness = tmp_path / "harness.sh"
    harness.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'TARGET_USER="$(id -un)"\n'
        f'TARGET_HOME="{fake_home.as_posix()}"\n' + helpers + '\n"$@"\n',
        encoding="utf-8",
    )
    harness.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
        NOESIS_TEST_ALLOW_TMPFS_WORKSPACES="1",
    )

    # 1. Refuses to mutate profile-state.db while orcad.lock is held.
    lock_path.write_text('{"pid": 999999}', encoding="utf-8")
    blocked = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked.returncode == 2
    assert "FAIL-CLOSED" in blocked.stderr
    assert "orcad.lock" in blocked.stderr

    # 2. Without orcad.lock, converges workspaceDir + history + SHA-256 content_hash + revision.
    lock_path.unlink()
    updated = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert updated.returncode == 0, updated.stderr

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT payload, revision, content_hash FROM profile_state_documents "
            "WHERE domain='settings'"
        ).fetchone()
        meta_rev = con.execute(
            "SELECT value FROM profile_state_meta WHERE key='revision'"
        ).fetchone()
    finally:
        con.close()
    assert row is not None and meta_rev is not None
    new_payload, new_rev, new_hash = row
    parsed = json.loads(new_payload)
    assert parsed["workspaceDir"] == target_ws
    assert parsed["agentPermissionDefault"] == "full-access"
    assert {"path": old_ws, "nestWorkspaces": True} in parsed["workspaceDirHistory"]
    assert new_hash == hashlib.sha256(new_payload.encode("utf-8")).hexdigest()
    assert new_rev == 11
    assert meta_rev[0] == "11"

    # 3. Idempotent no-op when workspaceDir already matches (even if orcad.lock is held).
    lock_path.write_text('{"pid": 999999}', encoding="utf-8")
    noop = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert noop.returncode == 0, noop.stderr

    # 4. build_sanitized_serve_path includes native ext4 venv if present and strips relative,
    # /tmp, and stub-bin segments.
    path_res = subprocess.run(
        [
            bash,
            str(harness),
            "build_sanitized_serve_path",
            "relative/bin:.:./sub:/tmp/evil/stub-bin:/var/tmp/drop-me:/opt/stub-bin:/usr/bin:/bin",  # noqa: S108
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert path_res.returncode == 0, path_res.stderr
    segs = path_res.stdout.strip().split(":")
    assert f"{fake_home.as_posix()}/noesis/.venv/bin" in segs
    assert all(seg.startswith("/") for seg in segs), segs
    assert "relative/bin" not in segs
    assert "." not in segs
    assert "./sub" not in segs
    assert "/tmp/evil/stub-bin" not in segs  # noqa: S108
    assert "/var/tmp/drop-me" not in segs  # noqa: S108
    assert "/opt/stub-bin" not in segs

    # 4b. version_matches_exact accepts the exact pin (bare, v-prefixed, embedded) and rejects
    # digit collisions, a four-part version, a pre-release suffix and earlier pins.
    pin = EXPECTED_ORCA_VERSION
    for good_ver in (pin, f"v{pin}", f"orca {pin}", f"orca-ide v{pin} (linux-x64)"):
        ok_ver = subprocess.run(
            [bash, str(harness), "version_matches_exact", good_ver, pin],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_ver.returncode == 0, good_ver
    for bad_ver in (
        f"{pin}0",
        f"1{pin}",
        f"{pin}.1",
        f"{pin}-rc1",
        "1.4.281",
        "1.4.285",
        "1.4.287",
    ):
        rej_ver = subprocess.run(
            [bash, str(harness), "version_matches_exact", bad_ver, pin],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert rej_ver.returncode != 0, bad_ver

    # 4c. Symlinked profile-state.db escaping ORCA_USER_DATA_PATH is rejected fail-closed.
    outside_db = tmp_path / "outside.db"
    outside_db.write_bytes(db_path.read_bytes())
    escaped_link = fake_home / ".config" / "orca" / "profiles" / "local-default" / "escaped.db"
    escaped_link.symlink_to(outside_db)
    escaped_res = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            escaped_link.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert escaped_res.returncode == 2
    assert "FAIL-CLOSED" in escaped_res.stderr

    # 4d. Non-ext4 workspaces root (9p /mnt/z) is rejected fail-closed.
    env_no_tmpfs_override = dict(env)
    env_no_tmpfs_override.pop("NOESIS_TEST_ALLOW_TMPFS_WORKSPACES", None)
    if Path("/mnt/z").is_dir():
        bad_fs = subprocess.run(
            [bash, str(harness), "resolve_and_validate_workspaces_root", "/mnt/z/workspaces"],
            env=env_no_tmpfs_override,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_fs.returncode == 2
        assert "FAIL-CLOSED" in bad_fs.stderr

    # 5. Live service guard detects active systemd unit cleanly.
    fake_systemctl.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    active_res = subprocess.run(
        [bash, str(harness), "is_user_service_active", "orca-serve.service"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert active_res.returncode == 0

    # 6. [R3 P1-4] Offline SQLite writer rejects incompatible schemas (missing content_hash,
    # 2-column settings table, missing profile_id) fail-closed (exit 2) without mutating the DB,
    # BOTH when workspaceDir is stale AND when workspaceDir already matches target_ws.
    fake_systemctl.write_text("#!/usr/bin/env bash\nexit 3\n", encoding="utf-8")
    if lock_path.exists():
        lock_path.unlink()

    def _build_missing_content_hash_db(path: Path, ws_val: str) -> None:
        if path.exists():
            path.unlink()
        raw_p = json.dumps(
            {"workspaceDir": ws_val, "agentPermissionDefault": "full-access"},
            separators=(",", ":"),
        )
        con_bad = sqlite3.connect(path)
        try:
            con_bad.execute("PRAGMA user_version = 3")
            con_bad.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con_bad.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL)"
            )
            con_bad.execute(
                "INSERT INTO profile_state_meta (key, value) VALUES ('profile_id', 'local-default')"
            )
            con_bad.execute("INSERT INTO profile_state_meta (key, value) VALUES ('revision', '2')")
            con_bad.execute(
                "INSERT INTO profile_state_documents "
                "(domain, payload, domain_version, revision, updated_at) "
                "VALUES ('settings', ?, 1, 2, 1700000000000)",
                (raw_p,),
            )
            con_bad.commit()
        finally:
            con_bad.close()

    def _build_two_col_db(path: Path, ws_val: str) -> None:
        if path.exists():
            path.unlink()
        raw_p = json.dumps(
            {"workspaceDir": ws_val, "agentPermissionDefault": "full-access"},
            separators=(",", ":"),
        )
        con_bad = sqlite3.connect(path)
        try:
            con_bad.execute(
                "CREATE TABLE profile_state_documents (domain TEXT PRIMARY KEY, payload TEXT)"
            )
            con_bad.execute(
                "INSERT INTO profile_state_documents (domain, payload) VALUES ('settings', ?)",
                (raw_p,),
            )
            con_bad.commit()
        finally:
            con_bad.close()

    def _build_missing_profile_id_db(path: Path, ws_val: str) -> None:
        if path.exists():
            path.unlink()
        raw_p = json.dumps(
            {"workspaceDir": ws_val, "agentPermissionDefault": "full-access"},
            separators=(",", ":"),
        )
        digest = hashlib.sha256(raw_p.encode("utf-8")).hexdigest()
        con_bad = sqlite3.connect(path)
        try:
            con_bad.execute("PRAGMA user_version = 3")
            con_bad.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con_bad.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con_bad.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con_bad.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con_bad.execute("INSERT INTO profile_state_meta (key, value) VALUES ('revision', '2')")
            con_bad.execute(
                "INSERT INTO profile_state_documents "
                "(domain, payload, domain_version, revision, updated_at, content_hash) "
                "VALUES ('settings', ?, 1, 2, 1700000000000, ?)",
                (raw_p, digest),
            )
            con_bad.commit()
        finally:
            con_bad.close()

    for bad_label, builder in (
        ("missing-content-hash", _build_missing_content_hash_db),
        ("two-col-settings", _build_two_col_db),
        ("missing-profile-id", _build_missing_profile_id_db),
    ):
        for ws_case, ws_val in (("stale", old_ws), ("already-matching", target_ws)):
            builder(db_path, ws_val)
            before_bytes = db_path.read_bytes()
            bad_res = subprocess.run(
                [
                    bash,
                    str(harness),
                    "converge_orca_workspace_dir",
                    db_path.as_posix(),
                    lock_path.as_posix(),
                    target_ws,
                    "orca-serve.service",
                    "full-access",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert bad_res.returncode == 2, (
                f"{bad_label}/{ws_case}: rc={bad_res.returncode} stderr={bad_res.stderr}"
            )
            assert "FAIL-CLOSED" in bad_res.stderr, (bad_label, ws_case)
            assert db_path.read_bytes() == before_bytes, (
                f"{bad_label}/{ws_case}: incompatible DB was mutated!"
            )


def test_windows_tailscale_serve_ps1_contracts_and_broker_firewall() -> None:
    """Verify Windows Tailscale Serve enforces tailnet-only routes, Funnel OFF, and 0 brokers."""
    assert WIN_SERVE_PS1.is_file(), f"Missing {WIN_SERVE_PS1}"
    text = WIN_SERVE_PS1.read_text(encoding="utf-8")

    assert not re.search(r"/home/[A-Za-z0-9._-]+", text), (
        "Windows Tailscale Serve script must never hardcode a Linux user home path"
    )
    assert "[switch]$VerifyOnly" in text
    assert "[switch]$DryRun" in text
    assert "AllowFunnel" in text
    assert "tailscale funnel" in text.lower()
    assert "tcp://127.0.0.1:" in text
    assert "http://127.0.0.1:" in text
    assert not re.search(r"\b0\.0\.0\.0\b", text)

    tcp_match = re.search(r"\$TcpServePortMap\s*=\s*\[ordered\]@\{([^}]+)\}", text)
    assert tcp_match is not None
    tcp_pairs = tuple(
        (int(k), int(v)) for k, v in re.findall(r"(\d+)\s*=\s*(\d+)", tcp_match.group(1))
    )
    tcp_ports = tuple(k for k, _ in tcp_pairs)
    tcp_targets = tuple(v for _, v in tcp_pairs)
    assert tcp_ports == EXPECTED_TCP_PORTS
    assert dict(tcp_pairs) == EXPECTED_TCP_PORT_MAP

    https_match = re.search(r"\$HttpsServePortMap\s*=\s*\[ordered\]@\{([^}]+)\}", text)
    assert https_match is not None
    https_pairs = tuple(
        (int(k), int(v)) for k, v in re.findall(r"(\d+)\s*=\s*(\d+)", https_match.group(1))
    )
    assert tuple(k for k, _ in https_pairs) == EXPECTED_HTTPS_PORTS
    assert dict(https_pairs) == EXPECTED_HTTPS_PORT_MAP
    https_ports = tuple(k for k, _ in https_pairs)
    https_targets = tuple(v for _, v in https_pairs)

    # Strict +10000 disjointness across all 14 served vs internal bind ports,
    # stale ports (20128/9093/9200) and deferred Bifrost (20129) dropped,
    # and no broker, VNC, or CDP port in either serve port list or targets.
    served_ports = set(tcp_ports) | set(https_ports)
    internal_targets = set(tcp_targets) | set(https_targets)
    assert len(served_ports) == 14
    assert served_ports.isdisjoint(internal_targets)
    assert served_ports.isdisjoint({20128, 9093, 9200, 20129})
    exposed = served_ports | internal_targets
    assert exposed.isdisjoint(FORBIDDEN_BROKER_PORTS)
    assert exposed.isdisjoint({5900, 6080, 9223})

    fb_match = re.search(r"\$ForbiddenTailscaleBrokerPorts\s*=\s*@\(([^)]+)\)", text)
    assert fb_match is not None
    guarded = tuple(int(p.strip()) for p in fb_match.group(1).split(",") if p.strip())
    assert set(FORBIDDEN_BROKER_PORTS).issubset(set(guarded))


def test_noesis_remote_doctor_readonly_checks_and_zero_hardcoded_home() -> None:
    """Verify noesis_remote_doctor.sh is read-only and passes bash -n and shellcheck."""
    assert DOCTOR_SH.is_file(), f"Missing {DOCTOR_SH}"
    text = DOCTOR_SH.read_text(encoding="utf-8")

    assert not re.search(r"/home/[A-Za-z0-9._-]+", text), (
        "Doctor script must never hardcode a Linux user home path"
    )
    assert "set -euo pipefail" in text
    for check_id in (
        "wsl_sshd_loopback_12222",
        "systemd_linger",
        "orca_serve_loopback_16768",
        "tmux_installed",
        "login_shell_toolchain",
        "loopback_portals_15",
        "live_broker_and_cdp_ports_zero",
        "zero_wildcard_tcp_exposures",
        "orca_headless_browser_ready",
        "orca_worktree_base_path",
        "orca_agent_permission_safe",
    ):
        assert check_id in text, f"Missing remote doctor check: {check_id}"

    for token in (
        "browser.headless.v1",
        "degradations",
        "worktreeBasePath",
        "mode=ro",
        "full-access",
        "20-browser-provider.conf",
        "/opt/Orca/orca-ide",
        "${HOME}/workspaces",
        "TIER0_WORKSPACES_DIR",
        "ORCA_USER_DATA_PATH",
        "public_bind_safe",
    ):
        assert token in text, f"Doctor script missing required invariant token: {token}"
    assert "0.0.0.0:*|\\*:*|\\[::\\]:*)" in text
    assert "6771" not in text, "Doctor must not allow-list the retired WSLg client port"
    assert ".ts.net" not in text

    # Ensure doctor never performs mutating systemctl/apt/tailscale/RPC writes.
    assert "apt-get" not in text
    assert "systemctl start" not in text
    assert "systemctl restart" not in text
    assert "systemctl enable" not in text
    assert "settings.mutateAgentLaunch" not in text

    if os.name != "nt":
        assert os.access(DOCTOR_SH, os.X_OK), f"{DOCTOR_SH.name} must have executable bit"
        bash = shutil.which("bash")
        assert bash is not None
        syntax = subprocess.run(
            [bash, "-n", str(DOCTOR_SH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

        shellcheck = shutil.which("shellcheck")
        if shellcheck is not None:
            sc = subprocess.run(
                [shellcheck, str(WSL_SETUP_SH), str(DOCTOR_SH)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert sc.returncode == 0, f"shellcheck failed:\n{sc.stdout}\n{sc.stderr}"


def test_noesis_remote_doctor_full_access_accepted_and_fail_closed(tmp_path: Path) -> None:
    """Doctor accepts full-access + ext4 worktrees and fails closed on missing/public."""
    if os.name == "nt":
        return
    bash = shutil.which("bash")
    assert bash is not None

    fake_home = tmp_path / "home"
    for rel in (
        ".local/share/mise/shims",
        ".local/bin",
        ".local/npm-global/bin",
        ".local/opt/orca-server/bin",
        ".config/orca/profiles/local-default",
        "workspaces",
    ):
        (fake_home / rel).mkdir(parents=True, exist_ok=True)

    # Ensure login shell (`bash -lc`) resolves canonical PATH order inside the synthetic HOME.
    profile_path = (
        "$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.local/npm-global/bin:$PATH"
    )
    (fake_home / ".profile").write_text(
        f'export PATH="{profile_path}"\n',
        encoding="utf-8",
    )
    (fake_home / ".bash_profile").write_text(
        'source "$HOME/.profile"\n',
        encoding="utf-8",
    )

    ws_root = (fake_home / "workspaces").as_posix()
    repo_root = (fake_home / "noesis").as_posix()
    setups_payload = json.dumps(
        {"ok": True, "result": {"setups": [{"path": repo_root, "worktreeBasePath": ws_root}]}}
    )
    status_payload = json.dumps(
        {
            "ok": True,
            "result": {
                "runtime": {
                    "state": "ready",
                    "reachable": True,
                    "capabilities": ["browser.headless.v1"],
                },
                "graph": {"state": "ready"},
            },
        }
    )
    fake_orca = fake_home / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
    fake_orca.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "project" && "$2" == "setups" ]]; then\n'
        f"  printf '%s\\n' '{setups_payload}'\n"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' '{status_payload}'\n",
        encoding="utf-8",
    )
    fake_orca.chmod(0o755)

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_curl = fake_bin / "curl"
    fake_curl.write_text("#!/usr/bin/env bash\nprintf '000'\n", encoding="utf-8")
    fake_curl.chmod(0o755)
    fake_systemctl = fake_bin / "systemctl"
    fake_systemctl.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ -n "${NOESIS_TEST_SYSTEMCTL_SHOW+x}" ]]; then\n'
        '  printf "%s\\n" "${NOESIS_TEST_SYSTEMCTL_SHOW}"\n'
        "  exit 0\n"
        "fi\n"
        "echo 'ActiveState=active'\n"
        f"echo 'MainPID={os.getpid()}'\n"
        'echo "Environment=ORCA_USER_DATA_PATH=${HOME}/.config/orca"\n',
        encoding="utf-8",
    )
    fake_systemctl.chmod(0o755)
    fake_ss = fake_bin / "ss"

    def _write_ss(lines: str) -> None:
        fake_ss.write_text(f"#!/usr/bin/env bash\ncat <<'EOF'\n{lines}\nEOF\n", encoding="utf-8")
        fake_ss.chmod(0o755)

    db_path = fake_home / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
    rt_path = fake_home / ".config" / "orca" / "orca-runtime.json"

    def _write_profile_db(settings: object | None) -> None:
        import hashlib

        if db_path.exists():
            db_path.unlink()
        if settings is None:
            return
        raw_payload = json.dumps(settings, separators=(",", ":"))
        digest = hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()
        con = sqlite3.connect(db_path)
        try:
            con.execute("PRAGMA user_version = 3")
            con.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con.execute("INSERT INTO profile_state_meta VALUES ('profile_id', 'local-default')")
            con.execute("INSERT INTO profile_state_meta VALUES ('revision', '10')")
            con.execute(
                "INSERT INTO profile_state_documents "
                "VALUES ('settings', ?, 1, 10, 1700000000000, ?)",
                (raw_payload, digest),
            )
            con.commit()
        finally:
            con.close()

    last_doctor_rpc_methods: list[str] = []

    def _run_doctor(
        *,
        allow_tmpfs: bool = True,
        extra_env: dict[str, str] | None = None,
        include_runtime: bool = True,
        setups_override: list[dict[str, object]] | None = None,
        status_override: dict[str, object] | None = None,
    ) -> dict[str, object]:
        import socket as sock_mod

        last_doctor_rpc_methods.clear()
        env = dict(
            os.environ,
            HOME=fake_home.as_posix(),
            MISE_TRUSTED_CONFIG_PATHS=REPO_ROOT.as_posix(),
            PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
        )
        env.pop("NOESIS_WORKSPACES_ROOT", None)
        env.pop("NOESIS_REPO_ROOT", None)
        env.pop("TIER0_WORKSPACES_DIR", None)
        if allow_tmpfs:
            env["NOESIS_TEST_ALLOW_TMPFS_WORKSPACES"] = "1"
        else:
            env.pop("NOESIS_TEST_ALLOW_TMPFS_WORKSPACES", None)
        if extra_env:
            env.update(extra_env)

        if not include_runtime:
            if rt_path.exists():
                rt_path.unlink()
            proc = subprocess.run(
                [bash, str(DOCTOR_SH), "--json"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.stdout.strip(), f"Empty doctor output; stderr={proc.stderr}"
            return json.loads(proc.stdout)

        eff_setups = (
            setups_override
            if setups_override is not None
            else [{"path": repo_root, "worktreeBasePath": ws_root}]
        )
        eff_status = (
            status_override
            if status_override is not None
            else {
                "runtimeId": "rt-doc-basic",
                "graphStatus": "ready",
                "capabilities": ["browser.headless.v1"],
            }
        )
        stop_evt = threading.Event()
        with (
            _pinned_orca_socket_ctx(
                fake_home / ".config" / "orca", os.getpid(), "rt-doc-basic"
            ) as sock_path,
            sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as srv_sock,
        ):
            srv_sock.bind(sock_path.as_posix())
            srv_sock.listen(5)
            srv_sock.settimeout(0.05)

            def _serve_doc() -> None:
                while not stop_evt.is_set():
                    try:
                        conn, _ = srv_sock.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn:
                        raw = conn.recv(65536).decode("utf-8").strip()
                        if not raw:
                            continue
                        req = json.loads(raw)
                        method = str(req.get("method") or "")
                        last_doctor_rpc_methods.append(method)
                        cur_s: dict[str, object] = {}
                        if db_path.is_file():
                            con_r = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
                            try:
                                row = con_r.execute(
                                    "SELECT payload FROM profile_state_documents "
                                    "WHERE domain='settings'"
                                ).fetchone()
                                if row and isinstance(row[0], str):
                                    loaded = json.loads(row[0])
                                    if isinstance(loaded, dict):
                                        cur_s = loaded
                            except (sqlite3.Error, json.JSONDecodeError):
                                cur_s = {}
                            finally:
                                con_r.close()
                        if method == "status.get":
                            resp: dict[str, object] = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": eff_status,
                            }
                        elif method == "projectHostSetup.list":
                            resp = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {"setups": eff_setups},
                            }
                        elif method == "settings.get":
                            resp = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {"settings": cur_s},
                            }
                        elif method == "settings.getAgentLaunch":
                            resp = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {"settings": _v14285_agent_launch_view(cur_s)},
                            }
                        else:
                            resp = {
                                "id": req.get("id"),
                                "ok": False,
                                "error": {"code": "UNKNOWN_METHOD"},
                            }
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

            rt_path.write_text(
                json.dumps(
                    {
                        "runtimeId": "rt-doc-basic",
                        "pid": os.getpid(),
                        "transports": [{"kind": "unix", "endpoint": sock_path.as_posix()}],
                        "authToken": "tok-doc-basic",
                    }
                ),
                encoding="utf-8",
            )
            t = threading.Thread(target=_serve_doc, daemon=True)
            t.start()
            try:
                proc = subprocess.run(
                    [bash, str(DOCTOR_SH), "--json"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            finally:
                stop_evt.set()
                srv_sock.close()
                t.join(timeout=2.0)
                if rt_path.exists():
                    rt_path.unlink()
        assert proc.stdout.strip(), f"Empty doctor output; stderr={proc.stderr}"
        return json.loads(proc.stdout)

    # 1. Owner-approved full-access + loopback bind + native ext4 workspaces -> PASSES cleanly.
    _write_ss("LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\nLISTEN 0 128 127.0.0.1:16768 0.0.0.0:*")
    _write_profile_db(
        {
            "workspaceDir": ws_root,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "full-access"},
        }
    )
    doc_ok = _run_doctor()
    checks_ok = doc_ok["checks"]
    assert isinstance(checks_ok, dict)
    assert checks_ok["orca_agent_permission_safe"]["ok"] is True, checks_ok
    assert "agentPermissionDefault=full-access" in checks_ok["orca_agent_permission_safe"]["detail"]
    assert checks_ok["orca_worktree_base_path"]["ok"] is True, checks_ok

    # 2. Missing profile-state.db -> FAILS CLOSED.
    _write_profile_db(None)
    doc_missing_db = _run_doctor()
    checks_missing_db = doc_missing_db["checks"]
    assert isinstance(checks_missing_db, dict)
    assert checks_missing_db["orca_agent_permission_safe"]["ok"] is False

    # 3. Missing agentPermissionDefault key -> FAILS CLOSED.
    _write_profile_db({"workspaceDir": ws_root})
    doc_missing_key = _run_doctor()
    checks_missing_key = doc_missing_key["checks"]
    assert isinstance(checks_missing_key, dict)
    assert checks_missing_key["orca_agent_permission_safe"]["ok"] is False

    # 4. Unsafe wildcard/public bind (0.0.0.0:6771) -> FAILS CLOSED with ZERO RPCs sent (R6 P2-1).
    _write_ss(
        "LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\n"
        "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\n"
        "LISTEN 0 128 0.0.0.0:6771 0.0.0.0:*"
    )
    _write_profile_db(
        {
            "workspaceDir": ws_root,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        }
    )
    doc_public = _run_doctor()
    checks_public = doc_public["checks"]
    assert isinstance(checks_public, dict)
    assert checks_public["zero_wildcard_tcp_exposures"]["ok"] is False
    assert checks_public["orca_agent_permission_safe"]["ok"] is False
    assert "rpc_status=unsafe_bind_blocked" in str(
        checks_public["orca_agent_permission_safe"]["detail"]
    )
    assert last_doctor_rpc_methods == [], last_doctor_rpc_methods

    # 5. [P1-6 + R6 P2-1] Specific non-loopback listener (100.64.0.10:16768) -> FAIL CLOSED, 0 RPCs.
    _write_ss(
        "LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\n"
        "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\n"
        "LISTEN 0 128 100.64.0.10:16768 0.0.0.0:*"
    )
    doc_nonloop = _run_doctor()
    checks_nonloop = doc_nonloop["checks"]
    assert isinstance(checks_nonloop, dict)
    assert checks_nonloop["orca_serve_loopback_16768"]["ok"] is False
    assert checks_nonloop["orca_agent_permission_safe"]["ok"] is False
    assert last_doctor_rpc_methods == [], last_doctor_rpc_methods

    # 6. [P1-6 + R6 P2-1] Missing/failed socket inventory (ss exits 1) -> FAIL CLOSED, 0 RPCs.
    fake_ss.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake_ss.chmod(0o755)
    doc_ss_fail = _run_doctor()
    checks_ss_fail = doc_ss_fail["checks"]
    assert isinstance(checks_ss_fail, dict)
    assert checks_ss_fail["orca_serve_loopback_16768"]["ok"] is False
    assert checks_ss_fail["orca_agent_permission_safe"]["ok"] is False
    assert checks_ss_fail["zero_wildcard_tcp_exposures"]["ok"] is False
    assert last_doctor_rpc_methods == [], last_doctor_rpc_methods

    # Restore clean loopback ss for remaining doctor regression tests.
    _write_ss("LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\nLISTEN 0 128 127.0.0.1:16768 0.0.0.0:*")

    # 7. [P2-4] JSON array [] stored in profile-state.db -> structured JSON output & clean fail.
    _write_profile_db([])
    doc_arr = _run_doctor()
    checks_arr = doc_arr["checks"]
    assert isinstance(checks_arr, dict)
    assert checks_arr["orca_worktree_base_path"]["ok"] is False
    assert "invalid_type:list" in checks_arr["orca_worktree_base_path"]["detail"]
    assert checks_arr["orca_agent_permission_safe"]["ok"] is False
    assert "invalid_type:list" in checks_arr["orca_agent_permission_safe"]["detail"]

    # 8. [P2-3] Duplicate-name decoy project cannot forge a false pass in Doctor.
    _write_profile_db(
        {
            "workspaceDir": ws_root,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        }
    )
    decoy_setups_list: list[dict[str, object]] = [
        {
            "id": "decoy-1",
            "displayName": "noesis",
            "path": "/opt/decoy/noesis",
            "worktreeBasePath": ws_root,
        },
        {
            "id": "remote-1",
            "displayName": "noesis",
            "path": repo_root,
            "connectionId": "conn-mac",
            "worktreeBasePath": ws_root,
        },
        {
            "id": "real-noesis",
            "displayName": "noesis",
            "path": repo_root,
            "worktreeBasePath": "/mnt/z/workspaces",
        },
    ]
    doc_decoy = _run_doctor(setups_override=decoy_setups_list)
    checks_decoy = doc_decoy["checks"]
    assert isinstance(checks_decoy, dict)
    assert checks_decoy["orca_worktree_base_path"]["ok"] is False, checks_decoy

    # 9. [P2-2] Non-ext4 backing filesystem (tmpfs without test opt-in) fails closed in Doctor.
    findmnt_bin = shutil.which("findmnt")
    if findmnt_bin is not None:
        ws_fstype_probe = subprocess.run(
            [findmnt_bin, "-no", "FSTYPE", "-T", ws_root],
            capture_output=True,
            text=True,
            check=False,
        )
        if ws_fstype_probe.returncode == 0 and ws_fstype_probe.stdout.strip() != "ext4":
            doc_non_ext4 = _run_doctor(allow_tmpfs=False)
            checks_non_ext4 = doc_non_ext4["checks"]
            assert isinstance(checks_non_ext4, dict)
            assert checks_non_ext4["orca_worktree_base_path"]["ok"] is False, checks_non_ext4

    # 10. [R3 P1-1] Valid local hostId="local" setups with kind="git" and kind="folder" PASS.
    for repo_kind in ("git", "folder"):
        kind_setups_list: list[dict[str, object]] = [
            {
                "id": f"local-noesis-{repo_kind}",
                "hostId": "local",
                "kind": repo_kind,
                "path": repo_root,
                "worktreeBasePath": ws_root,
            },
            {
                "id": f"ssh-noesis-{repo_kind}",
                "hostId": "ssh:mac",
                "kind": repo_kind,
                "path": repo_root,
                "worktreeBasePath": "/mnt/z/workspaces",
            },
        ]
        doc_kind = _run_doctor(setups_override=kind_setups_list)
        checks_kind = doc_kind["checks"]
        assert isinstance(checks_kind, dict)
        assert checks_kind["orca_worktree_base_path"]["ok"] is True, (repo_kind, checks_kind)

    # 11. [R4 P1-1 + R6 P1-1] Doctor queries local orca-serve directly over SO_PEERCRED-verified
    # Unix socket RPCs (status.get + projectHostSetup.list) with ZERO CLI invocations, immune to
    # ORCA_ENVIRONMENT / ORCA_PAIRING_CODE peer redirection.
    doctor_orca_log = tmp_path / "doctor-orca-calls.log"
    fake_orca.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{doctor_orca_log}"\nexit 99\n',
        encoding="utf-8",
    )
    fake_orca.chmod(0o755)

    # Case 11a: peer env vars set, local socket reports stale setup & starting graphStatus -> FAIL.
    doc_peer_env_stale_local = _run_doctor(
        extra_env={
            "ORCA_ENVIRONMENT": "test-peer",
            "ORCA_PAIRING_CODE": "orca://pair?token=test-peer-token",
        },
        setups_override=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "path": repo_root,
                "worktreeBasePath": "/mnt/z/workspaces",
            }
        ],
        status_override={
            "runtimeId": "rt-doc-basic",
            "graphStatus": "starting",
            "capabilities": [],
        },
    )
    checks_peer_stale = doc_peer_env_stale_local["checks"]
    assert isinstance(checks_peer_stale, dict)
    assert checks_peer_stale["orca_worktree_base_path"]["ok"] is False, checks_peer_stale
    assert checks_peer_stale["orca_headless_browser_ready"]["ok"] is False, checks_peer_stale
    assert "runtime=starting" in checks_peer_stale["orca_headless_browser_ready"]["detail"]
    assert not doctor_orca_log.exists(), "Doctor must use direct verified RPCs, not orca-ide CLI"
    assert last_doctor_rpc_methods == [
        "status.get",
        "projectHostSetup.list",
        "settings.get",
        "settings.getAgentLaunch",
    ], last_doctor_rpc_methods

    # Case 11b: peer env vars set, local socket reports healthy setup & ready status -> PASS.
    doc_peer_env_ok_local = _run_doctor(
        extra_env={
            "ORCA_ENVIRONMENT": "test-peer",
            "ORCA_PAIRING_CODE": "orca://pair?token=test-peer-token",
        },
        setups_override=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "path": repo_root,
                "worktreeBasePath": ws_root,
            }
        ],
        status_override={
            "runtimeId": "rt-doc-basic",
            "graphStatus": "ready",
            "capabilities": ["browser.headless.v1"],
        },
    )
    checks_peer_ok = doc_peer_env_ok_local["checks"]
    assert isinstance(checks_peer_ok, dict)
    assert checks_peer_ok["orca_worktree_base_path"]["ok"] is True, checks_peer_ok
    assert not doctor_orca_log.exists(), "Doctor must use direct verified RPCs, not orca-ide CLI"
    assert "runtime=ready" in checks_peer_ok["orca_headless_browser_ready"]["detail"]
    assert "worktreeBasePath=" in checks_peer_ok["orca_worktree_base_path"]["detail"]
    assert "/mnt/z/peer-stale" not in checks_peer_ok["orca_worktree_base_path"]["detail"]


def _wsl_setup_e2e_helpers():
    import hashlib
    import io
    import socket as sock_mod
    import tarfile
    import threading
    from typing import TypedDict

    class _SetupSandbox(TypedDict):
        env: dict[str, str]
        home: Path
        db_path: Path
        lock_path: Path
        ws_dir: Path
        curl_log: Path
        dpkg_log: Path
        installer_path_log: Path
        setup_updates_log: Path
        repo_add_log: Path
        setups_file: Path
        peer_setups_file: Path
        orca_calls_log: Path
        pgrep_args_log: Path

    bash = shutil.which("bash")
    assert bash is not None

    def _create_db(path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        raw = json.dumps(payload, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        con = sqlite3.connect(path)
        try:
            con.execute("PRAGMA user_version = 3")
            con.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con.execute(
                "INSERT INTO profile_state_meta (key, value) VALUES ('profile_id', 'local-default')"
            )
            con.execute("INSERT INTO profile_state_meta (key, value) VALUES ('revision', '5')")
            con.execute(
                "INSERT INTO profile_state_documents "
                "(domain, payload, domain_version, revision, updated_at, content_hash) "
                "VALUES ('settings', ?, 1, 5, 1700000000000, ?)",
                (raw, digest),
            )
            con.commit()
        finally:
            con.close()

    def _build_env(
        case_dir: Path,
        *,
        server_ver: str = EXPECTED_ORCA_VERSION,
        deb_ver: str = EXPECTED_ORCA_VERSION,
        serve_active: bool = False,
        gui_active: bool = False,
        systemctl_broken: bool = False,
        pgrep_rc: int = 1,
        pgrep_script_override: str | None = None,
        setup_update_rc: int = 0,
        setup_update_noop: bool = False,
        repo_add_rc: int = 0,
        repo_add_ok: bool = True,
        tarball_roots: tuple[str, ...] | None = None,
        status_script_override: str | None = None,
        project_setups_script_override: str | None = None,
        custom_setups: list[dict[str, object]] | None = None,
        peer_setups: list[dict[str, object]] | None = None,
        show_env_override: str | None = None,
        show_active_state_override: str | None = None,
        main_pid_override: int | None = None,
        create_db_on_restart_payload: dict[str, object] | None = None,
        restart_drop_overrides: bool = False,
        ss_script_override: str | None = None,
        extra_path_prefix: str = "",
        extra_env: dict[str, str] | None = None,
    ) -> _SetupSandbox:
        home = case_dir / "home"
        repo_dir = case_dir / "repo-noesis"
        repo_dir.mkdir(parents=True, exist_ok=True)
        (home / ".local" / "opt" / "orca-server" / "bin").mkdir(parents=True, exist_ok=True)
        (home / ".local" / "bin").mkdir(parents=True, exist_ok=True)
        (home / ".config" / "orca" / "profiles" / "local-default").mkdir(
            parents=True, exist_ok=True
        )
        ws_dir = home / "workspaces"
        ws_dir.mkdir(parents=True, exist_ok=True)

        desktop_bin = case_dir / "opt-orca-ide"
        desktop_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        desktop_bin.chmod(0o755)

        state_dir = case_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        serve_state = state_dir / "orca-serve.state"
        gui_state = state_dir / "orca-wsl-gui.state"
        serve_state.write_text("active\n" if serve_active else "inactive\n", encoding="utf-8")
        gui_state.write_text("active\n" if gui_active else "inactive\n", encoding="utf-8")
        dropin_loaded = state_dir / "dropin-loaded"
        curl_log = state_dir / "curl.log"
        dpkg_log = state_dir / "dpkg.log"
        installer_path_log = state_dir / "installer-path.log"
        setup_updates_log = state_dir / "setup-updates.log"
        repo_add_log = state_dir / "repo-add.log"
        orca_calls_log = state_dir / "orca-calls.log"
        pgrep_args_log = state_dir / "pgrep-args.log"
        setups_file = state_dir / "setups.json"
        peer_setups_file = state_dir / "peer-setups.json"
        default_setups: list[dict[str, object]] = [
            {
                "id": "unrelated-proj",
                "displayName": "other",
                "path": (case_dir / "other-repo").as_posix(),
                "worktreeBasePath": "/mnt/z/other-workspaces",
            },
            {
                "id": "remote-noesis",
                "displayName": "noesis",
                "path": repo_dir.as_posix(),
                "connectionId": "conn-mac",
                "worktreeBasePath": "/mnt/z/remote-workspaces",
            },
            {
                "id": "local-noesis",
                "displayName": "noesis",
                "path": repo_dir.as_posix(),
                "worktreeBasePath": "/mnt/z/workspaces",
            },
        ]
        setups_list = custom_setups if custom_setups is not None else default_setups
        setups_file.write_text(
            json.dumps({"ok": True, "result": {"setups": setups_list}}),
            encoding="utf-8",
        )
        peer_setups_list: list[dict[str, object]] = (
            peer_setups
            if peer_setups is not None
            else [
                {
                    "id": "local-noesis",
                    "hostId": "local",
                    "displayName": "noesis",
                    "path": repo_dir.as_posix(),
                    "worktreeBasePath": "/mnt/z/peer-untouched",
                }
            ]
        )
        peer_setups_file.write_text(
            json.dumps({"ok": True, "result": {"setups": peer_setups_list}}),
            encoding="utf-8",
        )

        db_path = home / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
        lock_path = home / ".config" / "orca" / "orcad.lock"
        restart_db_json = state_dir / "restart-db-payload.json"
        if create_db_on_restart_payload is not None:
            restart_db_json.write_text(json.dumps(create_db_on_restart_payload), encoding="utf-8")
        show_env_file = state_dir / "show-env-override.txt"
        if show_env_override is not None:
            show_env_file.write_text(show_env_override, encoding="utf-8")
        show_active_file = state_dir / "show-active-override.txt"
        if show_active_state_override is not None:
            show_active_file.write_text(show_active_state_override, encoding="utf-8")

        fake_bin = case_dir / "stub-bin"
        fake_bin.mkdir(parents=True, exist_ok=True)

        # Stub sudo (records dpkg calls, no-ops root host mutations).
        (fake_bin / "sudo").write_text(
            "#!/usr/bin/env bash\n"
            f'if [[ "$1" == "dpkg" ]]; then echo "$*" >> "{dpkg_log}"; fi\n'
            "exit 0\n",
            encoding="utf-8",
        )
        (fake_bin / "sudo").chmod(0o755)

        (fake_bin / "Xvfb").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (fake_bin / "Xvfb").chmod(0o755)
        if ss_script_override is not None:
            ss_body = f"#!/usr/bin/env bash\n{ss_script_override}\n"
        else:
            ss_body = (
                "#!/usr/bin/env bash\n"
                f'if [[ "$(cat "{serve_state}")" == "active" ]]; then\n'
                "  echo 'LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*'\n"
                "fi\n"
                "exit 0\n"
            )
        (fake_bin / "ss").write_text(ss_body, encoding="utf-8")
        (fake_bin / "ss").chmod(0o755)
        if pgrep_script_override is not None:
            pgrep_body = (
                f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{pgrep_args_log}"\n'
                f"{pgrep_script_override}\n"
            )
        else:
            pgrep_body = (
                f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{pgrep_args_log}"\nexit {pgrep_rc}\n'
            )
        (fake_bin / "pgrep").write_text(
            pgrep_body,
            encoding="utf-8",
        )
        (fake_bin / "pgrep").chmod(0o755)
        (fake_bin / "curl").write_text(
            f'#!/usr/bin/env bash\necho "$*" >> "{curl_log}"\nexit 99\n',
            encoding="utf-8",
        )
        (fake_bin / "curl").chmod(0o755)
        (fake_bin / "dpkg-query").write_text(
            f"#!/usr/bin/env bash\nprintf '%s' '{deb_ver}'\n",
            encoding="utf-8",
        )
        (fake_bin / "dpkg-query").chmod(0o755)

        # Helper script to materialize a fresh DB on systemctl restart when requested.
        init_db_py = state_dir / "init_db.py"
        init_db_lines = [
            "import hashlib, json, sqlite3, sys",
            "from pathlib import Path",
            "db_p, src_p = Path(sys.argv[1]), Path(sys.argv[2])",
            "db_p.parent.mkdir(parents=True, exist_ok=True)",
            'doc = json.loads(src_p.read_text(encoding="utf-8"))',
            'raw = json.dumps(doc, separators=(",", ":"))',
            'h = hashlib.sha256(raw.encode("utf-8")).hexdigest()',
            "con = sqlite3.connect(db_p)",
            "try:",
            '    con.execute("PRAGMA user_version = 3")',
            "    con.execute(",
            '        "CREATE TABLE profile_state_meta ("',
            '        "key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"',
            "    )",
            "    con.execute(",
            '        "CREATE TABLE profile_state_documents ("',
            '        "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "',
            '        "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "',
            '        "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"',
            "    )",
            "    con.execute(",
            '        "CREATE TABLE profile_state_automation_runs_meta ("',
            '        "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "',
            '        "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "',
            '        "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"',
            "    )",
            "    con.execute(",
            '        "CREATE TABLE profile_state_automation_runs ("',
            '        "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "',
            '        "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "',
            '        "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"',
            "    )",
            "    con.execute(",
            '        "INSERT INTO profile_state_meta (key, value) "',
            "        \"VALUES ('profile_id', 'local-default')\"",
            "    )",
            "    con.execute(",
            '        "INSERT INTO profile_state_meta (key, value) "',
            "        \"VALUES ('revision', '1')\"",
            "    )",
            "    con.execute(",
            '        "INSERT INTO profile_state_documents "',
            "        \"VALUES ('settings', ?, 1, 1, 1700000000000, ?)\",",
            "        (raw, h),",
            "    )",
            "    con.commit()",
            "finally:",
            "    con.close()",
        ]
        init_db_py.write_text("\n".join(init_db_lines) + "\n", encoding="utf-8")

        drop_ovr_py = state_dir / "drop_ovr.py"
        drop_ovr_py.write_text(
            "import hashlib, json, sqlite3, sys\n"
            "from pathlib import Path\n"
            "db_p = Path(sys.argv[1])\n"
            "con = sqlite3.connect(db_p)\n"
            "try:\n"
            "    row = con.execute("
            "\"SELECT payload, revision FROM profile_state_documents WHERE domain='settings'\""
            ").fetchone()\n"
            "    doc = json.loads(row[0])\n"
            "    rev = int(row[1]) + 1\n"
            '    doc["agentPermissionOverrides"] = {}\n'
            '    raw = json.dumps(doc, separators=(",", ":"))\n'
            '    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()\n'
            '    con.execute("UPDATE profile_state_documents SET payload=?, revision=?, '
            "content_hash=? WHERE domain='settings'\", (raw, rev, h))\n"
            '    con.execute("UPDATE profile_state_meta SET value=? '
            "WHERE key='revision'\", (str(rev),))\n"
            "    con.commit()\n"
            "finally:\n"
            "    con.close()\n",
            encoding="utf-8",
        )

        # Stateful systemctl stub modeling daemon-reload, stop, restart, is-active, and show.
        systemctl_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "{str(systemctl_broken).lower()}" == "true" ]]; then
  echo "Failed to connect to bus" >&2
  exit 1
fi
if [[ "${{1:-}}" == "--user" ]]; then
  shift
fi
cmd="${{1:-}}"
shift || true
case "$cmd" in
  is-active)
    quiet=false
    if [[ "${{1:-}}" == "--quiet" ]]; then
      quiet=true
      shift
    fi
    unit="${{1:-}}"
    st="inactive"
    if [[ "$unit" == "orca-serve.service" ]]; then
      st="$(cat "{serve_state}")"
    elif [[ "$unit" == "orca-wsl-gui.service" ]]; then
      st="$(cat "{gui_state}")"
    fi
    if [[ "$quiet" != "true" ]]; then
      echo "$st"
    fi
    [[ "$st" == "active" ]] && exit 0 || exit 3
    ;;
  stop)
    unit="${{1:-}}"
    if [[ "$unit" == "orca-serve.service" ]]; then
      echo "inactive" > "{serve_state}"
      rm -f "{lock_path}"
    elif [[ "$unit" == "orca-wsl-gui.service" ]]; then
      echo "inactive" > "{gui_state}"
    fi
    exit 0
    ;;
  daemon-reload)
    echo "reloaded" > "{dropin_loaded}"
    exit 0
    ;;
  enable)
    exit 0
    ;;
  restart)
    unit="${{1:-}}"
    if [[ "$unit" == "orca-serve.service" ]]; then
      echo "active" > "{serve_state}"
      if [[ -f "{restart_db_json}" && ! -f "{db_path}" ]]; then
        python3 "{init_db_py}" "{db_path}" "{restart_db_json}"
      fi
      if [[ "{str(restart_drop_overrides).lower()}" == "true" && -f "{db_path}" ]]; then
        python3 "{drop_ovr_py}" "{db_path}"
      fi
    fi
    exit 0
    ;;
  show)
    unit="${{@: -1}}"
    if [[ -f "{show_active_file}" ]]; then
      st="$(cat "{show_active_file}")"
    else
      st="$(cat "{serve_state}")"
    fi
    echo "ActiveState=$st"
    echo "MainPID={main_pid_override if main_pid_override is not None else os.getpid()}"
    if [[ -f "{show_env_file}" ]]; then
      printf 'Environment=%s\\n' "$(cat "{show_env_file}")"
    else
      dropin="{home}/.config/systemd/user/${{unit}}.d/05-orca-profile.conf"
      if [[ -f "{dropin_loaded}" && -f "$dropin" ]]; then
        env_line="$(grep '^Environment=' "$dropin" | head -n 1 | sed 's/^Environment=//')"
        echo "Environment=$env_line"
      else
        echo "Environment="
      fi
    fi
    exit 0
    ;;
esac
exit 0
"""
        (fake_bin / "systemctl").write_text(systemctl_script, encoding="utf-8")
        (fake_bin / "systemctl").chmod(0o755)

        # Stub orca-ide modeling `serve service install` activating orca-serve.service + lock!
        status_case_body = (
            status_script_override
            if status_script_override is not None
            else (
                'echo \'{"ok":true,"result":{"runtime":{"state":"ready","reachable":true},'
                '"graph":{"state":"ready"}}}\'\n    exit 0'
            )
        )
        project_setups_case_body = (
            project_setups_script_override
            if project_setups_script_override is not None
            else 'cat "$target_setups_file"\n      exit 0'
        )
        orca_bin = home / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
        orca_script = f"""#!/usr/bin/env bash
set -euo pipefail
env_flag=""
raw_args=("$@")
for ((i=0; i<${{#raw_args[@]}}; i++)); do
  if [[ "${{raw_args[$i]}}" == "--environment" && $((i + 1)) -lt ${{#raw_args[@]}} ]]; then
    env_flag="${{raw_args[$((i + 1))]}}"
  fi
done
printf '%s|%s|%s|%s|%s\\n' \\
  "${{1:-}}" "${{2:-}}" "$env_flag" "${{ORCA_ENVIRONMENT:-}}" "${{ORCA_PAIRING_CODE:-}}" \\
  >> "{orca_calls_log}"
effective_env="${{env_flag:-${{ORCA_ENVIRONMENT:-}}}}"
if [[ -z "$effective_env" && -n "${{ORCA_PAIRING_CODE:-}}" ]]; then
  effective_env="pairing-code"
fi
if [[ -z "$effective_env" ]]; then
  effective_env="local"
fi
target_setups_file="{setups_file}"
if [[ "$effective_env" != "local" ]]; then
  target_setups_file="{peer_setups_file}"
fi
case "${{1:-}}" in
  --version)
    echo "{server_ver}"
    exit 0
    ;;
  serve)
    if [[ "${{2:-}}" == "service" && "${{3:-}}" == "install" ]]; then
      printf '%s\\n' "$PATH" > "{installer_path_log}"
      mkdir -p "{home}/.config/systemd/user"
      printf '[Unit]\\nDescription=Orca Serve\\n' > "{home}/.config/systemd/user/orca-serve.service"
      # Upstream v1.4.285 serve service install enables AND starts orca-serve.service!
      echo "active" > "{serve_state}"
      printf '{{"pid":999999}}' > "{lock_path}"
      exit 0
    fi
    ;;
  status)
    {status_case_body}
    ;;
  repo)
    if [[ "${{2:-}}" == "add" ]]; then
      echo "$*" >> "{repo_add_log}"
      if [[ "{repo_add_rc}" -ne 0 ]]; then
        exit {repo_add_rc}
      fi
      if [[ "{str(repo_add_ok).lower()}" != "true" ]]; then
        echo '{{"ok":false,"error":"repo_add_rejected"}}'
        exit 0
      fi
      rpath=""
      rkind="git"
      shift 2
      while [[ $# -gt 0 ]]; do
        case "$1" in
          --environment) shift 2 ;;
          --path) rpath="$2"; shift 2 ;;
          --kind) rkind="$2"; shift 2 ;;
          *) shift ;;
        esac
      done
      python3 - "$target_setups_file" "$rpath" "$rkind" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rpath, rkind = sys.argv[2], sys.argv[3]
doc = json.loads(p.read_text(encoding="utf-8"))
new_setup = {{
    "id": "local-noesis-added",
    "hostId": "local",
    "kind": rkind or "git",
    "displayName": "noesis",
    "path": rpath,
    "worktreeBasePath": "",
}}
doc["result"]["setups"].append(new_setup)
p.write_text(json.dumps(doc), encoding="utf-8")
print(json.dumps({{"ok": True, "result": {{"setup": new_setup}}}}))
PY
      exit 0
    fi
    ;;
  project)
    if [[ "${{2:-}}" == "setups" ]]; then
      {project_setups_case_body}
    elif [[ "${{2:-}}" == "setup-update" ]]; then
      echo "$*" >> "{setup_updates_log}"
      if [[ "{setup_update_rc}" -ne 0 ]]; then
        exit {setup_update_rc}
      fi
      if [[ "{str(setup_update_noop).lower()}" == "true" ]]; then
        echo '{{"ok":true}}'
        exit 0
      fi
      shost=""
      sid=""
      wpath=""
      shift 2
      while [[ $# -gt 0 ]]; do
        case "$1" in
          --environment) shift 2 ;;
          --host) shost="$2"; shift 2 ;;
          --setup) sid="$2"; shift 2 ;;
          --worktree-base-path) wpath="$2"; shift 2 ;;
          *) shift ;;
        esac
      done
      python3 - "$target_setups_file" "$shost" "$sid" "$wpath" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
shost, sid, wpath = sys.argv[2], sys.argv[3], sys.argv[4]
doc = json.loads(p.read_text(encoding="utf-8"))
updated = None
for item in doc["result"]["setups"]:
    if item.get("id") != sid:
        continue
    item_host = str(item.get("hostId") or "local")
    if shost:
        if item_host == shost:
            item["worktreeBasePath"] = wpath
            updated = item
            break
    else:
        # Simulate real Orca ambiguity when --host is omitted: mutate first matching setup id.
        item["worktreeBasePath"] = wpath
        updated = item
        break
p.write_text(json.dumps(doc), encoding="utf-8")
print(json.dumps({{"ok": True, "result": {{"setup": updated}}}}))
PY
      exit 0
    fi
    ;;
esac
exit 0
"""
        orca_bin.write_text(orca_script, encoding="utf-8")
        orca_bin.chmod(0o755)

        if tarball_roots is not None:
            tarball_path = state_dir / "orca-server-linux-x64.tar.gz"
            installed_script = orca_script.replace(
                f'echo "{server_ver}"', f'echo "{EXPECTED_ORCA_VERSION}"', 1
            ).encode("utf-8")
            with tarfile.open(tarball_path, "w:gz") as tf:
                for root_spec in tarball_roots:
                    if root_spec.endswith(":no-bin"):
                        root_name = root_spec.removesuffix(":no-bin")
                        dir_info = tarfile.TarInfo(name=f"{root_name}/")
                        dir_info.type = tarfile.DIRTYPE
                        dir_info.mode = 0o755
                        tf.addfile(dir_info)
                        continue
                    bin_info = tarfile.TarInfo(name=f"{root_spec}/bin/orca-ide")
                    bin_info.size = len(installed_script)
                    bin_info.mode = 0o755
                    tf.addfile(bin_info, io.BytesIO(installed_script))
            (fake_bin / "curl").write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f'echo "$*" >> "{curl_log}"\n'
                'out=""\n'
                "while [[ $# -gt 0 ]]; do\n"
                '  if [[ "$1" == "-o" ]]; then out="$2"; shift 2; else shift; fi\n'
                "done\n"
                f'cp "{tarball_path}" "$out"\n',
                encoding="utf-8",
            )
            (fake_bin / "curl").chmod(0o755)
            (fake_bin / "sha256sum").write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'line="$(cat)"\n'
                f'if [[ "$line" != "{EXPECTED_ORCA_SHA256}  "* ]]; then\n'
                '  echo "unexpected sha256sum input: $line" >&2\n'
                "  exit 1\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            (fake_bin / "sha256sum").chmod(0o755)

        run_path = f"{extra_path_prefix}{fake_bin}:{os.environ.get('PATH', '')}"
        env = dict(
            os.environ,
            PATH=run_path,
            TMPDIR=str(case_dir),
            NOESIS_REMOTE_USER=os.environ.get("USER") or "sota",
            NOESIS_REMOTE_HOME=home.as_posix(),
            NOESIS_ORCA_DESKTOP_BIN=desktop_bin.as_posix(),
            NOESIS_REPO_ROOT=repo_dir.as_posix(),
            NOESIS_ORCA_STOP_WAIT_SECS="3",
            NOESIS_ORCA_READY_WAIT_SECS="3",
            NOESIS_TEST_ALLOW_TMPFS_WORKSPACES="1",
            TIER0_TAILSCALE_HOST="noesis-test.tailnet.internal",
        )
        env.pop("NOESIS_WORKSPACES_ROOT", None)
        env.pop("TIER0_WORKSPACES_DIR", None)
        if extra_env:
            env.update(extra_env)
        return {
            "env": env,
            "home": home,
            "db_path": db_path,
            "lock_path": lock_path,
            "ws_dir": ws_dir,
            "curl_log": curl_log,
            "dpkg_log": dpkg_log,
            "installer_path_log": installer_path_log,
            "setup_updates_log": setup_updates_log,
            "repo_add_log": repo_add_log,
            "setups_file": setups_file,
            "peer_setups_file": peer_setups_file,
            "orca_calls_log": orca_calls_log,
            "pgrep_args_log": pgrep_args_log,
        }

    e2e_non_auto_agents: tuple[str, ...] = (
        "aider",
        "amp",
        "ante",
        "autohand",
        "cline",
        "command-code",
        "continue",
        "copilot",
        "crush",
        "grok",
        "hermes",
        "kilo",
        "kiro",
        "mimo-code",
        "mistral-vibe",
        "muse",
        "omp",
        "openclaude",
        "opencode",
        "opencode2",
        "qoder",
        "qoder-cn",
        "rovo",
        "trae",
        "zcode",
    )

    def _run_e2e_setup(
        sb: _SetupSandbox,
        *,
        cwd: Path | None = None,
        live_rpc: bool = True,
        rpc_auth_marker: str = "tok-v14285",
        foreign_sock: bool = False,
        rt_pid_override: int | None = None,
        status_rpc_fn: object = None,
        setups_rpc_fn: object = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, object]]]:
        rpc_calls: list[dict[str, object]] = []
        profile_p = sb["home"] / ".config" / "orca"
        rt_json = profile_p / "orca-runtime.json"
        if not live_rpc:
            if rt_json.exists():
                rt_json.unlink()
            proc = subprocess.run(
                [bash, str(WSL_SETUP_SH)],
                cwd=cwd,
                env=sb["env"],
                capture_output=True,
                text=True,
                check=False,
            )
            return proc, rpc_calls

        stop_evt = threading.Event()
        rt_pid_val = rt_pid_override if rt_pid_override is not None else os.getpid()
        from contextlib import ExitStack

        with ExitStack() as stack:
            if foreign_sock:
                tmp_foreign_dir = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="orca-foreign-", dir="/tmp")  # noqa: S108
                )
                sock_path = Path(tmp_foreign_dir) / "o.sock"
            else:
                sock_path = stack.enter_context(
                    _pinned_orca_socket_ctx(profile_p, rt_pid_val, "rt-e2e-test")
                )
            with sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as srv_sock:
                srv_sock.bind(sock_path.as_posix())
                srv_sock.listen(5)
                srv_sock.settimeout(0.05)

                def _serve_e2e() -> None:
                    db_p = sb["db_path"]
                    setups_p = sb["setups_file"]
                    while not stop_evt.is_set():
                        try:
                            conn, _ = srv_sock.accept()
                        except TimeoutError:
                            continue
                        except OSError:
                            break
                        with conn:
                            data = conn.recv(65536).decode("utf-8").strip()
                            if not data:
                                continue
                            req = json.loads(data)
                            rpc_calls.append(req)
                            method_name = str(req.get("method") or "")
                            if req.get("authToken") != rpc_auth_marker:
                                resp: dict[str, object] = {
                                    "id": req.get("id"),
                                    "ok": False,
                                    "error": {"code": "UNAUTHORIZED"},
                                }
                            elif method_name == "status.get":
                                if callable(status_rpc_fn):
                                    custom_st = status_rpc_fn(req, rt_json)
                                    if isinstance(custom_st, dict) and "ok" in custom_st:
                                        resp = dict(custom_st)
                                        resp.setdefault("id", req.get("id"))
                                    else:
                                        resp = {
                                            "id": req.get("id"),
                                            "ok": True,
                                            "result": custom_st,
                                        }
                                else:
                                    resp = {
                                        "id": req.get("id"),
                                        "ok": True,
                                        "result": {
                                            "runtimeId": "rt-e2e-test",
                                            "graphStatus": "ready",
                                            "capabilities": ["browser.headless.v1"],
                                        },
                                    }
                            elif method_name == "projectHostSetup.list":
                                if callable(setups_rpc_fn):
                                    custom_su = setups_rpc_fn(req, setups_p)
                                    if isinstance(custom_su, dict) and "ok" in custom_su:
                                        resp = dict(custom_su)
                                        resp.setdefault("id", req.get("id"))
                                    else:
                                        resp = {
                                            "id": req.get("id"),
                                            "ok": True,
                                            "result": custom_su,
                                        }
                                else:
                                    s_doc = json.loads(setups_p.read_text(encoding="utf-8"))
                                    resp = {
                                        "id": req.get("id"),
                                        "ok": True,
                                        "result": s_doc.get("result", {"setups": []}),
                                    }
                            elif method_name in ("settings.get", "settings.getAgentLaunch"):
                                con_r = sqlite3.connect(f"{db_p.as_uri()}?mode=ro", uri=True)
                                try:
                                    cur_s = json.loads(
                                        con_r.execute(
                                            "SELECT payload FROM profile_state_documents "
                                            "WHERE domain='settings'"
                                        ).fetchone()[0]
                                    )
                                finally:
                                    con_r.close()
                                if req.get("method") == "settings.get":
                                    projected = dict(cur_s)
                                    if isinstance(cur_s.get("agentPermissionDefault"), str):
                                        projected["nativeChatPermissionMode"] = cur_s[
                                            "agentPermissionDefault"
                                        ]
                                    resp = {
                                        "id": req.get("id"),
                                        "ok": True,
                                        "result": {"settings": projected},
                                    }
                                else:
                                    resp = {
                                        "id": req.get("id"),
                                        "ok": True,
                                        "result": {"settings": _v14285_agent_launch_view(cur_s)},
                                    }
                            elif req.get("method") == "settings.mutateAgentLaunch":
                                choice = req.get("params", {}).get("choice")
                                con_w = sqlite3.connect(db_p)
                                try:
                                    row = con_w.execute(
                                        "SELECT payload, revision FROM profile_state_documents "
                                        "WHERE domain='settings'"
                                    ).fetchone()
                                    cur_s = json.loads(row[0])
                                    old_rev = int(row[1])
                                    if not isinstance(cur_s.get("agentPermissionDefault"), str):
                                        resp = {
                                            "id": req.get("id"),
                                            "ok": False,
                                            "error": {
                                                "code": "invalid_request",
                                                "message": (
                                                    "This host stores permissions "
                                                    "in launch arguments"
                                                ),
                                            },
                                        }
                                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                                        continue
                                    prev_def = cur_s["agentPermissionDefault"]
                                    raw_e2e_ovr = cur_s.get("agentPermissionOverrides")
                                    ovr = dict(raw_e2e_ovr) if isinstance(raw_e2e_ovr, dict) else {}
                                    if choice == "auto" and prev_def != "auto":
                                        for na in e2e_non_auto_agents:
                                            if na not in ovr:
                                                ovr[na] = prev_def
                                    cur_s["agentPermissionDefault"] = choice
                                    cur_s["agentPermissionOverrides"] = ovr
                                    cur_s["nativeChatPermissionMode"] = choice
                                    new_raw = json.dumps(cur_s, separators=(",", ":"))
                                    new_digest = hashlib.sha256(new_raw.encode("utf-8")).hexdigest()
                                    new_rev = old_rev + 1
                                    con_w.execute(
                                        "UPDATE profile_state_documents "
                                        "SET payload=?, revision=?, content_hash=? "
                                        "WHERE domain='settings'",
                                        (new_raw, new_rev, new_digest),
                                    )
                                    con_w.execute(
                                        "UPDATE profile_state_meta SET value=? "
                                        "WHERE key='revision'",
                                        (str(new_rev),),
                                    )
                                    con_w.commit()
                                finally:
                                    con_w.close()
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {"settings": _v14285_agent_launch_view(cur_s)},
                                }
                            else:
                                resp = {
                                    "id": req.get("id"),
                                    "ok": False,
                                    "error": {"code": "UNKNOWN_METHOD"},
                                }
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

                rt_json.write_text(
                    json.dumps(
                        {
                            "runtimeId": "rt-e2e-test",
                            "pid": rt_pid_val,
                            "transports": [{"kind": "unix", "endpoint": sock_path.as_posix()}],
                            "authToken": rpc_auth_marker,
                        }
                    ),
                    encoding="utf-8",
                )
                t_rpc = threading.Thread(target=_serve_e2e, daemon=True)
                t_rpc.start()
                try:
                    proc = subprocess.run(
                        [bash, str(WSL_SETUP_SH)],
                        cwd=cwd,
                        env=sb["env"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                finally:
                    stop_evt.set()
                    srv_sock.close()
                    t_rpc.join(timeout=2.0)
        return proc, rpc_calls

    return _build_env, _create_db, _run_e2e_setup


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0, reason="requires an unprivileged Linux user"
)
@pytest.mark.parametrize(
    "case",
    ["inaccessible", "first-init", "existing", "cleanup-success", "cleanup-exit", "cleanup-extra"],
)
def test_wsl_setup_override_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    build_env, create_db, run_setup = _wsl_setup_e2e_helpers()
    monkeypatch.chdir(tmp_path)
    snapshot_tmp = tmp_path / "tmp"
    snapshot_tmp.mkdir()
    settings = {
        "workspaceDir": str(tmp_path / "home" / "workspaces"),
        "agentPermissionDefault": "full-access",
        "nativeChatPermissionMode": "full-access",
        "agentPermissionOverrides": {"codex": "ask"},
    }
    # This short spelling keeps even a long pytest tmp_path's Unix socket in the
    # case directory. Both the mock listener and the setup process run there.
    home = Path("/proc/self/cwd/home")
    sandbox = build_env(
        tmp_path,
        create_db_on_restart_payload=settings if case == "first-init" else None,
        extra_env={
            "NOESIS_REMOTE_USER": "noesis-target-sim",
            "NOESIS_REMOTE_HOME": str(home),
            "NOESIS_ORCA_READY_WAIT_SECS": "1",
            "TMPDIR": str(snapshot_tmp),
            "FIXTURE_ROOT": str(tmp_path),
            "FIXTURE_ROLE": "caller",
            "FIXTURE_CASE": case,
        },
    )
    sandbox["home"] = home
    fake_bin = tmp_path / "stub-bin"
    (fake_bin / "sudo").write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == -u && "$2" == noesis-target-sim && "$3" == -H ]]; then\n'
        '  shift 3\n  export FIXTURE_ROLE=target\n  exec "$@"\n'
        "fi\nexit 0\n",
        encoding="utf-8",
    )
    # Model only the two single-path removal operations. Record every call,
    # including frozen recursive cleanup, before refusing unsupported arguments.
    rm_recorder = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

root = Path(os.environ["FIXTURE_ROOT"])
command = Path(sys.argv[0]).name
args = sys.argv[1:]
path = Path(args[-1]).absolute()
with (root / "removals.jsonl").open("a") as log:
    log.write(json.dumps([os.environ["FIXTURE_ROLE"], command, args[:-1], str(path)]) + "\\n")
if not path.resolve().is_relative_to(root) or os.geteuid() == 0:
    sys.exit(2)
if command == "rm" and args[:-1] == ["-rf"]:
    pass  # Record frozen cleanup without performing it.
elif command == "rm" and args[:-1] in (["-f"], ["-f", "--"]):
    path.unlink(missing_ok=True)
elif command == "rmdir" and args[:-1] == ["--"]:
    path.rmdir()
else:
    sys.exit(2)
"""
    for command in ("rm", "rmdir"):
        recorder = fake_bin / command
        recorder.write_text(rm_recorder, encoding="utf-8")
        recorder.chmod(0o755)

    service = fake_bin / "systemctl"
    service.rename(fake_bin / "mock-service")
    service.write_text(
        "#!/bin/bash\nset -eu\n"
        'if [[ "$1 $2" == "--user restart" ]]; then\n'
        '  echo "$FIXTURE_ROLE" >> "$FIXTURE_ROOT/restarts"\n'
        '  for file in "$TMPDIR"/noesis-orca-overrides.*/overrides.json; do\n'
        '    cat "$file" >> "$FIXTURE_ROOT/markers"\n'
        '    if [[ "$FIXTURE_CASE" == cleanup-extra ]]; then touch "$(dirname "$file")/keep"; fi\n'
        "  done\n"
        'fi\nexec "$(dirname "$0")/mock-service" "$@"\n',
        encoding="utf-8",
    )
    service.chmod(0o755)

    db = sandbox["db_path"]
    if case != "first-init":
        create_db(db, settings)
    if case == "inaccessible":
        original = db.stat()
        original_bytes = db.read_bytes()
        db.parent.chmod(0o600)
    try:
        if case == "inaccessible":
            with pytest.raises(PermissionError) as denied:
                db.stat()
        result, calls = run_setup(sandbox, live_rpc=case != "cleanup-exit")
    finally:
        if case == "inaccessible":
            db.parent.chmod(0o700)

    restart_log = tmp_path / "restarts"
    restarts = restart_log.read_text().splitlines() if restart_log.exists() else []
    markers = tmp_path / "markers"
    if case == "inaccessible":
        assert restarts == [], "inaccessible DB reached the mock restart"
        assert calls == []
        assert not markers.exists()
        assert result.returncode == 2 and "FAIL-CLOSED" in result.stderr
        assert f"errno={denied.value.errno}" in result.stderr
        assert "REMOTE HOST READY" not in result.stdout
        assert os.path.samestat(original, db.stat())
        assert db.read_bytes() == original_bytes
        return

    assert restarts == ["target"], result.stderr
    marker = json.loads(markers.read_text())
    expected_marker = (
        {"state": "first_init"}
        if case == "first-init"
        else {"state": "existing", "overrides": {"codex": "ask"}}
    )
    assert marker == expected_marker
    if case == "cleanup-exit":
        assert result.returncode == 2 and "FAIL-CLOSED" in result.stderr
        assert "REMOTE HOST READY" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert "REMOTE HOST READY" in result.stdout
    if case in {"first-init", "existing"}:
        return

    removals = [json.loads(line) for line in (tmp_path / "removals.jsonl").read_text().splitlines()]
    snapshot_ops = [row for row in removals if "noesis-orca-overrides." in row[3]]
    assert snapshot_ops, removals
    directory = Path(snapshot_ops[-1][3])
    assert snapshot_ops == [
        ["target", "rm", ["-f", "--"], str(directory / "overrides.json")],
        ["target", "rmdir", ["--"], str(directory)],
    ]
    assert directory.parent == snapshot_tmp
    if case == "cleanup-extra":
        assert list(directory.iterdir()) == [directory / "keep"]
        assert "override snapshot directory left in place" in result.stderr
    else:
        assert not directory.exists()


def test_wsl_setup_e2e_ordering_guards_rpc_readback_and_path_sanitization(
    tmp_path: Path,
) -> None:
    """End-to-end regressions for P1-1..P1-4, P2-1..P2-3, P2-5, and P2-6 on setup script."""
    if os.name == "nt":
        return
    import socket as sock_mod

    bash = shutil.which("bash")
    assert bash is not None
    _build_env, _create_db, _run_e2e_setup = _wsl_setup_e2e_helpers()

    # --- [P1-1] + [P2-3] + [P2-5]: serve service install activates unit + stale workspaceDir +
    # relative/tmp PATH sanitization + canonical-only project update ---
    c1 = _build_env(
        tmp_path / "case1",
        extra_path_prefix="relative/bin:/tmp/foo/stub-bin:",  # noqa: S108
    )
    _create_db(
        c1["db_path"],
        {"workspaceDir": "/mnt/z/workspaces", "agentPermissionDefault": "ask"},
    )
    r1, _ = _run_e2e_setup(c1)
    assert r1.returncode == 0, f"stderr={r1.stderr}\nstdout={r1.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r1.stdout
    assert not Path(c1["lock_path"]).exists(), "orcad.lock must be released after convergence"

    con1 = sqlite3.connect(f"file:{c1['db_path']}?mode=ro", uri=True)
    try:
        settings1 = json.loads(
            con1.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()[0]
        )
    finally:
        con1.close()
    assert settings1["workspaceDir"] == os.path.realpath(c1["ws_dir"])
    assert settings1["agentPermissionDefault"] == "full-access"

    # Verify [P2-5]: neither relative/bin nor /tmp/foo/stub-bin reached the installer PATH.
    seen_installer_path = Path(c1["installer_path_log"]).read_text(encoding="utf-8").strip()
    installer_segs = seen_installer_path.split(":")
    assert all(seg.startswith("/") for seg in installer_segs), installer_segs
    assert "relative/bin" not in installer_segs
    assert "/tmp/foo/stub-bin" not in installer_segs  # noqa: S108

    # Verify [P2-3]: ONLY canonical local Noesis setup was updated (unrelated & remote untouched).
    updated_setups = json.loads(Path(c1["setups_file"]).read_text(encoding="utf-8"))["result"][
        "setups"
    ]
    by_id = {item["id"]: item["worktreeBasePath"] for item in updated_setups}
    assert by_id["local-noesis"] == os.path.realpath(c1["ws_dir"])
    assert by_id["unrelated-proj"] == "/mnt/z/other-workspaces"
    assert by_id["remote-noesis"] == "/mnt/z/remote-workspaces"

    # --- [P1-2] + [P2-6]: Crossed service guards (ALL 4 combos + broken systemctl + pin + "0") ---
    guard_cases = [
        ("srv-active-srv-replace", "1.4.281", EXPECTED_ORCA_VERSION, True, False, False),
        ("gui-active-gui-replace", EXPECTED_ORCA_VERSION, "1.4.281", False, True, False),
        ("gui-active-srv-replace", "1.4.281", EXPECTED_ORCA_VERSION, False, True, False),
        ("srv-active-gui-replace", EXPECTED_ORCA_VERSION, "1.4.281", True, False, False),
        ("systemctl-broken-srv-replace", "1.4.281", EXPECTED_ORCA_VERSION, False, False, True),
        (
            "ver-pin-plus-zero-rejected",
            f"{EXPECTED_ORCA_VERSION}0",
            EXPECTED_ORCA_VERSION,
            True,
            False,
            False,
        ),
    ]
    for label, s_ver, d_ver, s_act, g_act, s_broken in guard_cases:
        cg = _build_env(
            tmp_path / label,
            server_ver=s_ver,
            deb_ver=d_ver,
            serve_active=s_act,
            gui_active=g_act,
            systemctl_broken=s_broken,
        )
        rg = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=cg["env"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rg.returncode == 2, f"{label}: rc={rg.returncode} stderr={rg.stderr}"
        assert "FAIL-CLOSED" in rg.stderr, label
        assert not Path(cg["curl_log"]).exists(), f"{label}: curl must not run before guard"
        assert not Path(cg["dpkg_log"]).exists(), f"{label}: dpkg must not run before guard"

    # --- [P1-3]: Live v1.4.285 transports-shaped orca-runtime.json RPC mutates ask->full-access ---
    c3 = _build_env(
        tmp_path / "case3-rpc",
        create_db_on_restart_payload={
            "workspaceDir": os.path.realpath(tmp_path / "case3-rpc" / "home" / "workspaces"),
            "agentPermissionDefault": "ask",
        },
    )
    r3, rpc_calls = _run_e2e_setup(c3)

    assert r3.returncode == 0, f"stderr={r3.stderr}\nstdout={r3.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r3.stdout
    assert any(call.get("method") == "settings.mutateAgentLaunch" for call in rpc_calls), rpc_calls
    con3 = sqlite3.connect(f"file:{c3['db_path']}?mode=ro", uri=True)
    try:
        settings3 = json.loads(
            con3.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()[0]
        )
    finally:
        con3.close()
    assert settings3["agentPermissionDefault"] == "full-access"

    # --- [P1-4a]: Missing profile-state.db -> FAIL CLOSED (no REMOTE HOST READY) ---
    c4a = _build_env(tmp_path / "case4a-missing-db")
    r4a, _ = _run_e2e_setup(c4a)
    assert r4a.returncode != 0
    assert "REMOTE HOST READY" not in r4a.stdout
    assert "FAIL-CLOSED" in r4a.stderr

    # --- [P1-4b]: Failing project setup-update (exit 43) -> FAIL CLOSED (no REMOTE HOST READY) ---
    c4b = _build_env(tmp_path / "case4b-setup-update-43", setup_update_rc=43)
    _create_db(
        c4b["db_path"],
        {
            "workspaceDir": os.path.realpath(c4b["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r4b, _ = _run_e2e_setup(c4b)
    assert r4b.returncode == 43
    assert "REMOTE HOST READY" not in r4b.stdout
    assert "FAIL-CLOSED" in r4b.stderr

    # --- [R3 P1-1]: Valid local hostId="local" setups with kind="git" AND kind="folder" ---
    for repo_kind in ("git", "folder"):
        case_dir = tmp_path / f"r3-p1-1-kind-{repo_kind}"
        repo_path = (case_dir / "repo-noesis").as_posix()
        ck = _build_env(
            case_dir,
            custom_setups=[
                {
                    "id": f"local-noesis-{repo_kind}",
                    "hostId": "local",
                    "kind": repo_kind,
                    "path": repo_path,
                    "worktreeBasePath": "/mnt/z/workspaces",
                },
                {
                    "id": f"ssh-noesis-{repo_kind}",
                    "hostId": "ssh:mac",
                    "kind": repo_kind,
                    "path": repo_path,
                    "worktreeBasePath": "/mnt/z/ssh-untouched",
                },
            ],
        )
        _create_db(
            ck["db_path"],
            {
                "workspaceDir": os.path.realpath(ck["ws_dir"]),
                "agentPermissionDefault": "full-access",
            },
        )
        rk, _ = _run_e2e_setup(ck)
        assert rk.returncode == 0, f"{repo_kind}: stderr={rk.stderr}\nstdout={rk.stdout}"
        assert "NOESIS WSL2 REMOTE HOST READY" in rk.stdout
        setups_after = json.loads(Path(ck["setups_file"]).read_text(encoding="utf-8"))["result"][
            "setups"
        ]
        by_pair = {(item["hostId"], item["id"]): item["worktreeBasePath"] for item in setups_after}
        assert by_pair[("local", f"local-noesis-{repo_kind}")] == os.path.realpath(ck["ws_dir"])
        assert by_pair[("ssh:mac", f"ssh-noesis-{repo_kind}")] == "/mnt/z/ssh-untouched"

    # --- [R3 P1-2]: Duplicate setup ID "twinned" (ssh first, local second) updates ONLY local ---
    case_twin = tmp_path / "r3-p1-2-twinned"
    twin_repo = (case_twin / "repo-noesis").as_posix()
    ct = _build_env(
        case_twin,
        custom_setups=[
            {
                "id": "twinned",
                "hostId": "ssh:mac",
                "kind": "git",
                "path": twin_repo,
                "worktreeBasePath": "/mnt/z/ssh-untouched",
            },
            {
                "id": "twinned",
                "hostId": "local",
                "kind": "git",
                "path": twin_repo,
                "worktreeBasePath": "/mnt/z/workspaces",
            },
        ],
    )
    _create_db(
        ct["db_path"],
        {
            "workspaceDir": os.path.realpath(ct["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    rt, _ = _run_e2e_setup(ct)
    assert rt.returncode == 0, f"twinned: stderr={rt.stderr}\nstdout={rt.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in rt.stdout
    update_log_txt = Path(ct["setup_updates_log"]).read_text(encoding="utf-8")
    assert "--host local --setup twinned" in update_log_txt, update_log_txt
    twin_after = json.loads(Path(ct["setups_file"]).read_text(encoding="utf-8"))["result"]["setups"]
    twin_by_host = {item["hostId"]: item["worktreeBasePath"] for item in twin_after}
    assert twin_by_host["local"] == os.path.realpath(ct["ws_dir"])
    assert twin_by_host["ssh:mac"] == "/mnt/z/ssh-untouched"

    # --- [R3 P1-3]: pgrep exit 2 & 3 abort BOTH server & desktop replacements BEFORE download ---
    pgrep_cases = [
        ("srv-replace-pgrep-2", "1.4.281", EXPECTED_ORCA_VERSION, 2),
        ("srv-replace-pgrep-3", "1.4.281", EXPECTED_ORCA_VERSION, 3),
        ("deb-replace-pgrep-2", EXPECTED_ORCA_VERSION, "1.4.281", 2),
        ("deb-replace-pgrep-3", EXPECTED_ORCA_VERSION, "1.4.281", 3),
    ]
    for label, s_ver, d_ver, p_rc in pgrep_cases:
        cp = _build_env(
            tmp_path / f"r3-p1-3-{label}",
            server_ver=s_ver,
            deb_ver=d_ver,
            pgrep_rc=p_rc,
        )
        rp = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=cp["env"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rp.returncode == 2, f"{label}: rc={rp.returncode} stderr={rp.stderr}"
        assert "FAIL-CLOSED" in rp.stderr, label
        assert not Path(cp["curl_log"]).exists(), f"{label}: curl must not run when pgrep exits"
        assert not Path(cp["dpkg_log"]).exists(), f"{label}: dpkg must not run when pgrep exits"

    # --- [R3 P1-5] + [R3 P2-2]: Prefix-match ORCA_USER_DATA_PATH=.../.config/orca-wsl-gui
    # rejected (exit 2) AND unrelated env markers NEVER leaked in stderr on either failure ---
    c_prefix = _build_env(
        tmp_path / "r3-p1-5-prefix-profile",
        show_env_override=(
            "UNRELATED_OPERATOR_SECRET=do-not-leak-999 "
            f"ORCA_USER_DATA_PATH={(tmp_path / 'r3-p1-5-prefix-profile' / 'home').as_posix()}"
            "/.config/orca-wsl-gui"
        ),
    )
    _create_db(
        c_prefix["db_path"],
        {
            "workspaceDir": os.path.realpath(c_prefix["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_prefix = subprocess.run(
        [bash, str(WSL_SETUP_SH)],
        env=c_prefix["env"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_prefix.returncode == 2, f"rc={r_prefix.returncode} stderr={r_prefix.stderr}"
    assert "FAIL-CLOSED" in r_prefix.stderr
    assert "REMOTE HOST READY" not in r_prefix.stdout
    assert "UNRELATED_OPERATOR_SECRET" not in r_prefix.stderr
    assert "do-not-leak-999" not in r_prefix.stderr
    assert "UNRELATED_OPERATOR_SECRET" not in r_prefix.stdout

    c_inactive = _build_env(
        tmp_path / "r3-p2-2-inactive-no-env-dump",
        show_active_state_override="failed",
        show_env_override=(
            "UNRELATED_OPERATOR_SECRET=do-not-leak-888 "
            f"ORCA_USER_DATA_PATH={(tmp_path / 'r3-p2-2-inactive-no-env-dump' / 'home').as_posix()}"
            "/.config/orca"
        ),
    )
    _create_db(
        c_inactive["db_path"],
        {
            "workspaceDir": os.path.realpath(c_inactive["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_inactive = subprocess.run(
        [bash, str(WSL_SETUP_SH)],
        env=c_inactive["env"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_inactive.returncode == 2, f"rc={r_inactive.returncode} stderr={r_inactive.stderr}"
    assert "FAIL-CLOSED" in r_inactive.stderr
    assert "ActiveState=failed" in r_inactive.stderr
    assert "UNRELATED_OPERATOR_SECRET" not in r_inactive.stderr
    assert "do-not-leak-888" not in r_inactive.stderr
    assert "UNRELATED_OPERATOR_SECRET" not in r_inactive.stdout

    # --- [R3 P2-1]: Relative stored "workspaces" repaired when mutable, rejected on readback ---
    case_rel_repair = tmp_path / "r3-p2-1-relative-repair"
    rel_repo = (case_rel_repair / "repo-noesis").as_posix()
    c_rel_ok = _build_env(
        case_rel_repair,
        custom_setups=[
            {
                "id": "local-rel",
                "hostId": "local",
                "kind": "git",
                "path": rel_repo,
                "worktreeBasePath": "workspaces",
            }
        ],
    )
    _create_db(
        c_rel_ok["db_path"],
        {"workspaceDir": "workspaces", "agentPermissionDefault": "full-access"},
    )
    # Run from cwd=home so naive os.path.realpath("workspaces") would falsely match home/workspaces!
    r_rel_ok, _ = _run_e2e_setup(c_rel_ok, cwd=c_rel_ok["home"])
    assert r_rel_ok.returncode == 0, f"stderr={r_rel_ok.stderr}\nstdout={r_rel_ok.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r_rel_ok.stdout
    con_rel = sqlite3.connect(f"file:{c_rel_ok['db_path']}?mode=ro", uri=True)
    try:
        rel_settings = json.loads(
            con_rel.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()[0]
        )
    finally:
        con_rel.close()
    assert rel_settings["workspaceDir"] == os.path.realpath(c_rel_ok["ws_dir"])
    rel_setups_after = json.loads(Path(c_rel_ok["setups_file"]).read_text(encoding="utf-8"))[
        "result"
    ]["setups"]
    assert rel_setups_after[0]["worktreeBasePath"] == os.path.realpath(c_rel_ok["ws_dir"])

    # Readback MUST reject relative workspaceDir in DB even when cwd=home.
    c_rel_db_rej = _build_env(
        tmp_path / "r3-p2-1-relative-db-readback",
        create_db_on_restart_payload={
            "workspaceDir": "workspaces",
            "agentPermissionDefault": "full-access",
        },
    )
    r_rel_db_rej, _ = _run_e2e_setup(c_rel_db_rej, cwd=c_rel_db_rej["home"])
    assert r_rel_db_rej.returncode == 2
    assert "FAIL-CLOSED" in r_rel_db_rej.stderr
    assert "REMOTE HOST READY" not in r_rel_db_rej.stdout

    # Readback MUST reject relative worktreeBasePath in project setups even when cwd=home.
    case_rel_setup_rej = tmp_path / "r3-p2-1-relative-setup-readback"
    c_rel_setup_rej = _build_env(
        case_rel_setup_rej,
        setup_update_noop=True,
        custom_setups=[
            {
                "id": "local-rel-stuck",
                "hostId": "local",
                "kind": "git",
                "path": (case_rel_setup_rej / "repo-noesis").as_posix(),
                "worktreeBasePath": "workspaces",
            }
        ],
    )
    _create_db(
        c_rel_setup_rej["db_path"],
        {
            "workspaceDir": os.path.realpath(c_rel_setup_rej["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_rel_setup_rej, _ = _run_e2e_setup(c_rel_setup_rej, cwd=c_rel_setup_rej["home"])
    assert r_rel_setup_rej.returncode == 2
    assert "FAIL-CLOSED" in r_rel_setup_rej.stderr
    assert "REMOTE HOST READY" not in r_rel_setup_rej.stdout

    # --- [R3 P1-4 E2E]: Incompatible DBs (missing content_hash, 2-col table) exit 2 unmodified ---
    for schema_label, create_sql, insert_sql in (
        (
            "missing-content-hash",
            (
                "PRAGMA user_version = 3;"
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL);"
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL);"
                "INSERT INTO profile_state_meta VALUES ('profile_id', 'local-default');"
                "INSERT INTO profile_state_meta VALUES ('revision', '1');"
            ),
            "INSERT INTO profile_state_documents VALUES ('settings', ?, 1, 1, 1700000000000)",
        ),
        (
            "two-col-settings",
            "CREATE TABLE profile_state_documents (domain TEXT PRIMARY KEY, payload TEXT);",
            "INSERT INTO profile_state_documents VALUES ('settings', ?)",
        ),
    ):
        c_bad = _build_env(tmp_path / f"r3-p1-4-e2e-{schema_label}")
        bad_payload = json.dumps(
            {"workspaceDir": "/mnt/z/workspaces", "agentPermissionDefault": "ask"},
            separators=(",", ":"),
        )
        con_bad = sqlite3.connect(c_bad["db_path"])
        try:
            con_bad.executescript(create_sql)
            con_bad.execute(insert_sql, (bad_payload,))
            con_bad.commit()
        finally:
            con_bad.close()
        before_bytes = c_bad["db_path"].read_bytes()
        r_bad = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=c_bad["env"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode == 2, f"{schema_label}: rc={r_bad.returncode} stderr={r_bad.stderr}"
        assert "FAIL-CLOSED" in r_bad.stderr
        assert "REMOTE HOST READY" not in r_bad.stdout
        assert c_bad["db_path"].read_bytes() == before_bytes, f"{schema_label}: DB was modified!"

    # --- [R4 P1-1]: Setup pins --environment local & strips ORCA_ENVIRONMENT/ORCA_PAIRING_CODE ---
    # Subcase A: local is stale while paired peer has distinct inventory -> updates local ONLY,
    # leaves paired peer completely untouched, and strips env vars on every local Orca CLI call.
    case_peer_iso = tmp_path / "r4-p1-1-peer-isolation"
    peer_iso_repo = (case_peer_iso / "repo-noesis").as_posix()
    c_peer_iso = _build_env(
        case_peer_iso,
        custom_setups=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "kind": "git",
                "path": peer_iso_repo,
                "worktreeBasePath": "/mnt/z/workspaces",
            }
        ],
        peer_setups=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "kind": "git",
                "path": peer_iso_repo,
                "worktreeBasePath": "/mnt/z/peer-untouched",
            }
        ],
        extra_env={
            "ORCA_ENVIRONMENT": "test-peer",
            "ORCA_PAIRING_CODE": "orca://pair?token=test-peer-token",
        },
    )
    _create_db(
        c_peer_iso["db_path"],
        {
            "workspaceDir": os.path.realpath(c_peer_iso["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    peer_bytes_before = c_peer_iso["peer_setups_file"].read_bytes()
    r_peer_iso, _ = _run_e2e_setup(c_peer_iso)
    assert r_peer_iso.returncode == 0, f"stderr={r_peer_iso.stderr}\nstdout={r_peer_iso.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r_peer_iso.stdout
    local_after = json.loads(c_peer_iso["setups_file"].read_text(encoding="utf-8"))["result"][
        "setups"
    ]
    assert local_after[0]["worktreeBasePath"] == os.path.realpath(c_peer_iso["ws_dir"])
    assert c_peer_iso["peer_setups_file"].read_bytes() == peer_bytes_before
    peer_update_log = c_peer_iso["setup_updates_log"].read_text(encoding="utf-8")
    assert "--environment local --host local --setup local-noesis" in peer_update_log, (
        peer_update_log
    )
    orca_calls = c_peer_iso["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert orca_calls, "expected logged orca calls"
    assert not any(row.startswith(("status|", "project|setups|")) for row in orca_calls), (
        f"setup must use verified RPC instead of CLI status/project setups: {orca_calls}"
    )
    for call_row in orca_calls:
        cmd1, cmd2, env_flag, env_var, pair_var = call_row.split("|")
        assert env_var == "", f"ORCA_ENVIRONMENT leaked into {call_row}"
        assert pair_var == "", f"ORCA_PAIRING_CODE leaked into {call_row}"
        if cmd1 == "status" or (cmd1 == "project" and cmd2 in ("setups", "setup-update")):
            assert env_flag == "local", f"expected --environment local on {call_row}"

    # Subcase B: paired peer is ALREADY converged while local remains stale (setup-update no-op)
    # -> setup MUST fail closed (exit 2) rather than reading converged peer inventory.
    case_peer_mask = tmp_path / "r4-p1-1-peer-cannot-mask-stale-local"
    peer_mask_repo = (case_peer_mask / "repo-noesis").as_posix()
    peer_mask_ws = os.path.realpath(case_peer_mask / "home" / "workspaces")
    c_peer_mask = _build_env(
        case_peer_mask,
        setup_update_noop=True,
        custom_setups=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "kind": "git",
                "path": peer_mask_repo,
                "worktreeBasePath": "/mnt/z/workspaces",
            }
        ],
        peer_setups=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "kind": "git",
                "path": peer_mask_repo,
                "worktreeBasePath": peer_mask_ws,
            }
        ],
        extra_env={
            "ORCA_ENVIRONMENT": "test-peer",
            "ORCA_PAIRING_CODE": "orca://pair?token=test-peer-token",
        },
    )
    _create_db(
        c_peer_mask["db_path"],
        {
            "workspaceDir": os.path.realpath(c_peer_mask["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_peer_mask, _ = _run_e2e_setup(c_peer_mask)
    assert r_peer_mask.returncode == 2, f"rc={r_peer_mask.returncode} stderr={r_peer_mask.stderr}"
    assert "FAIL-CLOSED" in r_peer_mask.stderr
    assert "REMOTE HOST READY" not in r_peer_mask.stdout

    # --- [R4 P1-2]: Preserve raw pgrep exit status — ONLY raw exit 1 proceeds to download ---
    # BOTH server and desktop replacement paths MUST abort fail-closed (exit 2, zero downloads)
    # when pgrep prints $$ ($PPID of setup shell) and exits 0, or prints an external PID and
    # exits 0; ONLY raw pgrep exit 1 proceeds to curl download.
    r4_pgrep_stop_cases = [
        ("srv-self-pid-exit0", "1.4.281", EXPECTED_ORCA_VERSION, 'printf "%s\\n" "$PPID"\nexit 0'),
        ("deb-self-pid-exit0", EXPECTED_ORCA_VERSION, "1.4.281", 'printf "%s\\n" "$PPID"\nexit 0'),
        ("srv-ext-pid-exit0", "1.4.281", EXPECTED_ORCA_VERSION, "printf '424242\\n'\nexit 0"),
        ("deb-ext-pid-exit0", EXPECTED_ORCA_VERSION, "1.4.281", "printf '424242\\n'\nexit 0"),
    ]
    for label, s_ver, d_ver, p_script in r4_pgrep_stop_cases:
        cp0 = _build_env(
            tmp_path / f"r4-p1-2-{label}",
            server_ver=s_ver,
            deb_ver=d_ver,
            pgrep_script_override=p_script,
        )
        rp0 = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=cp0["env"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rp0.returncode == 2, f"{label}: rc={rp0.returncode} stderr={rp0.stderr}"
        assert "FAIL-CLOSED" in rp0.stderr, label
        assert not cp0["curl_log"].exists(), f"{label}: curl must not run when pgrep exits 0"
        assert not cp0["dpkg_log"].exists(), f"{label}: dpkg must not run when pgrep exits 0"
        pgrep_invocations = cp0["pgrep_args_log"].read_text(encoding="utf-8")
        assert "-f [/" in pgrep_invocations or "-f [o]" in pgrep_invocations, (
            f"{label}: expected bracketed ERE probe pattern, got: {pgrep_invocations}"
        )

    # Confirm raw pgrep exit 1 DOES proceed past guard to download on BOTH server & desktop paths.
    for label, s_ver, d_ver in (
        ("srv-raw-exit1-proceeds", "1.4.281", EXPECTED_ORCA_VERSION),
        ("deb-raw-exit1-proceeds", EXPECTED_ORCA_VERSION, "1.4.281"),
    ):
        cp1 = _build_env(
            tmp_path / f"r4-p1-2-{label}",
            server_ver=s_ver,
            deb_ver=d_ver,
            pgrep_rc=1,
        )
        rp1 = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=cp1["env"],
            capture_output=True,
            text=True,
            check=False,
        )
        # Stub curl logs the download invocation and exits 99 -> proves guard allowed download!
        assert rp1.returncode == 99, f"{label}: rc={rp1.returncode} stderr={rp1.stderr}"
        assert cp1["curl_log"].exists(), f"{label}: curl should have been invoked on pgrep exit 1"

    # --- [Item #57 Cutover Bug #1]: Versioned tarball root installs cleanly; ambiguous/missing
    # tarballs fail closed without clobbering the existing installation ---
    c_tar_ok = _build_env(
        tmp_path / "item57-bug1-versioned-tarball",
        server_ver="1.4.281",
        tarball_roots=(f"orca-server-{EXPECTED_ORCA_VERSION}-linux-x64",),
    )
    _create_db(
        c_tar_ok["db_path"],
        {
            "workspaceDir": os.path.realpath(c_tar_ok["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_tar_ok, _ = _run_e2e_setup(c_tar_ok)
    assert r_tar_ok.returncode == 0, f"stderr={r_tar_ok.stderr}\nstdout={r_tar_ok.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r_tar_ok.stdout
    assert c_tar_ok["curl_log"].exists(), "expected tarball download to run"
    installed_bin = c_tar_ok["home"] / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
    installed_symlink = c_tar_ok["home"] / ".local" / "bin" / "orca-ide"
    assert installed_bin.is_file() and os.access(installed_bin, os.X_OK)
    assert installed_symlink.is_symlink()
    assert installed_symlink.resolve() == installed_bin.resolve()

    for amb_label, amb_roots in (
        (
            "two-glob-dirs",
            ("orca-server-1.4.284-linux-x64", "orca-server-1.4.286-linux-x64"),
        ),
        (
            "versioned-plus-extra-dir",
            (f"orca-server-{EXPECTED_ORCA_VERSION}-linux-x64", "orca-server-1.4.286-linux-x64"),
        ),
    ):
        c_tar_amb = _build_env(
            tmp_path / f"item57-bug1-ambiguous-{amb_label}",
            server_ver="1.4.281",
            tarball_roots=amb_roots,
        )
        sentinel_file = c_tar_amb["home"] / ".local" / "opt" / "orca-server" / "sentinel.txt"
        sentinel_file.write_text("keep-existing", encoding="utf-8")
        r_tar_amb = subprocess.run(
            [bash, str(WSL_SETUP_SH)],
            env=c_tar_amb["env"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_tar_amb.returncode == 2, (
            f"{amb_label}: rc={r_tar_amb.returncode} {r_tar_amb.stderr}"
        )
        assert "FAIL-CLOSED" in r_tar_amb.stderr
        assert "ambiguous" in r_tar_amb.stderr
        assert "REMOTE HOST READY" not in r_tar_amb.stdout
        assert sentinel_file.read_text(encoding="utf-8") == "keep-existing"

    c_tar_missing = _build_env(
        tmp_path / "item57-bug1-missing-binary",
        server_ver="1.4.281",
        tarball_roots=(f"orca-server-{EXPECTED_ORCA_VERSION}-linux-x64:no-bin",),
    )
    missing_sentinel = c_tar_missing["home"] / ".local" / "opt" / "orca-server" / "sentinel.txt"
    missing_sentinel.write_text("keep-existing", encoding="utf-8")
    r_tar_missing = subprocess.run(
        [bash, str(WSL_SETUP_SH)],
        env=c_tar_missing["env"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_tar_missing.returncode == 1, f"rc={r_tar_missing.returncode} {r_tar_missing.stderr}"
    assert "FAIL-CLOSED: expected Orca binary missing after extraction" in r_tar_missing.stderr
    assert "REMOTE HOST READY" not in r_tar_missing.stdout
    assert missing_sentinel.read_text(encoding="utf-8") == "keep-existing"

    # --- [Item #57 Cutover Bug #2 + R6 P1-1]: Post-start readiness wait retries direct
    # SO_PEERCRED-verified Unix-socket RPCs (status.get + projectHostSetup.list) until ready ---
    ready_dir = tmp_path / "item57-bug2-readiness-retry"
    status_attempts = [0]

    def _retry_status_rpc(_req: dict[str, object], _rt_p: Path) -> dict[str, object]:
        status_attempts[0] += 1
        if status_attempts[0] == 1:
            return {"runtimeId": "rt-e2e-test", "graphStatus": "starting"}
        return {
            "runtimeId": "rt-e2e-test",
            "graphStatus": "ready",
            "capabilities": ["browser.headless.v1"],
        }

    def _retry_setups_rpc(_req: dict[str, object], setups_p: Path) -> dict[str, object]:
        if status_attempts[0] < 2:
            return {"ok": False, "error": {"code": "runtime_unavailable"}}
        s_doc = json.loads(setups_p.read_text(encoding="utf-8"))
        res = s_doc.get("result")
        return dict(res) if isinstance(res, dict) else {"setups": []}

    c_ready = _build_env(
        ready_dir,
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "5"},
    )
    _create_db(
        c_ready["db_path"],
        {
            "workspaceDir": os.path.realpath(c_ready["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_ready, ready_calls = _run_e2e_setup(
        c_ready,
        status_rpc_fn=_retry_status_rpc,
        setups_rpc_fn=_retry_setups_rpc,
    )
    assert r_ready.returncode == 0, f"stderr={r_ready.stderr}\nstdout={r_ready.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r_ready.stdout
    assert status_attempts[0] == 2
    assert [c["method"] for c in ready_calls][:3] == [
        "status.get",
        "status.get",
        "projectHostSetup.list",
    ], ready_calls
    ready_setups_after = json.loads(c_ready["setups_file"].read_text(encoding="utf-8"))["result"][
        "setups"
    ]
    ready_by_id = {item["id"]: item["worktreeBasePath"] for item in ready_setups_after}
    assert ready_by_id["local-noesis"] == os.path.realpath(c_ready["ws_dir"])

    # Also verify Gate 2 independently: status.get reports ready on attempt 1, but
    # projectHostSetup.list fails on attempt 1 and succeeds on attempt 2 -> setup retries cleanly.
    ready2_dir = tmp_path / "item57-bug2-setups-gate-retry"
    setups_attempts = [0]

    def _gate2_setups_rpc(_req: dict[str, object], setups_p: Path) -> dict[str, object]:
        setups_attempts[0] += 1
        if setups_attempts[0] == 1:
            return {"ok": False, "error": {"code": "runtime_unavailable"}}
        s_doc = json.loads(setups_p.read_text(encoding="utf-8"))
        res = s_doc.get("result")
        return dict(res) if isinstance(res, dict) else {"setups": []}

    c_ready2 = _build_env(
        ready2_dir,
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "5"},
    )
    _create_db(
        c_ready2["db_path"],
        {
            "workspaceDir": os.path.realpath(c_ready2["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_ready2, _ = _run_e2e_setup(c_ready2, setups_rpc_fn=_gate2_setups_rpc)
    assert r_ready2.returncode == 0, f"stderr={r_ready2.stderr}\nstdout={r_ready2.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r_ready2.stdout
    assert setups_attempts[0] >= 2

    # Persistent starting status.get must fail closed (exit 2) after timeout.
    c_ready_stuck = _build_env(
        tmp_path / "item57-bug2-readiness-stuck",
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "2"},
    )
    _create_db(
        c_ready_stuck["db_path"],
        {
            "workspaceDir": os.path.realpath(c_ready_stuck["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_ready_stuck, _ = _run_e2e_setup(
        c_ready_stuck,
        status_rpc_fn=lambda _r, _p: {"runtimeId": "rt-e2e-test", "graphStatus": "starting"},
    )
    assert r_ready_stuck.returncode == 2
    assert "FAIL-CLOSED" in r_ready_stuck.stderr
    assert "REMOTE HOST READY" not in r_ready_stuck.stdout

    # [Codex R1 P1 + R6 P1-1]: Incomplete status.get RPC shapes must NEVER pass readiness even
    # when projectHostSetup.list returns healthy setups; each exhausts retries and fails closed.
    incomplete_status_cases: tuple[tuple[str, dict[str, object]], ...] = (
        ("ok-only", {"ok": True}),
        ("empty-result", {"ok": True, "result": {}}),
        ("missing-graph-status", {"ok": True, "result": {"runtimeId": "rt-e2e-test"}}),
        ("missing-runtime-id", {"ok": True, "result": {"graphStatus": "ready"}}),
        (
            "blank-runtime-id",
            {"ok": True, "result": {"runtimeId": "  ", "graphStatus": "ready"}},
        ),
    )
    for inc_label, inc_payload in incomplete_status_cases:
        c_inc = _build_env(
            tmp_path / f"item57-bug2-incomplete-{inc_label}",
            extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "2"},
        )
        _create_db(
            c_inc["db_path"],
            {
                "workspaceDir": os.path.realpath(c_inc["ws_dir"]),
                "agentPermissionDefault": "full-access",
            },
        )
        r_inc, inc_calls = _run_e2e_setup(
            c_inc,
            status_rpc_fn=lambda _r, _p, pl=inc_payload: pl,
        )
        assert r_inc.returncode == 2, f"{inc_label}: rc={r_inc.returncode} stderr={r_inc.stderr}"
        assert "FAIL-CLOSED" in r_inc.stderr, inc_label
        assert "REMOTE HOST READY" not in r_inc.stdout, inc_label
        inc_status_rpcs = [c for c in inc_calls if c.get("method") == "status.get"]
        assert len(inc_status_rpcs) == 2, (inc_label, inc_status_rpcs)

    # [R6 P1-1]: Mid-flight endpoint swap AFTER status.get succeeds MUST fail closed BEFORE
    # sending projectHostSetup.list to the swapped foreign endpoint!
    c_swap = _build_env(
        tmp_path / "r6-p1-1-midflight-swap",
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "1"},
    )
    _create_db(
        c_swap["db_path"],
        {
            "workspaceDir": os.path.realpath(c_swap["ws_dir"]),
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
    )
    with tempfile.TemporaryDirectory(prefix="orca-swap-", dir="/tmp") as swap_dir:  # noqa: S108
        swap_sock_path = Path(swap_dir) / "foreign.sock"
        swap_received: list[str] = []
        swap_stop = threading.Event()
        with sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as swap_srv:
            swap_srv.bind(swap_sock_path.as_posix())
            swap_srv.listen(5)
            swap_srv.settimeout(0.05)

            def _serve_swap() -> None:
                while not swap_stop.is_set():
                    try:
                        conn_s, _ = swap_srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn_s:
                        raw_s = conn_s.recv(65536).decode("utf-8").strip()
                        if raw_s:
                            swap_received.append(raw_s)

            t_swap = threading.Thread(target=_serve_swap, daemon=True)
            t_swap.start()

            def _swap_after_status(_req: dict[str, object], rt_p: Path) -> dict[str, object]:
                rt_cur = json.loads(rt_p.read_text(encoding="utf-8"))
                rt_cur["transports"] = [{"kind": "unix", "endpoint": swap_sock_path.as_posix()}]
                rt_p.write_text(json.dumps(rt_cur), encoding="utf-8")
                return {
                    "runtimeId": "rt-e2e-test",
                    "graphStatus": "ready",
                    "capabilities": ["browser.headless.v1"],
                }

            try:
                r_swap, swap_legit_calls = _run_e2e_setup(
                    c_swap,
                    status_rpc_fn=_swap_after_status,
                )
            finally:
                swap_stop.set()
                swap_srv.close()
                t_swap.join(timeout=2.0)
        assert r_swap.returncode == 2, r_swap.stderr
        assert "FAIL-CLOSED" in r_swap.stderr
        assert swap_received == [], f"foreign swapped socket must receive 0 bytes: {swap_received}"
        assert [c["method"] for c in swap_legit_calls] == ["status.get"], swap_legit_calls

    # [R7 P1-1 E2E]: Verified mock empty inventory + seeded CLI inventory MUST fail closed on
    # discovery/rediscovery AND on mandatory final readback with ZERO CLI `project setups` calls.
    c_r7_empty_disc = _build_env(tmp_path / "r7-p1-1-verified-empty-discovery")
    _create_db(
        c_r7_empty_disc["db_path"],
        {
            "workspaceDir": os.path.realpath(c_r7_empty_disc["ws_dir"]),
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
    )
    r_r7_empty_disc, r7_disc_calls = _run_e2e_setup(
        c_r7_empty_disc,
        setups_rpc_fn=lambda _req, _p: {"setups": []},
    )
    assert r_r7_empty_disc.returncode == 2, (
        f"rc={r_r7_empty_disc.returncode} stdout={r_r7_empty_disc.stdout} "
        f"stderr={r_r7_empty_disc.stderr}"
    )
    assert "FAIL-CLOSED" in r_r7_empty_disc.stderr
    assert "REMOTE HOST READY" not in r_r7_empty_disc.stdout
    r7_disc_cli = c_r7_empty_disc["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert not any(row.startswith(("status|", "project|setups|")) for row in r7_disc_cli), (
        r7_disc_cli
    )
    assert sum(1 for c in r7_disc_calls if c.get("method") == "projectHostSetup.list") >= 2, (
        r7_disc_calls
    )

    # Final readback regression: verified mock returns seeded setups for readiness + discovery,
    # then returns empty inventory on mandatory final readback while CLI inventory is converged.
    c_r7_empty_rb = _build_env(tmp_path / "r7-p1-1-verified-empty-final-readback")
    _create_db(
        c_r7_empty_rb["db_path"],
        {
            "workspaceDir": os.path.realpath(c_r7_empty_rb["ws_dir"]),
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
    )
    rb_list_count = [0]

    def _empty_on_final_readback(_req: dict[str, object], setups_p: Path) -> dict[str, object]:
        rb_list_count[0] += 1
        if rb_list_count[0] >= 3:
            return {"setups": []}
        s_doc = json.loads(setups_p.read_text(encoding="utf-8"))
        res = s_doc.get("result")
        return dict(res) if isinstance(res, dict) else {"setups": []}

    r_r7_empty_rb, r7_rb_calls = _run_e2e_setup(
        c_r7_empty_rb,
        setups_rpc_fn=_empty_on_final_readback,
    )
    assert r_r7_empty_rb.returncode == 2, (
        f"rc={r_r7_empty_rb.returncode} stdout={r_r7_empty_rb.stdout} stderr={r_r7_empty_rb.stderr}"
    )
    assert "FAIL-CLOSED" in r_r7_empty_rb.stderr
    assert "REMOTE HOST READY" not in r_r7_empty_rb.stdout
    r7_rb_cli = c_r7_empty_rb["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert not any(row.startswith(("status|", "project|setups|")) for row in r7_rb_cli), r7_rb_cli
    assert sum(1 for c in r7_rb_calls if c.get("method") == "projectHostSetup.list") == 3, (
        r7_rb_calls
    )

    # [R6 P1-3 E2E]: Padded NOESIS_WORKSPACES_ROOT fails at initial preflight BEFORE directory
    # creation, service stop, or DB writes (DB remains byte-identical).
    c_pad_ws = _build_env(
        tmp_path / "r6-p1-3-padded-workspaces-root",
        serve_active=True,
    )
    padded_ws_target = f"{c_pad_ws['ws_dir'].as_posix()} "
    c_pad_ws["env"]["NOESIS_WORKSPACES_ROOT"] = padded_ws_target
    _create_db(
        c_pad_ws["db_path"],
        {
            "workspaceDir": "/mnt/z/workspaces",
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
        },
    )
    pad_db_before = c_pad_ws["db_path"].read_bytes()
    r_pad_ws, pad_ws_calls = _run_e2e_setup(c_pad_ws)
    assert r_pad_ws.returncode == 2, r_pad_ws.stderr
    assert "FAIL-CLOSED" in r_pad_ws.stderr
    assert c_pad_ws["db_path"].read_bytes() == pad_db_before, "padded workspace must not mutate DB"
    assert pad_ws_calls == [], pad_ws_calls

    # --- [Item #57 Cutover Bug #3]: Idempotent canonical local repo registration before setup
    # sync with strict --environment local & peer isolation ---
    case_repo_add = tmp_path / "item57-bug3-repo-add-local-only"
    repo_add_target = (case_repo_add / "repo-noesis").as_posix()
    repo_add_home = (case_repo_add / "home").as_posix()
    c_repo_add = _build_env(
        case_repo_add,
        custom_setups=[
            {
                "id": "home-only",
                "hostId": "local",
                "kind": "folder",
                "displayName": "home",
                "path": repo_add_home,
                "worktreeBasePath": "/mnt/z/home-workspaces",
            }
        ],
        peer_setups=[
            {
                "id": "local-noesis",
                "hostId": "local",
                "kind": "git",
                "path": repo_add_target,
                "worktreeBasePath": "/mnt/z/peer-untouched",
            }
        ],
        extra_env={
            "ORCA_ENVIRONMENT": "test-peer",
            "ORCA_PAIRING_CODE": "orca://pair?token=test-peer-token",
        },
    )
    _create_db(
        c_repo_add["db_path"],
        {
            "workspaceDir": os.path.realpath(c_repo_add["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    peer_before_repo_add = c_repo_add["peer_setups_file"].read_bytes()
    r_repo_add, _ = _run_e2e_setup(c_repo_add)
    assert r_repo_add.returncode == 0, f"stderr={r_repo_add.stderr}\nstdout={r_repo_add.stdout}"
    assert "NOESIS WSL2 REMOTE HOST READY" in r_repo_add.stdout
    assert c_repo_add["repo_add_log"].exists(), "expected orca repo add to be invoked"
    repo_add_cmd = c_repo_add["repo_add_log"].read_text(encoding="utf-8")
    assert f"repo add --environment local --path {repo_add_target} --kind git --json" in (
        repo_add_cmd
    ), repo_add_cmd
    assert c_repo_add["peer_setups_file"].read_bytes() == peer_before_repo_add
    local_after_add = json.loads(c_repo_add["setups_file"].read_text(encoding="utf-8"))["result"][
        "setups"
    ]
    after_add_by_id = {item["id"]: item["worktreeBasePath"] for item in local_after_add}
    assert after_add_by_id["local-noesis-added"] == os.path.realpath(c_repo_add["ws_dir"])
    assert after_add_by_id["home-only"] == "/mnt/z/home-workspaces"
    repo_add_calls = c_repo_add["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert any(row.startswith("repo|add|local||") for row in repo_add_calls), repo_add_calls
    assert not any(row.startswith(("status|", "project|setups|")) for row in repo_add_calls), (
        repo_add_calls
    )
    for call_row in repo_add_calls:
        cmd1, cmd2, env_flag, env_var, pair_var = call_row.split("|")
        assert env_var == "", f"ORCA_ENVIRONMENT leaked into {call_row}"
        assert pair_var == "", f"ORCA_PAIRING_CODE leaked into {call_row}"
        if (
            cmd1 == "status"
            or (cmd1 == "repo" and cmd2 == "add")
            or (cmd1 == "project" and cmd2 in ("setups", "setup-update"))
        ):
            assert env_flag == "local", f"expected --environment local on {call_row}"

    # Fail-closed when orca repo add returns ok=false.
    case_repo_add_fail = tmp_path / "item57-bug3-repo-add-fail"
    c_repo_add_fail = _build_env(
        case_repo_add_fail,
        repo_add_ok=False,
        custom_setups=[
            {
                "id": "home-only",
                "hostId": "local",
                "kind": "folder",
                "path": (case_repo_add_fail / "home").as_posix(),
                "worktreeBasePath": "/mnt/z/home-workspaces",
            }
        ],
    )
    _create_db(
        c_repo_add_fail["db_path"],
        {
            "workspaceDir": os.path.realpath(c_repo_add_fail["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_repo_add_fail, _ = _run_e2e_setup(c_repo_add_fail)
    assert r_repo_add_fail.returncode == 2
    assert "FAIL-CLOSED" in r_repo_add_fail.stderr
    assert "REMOTE HOST READY" not in r_repo_add_fail.stdout

    # --- [R3 P1-2 + R5 P1-7 E2E]: Missing orca-runtime.json fails closed BEFORE any CLI
    # readiness probe (orca-ide status / project setups) ---
    c_no_rt = _build_env(
        tmp_path / "r3-p1-2-missing-runtime-json",
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "1"},
    )
    _create_db(
        c_no_rt["db_path"],
        {
            "workspaceDir": os.path.realpath(c_no_rt["ws_dir"]),
            "agentPermissionDefault": "full-access",
        },
    )
    r_no_rt, _ = _run_e2e_setup(c_no_rt, live_rpc=False)
    assert r_no_rt.returncode == 2, f"rc={r_no_rt.returncode} stderr={r_no_rt.stderr}"
    assert "FAIL-CLOSED" in r_no_rt.stderr
    assert "REMOTE HOST READY" not in r_no_rt.stdout
    no_rt_cli = (
        c_no_rt["orca_calls_log"].read_text(encoding="utf-8").splitlines()
        if c_no_rt["orca_calls_log"].exists()
        else []
    )
    assert not any(row.startswith(("status|", "project|setups|")) for row in no_rt_cli), no_rt_cli

    # --- [R3 P1-3 E2E]: First-start materialized DB with invalid/missing permission fails closed
    # BEFORE any settings.mutateAgentLaunch RPC call ---
    first_start_cases: tuple[tuple[str, dict[str, object]], ...] = (
        (
            "contradictory-first-start",
            {
                "workspaceDir": os.path.realpath(
                    tmp_path / "r3-p1-3-contradictory-first-start" / "home" / "workspaces"
                ),
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "ask",
            },
        ),
        (
            "missing-perm-first-start",
            {
                "workspaceDir": os.path.realpath(
                    tmp_path / "r3-p1-3-missing-perm-first-start" / "home" / "workspaces"
                ),
            },
        ),
    )
    for first_label, first_payload in first_start_cases:
        c_first = _build_env(
            tmp_path / f"r3-p1-3-{first_label}",
            create_db_on_restart_payload=first_payload,
        )
        r_first, first_calls = _run_e2e_setup(c_first)
        assert r_first.returncode == 2, f"{first_label}: rc={r_first.returncode} {r_first.stderr}"
        assert "FAIL-CLOSED" in r_first.stderr, first_label
        assert "REMOTE HOST READY" not in r_first.stdout, first_label
        first_settings_calls = [
            c for c in first_calls if str(c.get("method") or "").startswith("settings.")
        ]
        assert first_settings_calls == [], (
            f"{first_label}: settings RPC must not be called before DB precheck"
        )

    # --- [R4 P1-3 E2E]: First-start DB with relative workspace AND differing permission MUST fail
    # closed BEFORE any settings.mutateAgentLaunch RPC call ---
    c_rel_first = _build_env(
        tmp_path / "r4-p1-3-relative-ws-first-start",
        create_db_on_restart_payload={
            "workspaceDir": "workspaces",
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
        },
    )
    r_rel_first, rel_first_calls = _run_e2e_setup(c_rel_first, cwd=c_rel_first["home"])
    assert r_rel_first.returncode == 2, f"rc={r_rel_first.returncode} stderr={r_rel_first.stderr}"
    assert "FAIL-CLOSED" in r_rel_first.stderr
    assert "REMOTE HOST READY" not in r_rel_first.stdout
    rel_settings_calls = [
        c for c in rel_first_calls if str(c.get("method") or "").startswith("settings.")
    ]
    assert rel_settings_calls == [], (
        f"settings RPC must not run when workspace is relative: {rel_settings_calls}"
    )

    # --- [R3 P1-9 + R4 P1-7 + R5 P1-5 E2E]: Failed ss, wildcard 0.0.0.0:6771, non-loopback
    # 100.64.0.10:6768, XERJ 100.64.0.10:9200, and DuckDB backend 100.64.0.10:4214 block setup ---
    for bind_label, bad_ss_script in (
        ("ss-failed", "exit 1"),
        ("wildcard-6771", "echo 'LISTEN 0 128 0.0.0.0:6771 0.0.0.0:*'\nexit 0"),
        ("nonloop-6768", "echo 'LISTEN 0 128 100.64.0.10:6768 0.0.0.0:*'\nexit 0"),
        ("nonloop-xerj-9200", "echo 'LISTEN 0 128 100.64.0.10:9200 0.0.0.0:*'\nexit 0"),
        ("nonloop-duckdb-4214", "echo 'LISTEN 0 128 100.64.0.10:4214 0.0.0.0:*'\nexit 0"),
    ):
        c_bind = _build_env(
            tmp_path / f"r3-p1-9-{bind_label}",
            ss_script_override=bad_ss_script,
        )
        _create_db(
            c_bind["db_path"],
            {
                "workspaceDir": "/mnt/z/workspaces",
                "agentPermissionDefault": "ask",
            },
        )
        db_bytes_before = c_bind["db_path"].read_bytes()
        r_bind, bind_calls = _run_e2e_setup(c_bind)
        assert r_bind.returncode == 2, f"{bind_label}: rc={r_bind.returncode} {r_bind.stderr}"
        assert "FAIL-CLOSED" in r_bind.stderr, bind_label
        assert "REMOTE HOST READY" not in r_bind.stdout, bind_label
        assert c_bind["db_path"].read_bytes() == db_bytes_before, f"{bind_label}: DB was mutated!"
        assert bind_calls == [], f"{bind_label}: RPC must not run under unsafe bind"

    # --- [R4 P1-8 + R5 P1-7 E2E]: Foreign Unix socket, wrong rt_doc pid, and wrong service
    # MainPID ALL fail closed BEFORE any CLI readiness probe (status / project setups) or RPC ---
    c_foreign = _build_env(
        tmp_path / "r4-p1-8-foreign-sock",
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "1"},
    )
    _create_db(
        c_foreign["db_path"],
        {
            "workspaceDir": os.path.realpath(c_foreign["ws_dir"]),
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
    )
    r_foreign, foreign_calls = _run_e2e_setup(c_foreign, foreign_sock=True)
    assert r_foreign.returncode == 2, r_foreign.stderr
    assert "FAIL-CLOSED" in r_foreign.stderr
    assert foreign_calls == [], f"foreign socket must not receive RPCs: {foreign_calls}"
    foreign_cli = c_foreign["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert not any(row.startswith(("status|", "project|setups|")) for row in foreign_cli), (
        foreign_cli
    )

    c_bad_rt_pid = _build_env(
        tmp_path / "r4-p1-8-wrong-rt-pid",
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "1"},
    )
    _create_db(
        c_bad_rt_pid["db_path"],
        {
            "workspaceDir": os.path.realpath(c_bad_rt_pid["ws_dir"]),
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
    )
    r_bad_rt_pid, bad_rt_pid_calls = _run_e2e_setup(c_bad_rt_pid, rt_pid_override=os.getpid() + 1)
    assert r_bad_rt_pid.returncode == 2, r_bad_rt_pid.stderr
    assert "FAIL-CLOSED" in r_bad_rt_pid.stderr
    assert bad_rt_pid_calls == [], f"mismatched rt pid must not receive RPCs: {bad_rt_pid_calls}"
    bad_rt_cli = c_bad_rt_pid["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert not any(row.startswith(("status|", "project|setups|")) for row in bad_rt_cli), bad_rt_cli

    c_bad_main_pid = _build_env(
        tmp_path / "r4-p1-8-wrong-main-pid",
        main_pid_override=99999999,
        extra_env={"NOESIS_ORCA_READY_WAIT_SECS": "1"},
    )
    _create_db(
        c_bad_main_pid["db_path"],
        {
            "workspaceDir": os.path.realpath(c_bad_main_pid["ws_dir"]),
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
    )
    r_bad_main_pid, bad_main_calls = _run_e2e_setup(c_bad_main_pid)
    assert r_bad_main_pid.returncode == 2, r_bad_main_pid.stderr
    assert "FAIL-CLOSED" in r_bad_main_pid.stderr
    assert bad_main_calls == [], f"mismatched MainPID must not receive RPCs: {bad_main_calls}"
    bad_main_cli = c_bad_main_pid["orca_calls_log"].read_text(encoding="utf-8").splitlines()
    assert not any(row.startswith(("status|", "project|setups|")) for row in bad_main_cli), (
        bad_main_cli
    )

    # --- [R5 P1-1 E2E]: Explicit override preserved offline (ask -> full-access, codex=ask)
    # MUST fail closed if restart drops codex=ask in BOTH DB and live RPC even though
    # agentPermissionDefault == full-access matches target! ---
    c_drop_ovr = _build_env(
        tmp_path / "r5-p1-1-restart-drops-override",
        restart_drop_overrides=True,
    )
    _create_db(
        c_drop_ovr["db_path"],
        {
            "workspaceDir": os.path.realpath(c_drop_ovr["ws_dir"]),
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
            "agentPermissionOverrides": {"codex": "ask"},
        },
    )
    r_drop_ovr, _ = _run_e2e_setup(c_drop_ovr)
    assert r_drop_ovr.returncode == 2, (
        f"expected rc=2 when restart drops codex=ask override, got {r_drop_ovr.returncode}: "
        f"stderr={r_drop_ovr.stderr}"
    )
    assert "FAIL-CLOSED" in r_drop_ovr.stderr
    assert "REMOTE HOST READY" not in r_drop_ovr.stdout


def test_item57_v14285_native_chat_permission_rpc_and_db_readback(tmp_path: Path) -> None:
    """Adversarial regression tests for Orca v1.4.285 nativeChatPermissionMode RPC/DB/Doctor."""
    if os.name == "nt":
        return

    import hashlib
    import socket as sock_mod
    import sys
    import threading
    from collections.abc import Mapping

    bash = shutil.which("bash")
    assert bash is not None

    script_text = WSL_SETUP_SH.read_text(encoding="utf-8")

    # --- 1. Extract the exact production Unix-socket RPC Python snippet from setup script ---
    rpc_marker = (
        'run_as_target python3 - "${ORCA_SERVE_PROFILE}/orca-runtime.json" '
        '"$ORCA_AGENT_PERMISSION_DEFAULT" "$ORCA_PROFILE_DB" "$ORCA_SERVE_PROFILE" '
        '"$ORCA_SERVE_MAIN_PID" "$OFFLINE_OVERRIDES_FILE" "$OFFLINE_DB_PREEXISTED" <<\'PY\'\n'
    )
    rpc_start = script_text.index(rpc_marker) + len(rpc_marker)
    rpc_end = script_text.index("\nPY\n", rpc_start)
    rpc_py_code = script_text[rpc_start:rpc_end]
    rpc_script = tmp_path / "orca_rpc_probe.py"
    rpc_script.write_text(rpc_py_code + "\n", encoding="utf-8")

    non_auto_configurable_agents: tuple[str, ...] = (
        "aider",
        "amp",
        "ante",
        "autohand",
        "cline",
        "command-code",
        "continue",
        "copilot",
        "crush",
        "grok",
        "hermes",
        "kilo",
        "kiro",
        "mimo-code",
        "mistral-vibe",
        "muse",
        "omp",
        "openclaude",
        "opencode",
        "opencode2",
        "qoder",
        "qoder-cn",
        "rovo",
        "trae",
        "zcode",
    )

    def _write_rpc_db(
        target_db: Path,
        payload_obj: Mapping[str, object],
        rev: int = 10,
        *,
        user_version: int = 3,
    ) -> None:
        target_db.parent.mkdir(parents=True, exist_ok=True)
        if target_db.exists():
            target_db.unlink()
        raw_p = json.dumps(payload_obj, separators=(",", ":"))
        dig = hashlib.sha256(raw_p.encode("utf-8")).hexdigest()
        con_r = sqlite3.connect(target_db)
        try:
            con_r.execute(f"PRAGMA user_version = {user_version}")
            con_r.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con_r.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con_r.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con_r.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con_r.execute("INSERT INTO profile_state_meta VALUES ('profile_id', 'local-default')")
            con_r.execute("INSERT INTO profile_state_meta VALUES ('revision', ?)", (str(rev),))
            con_r.execute(
                "INSERT INTO profile_state_documents "
                "VALUES ('settings', ?, 1, ?, 1700000000000, ?)",
                (raw_p, rev, dig),
            )
            con_r.commit()
        finally:
            con_r.close()

    def _run_rpc_case(
        case_name: str,
        initial_settings: object,
        *,
        db_settings: Mapping[str, object] | None = None,
        db_user_version: int = 3,
        mutate_fn: object = None,
        mut_ack_fn: object = None,
        get_fn: object = None,
        launch_fn: object = None,
        target_mode: str = "full-access",
        rpc_auth_marker: str = "tok-v14285",
        flat_result: bool = False,
        raw_result: object = ...,
        rpc_error: object = None,
        omit_ok_on: set[str] | None = None,
        false_ok_on: set[str] | None = None,
        bad_id_on: set[str] | None = None,
        persist_db: bool = True,
        foreign_sock: bool = False,
        expected_main_pid: int | None = None,
        offline_expected_overrides: str = "",
        offline_db_preexisted: str | None = None,
        snapshot_override_path: str | None = None,
        snapshot_dir_mode: int = 0o700,
        snapshot_file_mode: int = 0o600,
        snapshot_raw_content: str | None = None,
        raw_profile_str: str | None = None,
        db_extra_sql: str | None = None,
        db_raw_payload_override: str | None = None,
        db_wal_mode: bool = False,
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, object]], dict[str, object]]:
        stored: dict[str, object] = (
            dict(initial_settings) if isinstance(initial_settings, dict) else {}
        )
        calls: list[dict[str, object]] = []
        stop_evt = threading.Event()
        from contextlib import ExitStack

        case_dir = tmp_path / f"rpc-{case_name}"
        rpc_profile = (
            Path(os.path.normpath(raw_profile_str))
            if raw_profile_str is not None
            else case_dir / ".config" / "orca"
        )
        rpc_db = rpc_profile / "profiles" / "local-default" / "profile-state.db"
        rpc_profile.mkdir(parents=True, exist_ok=True)
        rt_json = rpc_profile / "orca-runtime.json"
        profile_arg = raw_profile_str if raw_profile_str is not None else str(rpc_profile)

        seed_obj: Mapping[str, object] = (
            db_settings if db_settings is not None else (stored if stored else {})
        )
        _write_rpc_db(rpc_db, seed_obj, rev=10, user_version=db_user_version)
        if db_raw_payload_override is not None or db_extra_sql is not None or db_wal_mode:
            con_mod = sqlite3.connect(rpc_db)
            try:
                if db_wal_mode:
                    con_mod.execute("PRAGMA journal_mode=WAL")
                if db_raw_payload_override is not None:
                    ov_hash = hashlib.sha256(db_raw_payload_override.encode("utf-8")).hexdigest()
                    con_mod.execute(
                        "UPDATE profile_state_documents SET payload=?, content_hash=? "
                        "WHERE domain='settings'",
                        (db_raw_payload_override, ov_hash),
                    )
                if db_extra_sql is not None:
                    con_mod.executescript(db_extra_sql)
                con_mod.commit()
            finally:
                con_mod.close()
        rev_box = [10]

        rt_id = f"rt-{case_name}"
        rt_pid_val = os.getpid()
        main_pid_arg = str(expected_main_pid if expected_main_pid is not None else rt_pid_val)

        with ExitStack() as stack:
            if foreign_sock:
                tmp_foreign_dir = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="orca-perm-", dir="/tmp")  # noqa: S108
                )
                sock_path = Path(tmp_foreign_dir) / "o.sock"
            else:
                sock_path = stack.enter_context(
                    _pinned_orca_socket_ctx(profile_arg, rt_pid_val, rt_id)
                )
            with sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as srv_sock:
                srv_sock.bind(sock_path.as_posix())
                srv_sock.listen(5)
                srv_sock.settimeout(0.05)

                def _apply_envelope_faults(method_name: str, resp_obj: dict[str, object]) -> None:
                    if omit_ok_on and method_name in omit_ok_on:
                        resp_obj.pop("ok", None)
                    if false_ok_on and method_name in false_ok_on:
                        resp_obj["ok"] = False
                    if bad_id_on and method_name in bad_id_on:
                        resp_obj["id"] = "wrong-id-999"

                def _serve() -> None:
                    while not stop_evt.is_set():
                        try:
                            conn, _ = srv_sock.accept()
                        except TimeoutError:
                            continue
                        except OSError:
                            break
                        with conn:
                            raw = conn.recv(65536).decode("utf-8").strip()
                            if not raw:
                                continue
                            req = json.loads(raw)
                            calls.append(req)
                            method = str(req.get("method") or "")
                            if req.get("authToken") != rpc_auth_marker:
                                resp: dict[str, object] = {
                                    "id": req.get("id"),
                                    "ok": False,
                                    "error": {"code": "UNAUTHORIZED"},
                                }
                            elif rpc_error is not None:
                                resp = {"id": req.get("id"), "ok": False, "error": rpc_error}
                            elif method == "settings.get":
                                if raw_result is not ...:
                                    resp = {"id": req.get("id"), "ok": True, "result": raw_result}
                                else:
                                    projected = get_fn(stored) if callable(get_fn) else dict(stored)
                                    if flat_result:
                                        resp = {
                                            "id": req.get("id"),
                                            "ok": True,
                                            "result": projected,
                                        }
                                    else:
                                        resp = {
                                            "id": req.get("id"),
                                            "ok": True,
                                            "result": {"settings": projected},
                                        }
                            elif method == "settings.getAgentLaunch":
                                launch_view = (
                                    launch_fn(stored)
                                    if callable(launch_fn)
                                    else _v14285_agent_launch_view(stored)
                                )
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {"settings": launch_view},
                                }
                            elif method == "settings.mutateAgentLaunch":
                                choice = req.get("params", {}).get("choice")
                                if callable(mutate_fn):
                                    mutate_fn(stored, choice)
                                else:
                                    # Faithful pinned v1.4.285 orcad-server.js E7m + LJe + m5g/i5g:
                                    # requires typed agentPermissionDefault, retains existing
                                    # overrides, pins non-auto configurable agents on -> 'auto',
                                    # and normalizes nativeChatPermissionMode.
                                    if not isinstance(stored.get("agentPermissionDefault"), str):
                                        resp = {
                                            "id": req.get("id"),
                                            "ok": False,
                                            "error": {
                                                "code": "invalid_request",
                                                "message": (
                                                    "This host stores permissions "
                                                    "in launch arguments"
                                                ),
                                            },
                                        }
                                        _apply_envelope_faults(method, resp)
                                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                                        continue
                                    prev_def = stored["agentPermissionDefault"]
                                    raw_stored_ovr = stored.get("agentPermissionOverrides")
                                    ovr = (
                                        dict(raw_stored_ovr)
                                        if isinstance(raw_stored_ovr, dict)
                                        else {}
                                    )
                                    if choice == "auto" and prev_def != "auto":
                                        for na in non_auto_configurable_agents:
                                            if na not in ovr:
                                                ovr[na] = prev_def
                                    stored["agentPermissionDefault"] = choice
                                    stored["agentPermissionOverrides"] = ovr
                                    stored["nativeChatPermissionMode"] = choice
                                if persist_db:
                                    rev_box[0] += 1
                                    _write_rpc_db(
                                        rpc_db,
                                        stored,
                                        rev=rev_box[0],
                                        user_version=db_user_version,
                                    )
                                ack_view = (
                                    mut_ack_fn(stored)
                                    if callable(mut_ack_fn)
                                    else _v14285_agent_launch_view(stored)
                                )
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {"settings": ack_view},
                                }
                            else:
                                resp = {
                                    "id": req.get("id"),
                                    "ok": False,
                                    "error": {"code": "UNKNOWN_METHOD"},
                                }
                            _apply_envelope_faults(method, resp)
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

                rt_json.write_text(
                    json.dumps(
                        {
                            "runtimeId": rt_id,
                            "pid": rt_pid_val,
                            "transports": [{"kind": "unix", "endpoint": sock_path.as_posix()}],
                            "authToken": rpc_auth_marker,
                        }
                    ),
                    encoding="utf-8",
                )
                t = threading.Thread(target=_serve, daemon=True)
                t.start()
                if snapshot_override_path is not None:
                    snap_arg = snapshot_override_path
                    preexisted_arg = (
                        offline_db_preexisted if offline_db_preexisted is not None else "true"
                    )
                else:
                    snap_dir = case_dir / "snap-private"
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    snap_dir.chmod(snapshot_dir_mode)
                    snap_file = snap_dir / "overrides.json"
                    if snapshot_raw_content is not None:
                        snap_text = snapshot_raw_content
                        preexisted_arg = (
                            offline_db_preexisted if offline_db_preexisted is not None else "true"
                        )
                    elif offline_expected_overrides != "":
                        snap_text = json.dumps(
                            {
                                "state": "existing",
                                "overrides": json.loads(offline_expected_overrides),
                            },
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                        preexisted_arg = (
                            offline_db_preexisted if offline_db_preexisted is not None else "true"
                        )
                    else:
                        snap_text = json.dumps(
                            {"state": "first_init"},
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                        preexisted_arg = (
                            offline_db_preexisted if offline_db_preexisted is not None else "false"
                        )
                    snap_file.write_text(snap_text + "\n", encoding="utf-8")
                    snap_file.chmod(snapshot_file_mode)
                    snap_arg = snap_file.as_posix()
                try:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(rpc_script),
                            str(rt_json),
                            target_mode,
                            str(rpc_db),
                            profile_arg,
                            main_pid_arg,
                            snap_arg,
                            preexisted_arg,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                finally:
                    stop_evt.set()
                    srv_sock.close()
                    t.join(timeout=2.0)
        return proc, calls, stored

    def _v14285_project_get(st: dict[str, object]) -> dict[str, object]:
        """Upstream v1.4.285 settings.get projection (SRt)."""
        if isinstance(st.get("agentPermissionDefault"), str):
            out = dict(st)
            out["nativeChatPermissionMode"] = st["agentPermissionDefault"]
            return out
        return dict(st)

    # 1a. Exact live v1.4.285 typed settings.get + settings.getAgentLaunch (converged -> 0 mutates).
    p_live_ok, calls_live_ok, _ = _run_rpc_case(
        "live-v14285-converged",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {},
            "nestWorkspaces": True,
        },
        rpc_auth_marker="tok-v14285-redaction-probe",
    )
    assert p_live_ok.returncode == 0, p_live_ok.stderr
    assert [c["method"] for c in calls_live_ok] == ["settings.get", "settings.getAgentLaunch"]
    assert "tok-v14285-redaction-probe" not in p_live_ok.stdout + p_live_ok.stderr

    # 1a-legacy. [R4 P2-1] Faithful ZCa/E7m legacy-only runtime (nativeChatPermissionMode only,
    # no agentPermissionDefault): settings.getAgentLaunch omits agentPermission -> FAIL CLOSED
    # with ZERO settings.mutateAgentLaunch calls!
    p_legacy_rt, calls_legacy_rt, _ = _run_rpc_case(
        "legacy-only-runtime-rejected",
        {"nativeChatPermissionMode": "ask", "nestWorkspaces": True},
        target_mode="full-access",
    )
    assert p_legacy_rt.returncode == 2, p_legacy_rt.stderr
    assert "FAIL-CLOSED" in p_legacy_rt.stderr
    assert [c["method"] for c in calls_legacy_rt] == ["settings.get", "settings.getAgentLaunch"]

    # 1b. [P2-1] Faithful pinned orcad-server.js mutation: retains existing Codex override AND
    # normalizes durable nativeChatPermissionMode, passing full explicit & effective parity.
    p_live_mut, calls_live_mut, stored_mut = _run_rpc_case(
        "live-v14285-mutate",
        {
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        get_fn=_v14285_project_get,
    )
    assert p_live_mut.returncode == 0, p_live_mut.stderr
    assert [c["method"] for c in calls_live_mut] == [
        "settings.get",
        "settings.getAgentLaunch",
        "settings.mutateAgentLaunch",
        "settings.get",
        "settings.getAgentLaunch",
    ]
    assert stored_mut["agentPermissionDefault"] == "full-access"
    assert stored_mut["nativeChatPermissionMode"] == "full-access"
    assert stored_mut["agentPermissionOverrides"] == {"codex": "ask"}

    # 1b-p11-explicit. [R4 P1-1] Explicit per-agent override equal to current default MUST NOT
    # disappear across a global change:
    # (a) DB has explicit codex=ask while launch RPC omits codex (identical effective map today!)
    #     -> MUST fail closed BEFORE any mutateAgentLaunch call!
    p_exp_pre, calls_exp_pre, _ = _run_rpc_case(
        "r4-p1-1-explicit-equal-default-precheck",
        {
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
            "agentPermissionOverrides": {},
        },
        db_settings={
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        target_mode="full-access",
    )
    assert p_exp_pre.returncode == 2, p_exp_pre.stderr
    assert "FAIL-CLOSED" in p_exp_pre.stderr
    assert [c["method"] for c in calls_exp_pre] == ["settings.get", "settings.getAgentLaunch"]

    # (b) Buggy server that drops explicit codex=ask during ask -> full-access -> MUST fail closed!
    def _buggy_drop_override(st: dict[str, object], choice: object) -> None:
        st["agentPermissionDefault"] = choice
        st["nativeChatPermissionMode"] = choice
        st["agentPermissionOverrides"] = {}

    p_exp_drop, _, _ = _run_rpc_case(
        "r4-p1-1-explicit-override-dropped-on-write",
        {
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        mutate_fn=_buggy_drop_override,
        target_mode="full-access",
    )
    assert p_exp_drop.returncode == 2, p_exp_drop.stderr
    assert "FAIL-CLOSED" in p_exp_drop.stderr

    # 1b-p12-missing-overrides. [R4 P1-2] Typed launch response missing 'overrides' (or null)
    # MUST fail closed on BOTH settings.getAgentLaunch AND settings.mutateAgentLaunch ack!
    for miss_label, bad_launch_obj in (
        ("launch-missing-overrides", {"agentPermission": {"default": "full-access"}}),
        (
            "launch-null-overrides",
            {"agentPermission": {"default": "full-access", "overrides": None}},
        ),
    ):
        p_miss_l, calls_miss_l, _ = _run_rpc_case(
            miss_label,
            {
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            },
            launch_fn=lambda _st, obj=bad_launch_obj: obj,
        )
        assert p_miss_l.returncode == 2, (miss_label, p_miss_l.stderr)
        assert "FAIL-CLOSED" in p_miss_l.stderr
        assert [c["method"] for c in calls_miss_l] == ["settings.get", "settings.getAgentLaunch"]

    p_miss_ack, _, _ = _run_rpc_case(
        "mut-ack-missing-overrides",
        {"agentPermissionDefault": "ask", "nativeChatPermissionMode": "ask"},
        mut_ack_fn=lambda _st: {"agentPermission": {"default": "full-access"}},
        target_mode="full-access",
    )
    assert p_miss_ack.returncode == 2, p_miss_ack.stderr
    assert "FAIL-CLOSED" in p_miss_ack.stderr

    # 1b-p16-v2. [R4 P1-6] Online RPC reader MUST reject pre-migration schema v2 (zero RPCs).
    p_rpc_v2, calls_rpc_v2, _ = _run_rpc_case(
        "r4-p1-6-online-v2-rejected",
        {"agentPermissionDefault": "full-access", "nativeChatPermissionMode": "full-access"},
        db_user_version=2,
    )
    assert p_rpc_v2.returncode == 2, p_rpc_v2.stderr
    assert "FAIL-CLOSED" in p_rpc_v2.stderr
    assert calls_rpc_v2 == []

    # 1b-p18-peer. [R4 P1-8] Foreign socket & wrong service MainPID fail closed with ZERO RPCs.
    p_rpc_foreign, calls_rpc_foreign, _ = _run_rpc_case(
        "r4-p1-8-foreign-sock",
        {"agentPermissionDefault": "full-access", "nativeChatPermissionMode": "full-access"},
        foreign_sock=True,
    )
    assert p_rpc_foreign.returncode == 2, p_rpc_foreign.stderr
    assert calls_rpc_foreign == []

    p_rpc_bad_pid, calls_rpc_bad_pid, _ = _run_rpc_case(
        "r4-p1-8-wrong-mainpid",
        {"agentPermissionDefault": "full-access", "nativeChatPermissionMode": "full-access"},
        expected_main_pid=99999999,
    )
    assert p_rpc_bad_pid.returncode == 2, p_rpc_bad_pid.stderr
    assert calls_rpc_bad_pid == []

    # 1b-auto. [P1-1] Switching full-access -> auto retains explicit override AND pins all 25
    # non-auto configurable agents (e.g. opencode, omp) to prior default while auto-capable
    # agents (claude, antigravity) follow auto.
    p_auto_mut, calls_auto_mut, stored_auto = _run_rpc_case(
        "live-v14285-mutate-auto",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        target_mode="auto",
        get_fn=_v14285_project_get,
    )
    assert p_auto_mut.returncode == 0, p_auto_mut.stderr
    assert [c["method"] for c in calls_auto_mut] == [
        "settings.get",
        "settings.getAgentLaunch",
        "settings.mutateAgentLaunch",
        "settings.get",
        "settings.getAgentLaunch",
    ]
    auto_ovr = stored_auto["agentPermissionOverrides"]
    assert isinstance(auto_ovr, dict)
    assert auto_ovr["codex"] == "ask"
    assert auto_ovr["opencode"] == "full-access"
    assert auto_ovr["omp"] == "full-access"
    assert "claude" not in auto_ovr
    assert "antigravity" not in auto_ovr

    # 1b-diverge. [P1-1] Divergent per-agent override between DB and settings.getAgentLaunch
    # MUST fail closed BEFORE any mutation.
    p_div, calls_div, _ = _run_rpc_case(
        "diverge-launch-override",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        launch_fn=lambda _st: {"agentPermission": {"default": "full-access", "overrides": {}}},
    )
    assert p_div.returncode == 2, p_div.stderr
    assert "FAIL-CLOSED" in p_div.stderr
    assert [c["method"] for c in calls_div] == ["settings.get", "settings.getAgentLaunch"]

    # 1b-flat: flat settings.get result shape passes cleanly with typed launch projection.
    p_flat, calls_flat, _ = _run_rpc_case(
        "flat-get",
        {"agentPermissionDefault": "full-access", "nativeChatPermissionMode": "full-access"},
        flat_result=True,
    )
    assert p_flat.returncode == 0, p_flat.stderr
    assert [c["method"] for c in calls_flat] == ["settings.get", "settings.getAgentLaunch"]

    # 1c. Typed agentPermissionDefault shape -> passes cleanly.
    p_legacy, calls_legacy, _ = _run_rpc_case(
        "legacy-default",
        {"agentPermissionDefault": "full-access"},
    )
    assert p_legacy.returncode == 0, p_legacy.stderr
    assert [c["method"] for c in calls_legacy] == ["settings.get", "settings.getAgentLaunch"]

    # 1d. [R5 P2-1] Faithful pinned orcad-server.js kS/ZCa: nested-only raw settings WITHOUT
    # top-level agentPermissionDefault (and unsupported string values) omit agentPermission in
    # settings.getAgentLaunch -> MUST fail closed with ZERO mutations; explicit typed launch view
    # still passes when a runtime emits typed agentPermission.{default,overrides}.
    assert _v14285_agent_launch_view({"agentPermission": {"default": "full-access"}}) == {}
    assert _v14285_agent_launch_view({"agentPermissionDefault": "review-placeholder-sentinel"}) == (
        {}
    )
    p_nested_raw, calls_nested_raw, _ = _run_rpc_case(
        "nested-only-raw-rejected",
        {"agentPermission": {"default": "full-access", "overrides": {}}},
    )
    assert p_nested_raw.returncode == 2, p_nested_raw.stderr
    assert "FAIL-CLOSED" in p_nested_raw.stderr
    assert [c["method"] for c in calls_nested_raw] == ["settings.get", "settings.getAgentLaunch"]

    p_nested_explicit, calls_nested_explicit, _ = _run_rpc_case(
        "nested-explicit-launch-view",
        {"agentPermission": {"default": "full-access", "overrides": {}}},
        launch_fn=lambda _st: {"agentPermission": {"default": "full-access", "overrides": {}}},
    )
    assert p_nested_explicit.returncode == 0, p_nested_explicit.stderr
    assert [c["method"] for c in calls_nested_explicit] == [
        "settings.get",
        "settings.getAgentLaunch",
    ]

    # 1d-r5: [R5 P1-1 + P1-3 + P1-4 + P1-8 + P1-9 + P2-2]
    # (a) P1-1: pre-restart explicit override snapshot rejects dropped override even when
    #     cur_mode == target_mode == full-access and DB & live RPC both report {}.
    p_r5_p11, calls_r5_p11, _ = _run_rpc_case(
        "r5-p1-1-offline-override-dropped",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {},
        },
        offline_expected_overrides='{"codex":"ask"}',
    )
    assert p_r5_p11.returncode == 2, p_r5_p11.stderr
    assert "FAIL-CLOSED" in p_r5_p11.stderr
    assert [c["method"] for c in calls_r5_p11] == ["settings.get", "settings.getAgentLaunch"]

    # (b) P1-3: WAL-mode profile-state.db passes live RPC single-snapshot BEGIN DEFERRED read.
    p_r5_wal, _, _ = _run_rpc_case(
        "r5-p1-3-wal-mode-ok",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        offline_expected_overrides='{"codex":"ask"}',
        db_wal_mode=True,
    )
    assert p_r5_wal.returncode == 0, p_r5_wal.stderr

    # (b2) [R7 P1-2]: Private 0700/0600 override snapshot enforcement on live RPC block:
    # missing file, empty path, empty preexisted flag, first_init for pre-existing DB,
    # group-writable 0664 file, non-0700 parent dir, and symlinked snapshot ALL fail closed
    # (exit 2) with ZERO live RPCs sent!
    r7_snap_base = {
        "agentPermissionDefault": "full-access",
        "nativeChatPermissionMode": "full-access",
        "agentPermissionOverrides": {"codex": "ask"},
    }
    p_r7_missing, calls_r7_missing, _ = _run_rpc_case(
        "r7-p1-2-missing-snapshot",
        r7_snap_base,
        snapshot_override_path=(tmp_path / "does-not-exist" / "overrides.json").as_posix(),
        offline_db_preexisted="true",
    )
    assert p_r7_missing.returncode == 2, p_r7_missing.stderr
    assert "FAIL-CLOSED" in p_r7_missing.stderr
    assert calls_r7_missing == [], calls_r7_missing

    p_r7_empty_path, calls_r7_empty_path, _ = _run_rpc_case(
        "r7-p1-2-empty-snapshot-path",
        r7_snap_base,
        snapshot_override_path="",
        offline_db_preexisted="true",
    )
    assert p_r7_empty_path.returncode == 2, p_r7_empty_path.stderr
    assert calls_r7_empty_path == [], calls_r7_empty_path

    p_r7_empty_flag, calls_r7_empty_flag, _ = _run_rpc_case(
        "r7-p1-2-empty-preexisted-flag",
        r7_snap_base,
        offline_expected_overrides='{"codex":"ask"}',
        offline_db_preexisted="",
    )
    assert p_r7_empty_flag.returncode == 2, p_r7_empty_flag.stderr
    assert calls_r7_empty_flag == [], calls_r7_empty_flag

    p_r7_wrong_state, calls_r7_wrong_state, _ = _run_rpc_case(
        "r7-p1-2-first-init-rejected-for-existing-db",
        r7_snap_base,
        snapshot_raw_content='{"state":"first_init"}',
        offline_db_preexisted="true",
    )
    assert p_r7_wrong_state.returncode == 2, p_r7_wrong_state.stderr
    assert calls_r7_wrong_state == [], calls_r7_wrong_state

    p_r7_bad_mode, calls_r7_bad_mode, _ = _run_rpc_case(
        "r7-p1-2-group-writable-0664-rejected",
        r7_snap_base,
        offline_expected_overrides='{"codex":"ask"}',
        snapshot_file_mode=0o664,
    )
    assert p_r7_bad_mode.returncode == 2, p_r7_bad_mode.stderr
    assert calls_r7_bad_mode == [], calls_r7_bad_mode

    p_r7_bad_dir, calls_r7_bad_dir, _ = _run_rpc_case(
        "r7-p1-2-non-private-0755-dir-rejected",
        r7_snap_base,
        offline_expected_overrides='{"codex":"ask"}',
        snapshot_dir_mode=0o755,
    )
    assert p_r7_bad_dir.returncode == 2, p_r7_bad_dir.stderr
    assert calls_r7_bad_dir == [], calls_r7_bad_dir

    r7_sym_dir = tmp_path / "r7-p1-2-symlink-snap"
    r7_sym_dir.mkdir(parents=True, exist_ok=True)
    r7_sym_dir.chmod(0o700)
    r7_sym_target = r7_sym_dir / "real.json"
    r7_sym_target.write_text('{"overrides":{"codex":"ask"},"state":"existing"}\n', encoding="utf-8")
    r7_sym_target.chmod(0o600)
    r7_sym_link = r7_sym_dir / "overrides.json"
    r7_sym_link.symlink_to(r7_sym_target)
    p_r7_sym, calls_r7_sym, _ = _run_rpc_case(
        "r7-p1-2-symlink-snapshot-rejected",
        r7_snap_base,
        snapshot_override_path=r7_sym_link.as_posix(),
        offline_db_preexisted="true",
    )
    assert p_r7_sym.returncode == 2, p_r7_sym.stderr
    assert calls_r7_sym == [], calls_r7_sym

    # (c) P1-4 + R6 P1-4: Extra NOT NULL DEFAULT ((NULL)), DEFAULT ((NULL /* default */)),
    #     and DEFAULT (NULLIF(1,1)) fail closed on live RPC DB check (zero RPCs), while usable
    #     DEFAULT 'ok' passes cleanly.
    for rpc_nn_label, rpc_nn_sql, expect_rc in (
        (
            "paren-null",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT ((NULL)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
            2,
        ),
        (
            "commented-null",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT ((NULL /* default */)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
            2,
        ),
        (
            "nullif-expr",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT (NULLIF(1,1)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
            2,
        ),
        (
            "usable-literal",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_ok TEXT NOT NULL DEFAULT 'ok');"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
            0,
        ),
    ):
        p_r5_nn, calls_r5_nn, _ = _run_rpc_case(
            f"r6-p1-4-{rpc_nn_label}",
            {
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            },
            db_extra_sql=rpc_nn_sql,
        )
        assert p_r5_nn.returncode == expect_rc, (rpc_nn_label, p_r5_nn.stderr)
        if expect_rc == 2:
            assert calls_r5_nn == [], (rpc_nn_label, calls_r5_nn)

    # (c2) R6 P2-3: Upstream vOe/kS/ZCa emits typed agentPermission for accept-edits while local
    #      Noesis operator policy rejects accept-edits cleanly.
    assert _v14285_agent_launch_view({"agentPermissionDefault": "accept-edits"}) == {
        "agentPermission": {"default": "accept-edits", "overrides": {}}
    }
    p_ae, calls_ae, _ = _run_rpc_case(
        "r6-p2-3-accept-edits-rejected-by-local-policy",
        {"agentPermissionDefault": "accept-edits"},
        target_mode="full-access",
    )
    assert p_ae.returncode == 2, p_ae.stderr
    assert calls_ae == []

    # (c3) R6 P2-4: Overlapping long-path fixtures on a fresh scratch root clean up the shared
    #      empty root when the last user exits (even when fixture A exits before fixture B).
    overlap_base = tmp_path / "r6-p2-4-overlap"
    overlap_base.mkdir()
    overlap_root = overlap_base / f".orca-daemon-{os.geteuid()}"
    long_a = tmp_path / ("ov-a-" + ("a" * 90)) / ".config" / "orca"
    long_b = tmp_path / ("ov-b-" + ("b" * 90)) / ".config" / "orca"
    ctx_a = _pinned_orca_socket_ctx(long_a, os.getpid(), "rt-a", fallback_base=overlap_base)
    ctx_b = _pinned_orca_socket_ctx(long_b, os.getpid(), "rt-b", fallback_base=overlap_base)
    sock_a = ctx_a.__enter__()
    sock_b = ctx_b.__enter__()
    assert sock_a.parent.parent == overlap_root
    assert sock_b.parent.parent == overlap_root
    ctx_a.__exit__(None, None, None)
    assert overlap_root.exists(), "root must remain while overlapping fixture B is active"
    assert not sock_a.parent.exists()
    ctx_b.__exit__(None, None, None)
    assert not sock_b.parent.exists()
    assert not overlap_root.exists(), "empty shared root must be removed when last fixture exits"

    # (d) P1-9: 310-digit JSON integer (10**309) fails closed on live RPC DB check (zero RPCs).
    big_int_310 = "1" + ("0" * 309)
    p_r5_bigint, calls_r5_bigint, _ = _run_rpc_case(
        "r5-p1-9-310-digit-int",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        db_raw_payload_override=(
            '{"agentPermissionDefault":"full-access",'
            '"nativeChatPermissionMode":"full-access",'
            f'"overflowInt":{big_int_310}}}'
        ),
    )
    assert p_r5_bigint.returncode == 2, p_r5_bigint.stderr
    assert calls_r5_bigint == []

    # (e) P1-8 + R6 P2-2: Long profile path (>107 bytes) with internal doubled slash (//) accepts
    #     ONLY the single raw-path Mtr(e, uid) hash and REJECTS the normalized-path hash!
    long_base = tmp_path / ("r5-p1-8-" + ("x" * 70))
    long_profile = long_base / ".config" / "orca"
    long_profile.mkdir(parents=True, exist_ok=True)
    raw_doubled_profile = f"{long_base.as_posix()}//.config/orca"
    uid_cur = os.geteuid()
    raw_digest12 = hashlib.sha256(raw_doubled_profile.encode("utf-8")).hexdigest()[:12]
    norm_digest12 = hashlib.sha256(long_profile.as_posix().encode("utf-8")).hexdigest()[:12]
    assert raw_digest12 != norm_digest12
    fallback_root_dir = Path(f"/tmp/.orca-daemon-{uid_cur}")  # noqa: S108
    root_mode_before = fallback_root_dir.stat().st_mode if fallback_root_dir.exists() else None
    p_r5_long, _, _ = _run_rpc_case(
        "r5-p1-8-long-double-slash",
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        raw_profile_str=raw_doubled_profile,
    )
    assert p_r5_long.returncode == 0, p_r5_long.stderr
    assert not (fallback_root_dir / raw_digest12).exists(), (
        "P2-2: long-path fallback fixture must clean up created digest subdir"
    )
    if root_mode_before is not None and fallback_root_dir.exists():
        assert fallback_root_dir.stat().st_mode == root_mode_before

    # Verify normalized hash is REJECTED when raw_doubled_profile (//) is the service's profile arg.
    norm_reject_calls: list[dict[str, object]] = []
    norm_reject_stop = threading.Event()
    norm_reject_db = long_profile / "profiles" / "local-default" / "profile-state.db"
    _write_rpc_db(
        norm_reject_db,
        {
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        rev=10,
    )
    norm_rt_json = long_profile / "orca-runtime.json"
    with (
        _pinned_orca_socket_ctx(long_profile, os.getpid(), "rt-norm-rej") as norm_sock,
        sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as norm_srv,
    ):
        assert norm_sock.parent.name == norm_digest12
        norm_srv.bind(norm_sock.as_posix())
        norm_srv.listen(5)
        norm_srv.settimeout(0.05)

        def _serve_norm_rej() -> None:
            while not norm_reject_stop.is_set():
                try:
                    c_nr, _ = norm_srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with c_nr:
                    raw_nr = c_nr.recv(65536).decode("utf-8").strip()
                    if raw_nr:
                        norm_reject_calls.append(json.loads(raw_nr))

        norm_rt_json.write_text(
            json.dumps(
                {
                    "runtimeId": "rt-norm-rej",
                    "pid": os.getpid(),
                    "transports": [{"kind": "unix", "endpoint": norm_sock.as_posix()}],
                    "authToken": "tok-norm-rej",
                }
            ),
            encoding="utf-8",
        )
        t_nr = threading.Thread(target=_serve_norm_rej, daemon=True)
        t_nr.start()
        norm_snap_dir = tmp_path / "norm-rej-snap"
        norm_snap_dir.mkdir(parents=True, exist_ok=True)
        norm_snap_dir.chmod(0o700)
        norm_snap_file = norm_snap_dir / "overrides.json"
        norm_snap_file.write_text('{"state":"first_init"}\n', encoding="utf-8")
        norm_snap_file.chmod(0o600)
        try:
            p_norm_rej = subprocess.run(
                [
                    sys.executable,
                    str(rpc_script),
                    str(norm_rt_json),
                    "full-access",
                    str(norm_reject_db),
                    raw_doubled_profile,
                    str(os.getpid()),
                    norm_snap_file.as_posix(),
                    "false",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            norm_reject_stop.set()
            norm_srv.close()
            t_nr.join(timeout=2.0)
            if norm_rt_json.exists():
                norm_rt_json.unlink()
    assert p_norm_rej.returncode == 2, p_norm_rej.stderr
    assert norm_reject_calls == [], norm_reject_calls

    # 1e. Agreeing dual keys -> passes cleanly.
    p_dual, _, _ = _run_rpc_case(
        "dual-agree",
        {"agentPermissionDefault": "full-access", "nativeChatPermissionMode": "full-access"},
    )
    assert p_dual.returncode == 0, p_dual.stderr

    # 1f. Contradictory top-level keys in RPC response -> FAIL CLOSED before any mutation.
    valid_db_baseline: dict[str, object] = {
        "agentPermissionDefault": "full-access",
        "nativeChatPermissionMode": "full-access",
    }
    p_contra, calls_contra, _ = _run_rpc_case(
        "contradictory-top",
        {"agentPermissionDefault": "full-access", "nativeChatPermissionMode": "ask"},
        db_settings=valid_db_baseline,
    )
    assert p_contra.returncode == 2, f"expected rc=2, got {p_contra.returncode}"
    assert "FAIL-CLOSED" in p_contra.stderr
    assert "contradictory" in p_contra.stderr
    assert [c["method"] for c in calls_contra] == ["settings.get"]

    # 1g. Contradictory nested agentPermission.default vs nativeChatPermissionMode -> FAIL CLOSED.
    p_contra_nested, calls_contra_nested, _ = _run_rpc_case(
        "contradictory-nested",
        {
            "nativeChatPermissionMode": "full-access",
            "agentPermission": {"default": "ask"},
        },
        db_settings=valid_db_baseline,
    )
    assert p_contra_nested.returncode == 2
    assert "FAIL-CLOSED" in p_contra_nested.stderr
    assert "contradictory" in p_contra_nested.stderr
    assert [c["method"] for c in calls_contra_nested] == ["settings.get"]

    # 1h. [R1 + P1-8] Invalid initial RPC states MUST fail closed BEFORE any mutation.
    for bad_label, bad_payload in (
        ("empty-val", {"nativeChatPermissionMode": ""}),
        ("blank-val", {"nativeChatPermissionMode": "  "}),
        ("padded-val", {"nativeChatPermissionMode": " full-access "}),
        ("missing-key", {"nestWorkspaces": True}),
        ("unknown-bypass", {"nativeChatPermissionMode": "bypass"}),
        ("unknown-default", {"nativeChatPermissionMode": "default"}),
        ("nested-empty-obj", {"nativeChatPermissionMode": "full-access", "agentPermission": {}}),
        ("nested-null", {"nativeChatPermissionMode": "full-access", "agentPermission": None}),
        ("null-val", {"nativeChatPermissionMode": "full-access", "agentPermissionDefault": None}),
        ("int-val", {"nativeChatPermissionMode": "full-access", "agentPermissionDefault": 123}),
        ("bool-val", {"nativeChatPermissionMode": "full-access", "agentPermissionDefault": True}),
        ("list-val", {"nativeChatPermissionMode": "full-access", "agentPermissionDefault": []}),
        ("dict-val", {"nativeChatPermissionMode": "full-access", "agentPermissionDefault": {}}),
        (
            "invalid-override",
            {
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"codex": "invalid"},
            },
        ),
        (
            "padded-override",
            {
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"codex": " full-access "},
            },
        ),
        (
            "empty-override-key",
            {
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"": "full-access"},
            },
        ),
        (
            "excluded-agent-override",
            {
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"openclaw": "ask"},
            },
        ),
        (
            "unknown-agent-override",
            {
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"unregistered-bot": "full-access"},
            },
        ),
        (
            "conflicting-override-aliases",
            {
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"codex": "ask"},
                "agentPermission": {
                    "default": "full-access",
                    "overrides": {"codex": "full-access"},
                },
            },
        ),
    ):
        p_bad, calls_bad, _ = _run_rpc_case(
            bad_label,
            bad_payload,
            db_settings=valid_db_baseline,
            target_mode="ask",
            get_fn=_v14285_project_get,
        )
        assert p_bad.returncode == 2, (bad_label, p_bad.returncode, p_bad.stderr)
        assert "FAIL-CLOSED" in p_bad.stderr, bad_label
        assert [c["method"] for c in calls_bad] == ["settings.get"], (bad_label, calls_bad)

    # 1i. [P1-6] Invalid RPC envelopes (result: null, omitted ok, ok: false, mismatched id on
    # settings.get, settings.getAgentLaunch, AND settings.mutateAgentLaunch) fail closed!
    p_null_env, calls_null_env, _ = _run_rpc_case(
        "null-envelope",
        {},
        db_settings=valid_db_baseline,
        raw_result=None,
    )
    assert p_null_env.returncode == 2
    assert "FAIL-CLOSED" in p_null_env.stderr
    assert [c["method"] for c in calls_null_env] == ["settings.get"]

    env_fault_cases: tuple[
        tuple[str, set[str] | None, set[str] | None, set[str] | None, dict[str, object], str], ...
    ] = (
        ("omit-ok-get", {"settings.get"}, None, None, valid_db_baseline, "full-access"),
        ("false-ok-get", None, {"settings.get"}, None, valid_db_baseline, "full-access"),
        ("bad-id-get", None, None, {"settings.get"}, valid_db_baseline, "full-access"),
        (
            "omit-ok-launch",
            {"settings.getAgentLaunch"},
            None,
            None,
            valid_db_baseline,
            "full-access",
        ),
        (
            "bad-id-launch",
            None,
            None,
            {"settings.getAgentLaunch"},
            valid_db_baseline,
            "full-access",
        ),
        (
            "omit-ok-mut",
            {"settings.mutateAgentLaunch"},
            None,
            None,
            {"agentPermissionDefault": "ask", "nativeChatPermissionMode": "ask"},
            "full-access",
        ),
        (
            "bad-id-mut",
            None,
            None,
            {"settings.mutateAgentLaunch"},
            {"agentPermissionDefault": "ask", "nativeChatPermissionMode": "ask"},
            "full-access",
        ),
    )
    for env_label, omit_s, false_s, bad_id_s, start_doc, tgt_mode in env_fault_cases:
        p_env, _, _ = _run_rpc_case(
            env_label,
            start_doc,
            target_mode=tgt_mode,
            omit_ok_on=omit_s,
            false_ok_on=false_s,
            bad_id_on=bad_id_s,
        )
        assert p_env.returncode == 2, (env_label, p_env.returncode, p_env.stderr)
        assert "FAIL-CLOSED" in p_env.stderr, env_label

    # 1j. [P1-7] Diagnostics never echo raw invalid values, raw peer RPC error codes, or targets.
    p_diag, calls_diag, _ = _run_rpc_case(
        "diag-redaction",
        {
            "nativeChatPermissionMode": "full-access",
            "agentPermissionDefault": "review-placeholder-sentinel",
        },
        db_settings=valid_db_baseline,
        rpc_auth_marker="auth-redaction-probe",
    )
    assert p_diag.returncode == 2
    assert [c["method"] for c in calls_diag] == ["settings.get"]
    assert "review-placeholder-sentinel" not in p_diag.stdout + p_diag.stderr
    assert "auth-redaction-probe" not in p_diag.stdout + p_diag.stderr

    p_err_diag, _, _ = _run_rpc_case(
        "rpc-error-redaction",
        {"nativeChatPermissionMode": "full-access"},
        rpc_error={"code": "SECRET_PEER_CODE_999", "message": "rpc-secret-leak-marker"},
    )
    assert p_err_diag.returncode == 2
    assert "SECRET_PEER_CODE_999" not in p_err_diag.stdout + p_err_diag.stderr
    assert "rpc-secret-leak-marker" not in p_err_diag.stdout + p_err_diag.stderr

    p_bad_tgt, calls_bad_tgt, _ = _run_rpc_case(
        "bad-target-redaction",
        {"nativeChatPermissionMode": "full-access"},
        target_mode="target-secret-marker",
    )
    assert p_bad_tgt.returncode == 2
    assert calls_bad_tgt == []
    assert "target-secret-marker" not in p_bad_tgt.stdout + p_bad_tgt.stderr

    # --- 2. profile-state.db precheck, offline convergence, and unconditional readback ---
    h_start = script_text.index("run_as_target() {")
    h_end = script_text.index("resolve_orca_extracted_root() {")
    db_helpers = script_text[h_start:h_end]

    db_home = tmp_path / "db-home"
    profile_dir = db_home / ".config" / "orca"
    (profile_dir / "profiles" / "local-default").mkdir(parents=True)
    db_path = profile_dir / "profiles" / "local-default" / "profile-state.db"
    lock_path = profile_dir / "orcad.lock"
    ws_dir = db_home / "workspaces"
    ws_dir.mkdir(parents=True)
    target_ws = os.path.realpath(ws_dir)

    fake_bin = tmp_path / "db-fake-bin"
    fake_bin.mkdir()
    fake_systemctl = fake_bin / "systemctl"
    fake_systemctl.write_text("#!/usr/bin/env bash\nexit 3\n", encoding="utf-8")
    fake_systemctl.chmod(0o755)
    fake_db_ss = fake_bin / "ss"
    fake_db_ss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_db_ss.chmod(0o755)

    harness = tmp_path / "db-harness.sh"
    harness.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'TARGET_USER="$(id -un)"\n'
        f'TARGET_HOME="{db_home.as_posix()}"\n' + db_helpers + '\n"$@"\n',
        encoding="utf-8",
    )
    harness.chmod(0o755)
    db_env = dict(
        os.environ,
        PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
        NOESIS_TEST_ALLOW_TMPFS_WORKSPACES="1",
    )

    def _seed_v3_db(payload_obj: Mapping[str, object], rev: int = 10) -> None:
        if db_path.exists():
            db_path.unlink()
        raw = json.dumps(payload_obj, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        con = sqlite3.connect(db_path)
        try:
            con.execute("PRAGMA user_version = 3")
            con.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con.execute("INSERT INTO profile_state_meta VALUES ('profile_id', 'local-default')")
            con.execute("INSERT INTO profile_state_meta VALUES ('revision', ?)", (str(rev),))
            con.execute(
                "INSERT INTO profile_state_documents "
                "VALUES ('settings', ?, 1, ?, 1700000000000, ?)",
                (raw, rev, digest),
            )
            con.commit()
        finally:
            con.close()

    def _run_db_check(
        mode: str, target_perm: str = "full-access"
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                bash,
                str(harness),
                "check_orca_profile_db_state",
                mode,
                db_path.as_posix(),
                profile_dir.as_posix(),
                target_ws,
                target_perm,
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )

    # 2a/2b/2c. Dual-key, nativeChatPermissionMode-only, agentPermissionDefault-only, nested,
    # and valid agentPermissionOverrides all pass.
    for valid_shape in (
        {
            "workspaceDir": target_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        {"workspaceDir": target_ws, "nativeChatPermissionMode": "full-access"},
        {"workspaceDir": target_ws, "agentPermissionDefault": "full-access"},
        {"workspaceDir": target_ws, "agentPermission": {"default": "full-access", "overrides": {}}},
        {
            "workspaceDir": target_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "ask"},
        },
    ):
        _seed_v3_db(valid_shape)
        assert _run_db_check("precheck").returncode == 0, valid_shape
        assert _run_db_check("readback").returncode == 0, valid_shape

    # 2d. [P1-1 / P1-2 / P1-3 / P2-2] Invalid/contradictory/padded/missing/override-bad DB states
    # MUST fail closed (rc=2, NOT rc=10) in precheck, offline converge (zero revision bump!), and
    # readback, and never echo raw invalid values.
    invalid_db_cases: list[tuple[str, dict[str, object], str | None]] = [
        (
            "contradictory",
            {
                "workspaceDir": target_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "ask",
            },
            None,
        ),
        (
            "present-null",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "ask",
                "agentPermissionDefault": None,
            },
            None,
        ),
        ("missing-keys", {"workspaceDir": target_ws}, None),
        (
            "padded-val",
            {"workspaceDir": target_ws, "nativeChatPermissionMode": " full-access "},
            None,
        ),
        ("blank-val", {"workspaceDir": target_ws, "nativeChatPermissionMode": "  "}, None),
        (
            "unknown-val",
            {"workspaceDir": target_ws, "nativeChatPermissionMode": "secret-raw-mode-token"},
            "secret-raw-mode-token",
        ),
        (
            "nested-empty",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermission": {},
            },
            None,
        ),
        (
            "invalid-override",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"codex": "invalid-override-sentinel"},
            },
            "invalid-override-sentinel",
        ),
        (
            "empty-override-key",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"": "full-access"},
            },
            None,
        ),
        (
            "null-overrides",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": None,
            },
            None,
        ),
        (
            "diag-placeholder",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionDefault": "review-placeholder-sentinel",
            },
            "review-placeholder-sentinel",
        ),
        (
            "excluded-agent-override",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"openclaw": "ask"},
            },
            None,
        ),
        (
            "unknown-agent-override",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"unregistered-bot": "full-access"},
            },
            "unregistered-bot",
        ),
        (
            "conflicting-override-aliases",
            {
                "workspaceDir": target_ws,
                "nativeChatPermissionMode": "full-access",
                "agentPermissionOverrides": {"codex": "ask"},
                "agentPermission": {
                    "default": "full-access",
                    "overrides": {"codex": "full-access"},
                },
            },
            None,
        ),
    ]
    for label, bad_shape, secret_sentinel in invalid_db_cases:
        _seed_v3_db(bad_shape, rev=10)
        before_bytes = db_path.read_bytes()
        pre_bad = _run_db_check("precheck", target_perm="ask")
        assert pre_bad.returncode == 2, (label, pre_bad.returncode, pre_bad.stderr)
        assert "FAIL-CLOSED" in pre_bad.stderr, label
        rb_bad = _run_db_check("readback", target_perm="ask")
        assert rb_bad.returncode == 2, (label, rb_bad.returncode, rb_bad.stderr)
        assert "FAIL-CLOSED" in rb_bad.stderr, label
        conv_bad = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "ask",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert conv_bad.returncode == 2, (label, conv_bad.returncode, conv_bad.stderr)
        assert db_path.read_bytes() == before_bytes, f"{label}: DB must not be mutated"
        if secret_sentinel is not None:
            for proc_out in (pre_bad, rb_bad, conv_bad):
                assert secret_sentinel not in proc_out.stdout + proc_out.stderr, (
                    label,
                    proc_out.stderr,
                )

    # 2d-tx. [P1-2] Revalidation INSIDE the BEGIN IMMEDIATE SQLite write transaction rejects
    # invalid state even if precheck is bypassed directly (zero revision bump).
    tx_marker = (
        '  run_as_target python3 - "$db_path" "$lock_path" "$profile_dir" "$canonical_ws" '
        '"$unit_name" "$target_perm" "${ORCA_VERSION:-1.4.288}" "$overrides_out_file" <<\'PY\'\n'
    )
    tx_start = script_text.index(tx_marker) + len(tx_marker)
    tx_end = script_text.index("\nPY\n}\n", tx_start)
    tx_script = tmp_path / "orca_offline_tx_probe.py"
    tx_script.write_text(script_text[tx_start:tx_end] + "\n", encoding="utf-8")
    _seed_v3_db(
        {
            "workspaceDir": target_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "ask",
        },
        rev=10,
    )
    tx_before = db_path.read_bytes()
    tx_proc = subprocess.run(
        [
            sys.executable,
            str(tx_script),
            db_path.as_posix(),
            lock_path.as_posix(),
            profile_dir.as_posix(),
            target_ws,
            "orca-serve.service",
            "ask",
            EXPECTED_ORCA_VERSION,
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tx_proc.returncode == 2, tx_proc.stderr
    assert "FAIL-CLOSED" in tx_proc.stderr
    assert db_path.read_bytes() == tx_before

    # 2e. Offline convergence on valid differing nativeChatPermissionMode='ask' -> 'full-access'
    # returns precheck=10, converges cleanly (rev 20->21), and passes readback.
    _seed_v3_db({"workspaceDir": "/mnt/z/workspaces", "nativeChatPermissionMode": "ask"}, rev=20)
    assert _run_db_check("precheck").returncode == 10
    conv_native = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
            "full-access",
            profile_dir.as_posix(),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert conv_native.returncode == 0, conv_native.stderr
    con_check2 = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        raw2, rev2, hash2 = con_check2.execute(
            "SELECT payload, revision, content_hash FROM profile_state_documents "
            "WHERE domain='settings'"
        ).fetchone()
    finally:
        con_check2.close()
    obj2 = json.loads(raw2)
    assert obj2["workspaceDir"] == target_ws
    assert obj2["agentPermissionDefault"] == "full-access"
    assert obj2["nativeChatPermissionMode"] == "full-access"
    assert hash2 == hashlib.sha256(raw2.encode("utf-8")).hexdigest()
    assert rev2 == 21
    assert _run_db_check("readback").returncode == 0

    # 2f. Valid differing mode fails readback when it disagrees with target.
    _seed_v3_db({"workspaceDir": target_ws, "agentPermissionDefault": "ask"})
    assert _run_db_check("precheck").returncode == 10
    rb_mismatch = _run_db_check("readback")
    assert rb_mismatch.returncode == 2
    assert "FAIL-CLOSED" in rb_mismatch.stderr

    # 2g. [P2-1] Read-only SQLite URI works for paths containing '#' and '?' with zero stray files.
    for special_dir in ("fixture#folder", "fixture?folder"):
        sp_root = tmp_path / special_dir
        sp_profile = sp_root / ".config" / "orca"
        sp_db = sp_profile / "profiles" / "local-default" / "profile-state.db"
        sp_db.parent.mkdir(parents=True, exist_ok=True)
        raw_sp = json.dumps(
            {"workspaceDir": target_ws, "nativeChatPermissionMode": "full-access"},
            separators=(",", ":"),
        )
        dig_sp = hashlib.sha256(raw_sp.encode("utf-8")).hexdigest()
        con_sp = sqlite3.connect(sp_db)
        try:
            con_sp.execute("PRAGMA user_version = 3")
            con_sp.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            con_sp.execute(
                "CREATE TABLE profile_state_documents ("
                "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con_sp.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con_sp.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con_sp.execute("INSERT INTO profile_state_meta VALUES ('profile_id', 'local-default')")
            con_sp.execute("INSERT INTO profile_state_meta VALUES ('revision', '10')")
            con_sp.execute(
                "INSERT INTO profile_state_documents "
                "VALUES ('settings', ?, 1, 10, 1700000000000, ?)",
                (raw_sp, dig_sp),
            )
            con_sp.commit()
        finally:
            con_sp.close()
        before_entries = sorted(p.name for p in tmp_path.iterdir())
        for sp_mode in ("precheck", "readback"):
            sp_proc = subprocess.run(
                [
                    bash,
                    str(harness),
                    "check_orca_profile_db_state",
                    sp_mode,
                    sp_db.as_posix(),
                    sp_profile.as_posix(),
                    target_ws,
                    "full-access",
                ],
                env=db_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert sp_proc.returncode == 0, (special_dir, sp_mode, sp_proc.stderr)
        assert sorted(p.name for p in tmp_path.iterdir()) == before_entries

    # 2h. [R3 P1-1] Offline converge full-access -> auto retains existing overrides AND pins all
    # 25 non-auto configurable agents to prior default (mirroring pinned orcad-server.js LJe).
    _seed_v3_db(
        {
            "workspaceDir": target_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "ask"},
        },
        rev=30,
    )
    conv_auto = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
            "auto",
            profile_dir.as_posix(),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert conv_auto.returncode == 0, conv_auto.stderr
    con_auto = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        auto_doc = json.loads(
            con_auto.execute(
                "SELECT payload FROM profile_state_documents WHERE domain='settings'"
            ).fetchone()[0]
        )
    finally:
        con_auto.close()
    assert auto_doc["agentPermissionDefault"] == "auto"
    assert auto_doc["nativeChatPermissionMode"] == "auto"
    assert auto_doc["agentPermissionOverrides"]["codex"] == "ask"
    assert auto_doc["agentPermissionOverrides"]["opencode"] == "full-access"
    assert auto_doc["agentPermissionOverrides"]["omp"] == "full-access"
    assert "claude" not in auto_doc["agentPermissionOverrides"]
    assert "antigravity" not in auto_doc["agentPermissionOverrides"]
    assert _run_db_check("readback", target_perm="auto").returncode == 0

    # 2i. [R3 P1-4 + P1-7] Row-parser bounds (revision=0, updated_at=2**53, revision overflow
    # 2**53-1), incompatible extra NOT NULL column without default, and custom declared column
    # type (never leaked to stderr!) fail closed with zero DB writes; nullable/defaulted extra
    # column passes cleanly.
    max_safe_int = (1 << 53) - 1
    _seed_v3_db({"workspaceDir": target_ws, "nativeChatPermissionMode": "full-access"}, rev=10)
    con_compat = sqlite3.connect(db_path)
    try:
        con_compat.execute(
            "ALTER TABLE profile_state_documents ADD COLUMN extra_note TEXT DEFAULT ''"
        )
        con_compat.commit()
    finally:
        con_compat.close()
    assert _run_db_check("precheck").returncode == 0
    assert _run_db_check("readback").returncode == 0

    for p14_label, mutate_sql in (
        (
            "revision-zero",
            "UPDATE profile_state_documents SET revision = 0 WHERE domain = 'settings';"
            "UPDATE profile_state_meta SET value = '0' WHERE key = 'revision';",
        ),
        (
            "updated-at-unsafe",
            "UPDATE profile_state_documents SET updated_at = 9007199254740992 "
            "WHERE domain = 'settings';",
        ),
        (
            "extra-notnull-no-default",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_extra TEXT NOT NULL);"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "custom-col-type-no-leak",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload SECRET_COL_TYPE_999 NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL);"
            "INSERT INTO profile_state_documents_bad SELECT * FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
    ):
        _seed_v3_db({"workspaceDir": target_ws, "nativeChatPermissionMode": "full-access"}, rev=10)
        con_m = sqlite3.connect(db_path)
        try:
            con_m.executescript(mutate_sql)
            con_m.commit()
        finally:
            con_m.close()
        before_m = db_path.read_bytes()
        for mode_m in ("precheck", "readback"):
            pm = _run_db_check(mode_m)
            assert pm.returncode == 2, (p14_label, mode_m, pm.returncode, pm.stderr)
            assert "FAIL-CLOSED" in pm.stderr, p14_label
            assert "SECRET_COL_TYPE_999" not in pm.stdout + pm.stderr
        conv_m = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "ask",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert conv_m.returncode == 2, (p14_label, conv_m.returncode, conv_m.stderr)
        assert "SECRET_COL_TYPE_999" not in conv_m.stdout + conv_m.stderr
        assert db_path.read_bytes() == before_m

    # Next revision overflow (rev = 2**53 - 1 -> next rev 2**53 exceeds MAX_SAFE_INT) blocks write.
    _seed_v3_db({"workspaceDir": target_ws, "nativeChatPermissionMode": "ask"}, rev=max_safe_int)
    before_ovf = db_path.read_bytes()
    conv_ovf = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
            "full-access",
            profile_dir.as_posix(),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert conv_ovf.returncode == 2, conv_ovf.stderr
    assert db_path.read_bytes() == before_ovf

    # 2j. [R3 P1-5] Symlinked profiles/local-default -> profiles/other-profile inside the SAME
    # Orca root MUST fail closed in precheck, converge, and readback (zero writes).
    sym_root = tmp_path / "sym-profile-home" / ".config" / "orca"
    other_prof_dir = sym_root / "profiles" / "other-profile"
    other_prof_dir.mkdir(parents=True)
    other_db = other_prof_dir / "profile-state.db"
    _write_rpc_db(
        other_db,
        {"workspaceDir": target_ws, "nativeChatPermissionMode": "ask"},
        rev=5,
    )
    sym_local = sym_root / "profiles" / "local-default"
    sym_local.symlink_to(other_prof_dir)
    sym_db = sym_local / "profile-state.db"
    sym_before = other_db.read_bytes()
    for sym_mode in ("precheck", "readback"):
        sym_chk = subprocess.run(
            [
                bash,
                str(harness),
                "check_orca_profile_db_state",
                sym_mode,
                sym_db.as_posix(),
                sym_root.as_posix(),
                target_ws,
                "ask",
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert sym_chk.returncode == 2, (sym_mode, sym_chk.returncode, sym_chk.stderr)
        assert "FAIL-CLOSED" in sym_chk.stderr
    sym_conv = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            sym_db.as_posix(),
            (sym_root / "orcad.lock").as_posix(),
            target_ws,
            "orca-serve.service",
            "full-access",
            sym_root.as_posix(),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sym_conv.returncode == 2, sym_conv.stderr
    assert other_db.read_bytes() == sym_before

    # 2k. [R3 P1-9 + R4 P1-7] Failed ss, wildcard 0.0.0.0:6771, non-loopback 100.64.0.10:6768,
    # and interface-bound managed portal 100.64.0.10:9200 block offline converge_orca_workspace_dir.
    _seed_v3_db({"workspaceDir": "/mnt/z/workspaces", "nativeChatPermissionMode": "ask"}, rev=12)
    bind_before = db_path.read_bytes()
    for off_label, bad_ss_body in (
        ("ss-fail", "exit 1"),
        ("wildcard-6771", "echo 'LISTEN 0 128 0.0.0.0:6771 0.0.0.0:*'\nexit 0"),
        ("nonloop-6768", "echo 'LISTEN 0 128 100.64.0.10:6768 0.0.0.0:*'\nexit 0"),
        ("nonloop-xerj-9200", "echo 'LISTEN 0 128 100.64.0.10:9200 0.0.0.0:*'\nexit 0"),
    ):
        fake_db_ss.write_text(f"#!/usr/bin/env bash\n{bad_ss_body}\n", encoding="utf-8")
        fake_db_ss.chmod(0o755)
        off_conv = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "full-access",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert off_conv.returncode == 2, (off_label, off_conv.returncode, off_conv.stderr)
        assert "FAIL-CLOSED" in off_conv.stderr, off_label
        assert db_path.read_bytes() == bind_before
    fake_db_ss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_db_ss.chmod(0o755)

    # 2l. [R4 P1-4] Contradictory profile revision across documents, automations, and parts tables
    # MUST fail closed across precheck, online_precheck, readback, and offline converge.
    other_ui_raw = json.dumps({"unrelated": True}, separators=(",", ":"))
    other_ui_hash = hashlib.sha256(other_ui_raw.encode("utf-8")).hexdigest()
    auto_run_raw = json.dumps({"id": "run-1"}, separators=(",", ":"))
    auto_run_hash = hashlib.sha256(auto_run_raw.encode("utf-8")).hexdigest()
    rev_contradiction_cases: tuple[tuple[str, str | None, str, tuple[object, ...]], ...] = (
        (
            "unrelated-doc-rev-11",
            None,
            "INSERT INTO profile_state_documents VALUES ('ui', ?, 1, 11, 1700000000000, ?)",
            (other_ui_raw, other_ui_hash),
        ),
        (
            "automation-meta-rev-11",
            None,
            "INSERT INTO profile_state_automation_runs_meta "
            "VALUES ('automationRuns', 'runs', 1, 11, 1700000000000, ?)",
            (other_ui_hash,),
        ),
        (
            "automation-run-rev-11",
            None,
            "INSERT INTO profile_state_automation_runs "
            "VALUES ('run-1', 0, ?, ?, 11, 1700000000000)",
            (auto_run_raw, auto_run_hash),
        ),
        (
            "parts-meta-rev-11",
            "CREATE TABLE profile_state_document_parts_meta ("
            "domain TEXT PRIMARY KEY NOT NULL, domain_version INTEGER NOT NULL, "
            "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL, "
            "content_hash TEXT NOT NULL, legacy_revision INTEGER);"
            "CREATE TABLE profile_state_document_parts ("
            "domain TEXT NOT NULL, part_key TEXT NOT NULL, ordinal INTEGER NOT NULL, "
            "payload TEXT NOT NULL, content_hash TEXT NOT NULL, PRIMARY KEY (domain, part_key));",
            "INSERT INTO profile_state_document_parts_meta "
            "VALUES ('worktreeMeta', 1, 11, 1700000000000, ?, NULL)",
            (other_ui_hash,),
        ),
    )
    for rev_label, ddl_sql, ins_sql, ins_params in rev_contradiction_cases:
        _seed_v3_db(
            {
                "workspaceDir": target_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            },
            rev=10,
        )
        con_rev = sqlite3.connect(db_path)
        try:
            if ddl_sql is not None:
                con_rev.executescript(ddl_sql)
            con_rev.execute(ins_sql, ins_params)
            con_rev.commit()
        finally:
            con_rev.close()
        rev_before = db_path.read_bytes()
        for rev_mode in ("precheck", "online_precheck", "readback"):
            pr = _run_db_check(rev_mode)
            assert pr.returncode == 2, (rev_label, rev_mode, pr.returncode, pr.stderr)
        conv_rev = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "ask",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert conv_rev.returncode == 2, (rev_label, conv_rev.returncode, conv_rev.stderr)
        assert db_path.read_bytes() == rev_before

    # 2m. [R4 P1-5 + R5 P1-4] Extra NOT NULL DEFAULT NULL / (NULL) / ((NULL)) columns MUST fail
    # closed across all modes with zero DB writes.
    for nn_def_label, nn_sql in (
        (
            "default-null",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT NULL);"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "default-paren-null",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT (NULL));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "default-double-paren-null",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT ((NULL)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "default-commented-null",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT ((NULL /* default */)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "default-nullif-expr",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT (NULLIF(1,1)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
    ):
        _seed_v3_db(
            {
                "workspaceDir": target_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            },
            rev=10,
        )
        con_nn = sqlite3.connect(db_path)
        try:
            con_nn.executescript(nn_sql)
            con_nn.commit()
        finally:
            con_nn.close()
        nn_before = db_path.read_bytes()
        for nn_mode in ("precheck", "online_precheck", "readback"):
            p_nn = _run_db_check(nn_mode)
            assert p_nn.returncode == 2, (nn_def_label, nn_mode, p_nn.returncode, p_nn.stderr)
        conv_nn = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "ask",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert conv_nn.returncode == 2, (nn_def_label, conv_nn.stderr)
        assert db_path.read_bytes() == nn_before

    # 2n. [R4 P1-6] Pre-migration schema v2 is allowed ONLY on offline precheck/converge, and
    # REJECTED on online_precheck & readback.
    _write_rpc_db(
        db_path,
        {
            "workspaceDir": target_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        rev=10,
        user_version=2,
    )
    assert _run_db_check("precheck").returncode == 0
    assert _run_db_check("online_precheck").returncode == 2
    assert _run_db_check("readback").returncode == 2

    # 2o. [R4 P1-9 + R5 P1-2 + P1-3 + P1-9] Non-finite JSON (1e309, NaN, and 310-digit integer
    # 10**309) MUST fail closed with zero DB commits across precheck, online_precheck, readback,
    # and offline converge; padded workspaceDir MUST NOT pass online_precheck (rc=2, NOT 10).
    for nf_label, nf_raw in (
        (
            "large-exponent-inf",
            json.dumps(
                {
                    "workspaceDir": target_ws,
                    "agentPermissionDefault": "ask",
                    "nativeChatPermissionMode": "ask",
                },
                separators=(",", ":"),
            )[:-1]
            + ',"metric":1e309}',
        ),
        (
            "nan-literal",
            json.dumps(
                {
                    "workspaceDir": target_ws,
                    "agentPermissionDefault": "ask",
                    "nativeChatPermissionMode": "ask",
                },
                separators=(",", ":"),
            )[:-1]
            + ',"metric":NaN}',
        ),
        (
            "310-digit-integer-overflow",
            json.dumps(
                {
                    "workspaceDir": target_ws,
                    "agentPermissionDefault": "ask",
                    "nativeChatPermissionMode": "ask",
                },
                separators=(",", ":"),
            )[:-1]
            + f',"metric":{big_int_310}}}',
        ),
    ):
        _seed_v3_db({"workspaceDir": target_ws, "agentPermissionDefault": "ask"}, rev=10)
        nf_hash = hashlib.sha256(nf_raw.encode("utf-8")).hexdigest()
        con_nf = sqlite3.connect(db_path)
        try:
            con_nf.execute(
                "UPDATE profile_state_documents SET payload=?, content_hash=? "
                "WHERE domain='settings'",
                (nf_raw, nf_hash),
            )
            con_nf.commit()
        finally:
            con_nf.close()
        nf_before = db_path.read_bytes()
        for nf_mode in ("precheck", "online_precheck", "readback"):
            p_nf = _run_db_check(nf_mode, target_perm="ask")
            assert p_nf.returncode == 2, (nf_label, nf_mode, p_nf.returncode, p_nf.stderr)
        conv_nf = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "full-access",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert conv_nf.returncode == 2, (nf_label, conv_nf.returncode, conv_nf.stderr)
        assert db_path.read_bytes() == nf_before

    # [R5 P1-2] Leading or trailing whitespace on workspaceDir MUST return 10 on offline precheck
    # (needs rewrite) and MUST fail closed (exit 2, NOT 10) on online_precheck and readback.
    for pad_ws_label, pad_ws_val in (
        ("trailing-space", f"{target_ws} "),
        ("leading-space", f" {target_ws}"),
    ):
        _seed_v3_db(
            {
                "workspaceDir": pad_ws_val,
                "agentPermissionDefault": "ask",
                "nativeChatPermissionMode": "ask",
            },
            rev=10,
        )
        assert _run_db_check("precheck", target_perm="full-access").returncode == 10, pad_ws_label
        assert _run_db_check("online_precheck", target_perm="full-access").returncode == 2, (
            pad_ws_label
        )
        assert _run_db_check("readback", target_perm="ask").returncode == 2, pad_ws_label

    # [R5 P1-3] Single-snapshot WAL reads: BEGIN DEFERRED present in all 4 read-only validators
    # across setup + doctor, and a WAL-mode DB passes precheck/online_precheck/readback cleanly.
    doctor_text = DOCTOR_SH.read_text(encoding="utf-8")
    assert script_text.count('con.execute("BEGIN DEFERRED")') >= 2
    assert doctor_text.count('con.execute("BEGIN DEFERRED")') >= 2
    _seed_v3_db(
        {
            "workspaceDir": target_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        rev=10,
    )
    con_wal = sqlite3.connect(db_path)
    try:
        con_wal.execute("PRAGMA journal_mode=WAL")
        con_wal.commit()
    finally:
        con_wal.close()
    for wal_mode_chk in ("precheck", "online_precheck", "readback"):
        assert _run_db_check(wal_mode_chk).returncode == 0, wal_mode_chk

    # [R6 P1-2 + R7 P1-2] Atomic override capture from committing transaction, already-converged
    # snapshot, AND first-init under ambient umask 0002: MUST require a 0700 private dir, emit
    # strict 0600 file permissions (never 0664), explicitly distinguish existing vs first_init,
    # and fail closed on missing/mismatched/group-writable snapshots!
    for cap_label, init_perm in (("committed-write", "ask"), ("already-converged", "full-access")):
        _seed_v3_db(
            {
                "workspaceDir": target_ws,
                "agentPermissionDefault": init_perm,
                "nativeChatPermissionMode": init_perm,
                "agentPermissionOverrides": {"codex": "ask"},
            },
            rev=10,
        )
        priv_dir = tmp_path / f"r7-p1-2-priv-{cap_label}"
        priv_dir.mkdir(parents=True, exist_ok=True)
        priv_dir.chmod(0o700)
        ovr_out = priv_dir / "overrides.json"
        if ovr_out.exists():
            ovr_out.unlink()
        p_cap = subprocess.run(
            [
                bash,
                "-c",
                'umask 0002; "$1" converge_orca_workspace_dir "$2" "$3" "$4" "$5" "$6" "$7" "$8"',
                "_",
                str(harness),
                db_path.as_posix(),
                lock_path.as_posix(),
                target_ws,
                "orca-serve.service",
                "full-access",
                profile_dir.as_posix(),
                ovr_out.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_cap.returncode == 0, (cap_label, p_cap.stderr)
        assert ovr_out.is_file(), cap_label
        assert not ovr_out.is_symlink(), cap_label
        assert (ovr_out.stat().st_mode & 0o777) == 0o600, (
            cap_label,
            oct(ovr_out.stat().st_mode & 0o777),
        )
        captured_ovr = json.loads(ovr_out.read_text(encoding="utf-8"))
        assert captured_ovr == {"state": "existing", "overrides": {"codex": "ask"}}, (
            cap_label,
            captured_ovr,
        )
        p_ver_ok = subprocess.run(
            [
                bash,
                str(harness),
                "verify_offline_overrides_snapshot",
                ovr_out.as_posix(),
                "true",
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_ver_ok.returncode == 0, (cap_label, p_ver_ok.stderr)
        p_ver_mismatch = subprocess.run(
            [
                bash,
                str(harness),
                "verify_offline_overrides_snapshot",
                ovr_out.as_posix(),
                "false",
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_ver_mismatch.returncode == 2, (cap_label, p_ver_mismatch.stderr)

    # Non-private 0755 parent dir MUST be rejected when writing override snapshot.
    non_priv_dir = tmp_path / "r7-p1-2-non-priv-0755"
    non_priv_dir.mkdir(parents=True, exist_ok=True)
    non_priv_dir.chmod(0o755)
    p_non_priv = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            db_path.as_posix(),
            lock_path.as_posix(),
            target_ws,
            "orca-serve.service",
            "full-access",
            profile_dir.as_posix(),
            (non_priv_dir / "overrides.json").as_posix(),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_non_priv.returncode == 2, p_non_priv.stderr
    assert not (non_priv_dir / "overrides.json").exists()

    # First-init (no DB yet in canonical ancestry) under umask 0002 writes explicit 0600
    # {"state":"first_init"} which passes verify_offline_overrides_snapshot(..., false) and
    # fails for a pre-existing DB (true).
    first_init_dir = tmp_path / "r7-p1-2-first-init-priv"
    first_init_dir.mkdir(parents=True, exist_ok=True)
    first_init_dir.chmod(0o700)
    first_init_snap = first_init_dir / "overrides.json"
    first_init_profile = tmp_path / "r8-first-init-profile"
    (first_init_profile / "profiles" / "local-default").mkdir(parents=True, exist_ok=True)
    absent_db = first_init_profile / "profiles" / "local-default" / "profile-state.db"
    # A first-init marker is only valid for the canonical database in this profile.
    wrong_name = subprocess.run(
        [
            bash,
            str(harness),
            "converge_orca_workspace_dir",
            str(absent_db.with_name("other.db")),
            str(first_init_profile / "orcad.lock"),
            target_ws,
            "orca-serve.service",
            "full-access",
            str(first_init_profile),
            str(first_init_snap),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrong_name.returncode == 2
    assert not first_init_snap.exists()

    p_fi = subprocess.run(
        [
            bash,
            "-c",
            'umask 0002; "$1" converge_orca_workspace_dir "$2" "$3" "$4" "$5" "$6" "$7" "$8"',
            "_",
            str(harness),
            absent_db.as_posix(),
            (first_init_profile / "orcad.lock").as_posix(),
            target_ws,
            "orca-serve.service",
            "full-access",
            first_init_profile.as_posix(),
            first_init_snap.as_posix(),
        ],
        env=db_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fi.returncode == 0, p_fi.stderr
    assert (first_init_snap.stat().st_mode & 0o777) == 0o600
    assert json.loads(first_init_snap.read_text(encoding="utf-8")) == {"state": "first_init"}
    assert (
        subprocess.run(
            [
                bash,
                str(harness),
                "verify_offline_overrides_snapshot",
                first_init_snap.as_posix(),
                "false",
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )
    assert (
        subprocess.run(
            [
                bash,
                str(harness),
                "verify_offline_overrides_snapshot",
                first_init_snap.as_posix(),
                "true",
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 2
    )
    assert (
        subprocess.run(
            [
                bash,
                str(harness),
                "verify_offline_overrides_snapshot",
                (first_init_dir / "missing.json").as_posix(),
                "true",
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 2
    )

    # Arbitrary dir name without noesis-orca-overrides. prefix -> completely untouched!
    victim_dir = tmp_path / "not-an-override-dir"
    victim_dir.mkdir(parents=True, exist_ok=True)
    victim_dir.chmod(0o700)
    victim_file = victim_dir / "overrides.json"
    victim_file.write_text("untouched\n", encoding="utf-8")
    victim_file.chmod(0o600)
    assert (
        subprocess.run(
            [bash, str(harness), "cleanup_offline_overrides_snapshot", victim_dir.as_posix()],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )
    assert victim_file.is_file()

    # [R6 P1-3] Padded or control-char NOESIS_WORKSPACES_ROOT rejected BEFORE any DB commit.
    _seed_v3_db(
        {
            "workspaceDir": "/mnt/z/workspaces",
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
        },
        rev=10,
    )
    pad_target_before = db_path.read_bytes()
    for bad_ws_target in (f"{target_ws} ", f" {target_ws}", f"{target_ws}\n"):
        p_bad_ws = subprocess.run(
            [
                bash,
                str(harness),
                "converge_orca_workspace_dir",
                db_path.as_posix(),
                lock_path.as_posix(),
                bad_ws_target,
                "orca-serve.service",
                "full-access",
                profile_dir.as_posix(),
            ],
            env=db_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_bad_ws.returncode == 2, (bad_ws_target, p_bad_ws.stderr)
        assert db_path.read_bytes() == pad_target_before

    # --- 3. noesis_remote_doctor.sh schema/identity/hash/overrides/RPC/target/URI/redaction ---
    doc_home = tmp_path / "doc-home"
    for rel in (
        ".local/share/mise/shims",
        ".local/bin",
        ".local/npm-global/bin",
        ".local/opt/orca-server/bin",
        ".config/orca/profiles/local-default",
        "workspaces",
    ):
        (doc_home / rel).mkdir(parents=True, exist_ok=True)

    doc_profile_path = (
        "$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.local/npm-global/bin:$PATH"
    )
    (doc_home / ".profile").write_text(
        f'export PATH="{doc_profile_path}"\n',
        encoding="utf-8",
    )
    (doc_home / ".bash_profile").write_text('source "$HOME/.profile"\n', encoding="utf-8")

    doc_ws = (doc_home / "workspaces").as_posix()
    doc_repo = (doc_home / "noesis").as_posix()
    doc_setups = json.dumps(
        {"ok": True, "result": {"setups": [{"path": doc_repo, "worktreeBasePath": doc_ws}]}}
    )
    doc_status = json.dumps(
        {
            "ok": True,
            "result": {
                "runtime": {
                    "state": "ready",
                    "reachable": True,
                    "capabilities": ["browser.headless.v1"],
                },
                "graph": {"state": "ready"},
            },
        }
    )
    doc_orca_calls_log = tmp_path / "doc-orca-calls.log"
    doc_orca = doc_home / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
    doc_orca.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{doc_orca_calls_log}"\n'
        'if [[ "$1" == "project" && "$2" == "setups" ]]; then\n'
        f"  printf '%s\\n' '{doc_setups}'\n"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' '{doc_status}'\n",
        encoding="utf-8",
    )
    doc_orca.chmod(0o755)

    doc_fake_bin = tmp_path / "doc-fake-bin"
    doc_fake_bin.mkdir()
    doc_curl = doc_fake_bin / "curl"
    doc_curl.write_text("#!/usr/bin/env bash\nprintf '000'\n", encoding="utf-8")
    doc_curl.chmod(0o755)
    doc_systemctl = doc_fake_bin / "systemctl"
    doc_systemctl.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ -n "${NOESIS_TEST_SYSTEMCTL_SHOW+x}" ]]; then\n'
        '  printf "%s\\n" "${NOESIS_TEST_SYSTEMCTL_SHOW}"\n'
        "  exit 0\n"
        "fi\n"
        "echo 'ActiveState=active'\n"
        f"echo 'MainPID={os.getpid()}'\n"
        'echo "Environment=ORCA_USER_DATA_PATH=${HOME}/.config/orca"\n',
        encoding="utf-8",
    )
    doc_systemctl.chmod(0o755)
    doc_ss = doc_fake_bin / "ss"
    doc_ss.write_text(
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\n"
        "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\n"
        "EOF\n",
        encoding="utf-8",
    )
    doc_ss.chmod(0o755)

    doc_db = doc_home / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
    doc_rt = doc_home / ".config" / "orca" / "orca-runtime.json"

    def _seed_doc_db(
        settings_obj: Mapping[str, object],
        *,
        target_db: Path = doc_db,
        profile_id: str = "local-default",
        content_hash_override: str | None = None,
        extra_doc: bool = False,
        duplicate_settings_table: bool = False,
        user_version: int = 3,
    ) -> None:
        if target_db.exists():
            target_db.unlink()
        raw_doc = json.dumps(settings_obj, separators=(",", ":"))
        digest = (
            content_hash_override
            if content_hash_override is not None
            else hashlib.sha256(raw_doc.encode("utf-8")).hexdigest()
        )
        con = sqlite3.connect(target_db)
        try:
            con.execute(f"PRAGMA user_version = {user_version}")
            con.execute(
                "CREATE TABLE profile_state_meta "
                "(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)"
            )
            if duplicate_settings_table:
                con.execute(
                    "CREATE TABLE profile_state_documents ("
                    "domain TEXT NOT NULL, payload TEXT NOT NULL, "
                    "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                    "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
                )
            else:
                con.execute(
                    "CREATE TABLE profile_state_documents ("
                    "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
                    "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                    "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
                )
            con.execute(
                "CREATE TABLE profile_state_automation_runs_meta ("
                "domain TEXT PRIMARY KEY NOT NULL, presence TEXT NOT NULL, "
                "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE profile_state_automation_runs ("
                "run_id TEXT PRIMARY KEY NOT NULL, ordinal INTEGER NOT NULL, "
                "payload TEXT NOT NULL, content_hash TEXT NOT NULL, "
                "revision INTEGER NOT NULL, updated_at INTEGER NOT NULL)"
            )
            con.execute("INSERT INTO profile_state_meta VALUES ('profile_id', ?)", (profile_id,))
            con.execute("INSERT INTO profile_state_meta VALUES ('revision', '10')")
            con.execute(
                "INSERT INTO profile_state_documents "
                "VALUES ('settings', ?, 1, 10, 1700000000000, ?)",
                (raw_doc, digest),
            )
            if duplicate_settings_table:
                con.execute(
                    "INSERT INTO profile_state_documents "
                    "VALUES ('settings', ?, 1, 10, 1700000000000, ?)",
                    (raw_doc, digest),
                )
            if extra_doc:
                other_raw = json.dumps({"unrelated": True}, separators=(",", ":"))
                other_hash = hashlib.sha256(other_raw.encode("utf-8")).hexdigest()
                con.execute(
                    "INSERT INTO profile_state_documents VALUES ('ui', ?, 1, 10, 1700000000000, ?)",
                    (other_raw, other_hash),
                )
            con.commit()
        finally:
            con.close()

    last_doc_auto_methods: list[str] = []

    def _run_doc(
        *,
        home_override: Path = doc_home,
        extra_env: dict[str, str] | None = None,
        live_rpc: bool = True,
    ) -> tuple[dict[str, dict[str, object]], subprocess.CompletedProcess[str]]:
        last_doc_auto_methods.clear()
        env = dict(
            os.environ,
            HOME=home_override.as_posix(),
            MISE_TRUSTED_CONFIG_PATHS=REPO_ROOT.as_posix(),
            PATH=f"{doc_fake_bin}:{os.environ.get('PATH', '')}",
            NOESIS_TEST_ALLOW_TMPFS_WORKSPACES="1",
        )
        env.pop("NOESIS_WORKSPACES_ROOT", None)
        env.pop("NOESIS_REPO_ROOT", None)
        env.pop("TIER0_WORKSPACES_DIR", None)
        env.pop("NOESIS_ORCA_AGENT_PERMISSION_DEFAULT", None)
        if extra_env:
            env.update(extra_env)

        rt_file = home_override / ".config" / "orca" / "orca-runtime.json"
        if not live_rpc:
            proc = subprocess.run(
                [bash, str(DOCTOR_SH), "--json"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.stdout.strip(), f"Empty doctor output; stderr={proc.stderr}"
            parsed = json.loads(proc.stdout)
            raw_checks = parsed["checks"]
            assert isinstance(raw_checks, dict)
            checks: dict[str, dict[str, object]] = {
                str(k): v for k, v in raw_checks.items() if isinstance(v, dict)
            }
            return checks, proc

        db_target = (
            home_override / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
        )
        home_ws_str = (home_override / "workspaces").as_posix()
        home_repo_str = (home_override / "noesis").as_posix()
        stop_d = threading.Event()
        with (
            _pinned_orca_socket_ctx(
                home_override / ".config" / "orca", os.getpid(), "doc-rt-auto"
            ) as auto_sock,
            sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as auto_srv,
        ):
            auto_srv.bind(auto_sock.as_posix())
            auto_srv.listen(5)
            auto_srv.settimeout(0.05)

            def _serve_auto() -> None:
                while not stop_d.is_set():
                    try:
                        conn, _ = auto_srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    with conn:
                        raw = conn.recv(65536).decode("utf-8").strip()
                        if not raw:
                            continue
                        req = json.loads(raw)
                        method = str(req.get("method") or "")
                        last_doc_auto_methods.append(method)
                        cur_s: dict[str, object] = {}
                        if db_target.is_file():
                            con_r = sqlite3.connect(f"{db_target.as_uri()}?mode=ro", uri=True)
                            try:
                                row = con_r.execute(
                                    "SELECT payload FROM profile_state_documents "
                                    "WHERE domain='settings'"
                                ).fetchone()
                                if row and isinstance(row[0], str):
                                    loaded = json.loads(row[0])
                                    if isinstance(loaded, dict):
                                        cur_s = loaded
                            except (sqlite3.Error, json.JSONDecodeError):
                                cur_s = {}
                            finally:
                                con_r.close()
                        if method == "status.get":
                            resp: dict[str, object] = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {
                                    "runtimeId": "doc-rt-auto",
                                    "graphStatus": "ready",
                                    "capabilities": ["browser.headless.v1"],
                                },
                            }
                        elif method == "projectHostSetup.list":
                            resp = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {
                                    "setups": [
                                        {"path": home_repo_str, "worktreeBasePath": home_ws_str}
                                    ]
                                },
                            }
                        elif method == "settings.get":
                            resp = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {"settings": cur_s},
                            }
                        elif method == "settings.getAgentLaunch":
                            resp = {
                                "id": req.get("id"),
                                "ok": True,
                                "result": {"settings": _v14285_agent_launch_view(cur_s)},
                            }
                        else:
                            resp = {
                                "id": req.get("id"),
                                "ok": False,
                                "error": {"code": "UNKNOWN_METHOD"},
                            }
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

            rt_file.write_text(
                json.dumps(
                    {
                        "runtimeId": "doc-rt-auto",
                        "pid": os.getpid(),
                        "transports": [{"kind": "unix", "endpoint": auto_sock.as_posix()}],
                        "authToken": "doc-auto-tok",
                    }
                ),
                encoding="utf-8",
            )
            t_auto = threading.Thread(target=_serve_auto, daemon=True)
            t_auto.start()
            try:
                proc = subprocess.run(
                    [bash, str(DOCTOR_SH), "--json"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            finally:
                stop_d.set()
                auto_srv.close()
                t_auto.join(timeout=2.0)
                if rt_file.exists():
                    rt_file.unlink()
        assert proc.stdout.strip(), f"Empty doctor output; stderr={proc.stderr}"
        parsed = json.loads(proc.stdout)
        raw_checks = parsed["checks"]
        assert isinstance(raw_checks, dict)
        checks = {str(k): v for k, v in raw_checks.items() if isinstance(v, dict)}
        return checks, proc

    def _run_doc_with_settings(
        settings_obj: Mapping[str, object],
        *,
        extra_env: dict[str, str] | None = None,
        live_rpc: bool = True,
    ) -> dict[str, object]:
        if doc_rt.exists():
            doc_rt.unlink()
        _seed_doc_db(settings_obj)
        checks, _ = _run_doc(extra_env=extra_env, live_rpc=live_rpc)
        return checks["orca_agent_permission_safe"]

    # 3a/3b/3c: typed dual-key, agentPermissionDefault-only, and extra unrelated domain PASS;
    # legacy-only nativeChatPermissionMode AND nested-only agentPermission WITHOUT top-level
    # agentPermissionDefault FAIL live launch check because pinned kS/ZCa omits agentPermission
    # unless top-level agentPermissionDefault is a valid vOe mode (R5 P2-1).
    for ok_settings in (
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        {"workspaceDir": doc_ws, "agentPermissionDefault": "full-access"},
    ):
        chk = _run_doc_with_settings(ok_settings)
        assert chk["ok"] is True, (ok_settings, chk)

    for untyped_doc_settings in (
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access"},
        {"workspaceDir": doc_ws, "agentPermission": {"default": "full-access", "overrides": {}}},
    ):
        chk_untyped_doc = _run_doc_with_settings(untyped_doc_settings)
        assert chk_untyped_doc["ok"] is False, (untyped_doc_settings, chk_untyped_doc)

    _seed_doc_db(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        extra_doc=True,
    )
    checks_extra, _ = _run_doc()
    assert checks_extra["orca_agent_permission_safe"]["ok"] is True, checks_extra

    # 3d: contradictory keys FAIL CLOSED with perm_conflict=True.
    chk_contra = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "ask",
        }
    )
    assert chk_contra["ok"] is False, chk_contra
    assert "perm_conflict=True" in str(chk_contra["detail"])

    # 3e: empty/padded/malformed/unknown-agent/conflicting-override-aliases/sentinel FAIL CLOSED.
    chk_empty = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "",
        }
    )
    assert chk_empty["ok"] is False, chk_empty
    assert "nativeChatPermissionMode=invalid" in str(chk_empty["detail"])

    for bad_doc_case in (
        {"workspaceDir": doc_ws},
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": " full-access "},
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access", "agentPermission": {}},
        {
            "workspaceDir": doc_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "invalid"},
        },
        {
            "workspaceDir": doc_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"": "full-access"},
        },
        {
            "workspaceDir": doc_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"unregistered-bot": "full-access"},
        },
        {
            "workspaceDir": doc_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"openclaw": "full-access"},
        },
        {
            "workspaceDir": doc_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "ask"},
            "agentPermission": {
                "default": "full-access",
                "overrides": {"codex": "full-access"},
            },
        },
        {
            "workspaceDir": doc_ws,
            "nativeChatPermissionMode": "full-access",
            "agentPermissionDefault": "review-placeholder-sentinel",
        },
    ):
        chk_bad = _run_doc_with_settings(bad_doc_case)
        assert chk_bad["ok"] is False, (bad_doc_case, chk_bad)
        assert "review-placeholder-sentinel" not in str(chk_bad["detail"])

    # 3f. [R3 P1-4 + P1-5] Doctor rejects mismatched profile_id, wrong content_hash, duplicate
    # settings rows, invalid user_version, revision=0, updated_at=2**53, extra NOT NULL column
    # without default, AND symlinked profiles/local-default on BOTH permission & worktree checks.
    _seed_doc_db(
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access"},
        profile_id="other-profile",
    )
    chk_pid, _ = _run_doc()
    assert chk_pid["orca_agent_permission_safe"]["ok"] is False
    assert chk_pid["orca_worktree_base_path"]["ok"] is False
    assert "db_integrity=profile_id_mismatch" in str(
        chk_pid["orca_agent_permission_safe"]["detail"]
    )

    _seed_doc_db(
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access"},
        content_hash_override="0" * 64,
    )
    chk_hash, _ = _run_doc()
    assert chk_hash["orca_agent_permission_safe"]["ok"] is False
    assert chk_hash["orca_worktree_base_path"]["ok"] is False
    assert "db_integrity=hash_mismatch" in str(chk_hash["orca_agent_permission_safe"]["detail"])

    _seed_doc_db(
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access"},
        duplicate_settings_table=True,
    )
    chk_dup, _ = _run_doc()
    assert chk_dup["orca_agent_permission_safe"]["ok"] is False
    assert chk_dup["orca_worktree_base_path"]["ok"] is False

    _seed_doc_db(
        {"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access"},
        user_version=0,
    )
    chk_uv, _ = _run_doc()
    assert chk_uv["orca_agent_permission_safe"]["ok"] is False
    assert chk_uv["orca_worktree_base_path"]["ok"] is False
    assert "db_integrity=schema_invalid" in str(chk_uv["orca_agent_permission_safe"]["detail"])

    for doc_p14_label, doc_p14_sql in (
        (
            "rev-zero",
            "UPDATE profile_state_documents SET revision = 0 WHERE domain = 'settings';"
            "UPDATE profile_state_meta SET value = '0' WHERE key = 'revision';",
        ),
        (
            "updated-at-unsafe",
            "UPDATE profile_state_documents SET updated_at = 9007199254740992 "
            "WHERE domain = 'settings';",
        ),
        (
            "extra-notnull",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_extra TEXT NOT NULL);"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
    ):
        _seed_doc_db({"workspaceDir": doc_ws, "nativeChatPermissionMode": "full-access"})
        con_d14 = sqlite3.connect(doc_db)
        try:
            con_d14.executescript(doc_p14_sql)
            con_d14.commit()
        finally:
            con_d14.close()
        chk_d14, _ = _run_doc()
        assert chk_d14["orca_agent_permission_safe"]["ok"] is False, (doc_p14_label, chk_d14)
        assert chk_d14["orca_worktree_base_path"]["ok"] is False, (doc_p14_label, chk_d14)

    # [R4 P1-4 + P1-5 + P1-6 + P1-9] Doctor rejects v2 schema, extra NOT NULL DEFAULT NULL,
    # contradictory revision across unrelated doc/automations/parts, and non-finite 1e309 JSON
    # on BOTH orca_agent_permission_safe AND orca_worktree_base_path!
    _seed_doc_db(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        user_version=2,
    )
    chk_v2_doc, _ = _run_doc()
    assert chk_v2_doc["orca_agent_permission_safe"]["ok"] is False
    assert chk_v2_doc["orca_worktree_base_path"]["ok"] is False

    # [R4 P1-5 + R5 P1-4] Extra NOT NULL DEFAULT NULL / ((NULL)) fail on BOTH doctor checks.
    for doc_nn_label, doc_nn_sql in (
        (
            "DEFAULT NULL",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT NULL);"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "DEFAULT ((NULL))",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT ((NULL)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "DEFAULT ((NULL /* default */))",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT ((NULL /* default */)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
        (
            "DEFAULT (NULLIF(1,1))",
            "CREATE TABLE profile_state_documents_bad ("
            "domain TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL, "
            "domain_version INTEGER NOT NULL, revision INTEGER NOT NULL, "
            "updated_at INTEGER NOT NULL, content_hash TEXT NOT NULL, "
            "req_null TEXT NOT NULL DEFAULT (NULLIF(1,1)));"
            "INSERT INTO profile_state_documents_bad "
            "SELECT domain, payload, domain_version, revision, updated_at, content_hash, 'x' "
            "FROM profile_state_documents;"
            "DROP TABLE profile_state_documents;"
            "ALTER TABLE profile_state_documents_bad RENAME TO profile_state_documents;",
        ),
    ):
        _seed_doc_db(
            {
                "workspaceDir": doc_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            }
        )
        con_dnn = sqlite3.connect(doc_db)
        try:
            con_dnn.executescript(doc_nn_sql)
            con_dnn.commit()
        finally:
            con_dnn.close()
        chk_dnn, _ = _run_doc()
        assert chk_dnn["orca_agent_permission_safe"]["ok"] is False, doc_nn_label
        assert chk_dnn["orca_worktree_base_path"]["ok"] is False, doc_nn_label

    for doc_rev_label, doc_ddl, doc_ins, doc_params in rev_contradiction_cases:
        _seed_doc_db(
            {
                "workspaceDir": doc_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            }
        )
        con_dr = sqlite3.connect(doc_db)
        try:
            if doc_ddl is not None:
                con_dr.executescript(doc_ddl)
            con_dr.execute(doc_ins, doc_params)
            con_dr.commit()
        finally:
            con_dr.close()
        chk_dr, _ = _run_doc()
        assert chk_dr["orca_agent_permission_safe"]["ok"] is False, (doc_rev_label, chk_dr)
        assert chk_dr["orca_worktree_base_path"]["ok"] is False, (doc_rev_label, chk_dr)

    for doc_nf_lbl, doc_nf_suffix in (
        ("1e309", ',"big":1e309}'),
        ("310-digit-int", f',"big":{big_int_310}}}'),
    ):
        _seed_doc_db(
            {
                "workspaceDir": doc_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            }
        )
        doc_inf_raw = (
            json.dumps(
                {
                    "workspaceDir": doc_ws,
                    "agentPermissionDefault": "full-access",
                    "nativeChatPermissionMode": "full-access",
                },
                separators=(",", ":"),
            )[:-1]
            + doc_nf_suffix
        )
        doc_inf_hash = hashlib.sha256(doc_inf_raw.encode("utf-8")).hexdigest()
        con_dinf = sqlite3.connect(doc_db)
        try:
            con_dinf.execute(
                "UPDATE profile_state_documents SET payload=?, content_hash=? "
                "WHERE domain='settings'",
                (doc_inf_raw, doc_inf_hash),
            )
            con_dinf.commit()
        finally:
            con_dinf.close()
        chk_dinf, _ = _run_doc()
        assert chk_dinf["orca_agent_permission_safe"]["ok"] is False, doc_nf_lbl
        assert chk_dinf["orca_worktree_base_path"]["ok"] is False, doc_nf_lbl

    # [R5 P1-2] Doctor rejects leading/trailing whitespace on workspaceDir.
    for pad_doc_ws in (f"{doc_ws} ", f" {doc_ws}"):
        _seed_doc_db(
            {
                "workspaceDir": pad_doc_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            }
        )
        chk_pad_doc, _ = _run_doc()
        assert chk_pad_doc["orca_worktree_base_path"]["ok"] is False, (
            pad_doc_ws,
            chk_pad_doc["orca_worktree_base_path"],
        )

    # [R5 P1-3] WAL-mode profile-state.db passes BOTH doctor checks cleanly.
    _seed_doc_db(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        }
    )
    con_dwal = sqlite3.connect(doc_db)
    try:
        con_dwal.execute("PRAGMA journal_mode=WAL")
        con_dwal.commit()
    finally:
        con_dwal.close()
    chk_dwal, _ = _run_doc()
    assert chk_dwal["orca_agent_permission_safe"]["ok"] is True, chk_dwal
    assert chk_dwal["orca_worktree_base_path"]["ok"] is True, chk_dwal

    # [R3 P1-5] Doctor rejects symlinked profiles/local-default -> profiles/other-profile!
    sym_doc_home = tmp_path / "doc-sym-profile"
    for rel in (
        ".local/share/mise/shims",
        ".local/bin",
        ".local/npm-global/bin",
        ".local/opt/orca-server/bin",
        ".config/orca/profiles/other-profile",
        "workspaces",
    ):
        (sym_doc_home / rel).mkdir(parents=True, exist_ok=True)
    (sym_doc_home / ".profile").write_text(f'export PATH="{doc_profile_path}"\n', encoding="utf-8")
    (sym_doc_home / ".bash_profile").write_text('source "$HOME/.profile"\n', encoding="utf-8")
    sym_doc_ws = (sym_doc_home / "workspaces").as_posix()
    sym_doc_repo = (sym_doc_home / "noesis").as_posix()
    sym_doc_orca = sym_doc_home / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
    sym_doc_setups = json.dumps(
        {
            "ok": True,
            "result": {"setups": [{"path": sym_doc_repo, "worktreeBasePath": sym_doc_ws}]},
        }
    )
    sym_doc_orca.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "project" && "$2" == "setups" ]]; then\n'
        f"  printf '%s\\n' '{sym_doc_setups}'\n"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' '{doc_status}'\n",
        encoding="utf-8",
    )
    sym_doc_orca.chmod(0o755)
    sym_other_db = (
        sym_doc_home / ".config" / "orca" / "profiles" / "other-profile" / "profile-state.db"
    )
    _seed_doc_db(
        {"workspaceDir": sym_doc_ws, "nativeChatPermissionMode": "full-access"},
        target_db=sym_other_db,
    )
    (sym_doc_home / ".config" / "orca" / "profiles" / "local-default").symlink_to(
        sym_doc_home / ".config" / "orca" / "profiles" / "other-profile"
    )
    chk_sym_doc, _ = _run_doc(home_override=sym_doc_home)
    assert chk_sym_doc["orca_agent_permission_safe"]["ok"] is False, chk_sym_doc
    assert chk_sym_doc["orca_worktree_base_path"]["ok"] is False, chk_sym_doc

    # 3g. Target mode parity (default full-access rejects ask/auto; explicit env target accepts
    # matching ask; invalid target fails closed without echoing raw value).
    chk_ask_default = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
        }
    )
    assert chk_ask_default["ok"] is False, chk_ask_default
    chk_ask_targeted = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "ask",
            "nativeChatPermissionMode": "ask",
        },
        extra_env={"NOESIS_ORCA_AGENT_PERMISSION_DEFAULT": "ask"},
    )
    assert chk_ask_targeted["ok"] is True, chk_ask_targeted
    chk_bad_target = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        extra_env={"NOESIS_ORCA_AGENT_PERMISSION_DEFAULT": "bogus-target-sentinel"},
    )
    assert chk_bad_target["ok"] is False, chk_bad_target
    assert "bogus-target-sentinel" not in str(chk_bad_target["detail"])

    # 3g-p17. [R4 P1-7 + R5 P1-5] Doctor fails BOTH orca_agent_permission_safe AND
    # loopback_portals_15 when a managed portal (XERJ 9200 or DuckDB backend 4214) is bound to
    # a non-loopback interface.
    for nl_port in ("9200", "19200", "4214"):
        doc_ss.write_text(
            "#!/usr/bin/env bash\n"
            "cat <<'EOF'\n"
            "LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\n"
            "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\n"
            f"LISTEN 0 128 100.64.0.10:{nl_port} 0.0.0.0:*\n"
            "EOF\n",
            encoding="utf-8",
        )
        doc_ss.chmod(0o755)
        _seed_doc_db(
            {
                "workspaceDir": doc_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            }
        )
        chk_portal_nl, _ = _run_doc()
        assert chk_portal_nl["orca_agent_permission_safe"]["ok"] is False, (
            nl_port,
            chk_portal_nl,
        )
        assert "rpc_status=unsafe_bind_blocked" in str(
            chk_portal_nl["orca_agent_permission_safe"]["detail"]
        ), (nl_port, chk_portal_nl["orca_agent_permission_safe"])
        assert last_doc_auto_methods == [], (
            f"R6 P2-1: unsafe portal bind {nl_port} must block ALL RPCs: {last_doc_auto_methods}"
        )
        assert chk_portal_nl["loopback_portals_15"]["ok"] is False, (nl_port, chk_portal_nl)
    doc_ss.write_text(
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\n"
        "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\n"
        "EOF\n",
        encoding="utf-8",
    )
    doc_ss.chmod(0o755)

    # 3g-p16. [R5 P1-6 + P1-7] Doctor fails closed with service_identity_unavailable AND issues
    # ZERO orca-ide CLI calls when systemctl is empty, inactive, wrong profile, or MainPID=0.
    _seed_doc_db(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        }
    )
    for svc_label, bad_show in (
        ("empty-systemctl", ""),
        (
            "inactive-unit",
            f"ActiveState=inactive\nMainPID={os.getpid()}\n"
            f"Environment=ORCA_USER_DATA_PATH={doc_home}/.config/orca",
        ),
        (
            "mismatched-profile",
            f"ActiveState=active\nMainPID={os.getpid()}\n"
            f"Environment=ORCA_USER_DATA_PATH={doc_home}/.config/orca-other",
        ),
        (
            "zero-mainpid",
            f"ActiveState=active\nMainPID=0\n"
            f"Environment=ORCA_USER_DATA_PATH={doc_home}/.config/orca",
        ),
    ):
        if doc_orca_calls_log.exists():
            doc_orca_calls_log.unlink()
        chk_svc, _ = _run_doc(extra_env={"NOESIS_TEST_SYSTEMCTL_SHOW": bad_show})
        assert chk_svc["orca_agent_permission_safe"]["ok"] is False, (svc_label, chk_svc)
        assert "rpc_status=service_identity_unavailable" in str(
            chk_svc["orca_agent_permission_safe"]["detail"]
        ), (svc_label, chk_svc["orca_agent_permission_safe"])
        assert chk_svc["orca_headless_browser_ready"]["ok"] is False, svc_label
        assert "peer_transport_unverified=service_identity_unavailable" in str(
            chk_svc["orca_headless_browser_ready"]["detail"]
        ), (svc_label, chk_svc["orca_headless_browser_ready"])
        assert chk_svc["orca_worktree_base_path"]["ok"] is False, svc_label
        assert not doc_orca_calls_log.exists(), (
            f"{svc_label}: orca-ide CLI must NOT be called when service identity is unavailable"
        )

    # 3g-p12. [R3 P1-2] Missing orca-runtime.json MUST fail closed (never ok=True):
    # listening 127.0.0.1:6768 -> runtime_metadata_missing; offline -> unverified_offline.
    chk_missing_rt = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        live_rpc=False,
    )
    assert chk_missing_rt["ok"] is False, chk_missing_rt
    assert "rpc_status=runtime_metadata_missing" in str(chk_missing_rt["detail"])
    assert "rpc_mode=unverified" in str(chk_missing_rt["detail"])

    doc_ss.write_text(
        "#!/usr/bin/env bash\necho 'LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*'\n",
        encoding="utf-8",
    )
    doc_ss.chmod(0o755)
    chk_offline_rt = _run_doc_with_settings(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        live_rpc=False,
    )
    assert chk_offline_rt["ok"] is False, chk_offline_rt
    assert "rpc_status=unverified_offline" in str(chk_offline_rt["detail"])
    assert "rpc_mode=unverified" in str(chk_offline_rt["detail"])
    doc_ss.write_text(
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "LISTEN 0 128 127.0.0.1:12222 0.0.0.0:*\n"
        "LISTEN 0 128 127.0.0.1:16768 0.0.0.0:*\n"
        "EOF\n",
        encoding="utf-8",
    )
    doc_ss.chmod(0o755)

    # 3h. [R3+R4 P1-1 + P1-2 + P1-6 + P1-8] Doctor queries read-only settings.get +
    # settings.getAgentLaunch over profile-bound sOg/knn socket: checks explicit & effective
    # per-agent parity, required typed overrides, ok===true + id, foreign socket rejection,
    # zero mutations, and zero token leaks.
    _seed_doc_db(
        {
            "workspaceDir": doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
            "agentPermissionOverrides": {"codex": "full-access"},
        }
    )
    doc_rpc_matrix: tuple[
        tuple[
            str,
            str,
            dict[str, str] | None,
            bool,
            bool,
            bool,
            str | None,
            bool,
            bool,
            list[str],
        ],
        ...,
    ] = (
        (
            "disagree-default",
            "ask",
            {"codex": "full-access"},
            True,
            False,
            False,
            None,
            False,
            False,
            ["settings.get", "settings.getAgentLaunch"],
        ),
        (
            "diverge-explicit-equal-default",
            "full-access",
            {},
            True,
            False,
            False,
            None,
            False,
            False,
            ["settings.get", "settings.getAgentLaunch"],
        ),
        (
            "missing-overrides-field",
            "full-access",
            None,
            True,
            False,
            False,
            None,
            False,
            False,
            ["settings.get", "settings.getAgentLaunch"],
        ),
        (
            "foreign-socket-rejected",
            "full-access",
            {"codex": "full-access"},
            True,
            False,
            False,
            None,
            True,
            False,
            [],
        ),
        (
            "omit-ok-get",
            "full-access",
            {"codex": "full-access"},
            False,
            False,
            False,
            "settings.get",
            False,
            False,
            ["settings.get"],
        ),
        (
            "false-ok-launch",
            "full-access",
            {"codex": "full-access"},
            True,
            True,
            False,
            "settings.getAgentLaunch",
            False,
            False,
            ["settings.get", "settings.getAgentLaunch"],
        ),
        (
            "bad-id-launch",
            "full-access",
            {"codex": "full-access"},
            True,
            False,
            True,
            "settings.getAgentLaunch",
            False,
            False,
            ["settings.get", "settings.getAgentLaunch"],
        ),
        (
            "agree-full-effective",
            "full-access",
            {"codex": "full-access"},
            True,
            False,
            False,
            None,
            False,
            True,
            ["settings.get", "settings.getAgentLaunch"],
        ),
    )
    for (
        rpc_case_name,
        rpc_mode_val,
        rpc_ovr_val,
        include_ok,
        force_false_ok,
        force_bad_id,
        fault_method,
        use_foreign_sock,
        expect_ok,
        expected_methods,
    ) in doc_rpc_matrix:
        doc_rpc_calls: list[dict[str, object]] = []
        doc_stop = threading.Event()
        doc_tok = f"doctor-secret-token-{rpc_case_name}"
        doc_rt_id = f"doc-rt-{rpc_case_name}"
        if doc_orca_calls_log.exists():
            doc_orca_calls_log.unlink()
        from contextlib import ExitStack

        with ExitStack() as stack:
            if use_foreign_sock:
                tmp_doc_foreign = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="orca-doc-rpc-", dir="/tmp")  # noqa: S108
                )
                doc_sock_path = Path(tmp_doc_foreign) / "o.sock"
            else:
                doc_sock_path = stack.enter_context(
                    _pinned_orca_socket_ctx(doc_home / ".config" / "orca", os.getpid(), doc_rt_id)
                )
            with sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as doc_srv:
                doc_srv.bind(doc_sock_path.as_posix())
                doc_srv.listen(5)
                doc_srv.settimeout(0.05)

                def _serve_doc(
                    srv: sock_mod.socket = doc_srv,
                    stop: threading.Event = doc_stop,
                    calls_out: list[dict[str, object]] = doc_rpc_calls,
                    tok: str = doc_tok,
                    mode_val: str = rpc_mode_val,
                    ovr_val: dict[str, str] | None = rpc_ovr_val,
                    inc_ok: bool = include_ok,
                    f_false_ok: bool = force_false_ok,
                    f_bad_id: bool = force_bad_id,
                    f_method: str | None = fault_method,
                    rt_id_bound: str = doc_rt_id,
                ) -> None:
                    while not stop.is_set():
                        try:
                            conn, _ = srv.accept()
                        except TimeoutError:
                            continue
                        except OSError:
                            break
                        with conn:
                            raw = conn.recv(65536).decode("utf-8").strip()
                            if not raw:
                                continue
                            req = json.loads(raw)
                            calls_out.append(req)
                            m_name = str(req.get("method") or "")
                            if req.get("authToken") != tok:
                                resp: dict[str, object] = {
                                    "id": req.get("id"),
                                    "ok": False,
                                    "error": {"code": "UNAUTHORIZED"},
                                }
                            elif m_name == "status.get":
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {
                                        "runtimeId": rt_id_bound,
                                        "graphStatus": "ready",
                                        "capabilities": ["browser.headless.v1"],
                                    },
                                }
                            elif m_name == "projectHostSetup.list":
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {
                                        "setups": [{"path": doc_repo, "worktreeBasePath": doc_ws}]
                                    },
                                }
                            elif m_name == "settings.get":
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {
                                        "settings": {"nativeChatPermissionMode": mode_val},
                                    },
                                }
                            elif m_name == "settings.getAgentLaunch":
                                ap_obj: dict[str, object] = {"default": mode_val}
                                if ovr_val is not None:
                                    ap_obj["overrides"] = ovr_val
                                resp = {
                                    "id": req.get("id"),
                                    "ok": True,
                                    "result": {"settings": {"agentPermission": ap_obj}},
                                }
                            else:
                                resp = {
                                    "id": req.get("id"),
                                    "ok": False,
                                    "error": {"code": "UNEXPECTED_METHOD"},
                                }
                            if f_method == m_name:
                                if not inc_ok:
                                    resp.pop("ok", None)
                                if f_false_ok:
                                    resp["ok"] = False
                                if f_bad_id:
                                    resp["id"] = "wrong-doc-id"
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

                doc_rt.write_text(
                    json.dumps(
                        {
                            "runtimeId": doc_rt_id,
                            "pid": os.getpid(),
                            "transports": [{"kind": "unix", "endpoint": doc_sock_path.as_posix()}],
                            "authToken": doc_tok,
                        }
                    ),
                    encoding="utf-8",
                )
                t_doc = threading.Thread(target=_serve_doc, daemon=True)
                t_doc.start()
                try:
                    checks_rpc, proc_rpc = _run_doc(live_rpc=False)
                finally:
                    doc_stop.set()
                    doc_srv.close()
                    t_doc.join(timeout=2.0)
                    if doc_rt.exists():
                        doc_rt.unlink()

        settings_methods_seen = [
            c["method"] for c in doc_rpc_calls if str(c["method"]).startswith("settings.")
        ]
        assert settings_methods_seen == expected_methods, (
            rpc_case_name,
            doc_rpc_calls,
        )
        assert checks_rpc["orca_agent_permission_safe"]["ok"] is expect_ok, (
            rpc_case_name,
            checks_rpc["orca_agent_permission_safe"],
        )
        if use_foreign_sock:
            assert doc_rpc_calls == [], doc_rpc_calls
            assert checks_rpc["orca_headless_browser_ready"]["ok"] is False
            assert checks_rpc["orca_worktree_base_path"]["ok"] is False
            assert not doc_orca_calls_log.exists(), (
                "R5 P1-7: foreign socket must block orca-ide CLI invocations in doctor"
            )
        assert doc_tok not in proc_rpc.stdout + proc_rpc.stderr

    # 3i. [P2-1] Doctor handles HOME paths containing '#' and '?' cleanly without stray files.
    for sp_name in ("doc#home", "doc?home"):
        sp_home = tmp_path / sp_name
        for rel in (
            ".local/share/mise/shims",
            ".local/bin",
            ".local/npm-global/bin",
            ".local/opt/orca-server/bin",
            ".config/orca/profiles/local-default",
            "workspaces",
        ):
            (sp_home / rel).mkdir(parents=True, exist_ok=True)
        (sp_home / ".profile").write_text(
            f'export PATH="{doc_profile_path}"\n',
            encoding="utf-8",
        )
        (sp_home / ".bash_profile").write_text('source "$HOME/.profile"\n', encoding="utf-8")
        sp_ws = (sp_home / "workspaces").as_posix()
        sp_repo = (sp_home / "noesis").as_posix()
        sp_setups = json.dumps(
            {
                "ok": True,
                "result": {"setups": [{"path": sp_repo, "worktreeBasePath": sp_ws}]},
            }
        )
        sp_orca = sp_home / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
        sp_orca.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ "$1" == "project" && "$2" == "setups" ]]; then\n'
            f"  printf '%s\\n' '{sp_setups}'\n"
            "  exit 0\n"
            "fi\n"
            f"printf '%s\\n' '{doc_status}'\n",
            encoding="utf-8",
        )
        sp_orca.chmod(0o755)
        sp_doc_db = sp_home / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
        _seed_doc_db(
            {
                "workspaceDir": sp_ws,
                "agentPermissionDefault": "full-access",
                "nativeChatPermissionMode": "full-access",
            },
            target_db=sp_doc_db,
        )
        before_tmp_entries = sorted(p.name for p in tmp_path.iterdir())
        sp_checks, _ = _run_doc(home_override=sp_home)
        assert sp_checks["orca_agent_permission_safe"]["ok"] is True, (
            sp_name,
            sp_checks["orca_agent_permission_safe"],
        )
        assert sp_checks["orca_worktree_base_path"]["ok"] is True, (
            sp_name,
            sp_checks["orca_worktree_base_path"],
        )
        assert sorted(p.name for p in tmp_path.iterdir()) == before_tmp_entries

    # 3j. [R5 P1-8 + P2-2] Doctor matches raw-path Mtr(e, uid) fallback hash when systemd
    # ORCA_USER_DATA_PATH is >107 bytes with internal '//' and fixture cleans up fallback dir.
    long_doc_home = tmp_path / ("doc-long-" + ("y" * 70))
    for rel in (
        ".local/share/mise/shims",
        ".local/bin",
        ".local/npm-global/bin",
        ".local/opt/orca-server/bin",
        ".config/orca/profiles/local-default",
        "workspaces",
    ):
        (long_doc_home / rel).mkdir(parents=True, exist_ok=True)
    (long_doc_home / ".profile").write_text(f'export PATH="{doc_profile_path}"\n', encoding="utf-8")
    (long_doc_home / ".bash_profile").write_text('source "$HOME/.profile"\n', encoding="utf-8")
    long_doc_ws = (long_doc_home / "workspaces").as_posix()
    long_doc_repo = (long_doc_home / "noesis").as_posix()
    long_doc_setups = json.dumps(
        {
            "ok": True,
            "result": {"setups": [{"path": long_doc_repo, "worktreeBasePath": long_doc_ws}]},
        }
    )
    long_doc_orca = long_doc_home / ".local" / "opt" / "orca-server" / "bin" / "orca-ide"
    long_doc_orca.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "project" && "$2" == "setups" ]]; then\n'
        f"  printf '%s\\n' '{long_doc_setups}'\n"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' '{doc_status}'\n",
        encoding="utf-8",
    )
    long_doc_orca.chmod(0o755)
    long_doc_db = (
        long_doc_home / ".config" / "orca" / "profiles" / "local-default" / "profile-state.db"
    )
    _seed_doc_db(
        {
            "workspaceDir": long_doc_ws,
            "agentPermissionDefault": "full-access",
            "nativeChatPermissionMode": "full-access",
        },
        target_db=long_doc_db,
    )
    raw_doc_doubled_profile = f"{long_doc_home.as_posix()}//.config/orca"
    raw_doc_digest12 = hashlib.sha256(raw_doc_doubled_profile.encode("utf-8")).hexdigest()[:12]
    norm_doc_digest12 = hashlib.sha256(
        (long_doc_home / ".config" / "orca").as_posix().encode("utf-8")
    ).hexdigest()[:12]
    assert raw_doc_digest12 != norm_doc_digest12
    long_doc_rt = long_doc_home / ".config" / "orca" / "orca-runtime.json"
    long_doc_stop = threading.Event()
    with (
        _pinned_orca_socket_ctx(raw_doc_doubled_profile, os.getpid(), "doc-rt-long") as long_sock,
        sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as long_srv,
    ):
        long_srv.bind(long_sock.as_posix())
        long_srv.listen(5)
        long_srv.settimeout(0.05)

        def _serve_long_doc() -> None:
            while not long_doc_stop.is_set():
                try:
                    conn, _ = long_srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    raw = conn.recv(65536).decode("utf-8").strip()
                    if not raw:
                        continue
                    req = json.loads(raw)
                    m_name = str(req.get("method") or "")
                    if m_name == "status.get":
                        resp_l: dict[str, object] = {
                            "id": req.get("id"),
                            "ok": True,
                            "result": {
                                "runtimeId": "doc-rt-long",
                                "graphStatus": "ready",
                                "capabilities": ["browser.headless.v1"],
                            },
                        }
                    elif m_name == "projectHostSetup.list":
                        resp_l = {
                            "id": req.get("id"),
                            "ok": True,
                            "result": {
                                "setups": [{"path": long_doc_repo, "worktreeBasePath": long_doc_ws}]
                            },
                        }
                    elif m_name == "settings.get":
                        resp_l = {
                            "id": req.get("id"),
                            "ok": True,
                            "result": {
                                "settings": {
                                    "agentPermissionDefault": "full-access",
                                    "nativeChatPermissionMode": "full-access",
                                }
                            },
                        }
                    elif m_name == "settings.getAgentLaunch":
                        resp_l = {
                            "id": req.get("id"),
                            "ok": True,
                            "result": {
                                "settings": {
                                    "agentPermission": {
                                        "default": "full-access",
                                        "overrides": {},
                                    }
                                }
                            },
                        }
                    else:
                        resp_l = {
                            "id": req.get("id"),
                            "ok": False,
                            "error": {"code": "UNKNOWN_METHOD"},
                        }
                    conn.sendall((json.dumps(resp_l) + "\n").encode("utf-8"))

        long_doc_rt.write_text(
            json.dumps(
                {
                    "runtimeId": "doc-rt-long",
                    "pid": os.getpid(),
                    "transports": [{"kind": "unix", "endpoint": long_sock.as_posix()}],
                    "authToken": "tok-long-doc",
                }
            ),
            encoding="utf-8",
        )
        t_long_doc = threading.Thread(target=_serve_long_doc, daemon=True)
        t_long_doc.start()
        try:
            long_checks, _ = _run_doc(
                home_override=long_doc_home,
                live_rpc=False,
                extra_env={
                    "NOESIS_TEST_SYSTEMCTL_SHOW": (
                        f"ActiveState=active\nMainPID={os.getpid()}\n"
                        f"Environment=ORCA_USER_DATA_PATH={raw_doc_doubled_profile}"
                    )
                },
            )
        finally:
            long_doc_stop.set()
            long_srv.close()
            t_long_doc.join(timeout=2.0)
            if long_doc_rt.exists():
                long_doc_rt.unlink()
    assert long_checks["orca_agent_permission_safe"]["ok"] is True, long_checks
    assert long_checks["orca_worktree_base_path"]["ok"] is True, long_checks
    assert not (Path(f"/tmp/.orca-daemon-{os.geteuid()}") / raw_doc_digest12).exists()  # noqa: S108

    # [R6 P2-2] Doctor REJECTS the normalized fallback hash when the matched service unit uses '//'.
    norm_doc_calls: list[str] = []
    norm_doc_stop = threading.Event()
    with (
        _pinned_orca_socket_ctx(
            long_doc_home / ".config" / "orca", os.getpid(), "doc-rt-norm-rej"
        ) as norm_doc_sock,
        sock_mod.socket(sock_mod.AF_UNIX, sock_mod.SOCK_STREAM) as norm_doc_srv,
    ):
        assert norm_doc_sock.parent.name == norm_doc_digest12
        norm_doc_srv.bind(norm_doc_sock.as_posix())
        norm_doc_srv.listen(5)
        norm_doc_srv.settimeout(0.05)

        def _serve_norm_doc_rej() -> None:
            while not norm_doc_stop.is_set():
                try:
                    c_nd, _ = norm_doc_srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with c_nd:
                    raw_nd = c_nd.recv(65536).decode("utf-8").strip()
                    if raw_nd:
                        norm_doc_calls.append(raw_nd)

        long_doc_rt.write_text(
            json.dumps(
                {
                    "runtimeId": "doc-rt-norm-rej",
                    "pid": os.getpid(),
                    "transports": [{"kind": "unix", "endpoint": norm_doc_sock.as_posix()}],
                    "authToken": "tok-norm-doc",
                }
            ),
            encoding="utf-8",
        )
        t_nd = threading.Thread(target=_serve_norm_doc_rej, daemon=True)
        t_nd.start()
        try:
            norm_rej_checks, _ = _run_doc(
                home_override=long_doc_home,
                live_rpc=False,
                extra_env={
                    "NOESIS_TEST_SYSTEMCTL_SHOW": (
                        f"ActiveState=active\nMainPID={os.getpid()}\n"
                        f"Environment=ORCA_USER_DATA_PATH={raw_doc_doubled_profile}"
                    )
                },
            )
        finally:
            norm_doc_stop.set()
            norm_doc_srv.close()
            t_nd.join(timeout=2.0)
            if long_doc_rt.exists():
                long_doc_rt.unlink()
    assert norm_rej_checks["orca_agent_permission_safe"]["ok"] is False, norm_rej_checks
    assert norm_rej_checks["orca_headless_browser_ready"]["ok"] is False, norm_rej_checks
    assert norm_rej_checks["orca_worktree_base_path"]["ok"] is False, norm_rej_checks
    assert norm_doc_calls == [], norm_doc_calls
    assert not (Path(f"/tmp/.orca-daemon-{os.geteuid()}") / norm_doc_digest12).exists()  # noqa: S108


def test_item57_adr_runbook_and_manifest_convergence() -> None:
    """ADR-0033/0034, runbook, orca.yaml, and LLM manifest converge on Item #57 invariants."""
    adr33 = (REPO_ROOT / "docs" / "adr" / "ADR-0033.md").read_text(encoding="utf-8")
    for token in ("15.86x", "180.57 ms", "2,863.83 ms", "$HOME/workspaces", "1.4.285"):
        assert token in adr33, f"ADR-0033 missing {token!r}"
    cooldown_ver = f"1.4.{286}"
    assert "orca/workspaces" not in adr33
    assert cooldown_ver not in adr33
    assert ".ts.net" not in adr33

    adr34 = (REPO_ROOT / "docs" / "adr" / "ADR-0034.md").read_text(encoding="utf-8")
    for token in (
        EXPECTED_ORCA_VERSION,
        EXPECTED_ORCA_SHA256,
        EXPECTED_ORCA_DESKTOP_DEB_SHA256,
        "agentPermissionDefault=full-access",
        "--mobile --relay",
        "0.0.0.0:6771",
        "ADOPT_NATIVE_OMP",
        "mac-sota-ecosystem#24",
        "bot-home.ts:99-114",
        "orcad-host-key-v1",
        "electron-safe-storage-v1",
        "mask --runtime orca-serve.service",
        "mask orca-wsl-gui.service",
        "LoadState=masked",
        "sudo systemctl stop tier0-workstation-sota-guard.timer",
        "ORCA_ALLOW_RETIRED_WSLG_GUI=1",
    ):
        assert token in adr34, f"ADR-0034 missing {token!r}"
    assert "orca/workspaces" not in adr34
    assert cooldown_ver not in adr34
    assert ".ts.net" not in adr34

    # The live pin statements sit above the dated addendum; the previous release is recorded
    # only inside it (the repository half of the rollback record).
    pin_body, addendum_found, pin_addendum = adr34.partition("\n### Addendum (2026-12-03): ")
    assert addendum_found, "ADR-0034 missing the 2026-12-03 pin addendum"
    for token in (
        f"`v{EXPECTED_ORCA_VERSION}`",
        EXPECTED_ORCA_SHA256,
        EXPECTED_ORCA_DESKTOP_DEB_SHA256,
        EXPECTED_ORCA_WINDOWS_SETUP_SHA256,
    ):
        assert token in pin_body, f"ADR-0034 pin statements missing {token!r}"
    assert "Previous release: `v1.4.285`" in pin_addendum
    assert "ef8cac5d3286ccdee82a25714860b2834288699a" in pin_addendum
    assert "9559e16dfa0dc21d230acb01e7ac85a18c7eb9d8" in pin_addendum
    assert "2b532cbb78828706c43415fb5052adddca152c19" in pin_addendum
    setup_text = WSL_SETUP_SH.read_text(encoding="utf-8")
    for prev_name, prev_sha256 in PREVIOUS_ORCA_RELEASE_SHA256.items():
        assert prev_sha256 not in pin_body, f"ADR-0034 still pins the previous {prev_name}"
        assert prev_sha256 in pin_addendum, f"ADR-0034 addendum lacks the previous {prev_name}"
        assert prev_sha256 not in setup_text, f"setup script still carries the previous {prev_name}"
    for sup_name, sup_sha256 in SUPERSEDED_ORCA_14287_SHA256.items():
        assert sup_sha256 not in pin_body, f"ADR-0034 still pins superseded v1.4.287 {sup_name}"
        assert sup_sha256 in pin_addendum, f"ADR-0034 addendum lacks superseded v1.4.287 {sup_name}"
        assert sup_sha256 not in setup_text, (
            f"setup script still carries superseded v1.4.287 {sup_name}"
        )

    runbook = (REPO_ROOT / "docs" / "AGENT_HARNESS_RUNBOOK.md").read_text(encoding="utf-8")
    for token in (
        EXPECTED_ORCA_VERSION,
        "--mobile --relay",
        "agentPermissionDefault=full-access",
        "$HOME/workspaces",
        "ADOPT_NATIVE_OMP",
        "mac-sota-ecosystem#24",
        "bot-home.ts:99-114",
        "orcad-host-key-v1",
        "electron-safe-storage-v1",
        "mask --runtime orca-serve.service",
        "mask orca-wsl-gui.service",
        "LoadState=masked",
        "sudo systemctl stop tier0-workstation-sota-guard.timer",
        "ORCA_ALLOW_RETIRED_WSLG_GUI=1",
    ):
        assert token in runbook, f"AGENT_HARNESS_RUNBOOK missing {token!r}"
    assert "orca/workspaces" not in runbook
    assert cooldown_ver not in runbook
    assert ".ts.net" not in runbook

    manifest = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    practice = manifest["orca_practice"]
    assert practice["wsl_workspaces_dir"] == "~/workspaces"
    assert practice["agent_permission_default"] == "full-access"
    assert practice["wsl_orca_serve_profile"] == "~/.config/orca"
    assert practice["wsl_orca_gui_retired"] is True
    assert practice["wsl_orca_gui_network_pairings"] == 0
    assert "--mobile --relay" in practice["wsl_orca_phone_relay_command"]
    _assert_llm_manifest_orca_versions(manifest)


def _assert_llm_manifest_orca_versions(manifest: dict[str, object]) -> None:
    """Bind installer-pinned Orca manifest fields strictly to EXPECTED_ORCA_VERSION."""
    upstream_hooks = manifest["upstream_native_hooks"]
    assert isinstance(upstream_hooks, dict)
    hooks_orca = upstream_hooks["orca"]
    assert isinstance(hooks_orca, dict)
    hooks_orca_ver = hooks_orca["version"]

    messaging = manifest["cross_session_messaging"]
    assert isinstance(messaging, dict)
    tier1_messaging = messaging["tier1_cross_runtime"]
    assert isinstance(tier1_messaging, dict)
    messaging_orca_ver = tier1_messaging["version"]

    policy = manifest["sota_model_and_framework_policy"]
    assert isinstance(policy, dict)
    runtime_defaults = policy["runtime_defaults"]
    assert isinstance(runtime_defaults, dict)
    preferred_orca = runtime_defaults["orca"]
    assert isinstance(preferred_orca, dict)
    preferred_orca_ver = preferred_orca["version"]

    assert hooks_orca_ver == EXPECTED_ORCA_VERSION, (
        "upstream_native_hooks.orca.version drifted: "
        f"{hooks_orca_ver!r} != {EXPECTED_ORCA_VERSION!r}"
    )
    assert messaging_orca_ver == EXPECTED_ORCA_VERSION, (
        "cross_session_messaging.tier1_cross_runtime.version drifted: "
        f"{messaging_orca_ver!r} != {EXPECTED_ORCA_VERSION!r}"
    )
    assert preferred_orca_ver == EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION, (
        "sota_model_and_framework_policy.runtime_defaults.orca.version drifted: "
        f"{preferred_orca_ver!r} != {EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION!r}"
    )


@pytest.mark.parametrize(
    ("hooks_ver", "messaging_ver", "preferred_ver", "should_pass"),
    [
        (
            EXPECTED_ORCA_VERSION,
            EXPECTED_ORCA_VERSION,
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            True,
        ),
        (
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            EXPECTED_ORCA_VERSION,
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            False,
        ),
        (
            EXPECTED_ORCA_VERSION,
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            False,
        ),
        (
            EXPECTED_ORCA_VERSION,
            EXPECTED_ORCA_VERSION,
            "99.0.0",
            False,
        ),
        (
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            EXPECTED_PREFERRED_ORCA_RUNTIME_VERSION,
            False,
        ),
        (
            "99.0.0",
            "99.0.0",
            "99.0.0",
            False,
        ),
    ],
)
def test_item57_llm_manifest_orca_pin_drift_fails_closed(
    hooks_ver: str,
    messaging_ver: str,
    preferred_ver: str,
    should_pass: bool,
) -> None:
    """Exact Orca pin checks reject single-field, dual-installer, and triple-field drift."""
    synthetic_manifest: dict[str, object] = {
        "upstream_native_hooks": {"orca": {"version": hooks_ver}},
        "cross_session_messaging": {"tier1_cross_runtime": {"version": messaging_ver}},
        "sota_model_and_framework_policy": {
            "runtime_defaults": {"orca": {"version": preferred_ver}}
        },
    }
    if should_pass:
        _assert_llm_manifest_orca_versions(synthetic_manifest)
    else:
        with pytest.raises(AssertionError):
            _assert_llm_manifest_orca_versions(synthetic_manifest)


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0, reason="requires an unprivileged Linux user"
)
@pytest.mark.parametrize("artifact", ["server-archive", "desktop-package"])
def test_wsl_setup_pinned_digest_mismatch_refuses_install(tmp_path: Path, artifact: str) -> None:
    """A download that does not match its pinned SHA-256 is never installed.

    The sandbox's own ``sha256sum`` stub only compares strings. This case puts a logging
    pass-through to the real ``sha256sum`` first on ``PATH``, so the synthetic archive genuinely
    fails the digest the script pins. The script prints no message of its own on that failure:
    it stops on the status of ``sha256sum -c`` under ``set -e``.
    """
    bash = shutil.which("bash")
    real_sha256sum = shutil.which("sha256sum")
    assert bash is not None
    assert real_sha256sum is not None
    build_env, _, _ = _wsl_setup_e2e_helpers()

    real_bin = tmp_path / "real-sha256sum-bin"
    real_bin.mkdir()
    sha_log = tmp_path / "sha256sum-calls.log"
    sha_wrapper = real_bin / "sha256sum"
    sha_wrapper.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'line="$(cat)"\n'
        f'printf \'%s\\n\' "$line" >> "{sha_log}"\n'
        f'printf \'%s\\n\' "$line" | LC_ALL=C "{real_sha256sum}" "$@"\n',
        encoding="utf-8",
    )
    sha_wrapper.chmod(0o755)

    # The copying curl stub that `tarball_roots` enables serves the same synthetic archive for
    # either download, so a stale desktop package reaches its own digest check too.
    stale_ver = "1.4.281"
    archive_roots = (f"orca-server-{EXPECTED_ORCA_VERSION}-linux-x64",)
    if artifact == "server-archive":
        sandbox = build_env(
            tmp_path / "case",
            server_ver=stale_ver,
            tarball_roots=archive_roots,
            extra_path_prefix=f"{real_bin}:",
        )
        pinned_digest = EXPECTED_ORCA_SHA256
        asset_name = "orca-server-linux-x64.tar.gz"
    else:
        sandbox = build_env(
            tmp_path / "case",
            deb_ver=stale_ver,
            tarball_roots=archive_roots,
            extra_path_prefix=f"{real_bin}:",
        )
        pinned_digest = EXPECTED_ORCA_DESKTOP_DEB_SHA256
        asset_name = f"orca-ide_{EXPECTED_ORCA_VERSION}_amd64.deb"
    install_dir = sandbox["home"] / ".local" / "opt" / "orca-server"
    sentinel = install_dir / "sentinel.txt"
    sentinel.write_text("keep-existing", encoding="utf-8")
    installed_before = (install_dir / "bin" / "orca-ide").read_bytes()

    proc = subprocess.run(
        [bash, str(WSL_SETUP_SH)],
        env=sandbox["env"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode != 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "REMOTE HOST READY" not in proc.stdout
    # Exactly one download ran, for this release's asset, and exactly one digest check ran on
    # it, fed with the digest pinned for that asset (a swapped server/deb pin fails here).
    curl_calls = sandbox["curl_log"].read_text(encoding="utf-8").splitlines()
    assert len(curl_calls) == 1, curl_calls
    assert curl_calls[0].endswith(f"/download/v{EXPECTED_ORCA_VERSION}/{asset_name}")
    assert sha_log.exists(), "the script ran no digest check on the download"
    sha_calls = sha_log.read_text(encoding="utf-8").splitlines()
    assert len(sha_calls) == 1, sha_calls
    fed_digest, _, checked_path = sha_calls[0].partition("  ")
    assert fed_digest == pinned_digest
    assert checked_path.endswith(f"/{asset_name}")
    assert f"/{asset_name}: FAILED" in proc.stdout, proc.stdout
    # Nothing was installed: the existing server tree is byte-identical, no staging tree is
    # left behind and no package install was attempted.
    assert sentinel.read_text(encoding="utf-8") == "keep-existing"
    assert (install_dir / "bin" / "orca-ide").read_bytes() == installed_before
    assert not install_dir.with_name("orca-server.new").exists()
    assert not sandbox["dpkg_log"].exists(), "dpkg must not run after a digest mismatch"


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0, reason="requires an unprivileged Linux user"
)
def test_wsl_setup_installed_server_newer_than_pin_fails_closed_before_download(
    tmp_path: Path,
) -> None:
    """Rollback direction: the installed server reports a version newer than the pin.

    This is what a reverted pin meets on a host that has already cut over. While an Orca unit is
    active the script must refuse to replace the binary and must not download anything. The
    version is synthetic; it names no real release.
    """
    bash = shutil.which("bash")
    assert bash is not None
    build_env, _, _ = _wsl_setup_e2e_helpers()

    newer_ver = "9.9.9"
    sandbox = build_env(tmp_path / "case", server_ver=newer_ver, serve_active=True)
    install_dir = sandbox["home"] / ".local" / "opt" / "orca-server"
    installed_bin = install_dir / "bin" / "orca-ide"
    installed_before = installed_bin.read_bytes()
    reported = subprocess.run(
        [str(installed_bin), "--version"],
        env=sandbox["env"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert reported.stdout.strip() == newer_ver, "sandbox must model a newer installed server"

    proc = subprocess.run(
        [bash, str(WSL_SETUP_SH)],
        env=sandbox["env"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 2, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "FAIL-CLOSED: refusing to replace" in proc.stderr
    assert "while orca-serve.service is active" in proc.stderr
    assert "REMOTE HOST READY" not in proc.stdout
    assert not sandbox["curl_log"].exists(), "no download may run before the units are stopped"
    assert not sandbox["dpkg_log"].exists(), "no package install may run"
    assert installed_bin.read_bytes() == installed_before


def _parse_dockerfile_instructions(text: str) -> list[tuple[str, str]]:
    """Collapse backslash continuations into (KEYWORD, body) Dockerfile instructions."""
    instructions: list[tuple[str, str]] = []
    buf: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf.append(stripped[:-1].rstrip())
            continue
        buf.append(stripped)
        joined = " ".join(part for part in buf if part)
        buf.clear()
        parts = joined.split(None, 1)
        if parts:
            instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    return instructions


def _parse_service_env(text: str) -> dict[str, str]:
    """Extract Environment=KEY=VALUE assignments from a systemd unit file."""
    env_map: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Environment="):
            assignment = stripped.removeprefix("Environment=").strip().strip('"')
            if "=" in assignment:
                key, val = assignment.split("=", 1)
                env_map[key] = val
    return env_map


def _parse_service_directives(text: str, key: str) -> list[str]:
    """Extract all values for a repeated systemd directive (e.g. ExecStart, ExecStartPost)."""
    prefix = f"{key}="
    return [
        line.strip().removeprefix(prefix)
        for line in text.splitlines()
        if line.strip().startswith(prefix)
    ]


def test_dockerfile_research_eliminates_post_uv_sync_chown_copy_up() -> None:
    """Dockerfile.research creates user 1000 before uv sync with zero post-sync chown copy-up."""
    df_text = (REPO_ROOT / "docker" / "Dockerfile.research").read_text(encoding="utf-8")
    instructions = _parse_dockerfile_instructions(df_text)

    uv_sync_indices = [
        idx for idx, (kw, body) in enumerate(instructions) if kw == "RUN" and "uv sync" in body
    ]
    assert len(uv_sync_indices) == 2
    first_uv_sync_idx, second_uv_sync_idx = uv_sync_indices

    user_create_idx = next(
        idx
        for idx, (kw, body) in enumerate(instructions)
        if kw == "RUN" and "groupadd --gid 1000 sota" in body and "useradd" in body
    )
    assert user_create_idx < first_uv_sync_idx, (
        "non-root user 1000:1000 must be created before the first uv sync layer"
    )
    assert "mkdir -p /opt/venv /workspace" in instructions[user_create_idx][1]
    assert "chown 1000:1000 /opt/venv /workspace" in instructions[user_create_idx][1]

    # First uv sync layer must perform chown -R 1000:1000 /opt/venv in the exact same RUN layer.
    first_sync_body = instructions[first_uv_sync_idx][1]
    assert "--no-install-project" in first_sync_body
    assert "chown -R 1000:1000 /opt/venv" in first_sync_body

    # No RUN instruction after the first uv sync may chown -R /opt/venv across layers.
    for idx, (kw, body) in enumerate(instructions):
        if idx > first_uv_sync_idx and kw == "RUN":
            assert not re.search(r"\bchown\s+-R\b[^\n]*/opt/venv", body), (
                f"post-uv-sync chown -R copy-up layer detected at instruction {idx}: {body}"
            )

    # Second uv sync (project install) runs under USER sota with uid/gid=1000 cache mount.
    second_sync_body = instructions[second_uv_sync_idx][1]
    assert "uid=1000,gid=1000" in second_sync_body
    assert "UV_CACHE_DIR=/tmp/uv-cache" in second_sync_body
    user_sota_indices = [
        idx
        for idx, (kw, body) in enumerate(instructions)
        if kw == "USER" and body.strip() == "sota"
    ]
    assert user_sota_indices and user_sota_indices[0] < second_uv_sync_idx
    assert all(
        kw != "USER" or body.strip() == "sota" for kw, body in instructions[user_sota_indices[0] :]
    )
    assert 'PATH="/opt/venv/bin:$PATH"' in df_text
    assert "UV_PROJECT_ENVIRONMENT=/opt/venv" in df_text
    assert "HEALTHCHECK" in df_text


def test_compose_files_enforce_log_rotation_and_bounded_workers() -> None:
    """Compose stacks enforce json-file log rotation, bounded dagster threads, and shm_size."""
    docker_dir = REPO_ROOT / "docker"
    sota_raw = (docker_dir / "compose.sota.yml").read_text(encoding="utf-8")
    sota_doc = yaml.safe_load(sota_raw)
    services = sota_doc["services"]

    for svc_name, svc in services.items():
        logging_cfg = svc.get("logging")
        assert isinstance(logging_cfg, dict), f"{svc_name} missing logging config"
        assert logging_cfg.get("driver") == "json-file", svc_name
        opts = logging_cfg.get("options", {})
        assert opts.get("max-size") == "10m", svc_name
        assert opts.get("max-file") == "3", svc_name

    dagster = services["dagster-code-server"]
    assert dagster["cpus"] == "2.0"
    assert dagster.get("shm_size") == "512m"
    cmd = [str(item) for item in dagster["command"]]
    mw_idx = cmd.index("--max-workers")
    assert cmd[mw_idx + 1] == "2"

    dagster_env = dagster["environment"]
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "RAYON_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TOKIO_WORKER_THREADS",
        "TIER0_DUCKDB_THREADS",
    ):
        assert str(dagster_env.get(key)) == "2", f"dagster-code-server {key} must be 2"

    assert services["aideml-sandbox"].get("shm_size") == "512m"

    # zensical mounts nested ext4 volumes under /workspace/site and /workspace/.cache;
    # keep /workspace RW with explicit rationale so fresh clones do not fail mountpoint mkdir.
    assert "${TIER0_REPO_ROOT:-..}:/workspace" in services["zensical"]["volumes"]
    assert "Keep /workspace RW" in sota_raw

    ibkr_doc = yaml.safe_load((docker_dir / "compose.ibkr-paper.yml").read_text(encoding="utf-8"))
    ibkr_logging = ibkr_doc["services"]["ibkr-paper"].get("logging", {})
    assert ibkr_logging.get("driver") == "json-file"
    assert ibkr_logging.get("options", {}).get("max-size") == "10m"
    assert ibkr_logging.get("options", {}).get("max-file") == "3"


def test_wsl_cache_reclaim_uses_level1_pagecache_and_memavailable_guard() -> None:
    """WSL cache reclaim is strictly memory-pressure-gated level-1 pagecache reclaim only."""
    raw = (REPO_ROOT / "docker" / "systemd" / "tier0-wsl-cache-reclaim.service").read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")

    assert "Memory-Pressure-Gated Level-1 Page-Cache Reclaim" in text
    assert 'sync && printf "1\\n" > /proc/sys/vm/drop_caches' in text
    assert "echo 3 > /proc/sys/vm/drop_caches" not in text
    assert "MemAvailable:" in text
    assert "25165824" in text
    assert "12582912" in text

    # Never sweep /tmp directories or invoke system-wide zone compaction as root.
    assert "/tmp/tier0-gate-*" not in text  # noqa: S108
    assert "/tmp/tier0-iter-*" not in text  # noqa: S108
    assert "/tmp/rw*" not in text  # noqa: S108
    assert "/tmp/tier0-merit-*" not in text  # noqa: S108
    assert "compact_memory" not in text
    assert "fuser" not in text
    assert "rm -rf" not in text
    assert not re.search(r"(?<!%)%s", text)


def test_workstation_guard_preserves_active_pytest_and_dangling_only_image_prune(
    tmp_path: Path,
) -> None:
    """Workstation guard blocks mount traversal, retains numbered pytest dirs, prunes dangling."""
    import json
    import stat
    import time

    raw = (REPO_ROOT / "docker" / "systemd" / "tier0-workstation-sota-guard.service").read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")

    # Pytest natively owns numbered pytest-[0-9]* retention (read-only count only, zero rm -rf).
    pytest_line = next(
        line
        for line in _parse_service_directives(text, "ExecStartPost")
        if "/tmp/pytest-of-" in line  # noqa: S108
    )
    assert 'readlink -f "$$d/pytest-current"' in pytest_line
    assert "-xdev" in pytest_line
    assert "-mmin +10" in pytest_line
    assert '[ -e "$$p/.lock" ] || [ -e "$$p.lock" ]' in pytest_line
    assert "findmnt --json --list -o TARGET" in pytest_line
    assert "findmnt -rn" not in pytest_line
    assert "os.path.realpath" in pytest_line
    assert 'rm -rf --one-file-system -- "$$p"' in pytest_line
    numbered_part = pytest_line.split('name "pytest-[0-9]*"', 1)[1]
    assert "rm -rf" not in numbered_part
    assert "pytest_numbered_retained=" in numbered_part

    # No custom orphan-venv timer sweep and no unescaped %s systemd specifier bug.
    assert "noesis-venvs" not in text
    assert not re.search(r"(?<!%)%s", text)

    # Exact dangling-only Docker image prune line (never -a / -af / --all).
    prune_lines = [
        line
        for line in _parse_service_directives(text, "ExecStartPost")
        if "docker image prune" in line
    ]
    assert prune_lines == ['-/usr/bin/docker image prune -f --filter "until=168h"']
    assert "-a" not in prune_lines[0]
    assert "--all" not in prune_lines[0]

    # Behavioral regression: mounted candidates (including spaces in dir names, exact & descendant
    # mounts) and inventory errors fail closed without chmod/delete, while aged unlocked unmounted
    # garbage-* (including spaces) IS cleaned and fresh (<10m) / locked dirs are preserved.
    if os.name != "nt" and shutil.which("bash") is not None:
        m_cmd = re.search(r"/usr/bin/bash -c '(.*)'$", pytest_line)
        assert m_cmd is not None
        guard_script = m_cmd.group(1).replace("$$", "$")

        scratch = tmp_path / "pytest-guard-probe"
        scratch.mkdir()
        mounted_dir = scratch / "garbage-mounted"
        nested_mnt = mounted_dir / "mnt"
        nested_mnt.mkdir(parents=True)
        sentinel = nested_mnt / "sentinel.txt"
        sentinel.write_text("do-not-touch", encoding="utf-8")
        sentinel.chmod(0o444)

        spaced_exact = scratch / "garbage-exact space"
        spaced_exact.mkdir()
        spaced_exact_sentinel = spaced_exact / "sentinel.txt"
        spaced_exact_sentinel.write_text("exact-space-sentinel", encoding="utf-8")
        spaced_exact_sentinel.chmod(0o444)

        spaced_nested = scratch / "garbage-nested space"
        spaced_nested_mnt = spaced_nested / "sub dir"
        spaced_nested_mnt.mkdir(parents=True)
        spaced_nested_sentinel = spaced_nested_mnt / "sentinel.txt"
        spaced_nested_sentinel.write_text("nested-space-sentinel", encoding="utf-8")
        spaced_nested_sentinel.chmod(0o444)

        clean_old = scratch / "garbage-clean"
        clean_old.mkdir()
        clean_spaced = scratch / "garbage-clean space"
        clean_spaced.mkdir()
        fresh_dir = scratch / "garbage-fresh"
        fresh_dir.mkdir()
        locked_dir = scratch / "garbage-locked"
        locked_dir.mkdir()
        (locked_dir / ".lock").write_text("locked", encoding="utf-8")
        old_ts = time.time() - 3 * 3600
        for p in (mounted_dir, spaced_exact, spaced_nested, clean_old, clean_spaced, locked_dir):
            os.utime(p, (old_ts, old_ts))

        fake_bin = tmp_path / "fake-bin"
        fake_bin.mkdir()
        fake_findmnt = fake_bin / "findmnt"
        payload = json.dumps(
            {
                "filesystems": [
                    {"target": "/"},
                    {"target": str(nested_mnt.resolve())},
                    {"target": str(spaced_exact.resolve())},
                    {"target": str(spaced_nested_mnt.resolve())},
                ]
            }
        )
        payload_file = tmp_path / "findmnt-payload.json"
        payload_file.write_text(payload, encoding="utf-8")
        fake_findmnt.write_text(
            f'#!/usr/bin/env bash\ncat "{payload_file}"\n',
            encoding="utf-8",
        )
        fake_findmnt.chmod(0o755)
        patched_cmd = guard_script.replace('d="/tmp/pytest-of-$(id -un)"', f'd="{scratch}"')  # noqa: S108
        env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")
        res = subprocess.run(
            ["/usr/bin/bash", "-c", patched_cmd],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "pytest_garbage_pruned=2" in res.stdout
        for s_path, expected_text in (
            (sentinel, "do-not-touch"),
            (spaced_exact_sentinel, "exact-space-sentinel"),
            (spaced_nested_sentinel, "nested-space-sentinel"),
        ):
            assert s_path.is_file() and s_path.read_text(encoding="utf-8") == expected_text
            assert stat.S_IMODE(s_path.stat().st_mode) == 0o444
        assert not clean_old.exists()
        assert not clean_spaced.exists()
        assert fresh_dir.is_dir()
        assert locked_dir.is_dir()

        # Fail-closed regression: nonzero findmnt exit, invalid JSON, or missing filesystems
        # list must never chmod or delete aged unmounted candidates.
        failclosed_dir = scratch / "garbage-failclosed space"
        failclosed_dir.mkdir()
        failclosed_sentinel = failclosed_dir / "sentinel.txt"
        failclosed_sentinel.write_text("retain-on-error", encoding="utf-8")
        failclosed_sentinel.chmod(0o444)
        os.utime(failclosed_dir, (old_ts, old_ts))

        for shim_body in (
            'printf \'{"filesystems":[{"target":"/"}]}\\n\'; exit 1',
            "printf '{not-valid-json\\n'",
            "printf '{\"not_filesystems\":[]}\\n'",
            "printf '{\"filesystems\":[]}\\n'",
        ):
            fake_findmnt.write_text(f"#!/usr/bin/env bash\n{shim_body}\n", encoding="utf-8")
            fake_findmnt.chmod(0o755)
            fc_res = subprocess.run(
                ["/usr/bin/bash", "-c", patched_cmd],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            assert "pytest_garbage_pruned=0" in fc_res.stdout
            assert failclosed_sentinel.is_file()
            assert failclosed_sentinel.read_text(encoding="utf-8") == "retain-on-error"
            assert stat.S_IMODE(failclosed_sentinel.stat().st_mode) == 0o444

        # When unprivileged mount namespaces are enabled (WSL2 host / Linux CI), also verify
        # against real kernel exact tmpfs, descendant tmpfs, and descendant bind mounts on
        # candidate directories containing spaces using real findmnt --json.
        unshare_bin = shutil.which("unshare")
        if unshare_bin is not None:
            ns_probe = subprocess.run(
                [
                    unshare_bin,
                    "--user",
                    "--map-root-user",
                    "--mount",
                    "--propagation",
                    "private",
                    "/usr/bin/bash",
                    "-c",
                    "true",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if ns_probe.returncode == 0:
                real_root = tmp_path / "pytest-real-mount-probe"
                real_root.mkdir()
                bind_src = tmp_path / "pytest-bind-src"
                bind_src.mkdir()
                (bind_src / "sentinel.txt").write_text("bind-sentinel", encoding="utf-8")
                (bind_src / "sentinel.txt").chmod(0o444)
                real_cmd = guard_script.replace(
                    'd="/tmp/pytest-of-$(id -un)"',
                    f'd="{real_root}"',  # noqa: S108
                )
                ns_script = (
                    f'set -euo pipefail; root="{real_root}"; bsrc="{bind_src}"; '
                    'mkdir -p "$root/garbage-exact space" '
                    '"$root/garbage-nested space/sub dir" '
                    '"$root/garbage-bind space/bind dir" '
                    '"$root/garbage-clean space" '
                    '"$root/garbage-clean"; '
                    'mount -t tmpfs -o size=1m tmpfs "$root/garbage-exact space"; '
                    'printf "exact-tmpfs" > "$root/garbage-exact space/sentinel.txt"; '
                    'chmod 0444 "$root/garbage-exact space/sentinel.txt"; '
                    'mount -t tmpfs -o size=1m tmpfs "$root/garbage-nested space/sub dir"; '
                    'printf "nested-tmpfs" > "$root/garbage-nested space/sub dir/sentinel.txt"; '
                    'chmod 0444 "$root/garbage-nested space/sub dir/sentinel.txt"; '
                    'mount --bind "$bsrc" "$root/garbage-bind space/bind dir"; '
                    'touch -d "3 hours ago" "$root/garbage-exact space" '
                    '"$root/garbage-nested space" "$root/garbage-bind space" '
                    '"$root/garbage-clean space" "$root/garbage-clean"; '
                    f"{real_cmd}; "
                    'test "$(cat "$root/garbage-exact space/sentinel.txt")" = "exact-tmpfs"; '
                    'test "$(stat -c %a "$root/garbage-exact space/sentinel.txt")" = "444"; '
                    'test "$(cat "$root/garbage-nested space/sub dir/sentinel.txt")" '
                    '= "nested-tmpfs"; '
                    'test "$(stat -c %a "$root/garbage-nested space/sub dir/sentinel.txt")" '
                    '= "444"; '
                    'test "$(cat "$root/garbage-bind space/bind dir/sentinel.txt")" '
                    '= "bind-sentinel"; '
                    'test "$(stat -c %a "$root/garbage-bind space/bind dir/sentinel.txt")" '
                    '= "444"; '
                    'test ! -e "$root/garbage-clean space"; '
                    'test ! -e "$root/garbage-clean"; '
                    'umount "$root/garbage-bind space/bind dir"; '
                    'umount "$root/garbage-nested space/sub dir"; '
                    'umount "$root/garbage-exact space"'
                )
                ns_res = subprocess.run(
                    [
                        unshare_bin,
                        "--user",
                        "--map-root-user",
                        "--mount",
                        "--propagation",
                        "private",
                        "/usr/bin/bash",
                        "-c",
                        ns_script,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "pytest_garbage_pruned=2" in ns_res.stdout


def test_non_live_systemd_units_pin_cgroup_aligned_threads_and_duckdb_limits() -> None:
    """Non-live Python-runtime systemd units align thread/DuckDB env vars to cgroup quotas."""
    systemd_dir = REPO_ROOT / "docker" / "systemd"
    python_runtime_specs: dict[str, tuple[str, str, bool]] = {
        "tier0-compounding-loop.service": ("4", "2GB", True),
        "tier0-paper-farm-execution.service": ("2", "1GB", True),
        "tier0-early-mover-compound.service": ("2", "512MB", True),
        "tier0-marimo-workbench.service": ("2", "512MB", False),
    }
    native_thread_keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "RAYON_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TOKIO_WORKER_THREADS",
    )

    for unit_name, (threads, mem_limit, is_system_unit) in python_runtime_specs.items():
        raw = (systemd_dir / unit_name).read_bytes()
        assert b"\r\n" not in raw, unit_name
        text = raw.decode("utf-8")
        assert not re.search(r"(?<!%)%s", text), f"{unit_name} contains unescaped %s specifier"
        env_map = _parse_service_env(text)
        exec_starts = _parse_service_directives(text, "ExecStart")
        exec_posts = _parse_service_directives(text, "ExecStartPost")
        assert len(exec_starts) == 1, unit_name
        exec_start = exec_starts[0]

        for key in native_thread_keys:
            assert env_map.get(key) == threads, f"{unit_name} Environment {key} != {threads}"
            assert f"{key}={threads}" in exec_start, (
                f"{unit_name} ExecStart must re-export {key}={threads} after login profile"
            )

        assert env_map.get("TIER0_DUCKDB_THREADS") == threads, unit_name
        assert f"TIER0_DUCKDB_THREADS={threads}" in exec_start, unit_name
        assert env_map.get("TIER0_DUCKDB_MEMORY_LIMIT") == mem_limit, unit_name
        assert f"TIER0_DUCKDB_MEMORY_LIMIT={mem_limit}" in exec_start
        assert 'DUCKDB_TEMP_DIRECTORY="$HOME/.cache/duckdb-tmp"' in exec_start, unit_name
        assert "/root" not in text, f"{unit_name} must never reference /root"
        if is_system_unit:
            assert "User=sota" in text, unit_name
            assert "%h" not in text, f"system unit {unit_name} must not use %h (resolves to /root)"
        else:
            assert "User=" not in text, unit_name
            assert env_map.get("DUCKDB_TEMP_DIRECTORY") == "%h/.cache/duckdb-tmp", unit_name

        if unit_name == "tier0-compounding-loop.service":
            assert len(exec_posts) == 1
            exec_post = exec_posts[0]
            for extra_key in (
                *native_thread_keys,
                "TIER0_DUCKDB_THREADS",
                "TIER0_LGBM_THREADS",
                "TIER0_CATBOOST_THREAD_COUNT",
            ):
                assert f"{extra_key}={threads}" in exec_start, extra_key
                assert f"{extra_key}={threads}" in exec_post, extra_key
            assert f"TIER0_DUCKDB_MEMORY_LIMIT={mem_limit}" in exec_post
            assert 'DUCKDB_TEMP_DIRECTORY="$HOME/.cache/duckdb-tmp"' in exec_post

    # DuckDB UI launcher uses stdlib + standalone DuckDB CLI; must not export unused runtime vars.
    duckdb_ui_text = (systemd_dir / "tier0-duckdb-ui.service").read_text(encoding="utf-8")
    for unused_key in (
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "RAYON_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TOKIO_WORKER_THREADS",
        "TIER0_DUCKDB_THREADS",
        "TIER0_DUCKDB_MEMORY_LIMIT",
        "DUCKDB_TEMP_DIRECTORY",
    ):
        assert unused_key not in duckdb_ui_text, unused_key


def test_marimo_scratchpad_enforces_bounded_duckdb_config(
    tmp_path: Path, monkeypatch: object
) -> None:
    """docker/marimo/scratchpad.py query cell enforces bounded DuckDB config and clamps limits."""
    import importlib.util
    import sys
    import types
    from collections.abc import Callable
    from typing import Any

    import duckdb
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    cells: list[Callable[..., Any]] = []
    captured_tables: list[Any] = []

    class _FakeControl:
        def __init__(self, value: str) -> None:
            self.value = value

    class _FakeUI:
        @staticmethod
        def dropdown(**kwargs: object) -> _FakeControl:
            return _FakeControl(str(kwargs["value"]))

        @staticmethod
        def table(data: Any) -> Any:
            captured_tables.append(data)
            return data

    class _FakeApp:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def cell(self, fn: Callable[..., Any]) -> Callable[..., Any]:
            cells.append(fn)
            return fn

    class _FakeMarimo(types.ModuleType):
        App = _FakeApp
        ui = _FakeUI()

        @staticmethod
        def stop(predicate: bool, output: object = None) -> None:
            if predicate:
                raise RuntimeError(f"mo.stop: {output}")

    fake_marimo = _FakeMarimo("marimo")

    # Provision a real read-only catalog at TIER0_DATA_ROOT/manifests/paper_farm_ui/.
    ui_dir = tmp_path / "manifests" / "paper_farm_ui"
    ui_dir.mkdir(parents=True)
    catalog = ui_dir / "sim_prewall_audit.duckdb"
    with duckdb.connect(str(catalog)) as writer:
        writer.execute("CREATE TABLE probe AS SELECT 42 AS answer")

    scratchpad_path = REPO_ROOT / "docker" / "marimo" / "scratchpad.py"
    spec = importlib.util.spec_from_file_location("tier0_marimo_scratchpad_test", scratchpad_path)
    assert spec is not None and spec.loader is not None

    monkeypatch.setitem(sys.modules, "marimo", fake_marimo)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(cells) >= 3
    build_duckdb_config, catalog_picker, mod_duckdb, mod_mo, mod_ui_dir = cells[0]()
    query_cell = cells[2]
    assert callable(build_duckdb_config)
    assert callable(query_cell)

    # Verify thread clamping (1..4, default 2) & ASCII-only memory_limit sanitization.
    tmp_a = tmp_path / "duckdb-tmp-a"
    assert build_duckdb_config({"DUCKDB_TEMP_DIRECTORY": str(tmp_a)}) == {
        "enable_external_access": False,
        "threads": 2,
        "memory_limit": "512MB",
        "temp_directory": str(tmp_a),
    }
    assert tmp_a.is_dir()

    for bad_limit in (
        "-1",
        "0",
        "0MB",
        "10MB",
        "8GB",
        "3GiB",
        "unlimited",
        "not-a-size",
        "\uff16\uff14MB",
    ):
        sanitized = build_duckdb_config(
            {"TIER0_DUCKDB_MEMORY_LIMIT": bad_limit, "DUCKDB_TEMP_DIRECTORY": str(tmp_a)}
        )
        assert sanitized["memory_limit"] == "512MB", bad_limit

    for good_limit in ("256MB", "512MB", "1GB", "2GB", "1024MiB"):
        sanitized = build_duckdb_config(
            {"TIER0_DUCKDB_MEMORY_LIMIT": good_limit, "DUCKDB_TEMP_DIRECTORY": str(tmp_a)}
        )
        assert sanitized["memory_limit"] == good_limit, good_limit

    assert (
        build_duckdb_config({"TIER0_DUCKDB_THREADS": "16", "DUCKDB_TEMP_DIRECTORY": str(tmp_a)})[
            "threads"
        ]
        == 4
    )
    assert (
        build_duckdb_config({"TIER0_DUCKDB_THREADS": "0", "DUCKDB_TEMP_DIRECTORY": str(tmp_a)})[
            "threads"
        ]
        == 1
    )
    for bad_threads in ("\uff12", "\uff13", "0" * 4300 + "2"):
        assert (
            build_duckdb_config(
                {"TIER0_DUCKDB_THREADS": bad_threads, "DUCKDB_TEMP_DIRECTORY": str(tmp_a)}
            )["threads"]
            == 2
        ), bad_threads

    # Exercise the ACTUAL production query cell end-to-end with bounded & sentinel env overrides.
    tmp_live = tmp_path / "duckdb-tmp-live"
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "3")
    monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", "256MB")
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_live))
    settings_sql = (
        "SELECT current_setting('threads') AS t, current_setting('memory_limit') AS m, "
        "current_setting('temp_directory') AS d, current_setting('enable_external_access') AS e, "
        "current_setting('access_mode') AS am, current_setting('lock_configuration') AS lc"
    )
    query_cell(
        build_duckdb_config,
        catalog_picker,
        mod_duckdb,
        mod_mo,
        _FakeControl(settings_sql),
        mod_ui_dir,
    )
    assert len(captured_tables) == 1
    row = captured_tables[-1].to_pydict()
    assert row["t"] == [3]
    assert "244" in row["m"][0] or "256" in row["m"][0]
    assert row["d"] == [str(tmp_live)]
    assert row["e"] == [False]
    assert row["am"] == ["read_only"]
    assert row["lc"] == [True]

    # Overlength ASCII thread string (4,301 digits) cleanly falls back to 2 threads in query cell.
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "0" * 4300 + "2")
    query_cell(
        build_duckdb_config,
        catalog_picker,
        mod_duckdb,
        mod_mo,
        _FakeControl(settings_sql),
        mod_ui_dir,
    )
    assert captured_tables[-1].to_pydict()["t"] == [2]

    # Standalone sentinel & full-width Unicode overrides (-1, 8GB, ６４MB) stay bounded at 512MB.
    for sentinel in ("-1", "8GB", "\uff16\uff14MB"):
        monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", sentinel)
        query_cell(
            build_duckdb_config,
            catalog_picker,
            mod_duckdb,
            mod_mo,
            _FakeControl(settings_sql),
            mod_ui_dir,
        )
        r = captured_tables[-1].to_pydict()
        eff_mem = r["m"][0]
        assert "488" in eff_mem or "512" in eff_mem, (sentinel, eff_mem)
        assert r["am"] == ["read_only"]
        assert r["lc"] == [True]

    # Non-SELECT statement is blocked by the query cell guard.
    with pytest.raises(RuntimeError, match="Enter one SELECT or SHOW query"):
        query_cell(
            build_duckdb_config,
            catalog_picker,
            mod_duckdb,
            mod_mo,
            _FakeControl("SET threads = 8"),
            mod_ui_dir,
        )


def test_tier0_tailscale_host_loopback_16768_and_playbook_unc_contract(tmp_path: Path) -> None:
    """PR #297: endpoints conf writes TIER0_TAILSCALE_HOST, drop-in fails closed, playbook UNC."""
    bash_bin = shutil.which("bash") or "/bin/bash"
    setup_text = WSL_SETUP_SH.read_text(encoding="utf-8")
    fn_match = re.search(
        r"^write_orca_systemd_dropins\(\) \{.*?^\}",
        setup_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert fn_match is not None, "write_orca_systemd_dropins() not found in setup script"
    fn_body = fn_match.group(0)

    def _run_dropins(target_home: Path, tailscale_host: str) -> subprocess.CompletedProcess[str]:
        harness = (
            "set -euo pipefail\n"
            'run_as_target() { "$@"; }\n'
            f"{fn_body}\n"
            'write_orca_systemd_dropins "orca-serve.service"\n'
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "TARGET_HOME": str(target_home),
            "TAILSCALE_HOST": tailscale_host,
        }
        return subprocess.run(
            [bash_bin, "-c", harness],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )

    # Reject empty, placeholder, and invalid hostnames fail-closed (exit 2) without writing files.
    for bad_host in ("", "noesis.tailnet.example", "bad.example", "bad host;id"):
        bad_home = tmp_path / f"bad-{abs(hash(bad_host))}"
        bad_home.mkdir(parents=True, exist_ok=True)
        res = _run_dropins(bad_home, bad_host)
        assert res.returncode == 2, (bad_host, res.returncode, res.stderr)
        assert "FAIL-CLOSED:" in res.stderr
        assert not (bad_home / ".config/environment.d/50-tier0-wsl-endpoints.conf").exists()

    # Valid Tailscale host writes TIER0_TAILSCALE_HOST and matching fail-closed loopback drop-in.
    ok_home = tmp_path / "ok-home"
    ok_home.mkdir()
    ok_res = _run_dropins(ok_home, "noesis-host.tail1234.ts.net")
    assert ok_res.returncode == 0, ok_res.stderr

    endpoints_conf = (ok_home / ".config/environment.d/50-tier0-wsl-endpoints.conf").read_text(
        encoding="utf-8"
    )
    assert "TIER0_TAILSCALE_HOST=noesis-host.tail1234.ts.net" in endpoints_conf.splitlines()
    assert "ORCA_SERVE_PORT=16768" in endpoints_conf.splitlines()

    generated_dropin = (
        ok_home / ".config/systemd/user/orca-serve.service.d/15-noesis-loopback-16768.conf"
    ).read_text(encoding="utf-8")
    template_path = REPO_ROOT / "docker/systemd/orca-serve.service.d/15-noesis-loopback-16768.conf"
    template_text = template_path.read_text(encoding="utf-8")
    template_body = "\n".join(
        line for line in template_text.splitlines() if not line.startswith("#")
    ).strip()

    assert "EnvironmentFile=-%h/" not in template_text
    assert "EnvironmentFile=%h/.config/environment.d/50-tier0-wsl-endpoints.conf" in template_body
    assert 'ExecStartPre=/usr/bin/test -n "${TIER0_TAILSCALE_HOST}"' in template_body
    # Sentinel 721 R1 P1-1: drop-in must NOT emit any ExecStart= override so upstream
    # `orca-ide serve service install` preserves `--supervise --no-pairing` verbatim on boot.
    assert _parse_service_directives(template_text, "ExecStart") == []
    assert _parse_service_directives(generated_dropin, "ExecStart") == []
    assert "ExecStart=" not in template_body
    assert "ExecStart=" not in generated_dropin
    assert generated_dropin.strip() == template_body

    # Playbook invokes canonical ext4 UNC path via pwsh.exe, never Z:\noesis\.
    playbook_text = (REPO_ROOT / "docs/POST_RESTART_RESUME_PLAYBOOK.md").read_text(encoding="utf-8")
    expected_unc = (
        r"\\wsl.localhost\Noesis-SOTA\home\sota\noesis"
        r"\scripts\remote\setup_noesis_windows_tailscale_serve.ps1"
    )
    assert f"pwsh.exe -NoProfile -File {expected_unc}" in playbook_text
    assert f"pwsh.exe -NoProfile -File {expected_unc} -VerifyOnly" in playbook_text
    assert "Z:\\noesis\\" not in playbook_text
