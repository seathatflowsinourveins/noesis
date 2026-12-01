"""Contract tests for ADR-0034 dual-machine remote scripts & Tailscale Serve invariants."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_DIR = REPO_ROOT / "scripts" / "remote"
WSL_SETUP_SH = REMOTE_DIR / "setup_noesis_wsl_remote_host.sh"
WIN_SERVE_PS1 = REMOTE_DIR / "setup_noesis_windows_tailscale_serve.ps1"
DOCTOR_SH = REMOTE_DIR / "noesis_remote_doctor.sh"

EXPECTED_ORCA_VERSION = "1.4.281"
EXPECTED_ORCA_SHA256 = "5076e46d55d4221e55d2b3eec307be37c1f55a645b6535bb4b2fef378a759620"
EXPECTED_ORCA_DESKTOP_DEB_SHA256 = (
    "5155625ba9320909b43092e764c5e0b7fd6d2f175b55d1b458590e5bd116742d"
)
EXPECTED_TCP_PORTS = (2222, 6768)
EXPECTED_HTTPS_PORTS = (
    8793,
    5000,
    8080,
    3000,
    3001,
    8010,
    9200,
    2718,
    20128,
    7575,
    6900,
    1420,
    9090,
    9093,
    8090,
)
FORBIDDEN_BROKER_PORTS = (4001, 4002, 7496, 7497, 8796, 8798)
FORBIDDEN_LIVE_PORTS = (4001, 7496, 8798, 8796)


def test_caddyfile_and_compose_tailscale_https_loopback_invariants() -> None:
    """Verify Tailscale HTTPS readiness without breaking loopback-only or DuckDB CSRF posture."""
    caddy_text = (REPO_ROOT / "docker" / "Caddyfile").read_text(encoding="utf-8")
    expected_8793_hdr = (
        "http://127.0.0.1:8793, http://localhost:8793, "
        "http://{$TIER0_TAILSCALE_HOST:localhost}:8793 {"
    )
    assert expected_8793_hdr in caddy_text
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
    assert "20-browser-provider.conf" in text
    assert "Environment=DISPLAY=" in text
    assert "/mnt/z/workspaces" in text
    assert "--worktree-base-path" in text
    assert 'ORCA_AGENT_PERMISSION_DEFAULT="auto"' in text
    assert "full-access" in text
    assert ".local/share/mise/shims" in text
    assert ".local/npm-global/bin" in text
    assert "sha256sum -c" in text
    assert "/usr/bin/orca" in text, "Must explicitly refuse Linux GNOME /usr/bin/orca"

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
        assert "20-browser-provider.conf" in dry.stdout
        assert "/mnt/z/workspaces" in dry.stdout
        assert "agentPermissionDefault=auto" in dry.stdout
        assert "mise/shims" in dry.stdout
        assert "127.0.0.1" in dry.stdout
        pairing = re.search(
            r"^\s*pairing\s+= ORCA_USER_DATA_PATH=(\S+) \S+/\.local/bin/orca-ide pair "
            r"--address \S+:6768 ",
            dry.stdout,
            re.MULTILINE,
        )
        assert pairing is not None, dry.stdout
        assert pairing.group(1).endswith("/.config/orca")


def test_remote_pairing_targets_orca_serve_not_the_wsl_gui_profile() -> None:
    """Pairings go to loopback-pinned orca-serve; the WSLg client profile holds none.

    Orca 1.4.281 moves a desktop runtime's WebSocket listener to 0.0.0.0 after its first
    network pairing, and only `orca serve --bind` pins the address (`orca pair --help`).
    The doctor's zero-wildcard check stays strict instead of allow-listing the client.
    """
    text = WSL_SETUP_SH.read_text(encoding="utf-8")
    assert 'ORCA_SERVE_PROFILE="${TARGET_HOME}/.config/orca"' in text
    assert 'ORCA_PAIR_CMD="ORCA_USER_DATA_PATH=${ORCA_SERVE_PROFILE} ${ORCA_SYMLINK} pair"' in text
    for line in (
        'echo "Next Step (Pairing): ${ORCA_PAIR_CMD} --address '
        '${TAILSCALE_HOST}:${ORCA_SERVE_PORT}"',
        'echo "Next Step (Phone)  : ${ORCA_PAIR_CMD} --mobile --address '
        '${TAILSCALE_HOST}:${ORCA_SERVE_PORT}"',
    ):
        assert line in text
    assert "${ORCA_SYMLINK} pair --address" not in text, "pairing must pin the orca-serve profile"

    doctor = DOCTOR_SH.read_text(encoding="utf-8")
    assert "0.0.0.0:*|\\*:*|\\[::\\]:*)" in doctor
    assert "6771" not in doctor, "the doctor must not allow-list the WSLg client's port"

    runbook = (REPO_ROOT / "docs" / "AGENT_HARNESS_RUNBOOK.md").read_text(encoding="utf-8")
    assert "### Pair remote clients with orca-serve, not with the WSLg client" in runbook
    assert (
        'ORCA_USER_DATA_PATH="$HOME/.config/orca" ~/.local/bin/orca-ide pair --mobile '
        "--address <TAILSCALE_HOST>:6768"
    ) in runbook
    assert "Revoking a pairing does not narrow a listener that is already open." in runbook

    adr = (REPO_ROOT / "docs" / "adr" / "ADR-0034.md").read_text(encoding="utf-8")
    assert "**Remote Pairing Targets `orca-serve` Only (`2026-12-01`):**" in adr

    manifest = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    practice = manifest["orca_practice"]
    assert practice["wsl_orca_gui_profile"] == "~/.config/orca-wsl-gui"
    assert practice["wsl_orca_gui_network_pairings"] == 0
    assert practice["wsl_orca_remote_pairing_command"] == (
        'ORCA_USER_DATA_PATH="$HOME/.config/orca" orca-ide pair [--mobile] '
        "--address <TAILSCALE_HOST>:6768"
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

    tcp_match = re.search(r"\$TcpServePorts\s*=\s*@\(([^)]+)\)", text)
    assert tcp_match is not None
    tcp_ports = tuple(int(p.strip()) for p in tcp_match.group(1).split(",") if p.strip())
    assert tcp_ports == EXPECTED_TCP_PORTS

    https_match = re.search(r"\$HttpsServePorts\s*=\s*@\(([^)]+)\)", text)
    assert https_match is not None
    https_ports = tuple(int(p.strip()) for p in https_match.group(1).split(",") if p.strip())
    assert https_ports == EXPECTED_HTTPS_PORTS

    # No broker port may appear in either serve port array.
    exposed = set(tcp_ports) | set(https_ports)
    assert exposed.isdisjoint(FORBIDDEN_BROKER_PORTS)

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
        "wsl_sshd_loopback_2222",
        "systemd_linger",
        "orca_serve_loopback_6768",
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
        "/mnt/z/workspaces",
    ):
        assert token in text, f"Doctor script missing required invariant token: {token}"

    # Ensure doctor never performs mutating systemctl/apt/tailscale writes.
    assert "apt-get" not in text
    assert "systemctl start" not in text
    assert "systemctl restart" not in text
    assert "systemctl enable" not in text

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
