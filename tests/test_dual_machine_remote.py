"""Contract tests for ADR-0034 dual-machine remote scripts & Tailscale Serve invariants."""

from __future__ import annotations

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


def test_dockerfile_research_eliminates_post_uv_sync_chown_copy_up() -> None:
    """Dockerfile.research creates user 1000 before uv sync with zero post-sync chown copy-up."""
    df_text = (REPO_ROOT / "docker" / "Dockerfile.research").read_text(encoding="utf-8")
    instructions = _parse_dockerfile_instructions(df_text)

    first_uv_sync_idx = next(
        idx for idx, (kw, body) in enumerate(instructions) if kw == "RUN" and "uv sync" in body
    )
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

    # No RUN instruction after the first uv sync may chown -R /opt/venv across layers.
    for idx, (kw, body) in enumerate(instructions):
        if idx > first_uv_sync_idx and kw == "RUN":
            assert not re.search(r"\bchown\s+-R\b[^\n]*/opt/venv", body), (
                f"post-uv-sync chown -R copy-up layer detected at instruction {idx}: {body}"
            )

    # Second uv sync (project install) runs under USER sota, preserving non-root runtime user.
    uv_sync_indices = [
        idx for idx, (kw, body) in enumerate(instructions) if kw == "RUN" and "uv sync" in body
    ]
    assert len(uv_sync_indices) == 2
    second_uv_sync_idx = uv_sync_indices[1]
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
    """WSL cache reclaim drops pagecache only (level 1), preserves 9p dentries, and cleans /tmp."""
    raw = (REPO_ROOT / "docker" / "systemd" / "tier0-wsl-cache-reclaim.service").read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")

    assert "echo 1 > /proc/sys/vm/drop_caches" in text
    assert "echo 3 > /proc/sys/vm/drop_caches" not in text
    assert "MemAvailable:" in text
    assert "12582912" in text
    assert "/tmp/tier0-merit-*" in text  # noqa: S108
    assert "/tmp/rw*" in text  # noqa: S108
    assert "-mmin -60" in text
    assert "fuser -s" in text


def test_workstation_guard_enforces_30m_pytest_orphan_venv_gc_and_168h_docker_prune() -> None:
    """Workstation guard tightens pytest pruning, collects orphan venvs safely, and caps images."""
    raw = (REPO_ROOT / "docker" / "systemd" / "tier0-workstation-sota-guard.service").read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")

    assert '-name "pytest-[0-9]*" -mmin +30' in text
    assert '-name "pytest-[0-9]*" -mmin +120' not in text
    assert 'readlink -f "$$d/pytest-current"' in text

    assert 'vroot="$$HOME/.cache/noesis-venvs"' in text
    assert "[0-9a-f]{12}" in text
    assert "/mnt/z/workspaces/noesis/" in text
    assert "-mmin -60" in text
    assert 'readlink -f "$$p/exe"' in text

    assert 'docker image prune -af --filter "until=168h"' in text


def test_non_live_systemd_units_pin_cgroup_aligned_threads_and_duckdb_limits() -> None:
    """Non-live compute/UI systemd units align thread/DuckDB env vars to their cgroup quotas."""
    systemd_dir = REPO_ROOT / "docker" / "systemd"
    specs = {
        "tier0-compounding-loop.service": ("4", "2GB", True),
        "tier0-paper-farm-execution.service": ("2", "1GB", True),
        "tier0-early-mover-compound.service": ("2", "512MB", True),
        "tier0-duckdb-ui.service": ("2", "320MB", True),
        "tier0-marimo-workbench.service": ("2", "512MB", False),
    }
    thread_keys = (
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
    )

    for unit_name, (threads, mem_limit, is_system_unit) in specs.items():
        raw = (systemd_dir / unit_name).read_bytes()
        assert b"\r\n" not in raw, unit_name
        text = raw.decode("utf-8")
        env_map = _parse_service_env(text)
        exec_part = text.split("ExecStart=", 1)[1]

        for key in thread_keys:
            assert env_map.get(key) == threads, f"{unit_name} Environment {key} != {threads}"
            assert f"{key}={threads}" in exec_part, (
                f"{unit_name} ExecStart must re-export {key}={threads} after login profile"
            )

        assert env_map.get("TIER0_DUCKDB_MEMORY_LIMIT") == mem_limit, unit_name
        assert f"TIER0_DUCKDB_MEMORY_LIMIT={mem_limit}" in exec_part
        assert 'DUCKDB_TEMP_DIRECTORY="$HOME/.cache/duckdb-tmp"' in exec_part, unit_name
        assert "/root" not in text, f"{unit_name} must never reference /root"
        if is_system_unit:
            assert "User=sota" in text, unit_name
            assert "%h" not in text, f"system unit {unit_name} must not use %h (resolves to /root)"
        else:
            assert "User=" not in text, unit_name
            assert env_map.get("DUCKDB_TEMP_DIRECTORY") == "%h/.cache/duckdb-tmp", unit_name
