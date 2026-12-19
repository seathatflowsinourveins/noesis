"""Offline and real-entry verification for Item 599 Tailnet dashboard host configuration.

Covers all four loopback-only ordinary servers parameterized through TIER0_TAILSCALE_HOST:
- OpenBB/FINOS frontend (:1420, Vite 8.2.4 preview/server allowedHosts + :8000 CORS overlay)
- MLflow (:5000, mlflow 3.18.0 Host/CORS security middleware)
- Inspect View (:7575, inspect-ai 0.3.292 HostValidationMiddleware / ViewerNetworkPolicy)
- Zensical (:8010->8000, zensical 0.1.4 serve --external-origin real HTTP server)
"""

from __future__ import annotations

import asyncio
import http.client
import importlib.util
import inspect
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RESOLVER_PATH = REPO_ROOT / "scripts" / "resolve_tailnet_host.py"
COMPOSE_SOTA_PATH = REPO_ROOT / "docker" / "compose.sota.yml"
COMPOSE_FINOS_OVERLAY_PATH = REPO_ROOT / "docker" / "finos" / "compose.tailnet.yml"
FINOS_VITE_OVERLAY_PATH = REPO_ROOT / "docker" / "finos" / "vite.tailnet.config.mjs"
JUSTFILE_PATH = REPO_ROOT / "justfile"
PREFLIGHT_SH_PATH = REPO_ROOT / "scripts" / "preflight_resume.sh"
WIN_SERVE_PS1_PATH = REPO_ROOT / "scripts" / "remote" / "setup_noesis_windows_tailscale_serve.ps1"

TEST_TAILNET_HOST = "test-node.tail000000.ts.net"
TEST_TAILNET_SHORT = "test-node"
TEST_TAILNET_IP = "100.64.0.42"


def _load_resolver_module() -> Any:
    spec = importlib.util.spec_from_file_location("resolve_tailnet_host", RESOLVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _render_compose_var(raw: str, env: dict[str, str]) -> str:
    """Expand Docker Compose ``${VAR:-default}`` expressions deterministically."""
    pattern = re.compile(r"\$\{([A-Za-z0-9_]+):-([^}]*)\}")

    def _replace(match: re.Match[str]) -> str:
        key, default = match.group(1), match.group(2)
        val = env.get(key, "")
        return val if val else default

    return pattern.sub(_replace, raw)


def _extract_unix_recipe(just_text: str, recipe_name: str) -> str:
    pattern = re.compile(
        rf"(?ms)^\[unix\]\n{re.escape(recipe_name)}(?:\s+[^:\n]+)?:\n((?:    [^\n]*\n|\n)+)"
    )
    match = pattern.search(just_text)
    assert match is not None, f"Missing [unix] recipe {recipe_name!r} in justfile"
    lines = [line[4:] if line.startswith("    ") else line for line in match.group(1).splitlines()]
    return "\n".join(lines).rstrip() + "\n"


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_resolve_tailnet_host_precedence_cli_fallback_and_validation(tmp_path: Path) -> None:
    """Verify deterministic resolution order, Tailscale JSON parsing, and fail-closed validation."""
    mod = _load_resolver_module()

    profile = tmp_path / ".profile"
    profile.write_text(
        'export TIER0_TAILSCALE_HOST="profile-node.tail000000.ts.net." # comment\n'
        'export TIER0_TAILSCALE_SHORT="profile-node"\n'
        'export TIER0_TAILSCALE_IP="100.64.0.9"\n',
        encoding="utf-8",
    )

    fake_ts = tmp_path / "tailscale"
    fake_ts.write_text(
        "#!/usr/bin/env bash\n"
        'echo "<3>WSL (48 - ) ERROR: simulated stderr noise" >&2\n'
        "cat <<'JSON'\n"
        "{\n"
        '  "Self": {\n'
        f'    "DNSName": "{TEST_TAILNET_HOST}.",\n'
        f'    "HostName": "{TEST_TAILNET_SHORT}",\n'
        f'    "TailscaleIPs": ["{TEST_TAILNET_IP}", "fd7a:115c:a1e0::1"]\n'
        "  }\n"
        "}\n"
        "JSON\n",
        encoding="utf-8",
    )
    fake_ts.chmod(fake_ts.stat().st_mode | stat.S_IXUSR)

    # 1. Explicit env wins over ~/.profile and Tailscale CLI.
    res_env = mod.resolve_tailnet_identity(
        env={"TIER0_TAILSCALE_HOST": "Env-Node.Tail000000.ts.net."},
        profile_path=profile,
        tailscale_candidates=[str(fake_ts)],
    )
    assert res_env.source == "env"
    assert res_env.host == "env-node.tail000000.ts.net"
    assert res_env.short == "profile-node"
    assert res_env.ip == "100.64.0.9"
    cors_env = json.loads(res_env.as_env_dict()["TIER0_FINOS_BACKEND_CORS_ORIGINS"])
    assert cors_env == [
        "http://localhost:3000",
        "http://localhost:1420",
        "http://localhost:11420",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:1420",
        "http://127.0.0.1:11420",
        "https://env-node.tail000000.ts.net:1420",
        "http://env-node.tail000000.ts.net:1420",
    ]

    # 2. ~/.profile fallback wins over Tailscale CLI when env unset.
    res_profile = mod.resolve_tailnet_identity(
        env={},
        profile_path=profile,
        tailscale_candidates=[str(fake_ts)],
    )
    assert res_profile.source == "profile"
    assert res_profile.host == "profile-node.tail000000.ts.net"
    assert res_profile.short == "profile-node"
    assert res_profile.ip == "100.64.0.9"

    # 3. Tailscale CLI status --json resolves Self.DNSName while ignoring stderr noise.
    empty_profile = tmp_path / ".profile.empty"
    empty_profile.write_text("# no tailscale exports\n", encoding="utf-8")
    res_cli = mod.resolve_tailnet_identity(
        env={},
        profile_path=empty_profile,
        tailscale_candidates=[str(fake_ts)],
    )
    assert res_cli.source == "tailscale_cli"
    assert res_cli.host == TEST_TAILNET_HOST
    assert res_cli.short == TEST_TAILNET_SHORT
    assert res_cli.ip == TEST_TAILNET_IP
    cors_cli = json.loads(res_cli.as_env_dict()["TIER0_FINOS_BACKEND_CORS_ORIGINS"])
    assert cors_cli == [
        "http://localhost:3000",
        "http://localhost:1420",
        "http://localhost:11420",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:1420",
        "http://127.0.0.1:11420",
        f"https://{TEST_TAILNET_HOST}:1420",
        f"http://{TEST_TAILNET_HOST}:1420",
    ]

    # 4. Loopback fallback when no env, ~/.profile, or CLI resolves (never wildcard).
    res_fallback = mod.resolve_tailnet_identity(
        env={},
        profile_path=empty_profile,
        tailscale_candidates=[],
    )
    assert res_fallback.source == "fallback"
    assert res_fallback.host == "localhost"
    assert res_fallback.short == "localhost"
    assert res_fallback.ip == "127.0.0.1"
    assert json.loads(res_fallback.as_env_dict()["TIER0_FINOS_BACKEND_CORS_ORIGINS"]) == [
        "http://localhost:3000",
        "http://localhost:1420",
        "http://localhost:11420",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:1420",
        "http://127.0.0.1:11420",
    ]

    # 5. Wildcards, leading dots, port-qualified strings, and shell injections fail closed.
    for bad in (
        "*",
        "*.tail000000.ts.net",
        ".tail000000.ts.net",
        f"{TEST_TAILNET_HOST}:1420",
        "bad host",
        "node.ts.net;id",
        "https://node.ts.net",
    ):
        with pytest.raises(ValueError):
            mod.resolve_tailnet_identity(
                env={"TIER0_TAILSCALE_HOST": bad},
                profile_path=empty_profile,
                tailscale_candidates=[],
            )


def test_tailnet_dashboard_configs_security_invariants(tmp_path: Path) -> None:
    """Verify zero private hostnames, zero wildcards, loopback binds, and FINOS pins."""
    for path in (
        COMPOSE_SOTA_PATH,
        COMPOSE_FINOS_OVERLAY_PATH,
        FINOS_VITE_OVERLAY_PATH,
        JUSTFILE_PATH,
        PREFLIGHT_SH_PATH,
        RESOLVER_PATH,
    ):
        text = path.read_text(encoding="utf-8")
        assert ".ts.net" not in text, f"Hardcoded .ts.net domain forbidden in {path}"

    # Verify docker/finos/compose.tailnet.yml security & pin preservation.
    finos_raw = COMPOSE_FINOS_OVERLAY_PATH.read_text(encoding="utf-8")
    # Strip Compose !override tag for standard PyYAML safe_load parsing.
    finos_doc = yaml.safe_load(finos_raw.replace("!override", ""))
    expected_pins = json.dumps(
        {
            "ag-grid@2.3.0": "sha256-p7q3yRGZ_kHqlEV795zh8fV64CQlEqEsUiMSPvlCxG8",
            "plotly-charts@2.5.0": "sha256-COp1YPc6eSA5g_Qf3b-AXZOHRm08gdWmiO6dtKAuNHk",
            "catalyst-schedule@1.0.0": "sha256-Icx_w8P9Dj-7yHbWzPnVqev3LfxtdikwWYO65NpvTAI",
        },
        separators=(",", ":"),
    )
    for svc_name in ("backend", "backend-worker"):
        svc_env = finos_doc["services"][svc_name]["environment"]
        assert svc_env["WIDGET_PLUGINS_PINS"] == expected_pins
        assert svc_env["WIDGET_PLUGINS_REQUIRE_PINS"] == "true"

    for svc_name, svc in finos_doc["services"].items():
        assert "image" not in svc, (
            f"FINOS overlay service {svc_name!r} must not declare an image outside"
            " docker/compose*.yml"
        )
        for mapping in svc.get("ports", []):
            assert str(mapping).startswith("127.0.0.1:"), (svc_name, mapping)
            assert ":6900" not in str(mapping), "Must not touch :6900 openbb-tier0-backend"
            for excluded_port in (":5900", ":6080", ":4002"):
                assert excluded_port not in str(mapping), (svc_name, mapping)

    docker_exe = shutil.which("docker")
    if docker_exe is not None:
        synthetic_base = tmp_path / "compose.base.yaml"
        synthetic_base.write_text(
            "services:\n"
            "  backend:\n"
            "    image: finos-synthetic-backend:0.0.0\n"
            "    ports:\n"
            '      - "0.0.0.0:8000:8000"\n'
            "  backend-worker:\n"
            "    image: finos-synthetic-backend:0.0.0\n"
            "  frontend:\n"
            "    image: finos-synthetic-frontend:0.0.0\n"
            "    ports:\n"
            '      - "0.0.0.0:1420:1420"\n',
            encoding="utf-8",
        )
        compose_env = os.environ.copy()
        compose_env["TIER0_REPO_ROOT"] = str(REPO_ROOT)
        compose_env["TIER0_TAILSCALE_HOST"] = TEST_TAILNET_HOST
        rendered = subprocess.run(
            [
                docker_exe,
                "compose",
                "-f",
                str(synthetic_base),
                "-f",
                str(COMPOSE_FINOS_OVERLAY_PATH),
                "config",
            ],
            cwd=REPO_ROOT,
            env=compose_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert rendered.returncode == 0, rendered.stderr
        rendered_doc = yaml.safe_load(rendered.stdout)
        rendered_ports = {
            svc_name: [
                (str(p.get("host_ip", "")), str(p.get("published", "")), int(p["target"]))
                for p in svc.get("ports", [])
            ]
            for svc_name, svc in rendered_doc["services"].items()
        }
        assert rendered_ports["backend"] == [("127.0.0.1", "8000", 8000)]
        assert rendered_ports["frontend"] == [("127.0.0.1", "11420", 1420)]
        assert rendered_ports["backend-worker"] == []
        for svc_name, ports in rendered_ports.items():
            for host_ip, published, _target in ports:
                assert host_ip == "127.0.0.1", (svc_name, host_ip, published)
        assert "0.0.0.0:8000" not in rendered.stdout
        assert "0.0.0.0:1420" not in rendered.stdout

    frontend_cmd = " ".join(str(x) for x in finos_doc["services"]["frontend"]["command"])
    assert "vite preview --config /etc/tier0-finos/vite.tailnet.config.mjs" in frontend_cmd
    assert "--port 1420 --strictPort" in frontend_cmd
    assert "allowedHosts: true" not in FINOS_VITE_OVERLAY_PATH.read_text(encoding="utf-8")

    # Verify compose.sota.yml excludes wildcards and excluded ports on the dashboard services.
    sota_doc = yaml.safe_load(COMPOSE_SOTA_PATH.read_text(encoding="utf-8"))
    for svc_name in ("mlflow", "inspect-view", "zensical"):
        svc = sota_doc["services"][svc_name]
        cmd_str = " ".join(str(x) for x in svc["command"])
        assert "*" not in cmd_str, f"Wildcard forbidden in {svc_name} command: {cmd_str}"
        for mapping in svc["ports"]:
            assert str(mapping).startswith("127.0.0.1:"), (svc_name, mapping)

    # Verify Windows Tailscale Serve script keeps Funnel OFF, maps all 14 active WSL endpoints
    # (2 TCP + 12 HTTPS) by +10000 with 0 port overlap, drops stale 20128/9093/9200 (Bifrost
    # :20129 deferred), and excludes broker/VNC/CDP ports.
    serve_ps1 = WIN_SERVE_PS1_PATH.read_text(encoding="utf-8")
    assert "AllowFunnel" in serve_ps1
    tcp_match = re.search(r"\$TcpServePortMap\s*=\s*\[ordered\]@\{([^}]+)\}", serve_ps1)
    assert tcp_match is not None
    tcp_map = {int(k): int(v) for k, v in re.findall(r"(\d+)\s*=\s*(\d+)", tcp_match.group(1))}
    assert tcp_map == {2222: 12222, 6768: 16768}
    https_match = re.search(r"\$HttpsServePortMap\s*=\s*\[ordered\]@\{([^}]+)\}", serve_ps1)
    assert https_match is not None
    https_map = {int(k): int(v) for k, v in re.findall(r"(\d+)\s*=\s*(\d+)", https_match.group(1))}
    assert https_map == {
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
    all_served = set(tcp_map.keys()) | set(https_map.keys())
    all_internal = set(tcp_map.values()) | set(https_map.values())
    assert len(all_served) == 14
    assert all_served.isdisjoint(all_internal)
    assert all_served.isdisjoint({20128, 9093, 9200, 20129})
    excluded = {4001, 4002, 5900, 6080, 7496, 7497, 8796, 8798, 9223}
    assert all_served.isdisjoint(excluded)
    assert all_internal.isdisjoint(excluded)


def test_justfile_launchers_resolve_tailnet_host_via_cli_and_pass_overlays(tmp_path: Path) -> None:
    """Offline launcher test proving docker-up, docker-restart, and finos-up resolve Tailnet."""
    if os.name == "nt":
        pytest.skip("Unix bash launcher test")
    bash_exe = shutil.which("bash")
    assert bash_exe is not None

    just_text = JUSTFILE_PATH.read_text(encoding="utf-8")
    shellcheck_exe = shutil.which("shellcheck")

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    (fake_home / ".profile").write_text("# empty profile\n", encoding="utf-8")

    fake_data = tmp_path / "sota-data"
    finos_local = fake_data / "finos-workspace" / "local"
    finos_local.mkdir(parents=True)
    (finos_local / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    (finos_local / "compose.loopback.yaml").write_text("services: {}\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_file = tmp_path / "docker.log"

    tailscale_payload = json.dumps(
        {
            "Self": {
                "DNSName": f"{TEST_TAILNET_HOST}.",
                "HostName": TEST_TAILNET_SHORT,
                "TailscaleIPs": [TEST_TAILNET_IP],
            }
        },
        separators=(",", ":"),
    )
    tailscale_shim = bin_dir / "tailscale"
    tailscale_shim.write_text(
        f"#!/usr/bin/env bash\necho \"<3>WSL noise\" >&2\nprintf '%s\\n' '{tailscale_payload}'\n",
        encoding="utf-8",
    )
    tailscale_shim.chmod(tailscale_shim.stat().st_mode | stat.S_IXUSR)

    docker_shim = bin_dir / "docker"
    docker_shim.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "HOST=%s SHORT=%s IP=%s CORS=%s ARGS=%s\\n" '
        '"${TIER0_TAILSCALE_HOST:-}" "${TIER0_TAILSCALE_SHORT:-}" '
        '"${TIER0_TAILSCALE_IP:-}" "${TIER0_FINOS_BACKEND_CORS_ORIGINS:-}" '
        f'"$*" >> "{log_file}"\n',
        encoding="utf-8",
    )
    docker_shim.chmod(docker_shim.stat().st_mode | stat.S_IXUSR)
    (bin_dir / "python3").symlink_to(sys.executable)

    fake_mountinfo = tmp_path / "mountinfo"
    fake_mountinfo.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n",
        encoding="utf-8",
    )

    base_env = {
        "HOME": str(fake_home),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TIER0_DATA_ROOT": str(fake_data),
        "TIER0_TAILSCALE_BIN": str(tailscale_shim),
        "TIER0_MOUNTINFO_PATH": str(fake_mountinfo),
    }

    for recipe_name, rendered_override in (
        ("docker-up", None),
        ("docker-restart", "mlflow"),
        ("finos-up", None),
    ):
        body = _extract_unix_recipe(just_text, recipe_name)
        if rendered_override is not None:
            body = body.replace("{{svc}}", rendered_override)
        script = tmp_path / f"{recipe_name}.sh"
        script.write_text(body, encoding="utf-8")

        syntax = subprocess.run([bash_exe, "-n", str(script)], capture_output=True, text=True)
        assert syntax.returncode == 0, syntax.stderr
        if shellcheck_exe is not None:
            sc = subprocess.run([shellcheck_exe, str(script)], capture_output=True, text=True)
            assert sc.returncode == 0, sc.stdout + sc.stderr

        log_file.write_text("", encoding="utf-8")
        proc = subprocess.run(
            [bash_exe, str(script)],
            cwd=REPO_ROOT,
            env=base_env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (recipe_name, proc.stdout, proc.stderr)
        logged = log_file.read_text(encoding="utf-8").strip()
        assert f"HOST={TEST_TAILNET_HOST}" in logged, (recipe_name, logged)
        if recipe_name == "finos-up":
            cors_match = re.search(r"CORS=(\[[^\s]+\])", logged)
            assert cors_match is not None, logged
            assert json.loads(cors_match.group(1)) == [
                "http://localhost:3000",
                "http://localhost:1420",
                "http://localhost:11420",
                "http://127.0.0.1:3000",
                "http://127.0.0.1:1420",
                "http://127.0.0.1:11420",
                f"https://{TEST_TAILNET_HOST}:1420",
                f"http://{TEST_TAILNET_HOST}:1420",
            ]
            assert "docker/finos/compose.tailnet.yml" in logged, logged
            assert "compose.loopback.yaml" in logged, logged
        else:
            assert f"SHORT={TEST_TAILNET_SHORT}" in logged, (recipe_name, logged)
            assert f"IP={TEST_TAILNET_IP}" in logged, (recipe_name, logged)

    # Fail-closed check: wildcard explicit TIER0_TAILSCALE_HOST aborts before calling docker.
    log_file.write_text("", encoding="utf-8")
    bad_env = base_env | {"TIER0_TAILSCALE_HOST": "*"}
    bad_proc = subprocess.run(
        [bash_exe, str(tmp_path / "docker-up.sh")],
        cwd=REPO_ROOT,
        env=bad_env,
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0
    assert "FAIL-CLOSED" in bad_proc.stderr
    assert log_file.read_text(encoding="utf-8") == ""


def test_mlflow_3_18_real_security_middleware_host_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real-entry MLflow 3.18.0 security middleware test driven by compose.sota.yml flags."""
    from flask import Flask
    from mlflow.server.security import init_security_middleware

    compose = yaml.safe_load(COMPOSE_SOTA_PATH.read_text(encoding="utf-8"))
    cmd = [str(part) for part in compose["services"]["mlflow"]["command"]]
    allowed_hosts_tpl = cmd[cmd.index("--allowed-hosts") + 1]
    cors_origins_tpl = cmd[cmd.index("--cors-allowed-origins") + 1]

    def _build_client(env_vars: dict[str, str]) -> Any:
        monkeypatch.setenv(
            "MLFLOW_SERVER_ALLOWED_HOSTS", _render_compose_var(allowed_hosts_tpl, env_vars)
        )
        monkeypatch.setenv(
            "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", _render_compose_var(cors_origins_tpl, env_vars)
        )
        monkeypatch.delenv("MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE", raising=False)
        app = Flask(__name__)
        init_security_middleware(app)

        @app.get("/")
        def _index() -> tuple[str, int]:
            return ("mlflow-ok", 200)

        return app.test_client()

    # Pre-fix failing control: TIER0_TAILSCALE_HOST=localhost rejects Tailnet Host header.
    prefix_client = _build_client(
        {
            "TIER0_TAILSCALE_HOST": "localhost",
            "TIER0_TAILSCALE_SHORT": "localhost",
            "TIER0_TAILSCALE_IP": "127.0.0.1",
        }
    )
    assert prefix_client.get("/", headers={"Host": "127.0.0.1:5000"}).status_code == 200
    assert prefix_client.get("/", headers={"Host": f"{TEST_TAILNET_HOST}:5000"}).status_code == 403
    assert prefix_client.get("/", headers={"Host": "evil.invalid"}).status_code == 403

    # Post-fix controls: loopback + exact Tailnet Host (with & without port) 200; unknown 403.
    postfix_client = _build_client(
        {
            "TIER0_TAILSCALE_HOST": TEST_TAILNET_HOST,
            "TIER0_TAILSCALE_SHORT": TEST_TAILNET_SHORT,
            "TIER0_TAILSCALE_IP": TEST_TAILNET_IP,
        }
    )
    for ok_host in (
        "127.0.0.1:5000",
        "localhost:5000",
        "127.0.0.1:15000",
        "localhost:15000",
        f"{TEST_TAILNET_HOST}:5000",
        TEST_TAILNET_HOST,
    ):
        resp = postfix_client.get("/", headers={"Host": ok_host})
        assert resp.status_code == 200, (ok_host, resp.status_code, resp.get_data(as_text=True))

    for bad_host in (
        "evil.invalid",
        "evil.invalid:5000",
        "evil.invalid:15000",
        f"sub.{TEST_TAILNET_HOST}:5000",
    ):
        resp = postfix_client.get("/", headers={"Host": bad_host})
        assert resp.status_code == 403, (bad_host, resp.status_code)


def test_inspect_view_0_3_292_real_asgi_host_matrix() -> None:
    """Real-entry Inspect View 0.3.292 HostValidationMiddleware test driven by compose.sota.yml."""
    from inspect_ai._view.network import (
        HostValidationMiddleware,
        SecurityHeadersMiddleware,
        resolve_viewer_network_policy,
    )
    from starlette.responses import PlainTextResponse

    compose = yaml.safe_load(COMPOSE_SOTA_PATH.read_text(encoding="utf-8"))
    cmd = [str(part) for part in compose["services"]["inspect-view"]["command"]]

    def _extract_repeated(flag: str, env_vars: dict[str, str]) -> tuple[str, ...]:
        values: list[str] = []
        for idx, part in enumerate(cmd):
            if part == flag:
                values.append(_render_compose_var(cmd[idx + 1], env_vars))
        return tuple(values)

    async def _send_host(app: Any, host: str) -> int:
        status_holder: list[int] = []

        async def _receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status_holder.append(int(message["status"]))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": [(b"host", host.encode("ascii"))],
        }
        await app(scope, _receive, _send)
        assert len(status_holder) == 1
        return status_holder[0]

    def _build_app(env_vars: dict[str, str]) -> Any:
        bind_host = cmd[cmd.index("--host") + 1]
        policy = resolve_viewer_network_policy(
            bind_host=bind_host,
            port=7575,
            trusted_hosts=_extract_repeated("--trusted-host", env_vars),
            trusted_origins=_extract_repeated("--trusted-origin", env_vars),
            unsafe_allow_unauthenticated=True,
        )

        async def _ok_app(scope: Any, receive: Any, send: Any) -> None:
            await PlainTextResponse("inspect-view-ok", status_code=200)(scope, receive, send)

        return SecurityHeadersMiddleware(HostValidationMiddleware(_ok_app, policy))

    # Pre-fix failing control: TIER0_TAILSCALE_HOST=localhost rejects Tailnet Host header.
    prefix_app = _build_app(
        {
            "TIER0_TAILSCALE_HOST": "localhost",
            "TIER0_TAILSCALE_SHORT": "localhost",
            "TIER0_TAILSCALE_IP": "127.0.0.1",
        }
    )
    assert asyncio.run(_send_host(prefix_app, "127.0.0.1:7575")) == 200
    assert asyncio.run(_send_host(prefix_app, f"{TEST_TAILNET_HOST}:7575")) == 400
    assert asyncio.run(_send_host(prefix_app, "evil.invalid")) == 400

    # Post-fix controls: loopback + exact Tailnet Host (with & without port) 200; unknown 400.
    postfix_app = _build_app(
        {
            "TIER0_TAILSCALE_HOST": TEST_TAILNET_HOST,
            "TIER0_TAILSCALE_SHORT": TEST_TAILNET_SHORT,
            "TIER0_TAILSCALE_IP": TEST_TAILNET_IP,
        }
    )
    for ok_host in (
        "127.0.0.1:7575",
        "localhost:7575",
        "127.0.0.1:17575",
        "localhost:17575",
        f"{TEST_TAILNET_HOST}:7575",
        TEST_TAILNET_HOST,
    ):
        assert asyncio.run(_send_host(postfix_app, ok_host)) == 200, ok_host

    for bad_host in ("evil.invalid", "evil.invalid:7575", f"sub.{TEST_TAILNET_HOST}:7575"):
        assert asyncio.run(_send_host(postfix_app, bad_host)) == 400, bad_host


def test_zensical_0_1_4_real_http_server_host_matrix(tmp_path: Path) -> None:
    """Real-entry Zensical 0.1.4 HTTP server Host verification driven by compose.sota.yml."""
    zensical_bin = shutil.which("zensical")
    assert zensical_bin is not None, "zensical CLI must be installed in the pinned environment"

    compose = yaml.safe_load(COMPOSE_SOTA_PATH.read_text(encoding="utf-8"))
    cmd = [str(part) for part in compose["services"]["zensical"]["command"]]
    ext_origin_tpl = cmd[cmd.index("--external-origin") + 1]

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "index.md").write_text("# Item 599 Zensical Fixture\n", encoding="utf-8")
    cfg = tmp_path / "zensical.toml"
    cfg.write_text(
        '[project]\nsite_name = "Item 599 Fixture"\ndocs_dir = "docs"\n',
        encoding="utf-8",
    )

    def _probe_zensical(tailscale_host: str, hosts: list[str]) -> dict[str, int]:
        port = _free_loopback_port()
        ext_origin = _render_compose_var(ext_origin_tpl, {"TIER0_TAILSCALE_HOST": tailscale_host})
        proc = subprocess.Popen(
            [
                zensical_bin,
                "serve",
                "-f",
                str(cfg),
                "--dev-addr",
                f"127.0.0.1:{port}",
                "--external-origin",
                ext_origin,
            ],
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready = False
            for _ in range(100):
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    conn.request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})
                    resp = conn.getresponse()
                    resp.read()
                    conn.close()
                    if resp.status == 200:
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            assert ready, f"zensical serve did not become ready on 127.0.0.1:{port}"

            results: dict[str, int] = {}
            for host in hosts:
                rendered_host = host.replace("{port}", str(port))
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/", headers={"Host": rendered_host})
                resp = conn.getresponse()
                resp.read()
                conn.close()
                results[host] = resp.status
            return results
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    # Pre-fix failing control: TIER0_TAILSCALE_HOST=localhost rejects Tailnet Host header.
    prefix_results = _probe_zensical(
        "localhost",
        ["127.0.0.1:{port}", f"{TEST_TAILNET_HOST}:8010", "evil.invalid:8010"],
    )
    assert prefix_results["127.0.0.1:{port}"] == 200
    assert prefix_results[f"{TEST_TAILNET_HOST}:8010"] == 400
    assert prefix_results["evil.invalid:8010"] == 400

    # Post-fix passing controls: loopback + exact Tailnet Host:8010 return 200; unknown returns 400.
    postfix_results = _probe_zensical(
        TEST_TAILNET_HOST,
        [
            "127.0.0.1:{port}",
            "localhost:{port}",
            f"{TEST_TAILNET_HOST}:8010",
            "evil.invalid",
            "evil.invalid:8010",
        ],
    )
    assert postfix_results["127.0.0.1:{port}"] == 200
    assert postfix_results["localhost:{port}"] == 200
    assert postfix_results[f"{TEST_TAILNET_HOST}:8010"] == 200
    assert postfix_results["evil.invalid"] == 400
    assert postfix_results["evil.invalid:8010"] == 400


def test_finos_vite_8_tailnet_config_node_evaluation() -> None:
    """Verify Node.js evaluates docker/finos/vite.tailnet.config.mjs for server & preview hosts."""
    node_exe = shutil.which("node")
    assert node_exe is not None, "node must be installed to evaluate Vite Tailnet config"

    probe_js = (
        f"import({json.dumps(FINOS_VITE_OVERLAY_PATH.as_uri())}).then((m) => {{\n"
        "  const f = m.buildFinosTailnetViteConfig;\n"
        "  const out = {\n"
        "    localhost: f({ TIER0_TAILSCALE_HOST: 'localhost' }),\n"
        f"    tailnet: f({{ TIER0_TAILSCALE_HOST: '{TEST_TAILNET_HOST}.' }}),\n"
        "    wildcard: f({ TIER0_TAILSCALE_HOST: '*' }),\n"
        "    subdomain_wildcard: f({ TIER0_TAILSCALE_HOST: '.tail000000.ts.net' }),\n"
        "    port_qualified: f({ TIER0_TAILSCALE_HOST: 'node.ts.net:1420' }),\n"
        "  };\n"
        "  console.log(JSON.stringify(out));\n"
        "});\n"
    )
    proc = subprocess.run([node_exe, "-e", probe_js], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    # Pre-fix / loopback default: no extra allowedHosts (Vite allows localhost/127.0.0.1 only).
    assert data["localhost"]["server"]["allowedHosts"] == []
    assert data["localhost"]["preview"]["allowedHosts"] == []

    # Post-fix: BOTH server.allowedHosts and preview.allowedHosts contain exact Tailnet hostname.
    for section in ("server", "preview"):
        assert data["tailnet"][section]["port"] == 1420
        assert data["tailnet"][section]["strictPort"] is True
        assert data["tailnet"][section]["allowedHosts"] == [TEST_TAILNET_HOST]

    # Wildcards, leading dots, and port-qualified strings never widen allowedHosts.
    for bad_key in ("wildcard", "subdomain_wildcard", "port_qualified"):
        assert data[bad_key]["server"]["allowedHosts"] == []
        assert data[bad_key]["preview"]["allowedHosts"] == []


def test_resolve_xerj_mlflow_and_tearsheets_host_neutral_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify host-neutral Xerj (:9200 macOS / :19200 WSL), MLflow (:15000), and Tearsheets."""
    mod = _load_resolver_module()

    # OS defaults when env unset.
    assert mod.resolve_xerj_url(env={}, platform_system="Darwin") == "http://127.0.0.1:9200"
    assert mod.resolve_xerj_url(env={}, platform_system="Linux") == "http://127.0.0.1:19200"
    assert mod.resolve_xerj_url(env={}, platform_system="Windows") == "http://127.0.0.1:19200"

    # Precedence: explicit arg > XERJ_URL > TIER0_XERJ_URL > OS default.
    assert (
        mod.resolve_xerj_url(
            env={"TIER0_XERJ_URL": "http://127.0.0.1:29200"},
            platform_system="Darwin",
        )
        == "http://127.0.0.1:29200"
    )
    assert (
        mod.resolve_xerj_url(
            env={
                "XERJ_URL": "http://127.0.0.1:39200",
                "TIER0_XERJ_URL": "http://127.0.0.1:29200",
            },
            platform_system="Linux",
        )
        == "http://127.0.0.1:39200"
    )
    assert (
        mod.resolve_xerj_url(
            env={"XERJ_URL": "http://127.0.0.1:39200"},
            platform_system="Linux",
            explicit="http://127.0.0.1:49200",
        )
        == "http://127.0.0.1:49200"
    )

    # Fail-closed on invalid XERJ_URL schemes or whitespace injection.
    for bad_url in ("ftp://127.0.0.1:9200", "http://127.0.0.1:9200\nfoo", "not-a-url"):
        with pytest.raises(ValueError):
            mod.resolve_xerj_url(env={"XERJ_URL": bad_url}, platform_system="Linux")

    # CLI --format xerj-url honors env override and fails closed on bad URL.
    cli_env = {k: v for k, v in os.environ.items() if k not in {"XERJ_URL", "TIER0_XERJ_URL"}}
    proc_ok = subprocess.run(
        [sys.executable, str(RESOLVER_PATH), "--format", "xerj-url"],
        env=cli_env | {"XERJ_URL": "http://127.0.0.1:29201"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert proc_ok.stdout.strip() == "http://127.0.0.1:29201"

    proc_bad = subprocess.run(
        [sys.executable, str(RESOLVER_PATH), "--format", "xerj-url"],
        env=cli_env | {"XERJ_URL": "javascript://127.0.0.1:9200"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert "FAIL-CLOSED" in proc_bad.stderr

    # MLflow & Caddy tearsheets helpers.
    assert mod.resolve_mlflow_tracking_uri(env={}) == "http://127.0.0.1:15000"
    assert (
        mod.resolve_mlflow_tracking_uri(env={"MLFLOW_TRACKING_URI": "http://127.0.0.1:25000"})
        == "http://127.0.0.1:25000"
    )
    assert (
        mod.resolve_mlflow_tracking_uri(
            env={"MLFLOW_TRACKING_URI": "http://127.0.0.1:25000"},
            explicit="sqlite:///tmp/mlflow.db",
        )
        == "sqlite:///tmp/mlflow.db"
    )

    assert mod.resolve_tearsheets_base_url(env={}) == "http://127.0.0.1:18793"
    assert (
        mod.resolve_tearsheets_base_url(env={"TIER0_TEARSHEETS_URL": "http://127.0.0.1:28793/"})
        == "http://127.0.0.1:28793"
    )
    assert (
        mod.resolve_tearsheets_base_url(
            env={"TIER0_TEARSHEETS_URL": "http://127.0.0.1:28793"},
            explicit="https://example.test:8793/",
        )
        == "https://example.test:8793"
    )
    with pytest.raises(ValueError):
        mod.resolve_tearsheets_base_url(env={"TIER0_TEARSHEETS_URL": "ftp://127.0.0.1:18793"})

    monkeypatch.delenv("XERJ_URL", raising=False)
    monkeypatch.delenv("TIER0_XERJ_URL", raising=False)


def test_shared_agent_mcp_configs_host_neutral_xerj(tmp_path: Path) -> None:
    """All 10 shared agent/MCP configs must omit hardcoded WSL-only 127.0.0.1:19200."""
    shared_configs = (
        ".mcp.json",
        ".claude/settings.json",
        ".codex/config.toml",
        ".gemini/settings.json",
        ".pi/mcp.json",
        "opencode.json",
        ".claude/mcp-lanes/gate.mcp.json",
        ".claude/mcp-lanes/paper.mcp.json",
        ".claude/mcp-lanes/sim.mcp.json",
        ".claude/mcp-lanes/tv.mcp.json",
    )
    for rel_path in shared_configs:
        full_path = REPO_ROOT / rel_path
        assert full_path.is_file(), f"Missing shared config: {rel_path}"
        raw = full_path.read_text(encoding="utf-8")
        assert "127.0.0.1:19200" not in raw, f"Hardcoded WSL-only Xerj port in {rel_path}"

    # Structural verification per config format.
    for json_mcp_path in (
        ".mcp.json",
        ".claude/settings.json",
        ".gemini/settings.json",
        ".pi/mcp.json",
        ".claude/mcp-lanes/gate.mcp.json",
        ".claude/mcp-lanes/paper.mcp.json",
        ".claude/mcp-lanes/sim.mcp.json",
        ".claude/mcp-lanes/tv.mcp.json",
    ):
        doc = json.loads((REPO_ROOT / json_mcp_path).read_text(encoding="utf-8"))
        xerj_env = doc["mcpServers"]["xerj"].get("env", {})
        assert "XERJ_URL" not in xerj_env, f"Hardcoded XERJ_URL in {json_mcp_path}"
        if json_mcp_path == ".claude/settings.json":
            assert "XERJ_URL" not in doc.get("env", {}), (
                "Hardcoded XERJ_URL in .claude/settings.json top-level env"
            )

    opencode_doc = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    assert "XERJ_URL" not in opencode_doc["mcp"]["servers"]["xerj"].get("environment", {})

    codex_doc = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    codex_xerj = codex_doc["mcp_servers"]["xerj"]
    assert "XERJ_URL" not in codex_xerj.get("env", {})
    assert "XERJ_URL" in codex_xerj.get("env_vars", [])

    # Verify sync_manifest fail-closed checks reject hardcoded XERJ_URL in top-level or lane files.
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import sync_manifest as sm

    bad_lane = tmp_path / "bad.mcp.json"
    bad_lane.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "xerj": {
                        "type": "stdio",
                        "command": "xerj",
                        "args": ["mcp"],
                        "env": {"XERJ_URL": "http://127.0.0.1:19200"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="host-neutral"):
        sm._load_lane_mcp_servers(tmp_path, "bad.mcp.json")


def test_study_scripts_and_sync_manifest_endpoint_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify H109..H126 study scripts & sync_manifest resolve reconciled endpoints + env."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    study_files = (
        "scripts/run_h109_prewall_study.py",
        "scripts/run_h110_prewall_study.py",
        "scripts/run_h111_prewall_study.py",
        "scripts/run_h112_prewall_study.py",
        "scripts/run_h113_prewall_study.py",
        "scripts/run_h114_prewall_study.py",
        "scripts/run_h115_prewall_study.py",
        "scripts/run_h117_prewall_study.py",
        "scripts/run_h119_prewall_study.py",
        "scripts/run_h120_prewall_study.py",
        "scripts/run_h121_prewall_study.py",
        "scripts/run_h122_prewall_study.py",
        "scripts/run_h123_upstream_tv_parity_study.py",
        "scripts/run_h124_h126_positive_skew_study.py",
    )
    stale_re = re.compile(r"127\.0\.0\.1:(?:5000|9200|8793)")
    for rel_path in study_files:
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert stale_re.search(text) is None, f"Stale pre-portmap default left in {rel_path}"
        assert "resolve_tailnet_host" in text, f"{rel_path} must use resolve_tailnet_host helpers"

    # sync_manifest reconciled host endpoints (no stale :5000/:9200/:8793).
    from scripts import sync_manifest as sm

    portal_map = {item["name"]: item["url"] for item in sm.HOSTED_PORTALS}
    assert portal_map["mlflow"] == "http://127.0.0.1:15000/"
    assert portal_map["xerj"] == "http://127.0.0.1:19200/"
    assert portal_map["tearsheets"] == "http://127.0.0.1:18793/"
    ext_map = {item["name"]: item["url"] for item in sm.EXTENDED_PORTALS}
    assert ext_map["allure-test-reports"] == "http://127.0.0.1:18793/test-reports/allure/"

    llm_manifest = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    spine = llm_manifest["cross_session_messaging"]["tier3_shared_spine"]
    assert spine["xerj_url"] == "http://127.0.0.1:19200/"
    assert spine["mlflow_url"] == "http://127.0.0.1:15000/"

    # Ordinary entry/default resolution + env overrides for H109..H115 CLI parsers.
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("XERJ_URL", raising=False)
    monkeypatch.delenv("TIER0_XERJ_URL", raising=False)
    monkeypatch.delenv("TIER0_TEARSHEETS_URL", raising=False)

    cli_modules = (
        "scripts.run_h109_prewall_study",
        "scripts.run_h110_prewall_study",
        "scripts.run_h111_prewall_study",
        "scripts.run_h112_prewall_study",
        "scripts.run_h113_prewall_study",
        "scripts.run_h114_prewall_study",
        "scripts.run_h115_prewall_study",
    )
    for mod_name in cli_modules:
        mod = importlib.import_module(mod_name)
        assert mod.parse_args([]).mlflow_uri == "http://127.0.0.1:15000", mod_name
        with monkeypatch.context() as mp:
            mp.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:25001")
            assert mod.parse_args([]).mlflow_uri == "http://127.0.0.1:25001", mod_name
        assert (
            mod.parse_args(["--mlflow-uri", "http://127.0.0.1:25002"]).mlflow_uri
            == "http://127.0.0.1:25002"
        )

    # H109 push_h109_to_xerj resolves host-neutral default and honors XERJ_URL override.
    from scripts import run_h109_prewall_study as h109

    captured_conn: list[tuple[str, int]] = []

    class _FailFastConn:
        def __init__(self, host: str, port: int, timeout: float = 5.0) -> None:
            captured_conn.append((host, port))
            raise OSError("offline unit test")

        def close(self) -> None:
            return None

    minimal_h109_dossier = {
        "generated_at_utc": "2026-10-15T20:00:00+00:00",
        "hypothesis_id": "H109_TEST",
        "preregistration": {"prereg_sha256": "0" * 64},
        "tuning": {"selected_arm_id": "arm0"},
        "trial_accounting": {"cumulative_trials_total": 1},
        "holdout_six_gate": {
            "LONG": {"verdict": "DISCARD", "gates_passed_count": 0},
            "SHORT": {"verdict": "DISCARD", "gates_passed_count": 0},
        },
        "l1_queue_markout": {
            "LONG": {"passive_filled": 0},
            "SHORT": {"passive_filled": 0},
        },
        "verdict": {"overall_verdict": "DISCARD"},
    }
    resolver_mod = _load_resolver_module()
    expected_default_xerj = resolver_mod.resolve_xerj_url(env={})
    expected_default_port = 9200 if expected_default_xerj.endswith(":9200") else 19200
    monkeypatch.setattr(h109.http.client, "HTTPConnection", _FailFastConn)
    res_default = h109.push_h109_to_xerj(minimal_h109_dossier)
    assert res_default["url"] == expected_default_xerj
    assert captured_conn[-1] == ("127.0.0.1", expected_default_port)
    with monkeypatch.context() as mp:
        mp.setenv("XERJ_URL", "http://127.0.0.1:29205")
        res_override = h109.push_h109_to_xerj(minimal_h109_dossier)
        assert res_override["url"] == "http://127.0.0.1:29205"
        assert captured_conn[-1] == ("127.0.0.1", 29205)

    # H117 & H119 standalone host_upload source and H120..H126 upload_host signatures.
    for standalone_name in ("scripts.run_h117_prewall_study", "scripts.run_h119_prewall_study"):
        mod = importlib.import_module(standalone_name)
        src = inspect.getsource(mod.host_upload)
        assert "resolve_mlflow_tracking_uri" in src, standalone_name
        assert "http://127.0.0.1:15000" in src, standalone_name
        assert "http://127.0.0.1:5000" not in src, standalone_name

    for upload_name, has_xerj in (
        ("scripts.run_h120_prewall_study", False),
        ("scripts.run_h121_prewall_study", True),
        ("scripts.run_h122_prewall_study", True),
        ("scripts.run_h123_upstream_tv_parity_study", True),
        ("scripts.run_h124_h126_positive_skew_study", True),
    ):
        mod = importlib.import_module(upload_name)
        sig = inspect.signature(mod.upload_host)
        assert sig.parameters["mlflow_tracking_uri"].default is None, upload_name
        src = inspect.getsource(mod.upload_host)
        assert "resolve_mlflow_tracking_uri(explicit=mlflow_tracking_uri)" in src, upload_name
        if has_xerj:
            assert sig.parameters["xerj_url"].default is None, upload_name
            assert "resolve_xerj_url(explicit=xerj_url)" in src, upload_name


def test_caddy_tearsheets_forwarded_host_loopback_allow_deny_invariants() -> None:
    """Verify docker/Caddyfile :18793 allowlist matches loopback + exact Tailnet Host only."""
    caddy_text = (REPO_ROOT / "docker" / "Caddyfile").read_text(encoding="utf-8")
    block_match = re.search(r"http://:18793\s*\{(.*?)\n\}", caddy_text, re.DOTALL)
    assert block_match is not None, "Missing http://:18793 site block in docker/Caddyfile"
    block = block_match.group(1)

    assert "bind 127.0.0.1" in block
    assert 'respond "Forbidden Host" 403' in block
    assert "*" not in re.sub(r"root \*|\*\.[a-z]+", "", block)

    expr_match = re.search(
        r"@allowed_host\s+expression\s+`\{http\.request\.hostport\}\s+in\s+\[([^\]]+)\]`",
        block,
    )
    assert expr_match is not None, "Missing @allowed_host hostport expression in Caddyfile"
    templates = [m.group(1) for m in re.finditer(r'"([^"]+)"', expr_match.group(1))]
    assert templates == [
        "127.0.0.1:18793",
        "localhost:18793",
        "localhost:8793",
        "{$TIER0_TAILSCALE_HOST:localhost}:8793",
        "{$TIER0_TAILSCALE_HOST:localhost}",
    ]

    def _render_allowlist(tailnet_host: str | None) -> set[str]:
        val = tailnet_host if tailnet_host else "localhost"
        return {tpl.replace("{$TIER0_TAILSCALE_HOST:localhost}", val) for tpl in templates}

    loopback_only = _render_allowlist(None)
    assert "127.0.0.1:18793" in loopback_only
    assert "localhost:18793" in loopback_only
    assert "localhost:8793" in loopback_only
    assert f"{TEST_TAILNET_HOST}:8793" not in loopback_only
    assert "evil.invalid" not in loopback_only

    tailnet_allowed = _render_allowlist(TEST_TAILNET_HOST)
    for ok_host in (
        "127.0.0.1:18793",
        "localhost:18793",
        "localhost:8793",
        f"{TEST_TAILNET_HOST}:8793",
        TEST_TAILNET_HOST,
    ):
        assert ok_host in tailnet_allowed, ok_host

    for denied_host in (
        "127.0.0.1:8793",
        "evil.invalid",
        "evil.invalid:8793",
        "evil.invalid:18793",
        f"sub.{TEST_TAILNET_HOST}:8793",
        f"{TEST_TAILNET_HOST}:18793",
    ):
        assert denied_host not in tailnet_allowed, denied_host


def test_finos_tailnet_same_origin_backend_proxy_and_stamp_invalidation(tmp_path: Path) -> None:
    """FINOS Tailnet overlay routes API calls same-origin via /_backend -> http://backend:8000."""
    finos_raw = COMPOSE_FINOS_OVERLAY_PATH.read_text(encoding="utf-8")
    finos_doc = yaml.safe_load(finos_raw.replace("!override", ""))
    fe_env = finos_doc["services"]["frontend"]["environment"]
    assert fe_env["VITE_BACKEND_URL"] == "${TIER0_FINOS_BACKEND_PROXY_PREFIX:-/_backend}"
    assert (
        fe_env["TIER0_FINOS_BACKEND_PROXY_TARGET"]
        == "${TIER0_FINOS_BACKEND_PROXY_TARGET:-http://backend:8000}"
    )
    fe_cmd = " ".join(str(x) for x in finos_doc["services"]["frontend"]["command"])
    assert "VITE_BACKEND_URL" in fe_cmd, "Build stamp must hash VITE_BACKEND_URL to rebuild dist/"
    assert "TIER0_FINOS_BACKEND_PROXY_TARGET" in fe_cmd
    assert "parseBackendProxyPrefix" in fe_cmd
    assert "parseBackendProxyTarget" in fe_cmd
    assert fe_cmd.index("parseBackendProxyPrefix") < fe_cmd.index("npm run build")
    assert fe_cmd.index("parseBackendProxyTarget") < fe_cmd.index("npm run build")
    # Ensure failed npm run build cannot be masked by `&&` inside `if` under dash `set -e`.
    assert "npm run build &&" not in fe_cmd
    assert "rm -rf dist; npm run build;" in fe_cmd

    node_exe = shutil.which("node")
    assert node_exe is not None, "node must be installed to evaluate Vite Tailnet config"
    probe_js = (
        f"import({json.dumps(FINOS_VITE_OVERLAY_PATH.as_uri())}).then((m) => {{\n"
        "  const f = m.buildFinosTailnetViteConfig;\n"
        f"  const dflt = f({{ TIER0_TAILSCALE_HOST: '{TEST_TAILNET_HOST}' }});\n"
        "  const expectedKey = m.buildBackendProxyKey('/_backend');\n"
        "  const p = dflt.preview.proxy[expectedKey];\n"
        "  const re = new RegExp(expectedKey);\n"
        "  const throwsFor = (e) => { try { f(e); return false; } catch { return true; } };\n"
        "  const out = {\n"
        "    expected_key: expectedKey,\n"
        "    server_keys: Object.keys(dflt.server.proxy || {}),\n"
        "    preview_keys: Object.keys(dflt.preview.proxy || {}),\n"
        "    target: p && p.target,\n"
        "    changeOrigin: p && p.changeOrigin,\n"
        "    ws: p && p.ws,\n"
        "    match_exact: re.test('/_backend'),\n"
        "    match_slash: re.test('/_backend/'),\n"
        "    match_session: re.test('/_backend/app/session'),\n"
        "    match_query: re.test('/_backend?next=1'),\n"
        "    reject_sibling_dash: re.test('/_backend-evil/app/session'),\n"
        "    reject_sibling_num: re.test('/_backend2/login'),\n"
        "    reject_reserved_app: re.test('/app/session'),\n"
        "    rw_session: p && p.rewrite('/_backend/app/session'),\n"
        "    rw_query: p && p.rewrite('/_backend/app/login?next=1'),\n"
        "    rw_root_query: p && p.rewrite('/_backend?next=1'),\n"
        "    rw_root: p && p.rewrite('/_backend'),\n"
        "    rw_slash: p && p.rewrite('/_backend/'),\n"
        "    bad_external: throwsFor({\n"
        "      TIER0_FINOS_BACKEND_PROXY_TARGET: 'https://evil.invalid:8000',\n"
        "    }),\n"
        "    bad_broker_port: throwsFor({\n"
        "      TIER0_FINOS_BACKEND_PROXY_TARGET: 'http://127.0.0.1:4001',\n"
        "    }),\n"
        "    bad_cdp_port: throwsFor({\n"
        "      TIER0_FINOS_BACKEND_PROXY_TARGET: 'http://127.0.0.1:9223',\n"
        "    }),\n"
        "    bad_spa_app: throwsFor({ VITE_BACKEND_URL: '/app' }),\n"
        "    bad_spa_login: throwsFor({ VITE_BACKEND_URL: '/login' }),\n"
        "    bad_spa_root: throwsFor({ VITE_BACKEND_URL: '/' }),\n"
        "  };\n"
        "  console.log(JSON.stringify(out));\n"
        "});\n"
    )
    proc = subprocess.run([node_exe, "-e", probe_js], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    expected_key = r"^/_backend(?:/|\?|$)"
    assert res["expected_key"] == expected_key
    assert res["server_keys"] == [expected_key]
    assert res["preview_keys"] == [expected_key]
    assert res["target"] == "http://backend:8000"
    assert res["changeOrigin"] is True
    assert res["ws"] is True
    assert res["match_exact"] is True
    assert res["match_slash"] is True
    assert res["match_session"] is True
    assert res["match_query"] is True
    assert res["reject_sibling_dash"] is False
    assert res["reject_sibling_num"] is False
    assert res["reject_reserved_app"] is False
    assert res["rw_session"] == "/app/session"
    assert res["rw_query"] == "/app/login?next=1"
    assert res["rw_root_query"] == "/?next=1"
    assert res["rw_root"] == "/"
    assert res["rw_slash"] == "/"
    for bad_key in (
        "bad_external",
        "bad_broker_port",
        "bad_cdp_port",
        "bad_spa_app",
        "bad_spa_login",
        "bad_spa_root",
    ):
        assert res[bad_key] is True, (bad_key, res[bad_key])

    # Real POSIX /bin/sh control: failed rebuild clears stale dist and NEVER starts preview.
    sh_dir = tmp_path / "finos_rebuild_ctrl"
    (sh_dir / "src").mkdir(parents=True)
    (sh_dir / "dist").mkdir(parents=True)
    (sh_dir / "src" / "main.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (sh_dir / "dist" / "index.html").write_text("STALE_DIST", encoding="utf-8")
    (sh_dir / "dist" / ".build-src.sha256").write_text("stale-stamp\n", encoding="utf-8")
    marker = sh_dir / "preview_started"
    fail_script = (
        "set -eu; "
        'stamp="new-stamp-v2"; '
        "if [ ! -f dist/index.html ] || [ ! -f dist/.build-src.sha256 ] || "
        '[ "$(cat dist/.build-src.sha256)" != "$stamp" ]; then '
        "rm -rf dist; false; printf '%s\\n' \"$stamp\" > dist/.build-src.sha256; fi; "
        f'printf "started" > "{marker}"'
    )
    fail_proc = subprocess.run(
        ["/bin/sh", "-c", fail_script], cwd=sh_dir, capture_output=True, text=True, check=False
    )
    assert fail_proc.returncode != 0
    assert not marker.exists(), "Failed rebuild must never start vite preview"
    assert not (sh_dir / "dist" / "index.html").exists(), "Stale dist must be removed on rebuild"

    ok_script = (
        "set -eu; "
        'stamp="new-stamp-v2"; '
        "if [ ! -f dist/index.html ] || [ ! -f dist/.build-src.sha256 ] || "
        '[ "$(cat dist/.build-src.sha256)" != "$stamp" ]; then '
        "rm -rf dist; mkdir -p dist; printf 'FRESH_DIST' > dist/index.html; "
        "printf '%s\\n' \"$stamp\" > dist/.build-src.sha256; fi; "
        f'printf "started" > "{marker}"'
    )
    ok_proc = subprocess.run(
        ["/bin/sh", "-c", ok_script], cwd=sh_dir, capture_output=True, text=True, check=False
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert marker.read_text(encoding="utf-8") == "started"
    assert (sh_dir / "dist" / "index.html").read_text(encoding="utf-8") == "FRESH_DIST"
    assert (sh_dir / "dist" / ".build-src.sha256").read_text(
        encoding="utf-8"
    ).strip() == "new-stamp-v2"

    docker_exe = shutil.which("docker")
    if docker_exe is not None:
        base_file = tmp_path / "compose.base.yaml"
        base_file.write_text(
            "services:\n"
            "  backend:\n"
            "    image: finos-synthetic-backend:0.0.0\n"
            "    ports:\n"
            '      - "127.0.0.1:8000:8000"\n'
            "  backend-worker:\n"
            "    image: finos-synthetic-backend:0.0.0\n"
            "  frontend:\n"
            "    image: finos-synthetic-frontend:0.0.0\n"
            "    environment:\n"
            "      VITE_BACKEND_URL: http://localhost:8000\n"
            "    ports:\n"
            '      - "127.0.0.1:1420:1420"\n',
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["TIER0_REPO_ROOT"] = str(REPO_ROOT)
        env["TIER0_TAILSCALE_HOST"] = TEST_TAILNET_HOST
        rendered = subprocess.run(
            [
                docker_exe,
                "compose",
                "-f",
                str(base_file),
                "-f",
                str(COMPOSE_FINOS_OVERLAY_PATH),
                "config",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert rendered.returncode == 0, rendered.stderr
        rendered_doc = yaml.safe_load(rendered.stdout)
        rendered_fe_env = rendered_doc["services"]["frontend"]["environment"]
        assert rendered_fe_env["VITE_BACKEND_URL"] == "/_backend"
        assert rendered_fe_env["TIER0_FINOS_BACKEND_PROXY_TARGET"] == "http://backend:8000"
        assert "http://localhost:8000" not in rendered_fe_env["VITE_BACKEND_URL"]
