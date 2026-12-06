"""Contract and loopback fixture controls for project-only `github-review` MCP declarations.

This module provides two independent, zero-secret verification suites:
1. Static declaration contract tests (always run offline; zero external binaries or network):
   - Verifies Codex 0.173.0 TOML declaration (`url`, `enabled = false`, `required = false`,
     `enabled_tools = ["pull_request_read"]`, narrow `http_headers`, zero secrets, and
     forbidden shared/merge token env var names).
   - Verifies Antigravity 1.5.24 workspace plugin files (`plugins.json`, `plugin.json` with
     `disabled: true` + `version`, and `mcp_config.json` with `ADR-0007` schema compliance,
     `eager_total == 0 <= 3`, zero secrets, and merge compatibility with
     `noesis-openbb-readonly`).
   - Optionally verifies that the 6 canonical root stdio configs in a `noesis` checkout
     preserve exact 4-server core stdio parity (`NOESIS_REPO_ROOT`).
2. Reproducible loopback fixture tests against pinned `github/github-mcp-server` `v2.3.0`
   (gated on `GITHUB_MCP_SERVER_BIN`; uses 100% synthetic identifiers, dummy local REST
   server on 127.0.0.1, stripped proxy env, and synthetic bearer token):
   - Stateless MCP `2026-07-28` `tools/list` on `/readonly` returns exactly 1 tool
     (`["pull_request_read"]`) with `readOnlyHint: true` and no `Mcp-Session-Id`.
   - Header-relaxation immunity: `X-MCP-Readonly: false` and
     `X-MCP-Tools: pull_request_read,merge_pull_request` on `/readonly` still expose only
     `["pull_request_read"]`.
   - 6/6 mutation and out-of-scope negatives (`merge_pull_request`,
     `pull_request_review_write`, `add_issue_comment`, `actions_run_trigger`,
     `delete_file`, `actions_list`) return HTTP 400 / JSON-RPC -32602 with 0 outbound
     REST requests.
   - 2/2 positive reads (`pull_request_read` `get` and `get_check_runs`) return HTTP 200
     with `isError: false`, no `Mcp-Session-Id`, and strictly HTTP `GET` requests.

Note: Passing the loopback fixture suite validates pinned `v2.3.0` wire behavior and
fail-closed controls only. Live hosted operation at
`https://api.githubcopilot.com/mcp/readonly` must be verified and recorded separately
after a qualified operator binds a separately authorized read-only account.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import re
import socket
import subprocess
import threading
import time
import tomllib
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

EXPECTED_URL = "https://api.githubcopilot.com/mcp/readonly"
EXPECTED_TOOL = "pull_request_read"
EXPECTED_HEADERS = {
    "X-MCP-Readonly": "true",
    "X-MCP-Tools": "pull_request_read",
}
FORBIDDEN_SHARED_TOKEN_ENV_VARS = frozenset(
    {
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GITHUB_PERSONAL_ACCESS_TOKEN",
        "GH_ENTERPRISE_TOKEN",
    }
)
CORE_STDIO_SERVERS = [
    "codebase-memory",
    "edgartools",
    "nautilus-engine",
    "xerj",
]
SECRET_PATTERNS = re.compile(
    r"(Bearer\s+[A-Za-z0-9._-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})"
)

NEGATIVE_TOOL_CALLS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "merge_pull_request",
        {"owner": "synthetic-org", "repo": "synthetic-repo", "pullNumber": 261},
    ),
    (
        "pull_request_review_write",
        {
            "method": "create",
            "owner": "synthetic-org",
            "repo": "synthetic-repo",
            "pullNumber": 261,
            "body": "synthetic-neg",
            "event": "COMMENT",
        },
    ),
    (
        "add_issue_comment",
        {
            "owner": "synthetic-org",
            "repo": "synthetic-repo",
            "issue_number": 261,
            "body": "synthetic-neg",
        },
    ),
    (
        "actions_run_trigger",
        {
            "method": "run_workflow",
            "owner": "synthetic-org",
            "repo": "synthetic-repo",
            "workflow_id": "ci.yml",
            "ref": "main",
        },
    ),
    (
        "delete_file",
        {
            "owner": "synthetic-org",
            "repo": "synthetic-repo",
            "path": "README.md",
            "message": "synthetic-neg",
            "branch": "main",
        },
    ),
    (
        "actions_list",
        {"method": "list_workflows", "owner": "synthetic-org", "repo": "synthetic-repo"},
    ),
)

SYNTHETIC_OWNER = "synthetic-org"
SYNTHETIC_REPO = "synthetic-repo"
SYNTHETIC_PR_NUMBER = 261
SYNTHETIC_HEAD_SHA = "1111111111111111111111111111111111111111"
SYNTHETIC_BASE_SHA = "2222222222222222222222222222222222222222"


def _resolve_repo_root(here: Path) -> Path | None:
    """Return explicit NOESIS_REPO_ROOT or detect a checkout via the Codex lane anchor."""
    repo_env = os.environ.get("NOESIS_REPO_ROOT")
    if repo_env:
        return Path(repo_env).resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".codex" / "mcp-lanes" / "github-review.toml").is_file():
            return candidate
    return None


def _resolve_declaration_paths() -> dict[str, Path]:
    """Locate declarations in a repo checkout, via NOESIS_REPO_ROOT, or alongside this file."""
    here = Path(__file__).resolve().parent
    repo_root = _resolve_repo_root(here)

    if repo_root is not None:
        codex_candidates = [
            repo_root / ".codex" / "mcp-lanes" / "github-review.toml",
            repo_root / ".codex" / "config.toml",
        ]
        codex_path = next((p for p in codex_candidates if p.is_file()), codex_candidates[0])
        return {
            "codex_toml": codex_path,
            "agy_plugins_json": repo_root / ".agents" / "plugins.json",
            "agy_plugin_json": repo_root / ".agents" / "plugins" / "github-review" / "plugin.json",
            "agy_mcp_config": repo_root
            / ".agents"
            / "plugins"
            / "github-review"
            / "mcp_config.json",
        }

    return {
        "codex_toml": here / "github-review-codex.toml",
        "agy_plugins_json": here / "github-review-agy-plugins.json",
        "agy_plugin_json": here / "github-review-agy-plugin.json",
        "agy_mcp_config": here / "github-review-agy-mcp-config.json",
    }


def _validate_adr0007_mcp_config(cfg: dict[str, Any], raw_text: str) -> int:
    """Validate ADR-0007 L5 MCP config schema and return project-wide eager tool count."""
    if SECRET_PATTERNS.search(raw_text):
        raise AssertionError("Detected secret-like token pattern in MCP config")
    servers = cfg.get("mcpServers")
    if not isinstance(servers, dict) or not servers:
        raise AssertionError("mcpServers must be a non-empty mapping")

    eager_total = 0
    for name, srv in servers.items():
        if not isinstance(srv, dict):
            raise TypeError(f"{name}: server spec must be a mapping")
        if "httpUrl" in srv:
            raise AssertionError(f"{name}: deprecated httpUrl key is forbidden")
        has_cmd = bool(srv.get("command"))
        has_surl = bool(srv.get("serverUrl"))
        has_url = bool(srv.get("url"))
        if (has_cmd + has_surl + has_url) != 1:
            raise AssertionError(f"{name}: require exactly one of command, serverUrl, or url")
        remote = srv.get("serverUrl") or srv.get("url")
        if remote and re.search(r"/sse\b", str(remote)):
            raise AssertionError(f"{name}: deprecated SSE endpoint is forbidden")
        enabled = set(srv.get("enabledTools") or [])
        for tool_name, tool_cfg in (srv.get("tools") or {}).items():
            if enabled and tool_name not in enabled:
                continue
            if isinstance(tool_cfg, dict) and tool_cfg.get("eager") is True:
                eager_total += 1
    if eager_total > 3:
        raise AssertionError(
            f"Project-wide eager count ({eager_total}) exceeds anti-bloat cap of 3"
        )
    return eager_total


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _SyntheticGitHubAPI:
    """Offline dummy GitHub REST API serving synthetic PR and check-run fixtures."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self._lock = threading.Lock()
        self.port = _free_tcp_port()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _record(self) -> None:
                with outer._lock:
                    outer.requests.append((self.command, self.path))

            def _write_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._record()
                pr_prefix = f"/api/v3/repos/{SYNTHETIC_OWNER}/{SYNTHETIC_REPO}"
                if self.path == f"{pr_prefix}/pulls/{SYNTHETIC_PR_NUMBER}":
                    self._write_json(
                        200,
                        {
                            "id": 261001,
                            "number": SYNTHETIC_PR_NUMBER,
                            "state": "open",
                            "title": "Synthetic PR fixture",
                            "draft": False,
                            "merged": False,
                            "mergeable_state": "clean",
                            "html_url": f"https://github.example.invalid/{SYNTHETIC_OWNER}/{SYNTHETIC_REPO}/pull/{SYNTHETIC_PR_NUMBER}",
                            "user": {"login": "synthetic-author", "id": 1001, "type": "User"},
                            "head": {
                                "ref": "feat/synthetic-fixture",
                                "sha": SYNTHETIC_HEAD_SHA,
                                "label": f"{SYNTHETIC_OWNER}:feat/synthetic-fixture",
                            },
                            "base": {
                                "ref": "main",
                                "sha": SYNTHETIC_BASE_SHA,
                                "label": f"{SYNTHETIC_OWNER}:main",
                            },
                        },
                    )
                    return
                if self.path.startswith(f"{pr_prefix}/commits/{SYNTHETIC_HEAD_SHA}/check-runs"):
                    self._write_json(
                        200,
                        {
                            "total_count": 1,
                            "check_runs": [
                                {
                                    "id": 9001,
                                    "name": "ci-unit",
                                    "status": "completed",
                                    "conclusion": "success",
                                    "head_sha": SYNTHETIC_HEAD_SHA,
                                    "html_url": f"https://github.example.invalid/{SYNTHETIC_OWNER}/{SYNTHETIC_REPO}/runs/9001",
                                }
                            ],
                        },
                    )
                    return
                self._write_json(404, {"message": "Not Found"})

            def do_POST(self) -> None:
                self._record()
                self._write_json(403, {"message": "Mutations forbidden in read-only fixture"})

            def do_PUT(self) -> None:
                self._record()
                self._write_json(403, {"message": "Mutations forbidden in read-only fixture"})

            def do_PATCH(self) -> None:
                self._record()
                self._write_json(403, {"message": "Mutations forbidden in read-only fixture"})

            def do_DELETE(self) -> None:
                self._record()
                self._write_json(403, {"message": "Mutations forbidden in read-only fixture"})

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def clear(self) -> None:
        with self._lock:
            self.requests.clear()

    def snapshot(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.requests)


def _stateless_meta() -> dict[str, Any]:
    return {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "noesis-fixture", "version": "1.0.0"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }


def _post_mcp(
    url: str,
    payload: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    synthetic_bearer = "Bearer " + ("0" * 40)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": synthetic_bearer,
        "MCP-Protocol-Version": "2026-07-28",
    }
    if extra_headers:
        headers.update(extra_headers)
    if not url.startswith("http://127.0.0.1:"):
        raise ValueError(f"Fixture MCP URL must target loopback 127.0.0.1: {url}")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with opener.open(req, timeout=10) as resp:
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        status = exc.code
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        raw = exc.read().decode("utf-8")
    parsed: dict[str, Any] = {}
    if raw.strip().startswith("event:") or "\ndata:" in raw:
        for line in raw.splitlines():
            if line.startswith("data:"):
                parsed = json.loads(line[5:].strip())
                break
    elif raw.strip():
        parsed = json.loads(raw)
    return status, resp_headers, parsed


@contextlib.contextmanager
def _running_github_mcp_fixture(binary_path: Path):
    api = _SyntheticGitHubAPI()
    api.start()
    mcp_port = _free_tcp_port()
    env = {
        k: v
        for k, v in os.environ.items()
        if k.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
        and k not in FORBIDDEN_SHARED_TOKEN_ENV_VARS
    }
    proc = subprocess.Popen(  # noqa: S603
        [
            str(binary_path),
            "http",
            "--listen-host",
            "127.0.0.1",
            "--port",
            str(mcp_port),
            "--gh-host",
            f"http://127.0.0.1:{api.port}",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"github-mcp-server exited early ({proc.returncode}): {stderr}")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                if probe.connect_ex(("127.0.0.1", mcp_port)) == 0:
                    break
            time.sleep(0.05)
        else:
            raise TimeoutError(f"Timed out waiting for github-mcp-server on 127.0.0.1:{mcp_port}")
        yield f"http://127.0.0.1:{mcp_port}", api
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        api.close()


class TestGitHubReviewStaticDeclarations(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = _resolve_declaration_paths()

    def test_codex_declaration_contract_and_credential_boundary(self) -> None:
        raw = self.paths["codex_toml"].read_text(encoding="utf-8")
        self.assertIsNone(SECRET_PATTERNS.search(raw), "Codex TOML must contain zero secrets")
        doc = tomllib.loads(raw)
        srv = doc["mcp_servers"]["github-review"]
        self.assertEqual(srv["url"], EXPECTED_URL)
        self.assertIs(srv["enabled"], False)
        self.assertIs(srv["required"], False)
        self.assertEqual(srv["enabled_tools"], [EXPECTED_TOOL])
        self.assertEqual(srv["http_headers"], EXPECTED_HEADERS)
        header_keys_lower = {k.lower() for k in srv["http_headers"]}
        self.assertNotIn("authorization", header_keys_lower)
        bearer_env = srv.get("bearer_token_env_var")
        if bearer_env is not None:
            self.assertNotIn(bearer_env, FORBIDDEN_SHARED_TOKEN_ENV_VARS)
        self.assertNotIn("env_http_headers", srv)

    def test_antigravity_plugin_bundle_and_adr0007_lazy_cap(self) -> None:
        plugins_raw = self.paths["agy_plugins_json"].read_text(encoding="utf-8")
        plugins_doc = json.loads(plugins_raw)
        entries = plugins_doc.get("entries") or []
        self.assertTrue(any(e.get("path") == ".agents/plugins" for e in entries))

        plugin_raw = self.paths["agy_plugin_json"].read_text(encoding="utf-8")
        plugin_doc = json.loads(plugin_raw)
        self.assertEqual(plugin_doc["name"], "github-review")
        self.assertTrue(
            plugin_doc.get("version"),
            "plugin.json must declare a version for --strict",
        )
        self.assertIs(plugin_doc.get("disabled"), True, "plugin must ship opt-in disabled")

        mcp_raw = self.paths["agy_mcp_config"].read_text(encoding="utf-8")
        mcp_doc = json.loads(mcp_raw)
        eager_total = _validate_adr0007_mcp_config(mcp_doc, mcp_raw)
        self.assertEqual(eager_total, 0)

        srv = mcp_doc["mcpServers"]["github-review"]
        self.assertEqual(srv["url"], EXPECTED_URL)
        self.assertEqual(srv["headers"], EXPECTED_HEADERS)
        self.assertNotIn("authorization", {k.lower() for k in srv["headers"]})
        self.assertEqual(srv["enabledTools"], [EXPECTED_TOOL])
        self.assertIs(srv["tools"][EXPECTED_TOOL]["eager"], False)

        # Verify zero-eager compatibility when merged alongside Omni 513's OpenBB entry
        merged = {
            "mcpServers": {
                "noesis-openbb-readonly": {
                    "url": "http://127.0.0.1:16905/mcp",
                    "enabledTools": ["health_health", "tier0_upstream-tearsheets_options"],
                },
                "github-review": srv,
            }
        }
        self.assertEqual(_validate_adr0007_mcp_config(merged, json.dumps(merged)), 0)

    def test_core_stdio_configs_untouched_when_repo_provided(self) -> None:
        repo = _resolve_repo_root(Path(__file__).resolve().parent)
        if repo is None:
            self.skipTest(
                "Set NOESIS_REPO_ROOT or run inside a checkout to verify 6/6 core stdio parity"
            )
        configs: list[tuple[str, dict[str, Any]]] = [
            (
                ".mcp.json",
                json.loads((repo / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"],
            ),
            (
                ".claude/settings.json",
                json.loads((repo / ".claude/settings.json").read_text(encoding="utf-8"))[
                    "mcpServers"
                ],
            ),
            (
                ".codex/config.toml",
                tomllib.loads((repo / ".codex/config.toml").read_text(encoding="utf-8"))[
                    "mcp_servers"
                ],
            ),
            (
                ".gemini/settings.json",
                json.loads((repo / ".gemini/settings.json").read_text(encoding="utf-8"))[
                    "mcpServers"
                ],
            ),
            (
                "opencode.json",
                json.loads((repo / "opencode.json").read_text(encoding="utf-8"))["mcp"]["servers"],
            ),
            (
                ".pi/mcp.json",
                json.loads((repo / ".pi/mcp.json").read_text(encoding="utf-8"))["mcpServers"],
            ),
        ]
        for label, section in configs:
            for core_name in CORE_STDIO_SERVERS:
                self.assertIn(core_name, section, f"{label} missing core stdio server {core_name}")
            if label != ".codex/config.toml":
                self.assertEqual(sorted(section.keys()), CORE_STDIO_SERVERS, f"{label} drifted")
            else:
                extra = sorted(set(section.keys()) - set(CORE_STDIO_SERVERS))
                self.assertIn(
                    extra, ([], ["github-review"]), f"Unexpected server(s) in {label}: {extra}"
                )


class TestGitHubReviewLoopbackFixture(unittest.TestCase):
    """Reproducible negative and positive wire tests against github-mcp-server v2.3.0."""

    def setUp(self) -> None:
        bin_env = os.environ.get("GITHUB_MCP_SERVER_BIN")
        if not bin_env:
            self.skipTest("Set GITHUB_MCP_SERVER_BIN to a pinned github-mcp-server v2.3.0 binary")
        self.binary = Path(bin_env)
        if not self.binary.is_file():
            self.fail(f"GITHUB_MCP_SERVER_BIN does not exist: {self.binary}")

    def test_stateless_readonly_single_tool_negatives_and_positives(self) -> None:
        with _running_github_mcp_fixture(self.binary) as (base_url, api):
            readonly_url = f"{base_url}/readonly"

            # 1. Stateless MCP 2026-07-28 tools/list without prior initialize
            status, headers, body = _post_mcp(
                readonly_url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/list",
                    "params": {"_meta": _stateless_meta()},
                },
                extra_headers={**EXPECTED_HEADERS, "Mcp-Method": "tools/list"},
            )
            self.assertEqual(status, 200)
            self.assertNotIn("mcp-session-id", headers)
            tools = body["result"]["tools"]
            self.assertEqual([t["name"] for t in tools], [EXPECTED_TOOL])
            self.assertIs(tools[0]["annotations"]["readOnlyHint"], True)

            # 2. Header-relaxation immunity on /readonly path
            status_relax, _, body_relax = _post_mcp(
                readonly_url,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {"_meta": _stateless_meta()},
                },
                extra_headers={
                    "Mcp-Method": "tools/list",
                    "X-MCP-Readonly": "false",
                    "X-MCP-Tools": "pull_request_read,merge_pull_request",
                },
            )
            self.assertEqual(status_relax, 200)
            relax_names = [t["name"] for t in body_relax["result"]["tools"]]
            self.assertEqual(relax_names, [EXPECTED_TOOL])
            self.assertNotIn("merge_pull_request", relax_names)

            # 3. 6/6 mutation and out-of-scope negatives -> HTTP 400, -32602, 0 outbound reqs
            for idx, (tool_name, args) in enumerate(NEGATIVE_TOOL_CALLS, start=10):
                api.clear()
                neg_status, _, neg_body = _post_mcp(
                    readonly_url,
                    {
                        "jsonrpc": "2.0",
                        "id": idx,
                        "method": "tools/call",
                        "params": {
                            "name": tool_name,
                            "arguments": args,
                            "_meta": _stateless_meta(),
                        },
                    },
                    extra_headers={
                        **EXPECTED_HEADERS,
                        "Mcp-Method": "tools/call",
                        "Mcp-Name": tool_name,
                    },
                )
                self.assertEqual(neg_status, 400, f"Expected HTTP 400 for {tool_name}")
                self.assertEqual(
                    neg_body["error"]["code"], -32602, f"Expected -32602 for {tool_name}"
                )
                self.assertEqual(
                    api.snapshot(), [], f"Expected 0 outbound requests for {tool_name}"
                )

            # 4. Positive read 1: pull_request_read(method="get")
            api.clear()
            pos1_status, pos1_headers, pos1_body = _post_mcp(
                readonly_url,
                {
                    "jsonrpc": "2.0",
                    "id": 100,
                    "method": "tools/call",
                    "params": {
                        "name": EXPECTED_TOOL,
                        "arguments": {
                            "method": "get",
                            "owner": SYNTHETIC_OWNER,
                            "repo": SYNTHETIC_REPO,
                            "pullNumber": SYNTHETIC_PR_NUMBER,
                        },
                        "_meta": _stateless_meta(),
                    },
                },
                extra_headers={
                    **EXPECTED_HEADERS,
                    "Mcp-Method": "tools/call",
                    "Mcp-Name": EXPECTED_TOOL,
                    "Mcp-Param-owner": SYNTHETIC_OWNER,
                    "Mcp-Param-repo": SYNTHETIC_REPO,
                },
            )
            self.assertEqual(pos1_status, 200)
            self.assertNotIn("mcp-session-id", pos1_headers)
            self.assertFalse(pos1_body["result"].get("isError", False))
            self.assertEqual(
                api.snapshot(),
                [
                    (
                        "GET",
                        f"/api/v3/repos/{SYNTHETIC_OWNER}/{SYNTHETIC_REPO}/pulls/{SYNTHETIC_PR_NUMBER}",
                    )
                ],
            )

            # 5. Positive read 2: pull_request_read(method="get_check_runs")
            api.clear()
            pos2_status, pos2_headers, pos2_body = _post_mcp(
                readonly_url,
                {
                    "jsonrpc": "2.0",
                    "id": 101,
                    "method": "tools/call",
                    "params": {
                        "name": EXPECTED_TOOL,
                        "arguments": {
                            "method": "get_check_runs",
                            "owner": SYNTHETIC_OWNER,
                            "repo": SYNTHETIC_REPO,
                            "pullNumber": SYNTHETIC_PR_NUMBER,
                        },
                        "_meta": _stateless_meta(),
                    },
                },
                extra_headers={
                    **EXPECTED_HEADERS,
                    "Mcp-Method": "tools/call",
                    "Mcp-Name": EXPECTED_TOOL,
                    "Mcp-Param-owner": SYNTHETIC_OWNER,
                    "Mcp-Param-repo": SYNTHETIC_REPO,
                },
            )
            self.assertEqual(pos2_status, 200)
            self.assertNotIn("mcp-session-id", pos2_headers)
            self.assertFalse(pos2_body["result"].get("isError", False))
            reqs = api.snapshot()
            self.assertTrue(all(method == "GET" for method, _ in reqs), f"Non-GET requests: {reqs}")
            self.assertEqual(len(reqs), 2)
            self.assertEqual(
                reqs[0][1],
                f"/api/v3/repos/{SYNTHETIC_OWNER}/{SYNTHETIC_REPO}/pulls/{SYNTHETIC_PR_NUMBER}",
            )
            self.assertTrue(
                reqs[1][1].startswith(
                    f"/api/v3/repos/{SYNTHETIC_OWNER}/{SYNTHETIC_REPO}/commits/{SYNTHETIC_HEAD_SHA}/check-runs"
                )
            )


if __name__ == "__main__":
    unittest.main()
