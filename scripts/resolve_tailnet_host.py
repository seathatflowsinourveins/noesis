#!/usr/bin/env python3
"""Deterministic, fail-closed Tailnet hostname resolver for Tier-0 loopback portals.

Resolution order:
1. Explicit ``TIER0_TAILSCALE_HOST`` env var (validated; wildcards/invalid values fail closed).
2. ``~/.profile`` ``export TIER0_TAILSCALE_HOST=...`` (read-only line parse; never executed).
3. Local ``tailscale status --json`` or WSL Windows ``tailscale.exe status --json`` (stdout only).
4. Loopback fallback ``localhost`` / ``127.0.0.1`` (never a wildcard).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_PROFILE_EXPORT_RE = re.compile(
    r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=[\"']?([^\"'#\s]+)[\"']?.*$"
)
_WSL_WINDOWS_TAILSCALE_EXE = Path("/mnt/c/Program Files/Tailscale/tailscale.exe")
_FINOS_LOOPBACK_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://localhost:1420",
    "http://localhost:11420",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:1420",
    "http://127.0.0.1:11420",
)
DEFAULT_MACOS_XERJ_URL = "http://127.0.0.1:9200"
DEFAULT_WSL_XERJ_URL = "http://127.0.0.1:19200"
DEFAULT_WSL_MLFLOW_URI = "http://127.0.0.1:15000"
DEFAULT_WSL_TEARSHEETS_URL = "http://127.0.0.1:18793"


@dataclass(frozen=True)
class TailnetResolution:
    """Resolved Tailnet host identity and FINOS CORS origin allowlist."""

    host: str
    short: str
    ip: str
    source: str

    @property
    def is_loopback(self) -> bool:
        return self.host in {"localhost", "127.0.0.1", "::1"}

    @property
    def finos_backend_cors_origins(self) -> tuple[str, ...]:
        origins = list(_FINOS_LOOPBACK_CORS_ORIGINS)
        if not self.is_loopback:
            origins.append(f"https://{self.host}:1420")
            origins.append(f"http://{self.host}:1420")
        return tuple(origins)

    def as_env_dict(self) -> dict[str, str]:
        return {
            "TIER0_TAILSCALE_HOST": self.host,
            "TIER0_TAILSCALE_SHORT": self.short,
            "TIER0_TAILSCALE_IP": self.ip,
            "TIER0_FINOS_BACKEND_CORS_ORIGINS": json.dumps(
                list(self.finos_backend_cors_origins),
                separators=(",", ":"),
            ),
        }

    def format_shell(self) -> str:
        return "\n".join(
            f"export {key}={shlex.quote(value)}" for key, value in self.as_env_dict().items()
        )


def validate_tailnet_host(raw: str) -> str:
    """Normalize and strictly validate a DNS hostname (rejects wildcards/leading dots/ports)."""
    value = raw.strip()
    if value.endswith("."):
        value = value[:-1]
    lowered = value.lower()
    if (
        not lowered
        or len(lowered) > 253
        or lowered.startswith(".")
        or lowered.endswith(".")
        or "*" in lowered
        or ":" in lowered
        or "/" in lowered
        or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in lowered)
    ):
        raise ValueError(f"Invalid Tailnet hostname: {raw!r}")
    labels = lowered.split(".")
    if any(not _DNS_LABEL_RE.fullmatch(label) for label in labels):
        raise ValueError(f"Invalid Tailnet hostname label in: {raw!r}")
    return lowered


def validate_short_host(raw: str) -> str:
    """Normalize and validate a single DNS short-name label."""
    lowered = raw.strip().rstrip(".").lower()
    if not lowered or not _DNS_LABEL_RE.fullmatch(lowered):
        raise ValueError(f"Invalid Tailnet short hostname: {raw!r}")
    return lowered


def validate_ipv4(raw: str) -> str:
    """Validate an IPv4 address string."""
    candidate = raw.strip()
    try:
        addr = ipaddress.IPv4Address(candidate)
    except ValueError as exc:
        raise ValueError(f"Invalid Tailnet IPv4 address: {raw!r}") from exc
    return str(addr)


def read_profile_exports(profile_path: Path) -> dict[str, str]:
    """Read exported key=value assignments from ~/.profile without executing shell code."""
    if not profile_path.is_file():
        return {}
    exports: dict[str, str] = {}
    for line in profile_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = _PROFILE_EXPORT_RE.match(line)
        if match:
            exports[match.group(1)] = match.group(2)
    return exports


def parse_tailscale_status_json(raw_stdout: str) -> tuple[str, str, str] | None:
    """Extract (dns_name, short_name, ipv4) from ``tailscale status --json`` stdout."""
    payload = raw_stdout.strip()
    if not payload:
        return None
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    self_node = data.get("Self")
    if not isinstance(self_node, dict):
        return None

    raw_dns = self_node.get("DNSName")
    if not isinstance(raw_dns, str) or not raw_dns.strip():
        return None
    try:
        dns_host = validate_tailnet_host(raw_dns)
    except ValueError:
        return None

    raw_short = self_node.get("HostName")
    short_host = dns_host.split(".", 1)[0]
    if isinstance(raw_short, str) and raw_short.strip():
        try:
            short_host = validate_short_host(raw_short)
        except ValueError:
            short_host = dns_host.split(".", 1)[0]

    tailnet_ip = "127.0.0.1"
    raw_ips = self_node.get("TailscaleIPs")
    if isinstance(raw_ips, list):
        for entry in raw_ips:
            if isinstance(entry, str):
                try:
                    tailnet_ip = validate_ipv4(entry)
                    break
                except ValueError:
                    continue

    return (dns_host, short_host, tailnet_ip)


def _default_tailscale_candidates(env: Mapping[str, str]) -> list[str]:
    candidates: list[str] = []
    explicit_bin = env.get("TIER0_TAILSCALE_BIN", "").strip()
    if explicit_bin:
        return [explicit_bin]
    path_bin = shutil.which("tailscale")
    if path_bin:
        candidates.append(path_bin)
    if _WSL_WINDOWS_TAILSCALE_EXE.is_file():
        candidates.append(str(_WSL_WINDOWS_TAILSCALE_EXE))
    return candidates


def query_tailscale_cli(
    candidates: Sequence[str],
    *,
    timeout_s: float = 5.0,
) -> tuple[str, str, str] | None:
    """Query ``tailscale status --json`` from candidate executables using stdout only."""
    for exe in candidates:
        try:
            proc = subprocess.run(  # noqa: S603
                [exe, "status", "--json"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0:
            continue
        parsed = parse_tailscale_status_json(proc.stdout)
        if parsed is not None:
            return parsed
    return None


def validate_http_endpoint_url(raw: str, *, label: str = "endpoint URL") -> str:
    """Validate an http/https endpoint URL (fail-closed on empty/non-HTTP/malformed values)."""
    value = raw.strip()
    if not value or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"Invalid {label}: {raw!r}")
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Unsupported {label}: {raw!r}")
    return value


def resolve_xerj_url(
    *,
    env: Mapping[str, str] | None = None,
    platform_system: str | None = None,
    explicit: str | None = None,
) -> str:
    """Resolve host-neutral XERJ URL across macOS (:9200) and WSL2/Linux (:19200).

    Precedence:
    1. Explicit ``explicit`` argument override (when non-empty)
    2. Explicit ``XERJ_URL`` env override
    3. Explicit ``TIER0_XERJ_URL`` env override
    4. OS default: ``http://127.0.0.1:9200`` on macOS/Darwin;
       ``http://127.0.0.1:19200`` on WSL2/Linux/Windows.
    """
    if explicit is not None and explicit.strip():
        return validate_http_endpoint_url(explicit, label="XERJ_URL")
    active_env = os.environ if env is None else env
    env_explicit = active_env.get("XERJ_URL", "").strip()
    if env_explicit:
        return validate_http_endpoint_url(env_explicit, label="XERJ_URL")
    tier0_explicit = active_env.get("TIER0_XERJ_URL", "").strip()
    if tier0_explicit:
        return validate_http_endpoint_url(tier0_explicit, label="TIER0_XERJ_URL")
    sys_name = (platform.system() if platform_system is None else platform_system).strip().lower()
    if sys_name == "darwin":
        return DEFAULT_MACOS_XERJ_URL
    return DEFAULT_WSL_XERJ_URL


def resolve_mlflow_tracking_uri(
    *,
    env: Mapping[str, str] | None = None,
    explicit: str | None = None,
) -> str:
    """Resolve MLflow tracking URI: explicit arg -> MLFLOW_TRACKING_URI env -> :15000."""
    if explicit is not None and explicit.strip():
        return explicit.strip()
    active_env = os.environ if env is None else env
    env_uri = active_env.get("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    return DEFAULT_WSL_MLFLOW_URI


def resolve_tearsheets_base_url(
    *,
    env: Mapping[str, str] | None = None,
    explicit: str | None = None,
) -> str:
    """Resolve Caddy tearsheets base URL: explicit arg -> TIER0_TEARSHEETS_URL env -> :18793."""
    if explicit is not None and explicit.strip():
        return validate_http_endpoint_url(explicit, label="TIER0_TEARSHEETS_URL").rstrip("/")
    active_env = os.environ if env is None else env
    env_url = active_env.get("TIER0_TEARSHEETS_URL", "").strip()
    if env_url:
        return validate_http_endpoint_url(env_url, label="TIER0_TEARSHEETS_URL").rstrip("/")
    return DEFAULT_WSL_TEARSHEETS_URL


def resolve_tailnet_identity(
    *,
    env: Mapping[str, str] | None = None,
    profile_path: Path | None = None,
    tailscale_candidates: Sequence[str] | None = None,
    allow_cli_probe: bool = True,
) -> TailnetResolution:
    """Resolve Tailnet host/short/IP deterministically with fail-closed validation."""
    active_env = os.environ if env is None else env
    resolved_profile = (
        Path(active_env.get("HOME", str(Path.home()))) / ".profile"
        if profile_path is None
        else profile_path
    )
    profile_vars = read_profile_exports(resolved_profile)

    raw_env_host = active_env.get("TIER0_TAILSCALE_HOST", "")
    raw_env_short = active_env.get("TIER0_TAILSCALE_SHORT", "").strip()
    raw_env_ip = active_env.get("TIER0_TAILSCALE_IP", "").strip()

    raw_profile_host = profile_vars.get("TIER0_TAILSCALE_HOST", "").strip()
    raw_profile_short = profile_vars.get("TIER0_TAILSCALE_SHORT", "").strip()
    raw_profile_ip = profile_vars.get("TIER0_TAILSCALE_IP", "").strip()

    host: str | None = None
    short: str | None = None
    ip: str | None = None
    source = "fallback"

    if raw_env_host.strip():
        host = validate_tailnet_host(raw_env_host)
        source = "env"
    elif raw_profile_host:
        host = validate_tailnet_host(raw_profile_host)
        source = "profile"
    elif allow_cli_probe:
        candidates = (
            _default_tailscale_candidates(active_env)
            if tailscale_candidates is None
            else list(tailscale_candidates)
        )
        cli_result = query_tailscale_cli(candidates)
        if cli_result is not None:
            host, short, ip = cli_result
            source = "tailscale_cli"

    if host is None:
        host = "localhost"
        source = "fallback"

    if raw_env_short:
        short = validate_short_host(raw_env_short)
    elif raw_profile_short and source in {"env", "profile"}:
        short = validate_short_host(raw_profile_short)
    elif short is None:
        short = host.split(".", 1)[0]

    if raw_env_ip:
        ip = validate_ipv4(raw_env_ip)
    elif raw_profile_ip and source in {"env", "profile"}:
        ip = validate_ipv4(raw_profile_ip)
    elif ip is None:
        ip = "127.0.0.1"

    return TailnetResolution(host=host, short=short, ip=ip, source=source)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resolve Tier-0 Tailnet host variables for loopback dashboard launchers."
    )
    parser.add_argument(
        "--format",
        choices=("shell", "lines", "json", "host", "xerj-url"),
        default="shell",
        help="Output format (default: shell).",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional override path for ~/.profile.",
    )
    parser.add_argument(
        "--no-tailscale-cli",
        action="store_true",
        help="Disable invoking tailscale/tailscale.exe status --json.",
    )
    args = parser.parse_args(argv)

    if args.format == "xerj-url":
        try:
            print(resolve_xerj_url())
        except ValueError as exc:
            print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
            return 2
        return 0

    try:
        resolved = resolve_tailnet_identity(
            profile_path=args.profile,
            allow_cli_probe=not args.no_tailscale_cli,
        )
    except ValueError as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2

    if args.format == "shell":
        print(resolved.format_shell())
    elif args.format == "lines":
        env_map = resolved.as_env_dict()
        print(env_map["TIER0_TAILSCALE_HOST"])
        print(env_map["TIER0_TAILSCALE_SHORT"])
        print(env_map["TIER0_TAILSCALE_IP"])
        print(env_map["TIER0_FINOS_BACKEND_CORS_ORIGINS"])
    elif args.format == "host":
        print(resolved.host)
    else:
        payload = resolved.as_env_dict() | {"source": resolved.source}
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
