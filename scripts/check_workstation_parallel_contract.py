#!/usr/bin/env python3
"""Fail-closed contract verifier for Item 1220 60-vCPU workstation + parallel runtime harness.

Validates MASTER Home Item 1220 (`msg_a5e34482728f` & `msg_500f0480a97d`) repo-tracked SSOT
files and runtime policies with zero bare `assert` statements (holds identically under `python`
and `python -O`):

- Immutable `src/tier0_sota/risk.py` SHA-256 and `LIVE_EXECUTION_ENABLED=false`
- `docker/systemd/tier0-paper-farm-execution.service` (plus any `.service.d/*.conf` drop-ins)
  paired with root-child `docker/systemd/system.slice.d/30-tier0-paper-protection.conf`
  (`CPUWeight=400`, `MemoryMin=512M`, `MemoryLow=1G`) so Linux cgroup v2 memory protection
  and 2:1 `system.slice` vs `user.slice` CPU weighting are hierarchically active (with
  `IOWeight=1000` declared best-effort for `bfq`/`io.cost`), plus 10-key `=2` thread caps
- `docker/systemd/orca-serve.service.d/*.conf` merged in lexical order (matching systemd
  precedence, real multi-assignment & quoted `Environment=` tokenization, empty reset handling,
  apply-last `UnsetEnvironment`, `CacheDirectory=noesis/tmp`, and cross-drop-in `ORCA_SERVE_*` /
  `PassEnvironment` / `EnvironmentFile` guards), paired with
  `docker/systemd/user@.service.d/30-tier0-sota-nofile.conf` (`LimitNOFILE=1048576`)
- `ops/profile.d/99-tier0-sota-runtime.sh`, `scripts/grand_reset/01_wsl_bootstrap.sh`,
  and `scripts/bootstrap_env.{sh,ps1}` `8 -> 12` primary multi-mode thread alignment
- `scripts/run_parallel_pytest_item1220.sh` bounded `-n 4..8 --dist worksteal` on `ext4`
  `TMPDIR` + single-process Mode B `--timing` preservation (`-p no:xdist -p no:xdist.looponfail`)
- `4` default / `6` burst WSL worker slot admission floors
- `127.0.0.1` loopback-only binding & `MAC_BROKER_PORTS=0`
- `.wslconfig` `80GB` RAM hold (never silently bumped to `107 GiB`)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import ipaddress
import json
import math
import os
import platform
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

WSL_WORKER_SLOTS_DEFAULT = 4
WSL_WORKER_SLOTS_BURST = 6
MULTI_MODE_PRIMARY_THREADS = 12
MULTI_MODE_SECONDARY_THREADS = 8
PYTEST_PARALLEL_MIN_WORKERS = 4
PYTEST_PARALLEL_MAX_WORKERS = 8
WSLCONFIG_RAM_HOLD_GB = 80
MAC_BROKER_PORTS_POLICY = 0

MIN_AVAILABLE_RAM_GIB = 24.0
MAX_LOAD1_EXCLUSIVE = 24.0
MIN_QUOTA_HEADROOM_PCT = 25.0
MAX_FABLE_WEEKLY_PCT = 50.0

PRIMARY_NATIVE_THREAD_KEYS = (
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
    "GOMAXPROCS",
    "UV_THREADPOOL_SIZE",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)

SECONDARY_NATIVE_THREAD_KEYS = (
    "NUMBA_NUM_THREADS",
    "TIER0_CATBOOST_THREAD_COUNT",
    "TIER0_LGBM_THREADS",
    "TIER0_DUCKDB_THREADS",
)

PAPER_EXEC_THREAD_KEYS = (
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

SITECUSTOMIZE_PRIMARY_KEYS = (
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
)

ORCA_LOOPBACK_KEYS: frozenset[str] = frozenset(
    {"ORCA_SERVE_BIND", "ORCA_SERVE_PORT", "ORCA_PAIRING_PORT"}
)

PAPER_PROTECTED_ENV_KEYS: frozenset[str] = frozenset(
    {"LIVE_EXECUTION_ENABLED", "TIER0_DUCKDB_MEMORY_LIMIT", *PAPER_EXEC_THREAD_KEYS}
)

ORCA_PROTECTED_ENV_KEYS: frozenset[str] = frozenset(
    {
        *ORCA_LOOPBACK_KEYS,
        *PRIMARY_NATIVE_THREAD_KEYS,
        *SECONDARY_NATIVE_THREAD_KEYS,
        "PATH",
        "TZ",
        "TMPDIR",
        "HF_HOME",
        "TORCH_HOME",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "TRIVY_CACHE_DIR",
        "POLARS_TEMP_DIR",
        "DUCKDB_TEMP_DIRECTORY",
        "BASH_ENV",
        "TIER0_COMPUTE_MODE",
        "TIER0_WSL_WORKER_SLOTS_DEFAULT",
        "TIER0_WSL_WORKER_SLOTS_BURST",
        "TIER0_PYTEST_MAXPROCESSES",
        "OMP_WAIT_POLICY",
        "GOMP_SPINCOUNT",
    }
)

ALLOWED_SYSTEMD_SECTIONS: frozenset[str] = frozenset(
    {
        "Unit",
        "Service",
        "Install",
        "Slice",
        "Socket",
        "Timer",
        "Mount",
        "Automount",
        "Swap",
        "Path",
        "Scope",
    }
)

FORBIDDEN_LIVE_BROKER_PORTS: frozenset[int] = frozenset({4001, 7496, 8796, 8798})
FORBIDDEN_MAC_BROKER_PORTS: frozenset[int] = frozenset({4001, 4002, 7496, 7497, 8796, 8798})
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1"})

_SIZE_UNIT_BYTES: dict[str, Decimal] = {
    "": Decimal(1),
    "b": Decimal(1),
    "k": Decimal(1024),
    "kb": Decimal(1024),
    "kib": Decimal(1024),
    "m": Decimal(1024**2),
    "mb": Decimal(1024**2),
    "mib": Decimal(1024**2),
    "g": Decimal(1024**3),
    "gb": Decimal(1024**3),
    "gib": Decimal(1024**3),
    "t": Decimal(1024**4),
    "tb": Decimal(1024**4),
    "tib": Decimal(1024**4),
}

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]{0,3})\s*$")
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BYTES_PER_GIB = Decimal(1024**3)


@dataclasses.dataclass(frozen=True)
class WorkerAdmissionDecision:
    """Result of evaluating Item 1220 WSL worker slot admission policy."""

    admitted: bool
    admitted_slots: int
    mode: str
    violations: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class ContractAuditResult:
    """Structured result of auditing the Item 1220 workstation parallel runtime contract."""

    ok: bool
    risk_sha256: str
    wsl_worker_slots_default: int
    wsl_worker_slots_burst: int
    multi_mode_primary_threads: int
    wslconfig_ram_hold_gb: int
    mac_broker_ports_policy: int
    checks: dict[str, bool]
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "risk_sha256": self.risk_sha256,
            "wsl_worker_slots_default": self.wsl_worker_slots_default,
            "wsl_worker_slots_burst": self.wsl_worker_slots_burst,
            "multi_mode_primary_threads": self.multi_mode_primary_threads,
            "wslconfig_ram_hold_gb": self.wslconfig_ram_hold_gb,
            "mac_broker_ports_policy": self.mac_broker_ports_policy,
            "checks": dict(self.checks),
            "violations": list(self.violations),
        }


def _is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: object) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _parse_size_bytes(raw: str) -> Decimal | None:
    match = _SIZE_RE.fullmatch(raw)
    if match is None:
        return None
    num_str, unit_raw = match.group(1), match.group(2).lower()
    if unit_raw not in _SIZE_UNIT_BYTES:
        return None
    try:
        qty = Decimal(num_str)
    except InvalidOperation:
        return None
    if qty <= 0:
        return None
    return qty * _SIZE_UNIT_BYTES[unit_raw]


def _has_odd_trailing_backslashes(line: str) -> bool:
    """Return True iff `line` ends with an odd number of consecutive backslashes."""
    stripped_bs = line.rstrip("\\")
    return (len(line) - len(stripped_bs)) % 2 == 1


def _parse_systemd_sections(
    raw_bytes: bytes,
    layer_name: str,
) -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    """Parse a systemd unit/drop-in strictly (pure printable ASCII, LF-only, odd-backslash rule)."""
    errors: list[str] = []
    for byte_idx, b in enumerate(raw_bytes):
        if b not in (0x09, 0x0A) and not (0x20 <= b <= 0x7E):
            errors.append(
                f"{layer_name}: disallowed byte 0x{b:02x} at offset {byte_idx} "
                "(only printable ASCII, tab, and LF allowed)"
            )
            return {}, errors

    text = raw_bytes.decode("ascii")
    sections: dict[str, list[tuple[str, str]]] = {}
    current_section = ""
    lines = text.split("\n")
    idx = 0
    while idx < len(lines):
        lineno = idx + 1
        raw = lines[idx].strip(" \t")
        idx += 1
        if not raw or raw.startswith(("#", ";")):
            continue
        while _has_odd_trailing_backslashes(raw):
            if idx >= len(lines):
                errors.append(f"{layer_name}: dangling continuation backslash at line {lineno}")
                return sections, errors
            nxt = lines[idx].strip(" \t")
            idx += 1
            if nxt.startswith(("#", ";")):
                # Per systemd.syntax(7), comment lines inside continuations are skipped
                # while keeping the continuation active for the next non-comment line.
                continue
            raw = raw[:-1] + " " + nxt
        if raw.startswith("[") and raw.endswith("]"):
            # Systemd matches section names verbatim without stripping inner whitespace
            # (e.g. `[ Service ]` is an unknown section whose directives systemd ignores).
            current_section = raw[1:-1]
            if not current_section or current_section not in ALLOWED_SYSTEMD_SECTIONS:
                errors.append(
                    f"{layer_name}: unknown or malformed systemd section header "
                    f"[{current_section}] at line {lineno}"
                )
                current_section = ""
                continue
            sections.setdefault(current_section, [])
            continue
        if "=" not in raw:
            errors.append(
                f"{layer_name}: invalid systemd line {lineno} (neither section header nor K=V): "
                f"{raw!r}"
            )
            continue
        if not current_section:
            errors.append(
                f"{layer_name}: directive at line {lineno} appears before any [Section] header"
            )
            continue
        key, val = raw.split("=", 1)
        sections.setdefault(current_section, []).append((key.strip(" \t"), val.strip(" \t")))
    return sections, errors


def _tokenize_systemd_env_value(raw_val: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Tokenize one systemd `Environment=` value supporting spaces and quoted assignments."""
    if raw_val == "":
        return [], []
    try:
        tokens = shlex.split(raw_val, posix=True)
    except ValueError as exc:
        return [], [f"malformed quoting in systemd Environment={raw_val!r}: {exc}"]
    pairs: list[tuple[str, str]] = []
    errors: list[str] = []
    for tok in tokens:
        if "=" not in tok:
            errors.append(f"invalid systemd Environment= assignment without '=': {tok!r}")
            continue
        ek, ev = tok.split("=", 1)
        if not ek:
            errors.append(f"empty key in systemd Environment= assignment: {tok!r}")
            continue
        pairs.append((ek, ev))
    return pairs, errors


def _merge_systemd_service_layers(
    layers: list[tuple[str, bytes]],
    *,
    protected_env_keys: frozenset[str],
    allowed_environment_files: dict[str, frozenset[str]] | None = None,
) -> tuple[dict[str, str], dict[str, str], list[tuple[str, str, str]], list[str]]:
    """Merge unit + drop-in `[Service]` sections in lexical order with real systemd semantics.

    Returns `(directives, env_map, env_history, errors)` where `env_history` records every
    `(layer_name, env_key, env_val)` assignment in application order.
    """
    directives: dict[str, str] = {}
    env_map: dict[str, str] = {}
    env_history: list[tuple[str, str, str]] = []
    pending_unsets: list[tuple[str, str]] = []
    errors: list[str] = []
    allowed_ef = allowed_environment_files or {}
    protected_upper = frozenset(k.upper() for k in protected_env_keys)

    def _validate_env_key(layer_name: str, directive_name: str, key_raw: str) -> bool:
        if "%" in key_raw or not _ENV_KEY_RE.fullmatch(key_raw):
            errors.append(
                f"{layer_name}: specifier or invalid key {key_raw!r} forbidden in {directive_name}="
            )
            return False
        if key_raw.upper() in protected_upper and key_raw not in protected_env_keys:
            errors.append(
                f"{layer_name}: case-variant shadow {key_raw!r} of protected key forbidden "
                f"in {directive_name}="
            )
            return False
        return True

    for layer_name, raw_bytes in layers:
        sections, parse_errs = _parse_systemd_sections(raw_bytes, layer_name)
        errors.extend(parse_errs)
        for key, val in sections.get("Service", []):
            if key == "Environment":
                if val == "":
                    # Bare Environment= resets all prior Environment= assignments in systemd.
                    env_map.clear()
                    env_history.append((layer_name, "<RESET>", ""))
                    continue
                if "\\" in val:
                    errors.append(
                        f"{layer_name}: backslash/C-escape sequence forbidden in "
                        f"Environment={val!r}"
                    )
                    continue
                pairs, tok_errs = _tokenize_systemd_env_value(val)
                for err in tok_errs:
                    errors.append(f"{layer_name}: {err}")
                for ek, ev in pairs:
                    if not _validate_env_key(layer_name, "Environment", ek):
                        continue
                    env_map[ek] = ev
                    env_history.append((layer_name, ek, ev))
            elif key == "UnsetEnvironment":
                if "\\" in val:
                    errors.append(
                        f"{layer_name}: backslash/C-escape sequence forbidden in "
                        f"UnsetEnvironment={val!r}"
                    )
                    continue
                try:
                    unset_tokens = shlex.split(val, posix=True)
                except ValueError as exc:
                    errors.append(f"{layer_name}: malformed UnsetEnvironment={val!r}: {exc}")
                    continue
                if not unset_tokens:
                    # Bare UnsetEnvironment= clears earlier UnsetEnvironment= list in systemd.
                    pending_unsets.clear()
                else:
                    for tok in unset_tokens:
                        ukey = tok.split("=", 1)[0]
                        if not _validate_env_key(layer_name, "UnsetEnvironment", ukey):
                            continue
                        pending_unsets.append((layer_name, ukey))
            elif key == "PassEnvironment":
                if "\\" in val:
                    errors.append(
                        f"{layer_name}: backslash/C-escape sequence forbidden in "
                        f"PassEnvironment={val!r}"
                    )
                    continue
                try:
                    pass_tokens = shlex.split(val, posix=True)
                except ValueError as exc:
                    errors.append(f"{layer_name}: malformed PassEnvironment={val!r}: {exc}")
                    continue
                for pkey in pass_tokens:
                    if not _validate_env_key(layer_name, "PassEnvironment", pkey):
                        continue
                    if pkey in protected_env_keys or pkey.upper() in protected_upper:
                        errors.append(
                            f"{layer_name}: PassEnvironment touches protected key {pkey!r}"
                        )
            elif key == "EnvironmentFile":
                permitted = allowed_ef.get(layer_name, frozenset())
                if val not in permitted:
                    errors.append(
                        f"{layer_name}: unexpected EnvironmentFile={val!r} "
                        "(could override protected runtime invariants)"
                    )
            else:
                directives[key] = val

    # Systemd applies UnsetEnvironment= LAST (after all Environment= drop-in layers).
    for layer_name, ukey in pending_unsets:
        env_map.pop(ukey, None)
        if ukey in protected_env_keys:
            errors.append(
                f"{layer_name}: UnsetEnvironment touches protected key {ukey!r} (applied last)"
            )

    return directives, env_map, env_history, errors


def _detect_mount_fstype(target_path: str, mountinfo_text: str) -> str:
    """Resolve the deepest (and latest shadowed) mount point fstype from Linux mountinfo."""
    norm = re.sub(r"/+", "/", os.path.normpath(target_path))
    best_len = -1
    best_fs = ""
    for line in mountinfo_text.splitlines():
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        lparts = left.split()
        rparts = right.split()
        if len(lparts) < 5 or not rparts:
            continue
        mnt_point = lparts[4].replace("\\040", " ").replace("\\011", "\t").replace("\\134", "\\")
        fstype = rparts[0]
        if (
            norm == mnt_point or norm.startswith(mnt_point.rstrip("/") + "/") or mnt_point == "/"
        ) and len(mnt_point) >= best_len:
            best_len = len(mnt_point)
            best_fs = fstype
    return best_fs or "unknown"


def evaluate_wsl_worker_admission(
    *,
    requested_slots: Any,
    burst_requested: Any,
    available_ram_gib: Any,
    load1: Any,
    paper_services_healthy: Any,
    quota_headroom_pct: Any,
    fable_weekly_pct: Any,
) -> WorkerAdmissionDecision:
    """Enforce MASTER Item 1220 4-default / 6-burst WSL worker admission floors fail-closed."""
    violations: list[str] = []

    if not _is_strict_int(requested_slots):
        violations.append("requested_slots must be an integer (bool rejected)")
        req_slots = 0
    else:
        req_slots = int(requested_slots)
        if req_slots < 1 or req_slots > WSL_WORKER_SLOTS_BURST:
            violations.append(
                f"requested_slots={req_slots} outside Item 1220 bounds "
                f"[1, {WSL_WORKER_SLOTS_BURST}]"
            )

    if not isinstance(burst_requested, bool):
        violations.append("burst_requested must be a boolean")
        burst_flag = False
    else:
        burst_flag = burst_requested

    if not isinstance(paper_services_healthy, bool):
        violations.append("paper_services_healthy must be a boolean")
    elif not paper_services_healthy:
        violations.append("paper_services_healthy is False")

    if not _is_finite_real(available_ram_gib):
        violations.append("available_ram_gib must be a finite number")
    elif float(available_ram_gib) < MIN_AVAILABLE_RAM_GIB:
        violations.append(
            f"available_ram_gib={float(available_ram_gib):.2f} < "
            f"{MIN_AVAILABLE_RAM_GIB:.1f} GiB floor"
        )

    if not _is_finite_real(load1) or float(load1) < 0.0:
        violations.append("load1 must be a finite non-negative number")
    elif float(load1) >= MAX_LOAD1_EXCLUSIVE:
        violations.append(f"load1={float(load1):.2f} >= {MAX_LOAD1_EXCLUSIVE:.1f} ceiling")

    if not _is_finite_real(quota_headroom_pct):
        violations.append("quota_headroom_pct must be a finite number")
    else:
        q_pct = float(quota_headroom_pct)
        if q_pct < 0.0 or q_pct > 100.0:
            violations.append(f"quota_headroom_pct={q_pct:.2f} outside [0, 100]")
        elif q_pct < MIN_QUOTA_HEADROOM_PCT:
            violations.append(
                f"quota_headroom_pct={q_pct:.2f} < {MIN_QUOTA_HEADROOM_PCT:.1f}% floor"
            )

    if not _is_finite_real(fable_weekly_pct):
        violations.append("fable_weekly_pct must be a finite number")
    else:
        f_pct = float(fable_weekly_pct)
        if f_pct < 0.0 or f_pct > 100.0:
            violations.append(f"fable_weekly_pct={f_pct:.2f} outside [0, 100]")
        elif f_pct > MAX_FABLE_WEEKLY_PCT:
            violations.append(
                f"fable_weekly_pct={f_pct:.2f} > {MAX_FABLE_WEEKLY_PCT:.1f}% Fable cap"
            )

    if req_slots > WSL_WORKER_SLOTS_DEFAULT and not burst_flag:
        violations.append(
            f"requested_slots={req_slots} exceeds default cap {WSL_WORKER_SLOTS_DEFAULT} "
            "without explicit burst_requested=True"
        )

    mode = "burst" if burst_flag and req_slots > WSL_WORKER_SLOTS_DEFAULT else "default"
    if violations:
        return WorkerAdmissionDecision(
            admitted=False,
            admitted_slots=0,
            mode=mode,
            violations=tuple(violations),
        )
    return WorkerAdmissionDecision(
        admitted=True,
        admitted_slots=req_slots,
        mode=mode,
        violations=(),
    )


def validate_ext4_tmpdir(
    path: str,
    *,
    platform_name: str | None = None,
    mountinfo_text: str | None = None,
    check_exists: bool = True,
) -> list[str]:
    """Validate that TMPDIR is a clean, non-symlink, non-9p path (and ext4 on Linux)."""
    errors: list[str] = []
    if not isinstance(path, str) or not path:
        return ["TMPDIR must be a non-empty string"]
    if path != path.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        errors.append("TMPDIR contains leading/trailing whitespace or control characters")
    if not path.startswith("/"):
        errors.append(f"TMPDIR must be an absolute path: {path!r}")
    if "/../" in f"{path}/" or path.endswith("/.."):
        errors.append(f"TMPDIR must not contain parent traversal segments: {path!r}")
    collapsed = re.sub(r"/+", "/", path)
    if collapsed == "/mnt" or collapsed.startswith("/mnt/"):
        errors.append(f"TMPDIR must never reside on /mnt/* 9p mount: {path!r}")

    resolved = collapsed
    if check_exists:
        p_obj = Path(path)
        if p_obj.is_symlink():
            errors.append(f"TMPDIR must not be a symlink: {path!r}")
        resolved = re.sub(r"/+", "/", os.path.realpath(path))
        if resolved == "/mnt" or resolved.startswith("/mnt/"):
            errors.append(f"Resolved TMPDIR lands on forbidden /mnt/* 9p mount: {resolved!r}")
        if not p_obj.is_dir():
            errors.append(f"TMPDIR directory does not exist: {path!r}")

    sys_name = platform_name if platform_name is not None else platform.system()
    if sys_name == "Linux":
        mi = mountinfo_text
        if mi is None:
            try:
                mi = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
            except OSError:
                return [*errors, "Unable to read /proc/self/mountinfo to verify ext4 TMPDIR"]
        fstype = _detect_mount_fstype(resolved, mi)
        if fstype != "ext4":
            errors.append(
                f"Linux/WSL TMPDIR '{resolved}' must reside on ext4 (detected fstype={fstype!r})"
            )
    return errors


def validate_loopback_and_mac_broker_ports(
    bindings: list[tuple[str, int]],
    *,
    platform_name: str | None = None,
) -> list[str]:
    """Enforce 127.0.0.1/::1 loopback binding, zero live broker ports, and MAC_BROKER_PORTS=0."""
    errors: list[str] = []
    sys_name = platform_name if platform_name is not None else platform.system()
    for host, port in bindings:
        if not isinstance(host, str) or host not in LOOPBACK_HOSTS:
            errors.append(f"Non-loopback bind host rejected (loopback-only invariant): {host!r}")
        if not _is_strict_int(port) or port < 1 or port > 65535:
            errors.append(f"Invalid TCP port: {port!r}")
            continue
        if port in FORBIDDEN_LIVE_BROKER_PORTS:
            errors.append(f"Forbidden live broker port detected: {port}")
        if sys_name == "Darwin" and port in FORBIDDEN_MAC_BROKER_PORTS:
            errors.append(f"MAC_BROKER_PORTS=0 violated: broker port {port} forbidden on macOS")
    return errors


def validate_wslconfig_ram_hold(
    config_text: str,
    *,
    max_held_gb: int = WSLCONFIG_RAM_HOLD_GB,
    post_close_measurement_verified: bool = False,
    owner_restart_approved: bool = False,
    post_close_windows_free_gib: float | None = None,
) -> list[str]:
    """Verify `.wslconfig` holds VM memory <= 80GB unless measured & owner-approved."""
    errors: list[str] = []
    if "\x00" in config_text:
        return [".wslconfig contains NUL byte"]

    in_wsl2 = False
    seen_wsl2 = False
    memory_values: list[str] = []
    proc_values: list[str] = []

    raw_lines = config_text.splitlines()
    logical_lines: list[tuple[int, str]] = []
    idx = 0
    while idx < len(raw_lines):
        start_no = idx + 1
        cur = raw_lines[idx]
        idx += 1
        while cur.endswith("\\") and idx < len(raw_lines):
            cur = cur[:-1] + raw_lines[idx]
            idx += 1
        logical_lines.append((start_no, cur))

    for lineno, raw_line in logical_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            sec = stripped[1:-1].strip().lower()
            if sec == "wsl2":
                if seen_wsl2:
                    errors.append(f"Duplicate [wsl2] section at line {lineno}")
                seen_wsl2 = True
                in_wsl2 = True
            else:
                in_wsl2 = False
            continue
        if in_wsl2 and "=" in stripped:
            k_raw, v_raw = stripped.split("=", 1)
            key = k_raw.strip().lower()
            val = v_raw.split("#", 1)[0].strip()
            if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                val = val[1:-1].strip()
            if key == "memory":
                memory_values.append(val)
            elif key == "processors":
                proc_values.append(val)

    if not seen_wsl2:
        errors.append(".wslconfig missing [wsl2] section")
        return errors

    if not memory_values:
        errors.append(".wslconfig [wsl2] missing explicit memory= cap")
    elif len(memory_values) > 1:
        errors.append(f".wslconfig [wsl2] has duplicate memory= keys: {memory_values}")
    else:
        mem_bytes = _parse_size_bytes(memory_values[0])
        if mem_bytes is None:
            errors.append(f".wslconfig [wsl2] memory value invalid: {memory_values[0]!r}")
        else:
            max_bytes = Decimal(max_held_gb) * _BYTES_PER_GIB
            max_approved_bytes = Decimal(107) * _BYTES_PER_GIB
            if mem_bytes > max_bytes:
                approved_override = (
                    post_close_measurement_verified is True
                    and owner_restart_approved is True
                    and _is_finite_real(post_close_windows_free_gib)
                    and float(post_close_windows_free_gib or 0.0) >= 24.0
                    and mem_bytes <= max_approved_bytes
                )
                if not approved_override:
                    mem_gib = mem_bytes / _BYTES_PER_GIB
                    errors.append(
                        f".wslconfig memory={memory_values[0]} ({mem_gib:.2f} GiB) exceeds "
                        f"Item 1220 held cap {max_held_gb}GB without post-close Windows RAM "
                        "measurement + explicit owner approval"
                    )

    if len(proc_values) > 1:
        errors.append(f".wslconfig [wsl2] has duplicate processors= keys: {proc_values}")
    elif len(proc_values) == 1:
        if not re.fullmatch(r"[1-9][0-9]{0,2}", proc_values[0]):
            errors.append(f".wslconfig [wsl2] processors invalid: {proc_values[0]!r}")
        else:
            procs = int(proc_values[0])
            if procs < 8 or procs > 64:
                errors.append(f".wslconfig [wsl2] processors={procs} outside expected [8, 64]")

    return errors


def _check_system_slice_protection(
    slice_dropin_dir: Path,
    *,
    required_min_bytes: Decimal | None = None,
    required_low_bytes: Decimal | None = None,
    exclude_unit_name: str = "tier0-paper-farm-execution.service",
) -> list[str]:
    """Verify system.slice.d propagates >= sum of all system.slice MemoryMin/MemoryLow claims."""
    errors: list[str] = []
    if not slice_dropin_dir.is_dir():
        return [
            f"Missing system.slice ancestor protection drop-in directory: {slice_dropin_dir} "
            "(without root-child system.slice MemoryMin/MemoryLow, child protection is inert)"
        ]
    conf_paths = sorted(slice_dropin_dir.glob("*.conf"))
    if not conf_paths:
        return [f"Missing *.conf drop-ins in {slice_dropin_dir}"]

    slice_directives: dict[str, str] = {}
    for p in conf_paths:
        raw = p.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"CRLF forbidden in system.slice.d/{p.name}")
        if b"%h" in raw:
            errors.append(f"System slice drop-in {p.name} must not contain %h")
        if b"/mnt/z" in raw:
            errors.append(f"System slice drop-in {p.name} must not reference /mnt/z")
        sections, parse_errs = _parse_systemd_sections(raw, f"system.slice.d/{p.name}")
        errors.extend(parse_errs)
        for k, v in sections.get("Slice", []):
            slice_directives[k] = v

    cpu_raw = slice_directives.get("CPUWeight", "")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", cpu_raw) or int(cpu_raw) < 400:
        errors.append(
            f"system.slice.d expected CPUWeight>=400 (2:1 advantage over user.slice=200), "
            f"got {cpu_raw!r}"
        )

    s_min = _parse_size_bytes(slice_directives.get("MemoryMin", ""))
    s_low = _parse_size_bytes(slice_directives.get("MemoryLow", ""))
    min_floor = required_min_bytes if required_min_bytes is not None else Decimal(512 * 1024**2)
    low_floor = required_low_bytes if required_low_bytes is not None else Decimal(1024**3)

    # Sum sibling system.slice *.service MemoryMin/MemoryLow claims so siblings cannot dilute
    # tier0-paper-farm-execution.service's proportional kernel effective_protection() share.
    systemd_root = slice_dropin_dir.parent
    for sib in sorted(systemd_root.glob("*.service")):
        if sib.name == exclude_unit_name:
            continue
        sib_layers: list[Path] = [sib]
        sib_d = systemd_root / f"{sib.name}.d"
        if sib_d.is_dir():
            sib_layers.extend(sorted(sib_d.glob("*.conf")))
        sib_directives: dict[str, str] = {}
        for sp in sib_layers:
            sib_secs, _ = _parse_systemd_sections(sp.read_bytes(), sp.name)
            for sk, sv in sib_secs.get("Service", []):
                sib_directives[sk] = sv
        sib_slice = sib_directives.get("Slice", "")
        if sib_slice and sib_slice != "system.slice":
            continue
        if "MemoryMin" in sib_directives:
            sib_min = _parse_size_bytes(sib_directives["MemoryMin"])
            if sib_min is not None:
                min_floor += sib_min
        if "MemoryLow" in sib_directives:
            sib_low = _parse_size_bytes(sib_directives["MemoryLow"])
            if sib_low is not None:
                low_floor += sib_low

    if s_min is None or s_min < min_floor:
        errors.append(
            f"system.slice.d MemoryMin={slice_directives.get('MemoryMin')!r} must be >= "
            f"system.slice total MemoryMin ({int(min_floor // (1024**2))}M) for active floor"
        )
    if s_low is None or s_low < low_floor:
        errors.append(
            f"system.slice.d MemoryLow={slice_directives.get('MemoryLow')!r} must be >= "
            f"system.slice total MemoryLow ({int(low_floor // (1024**2))}M) for active floor"
        )
    if s_min is not None and s_low is not None and s_min > s_low:
        errors.append("system.slice.d MemoryMin must be <= MemoryLow")
    return errors


def _check_user_manager_nofile_dropins(
    user_dropin_dir: Path, *, required_nofile: int = 1048576
) -> list[str]:
    """Verify system user@.service.d raises RLIMIT_NOFILE >= required_nofile for user units."""
    errors: list[str] = []
    if not user_dropin_dir.is_dir():
        return [
            f"Missing system user@.service.d drop-in directory: {user_dropin_dir} "
            "(without raising user manager LimitNOFILE, orca-serve LimitNOFILE is silently clamped)"
        ]
    conf_paths = sorted(user_dropin_dir.glob("*.conf"))
    if not conf_paths:
        return [f"Missing *.conf drop-ins in {user_dropin_dir}"]

    svc_directives: dict[str, str] = {}
    for p in conf_paths:
        raw = p.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"CRLF forbidden in user@.service.d/{p.name}")
        if b"%h" in raw:
            errors.append(f"System drop-in user@.service.d/{p.name} must not contain %h")
        sections, parse_errs = _parse_systemd_sections(raw, f"user@.service.d/{p.name}")
        errors.extend(parse_errs)
        for k, v in sections.get("Service", []):
            svc_directives[k] = v

    nofile_raw = svc_directives.get("LimitNOFILE", "")
    # Systemd supports soft:hard or single integer or "infinity".
    if nofile_raw != "infinity":
        hard_part = nofile_raw.split(":", 1)[-1].strip()
        if not re.fullmatch(r"[1-9][0-9]{0,9}", hard_part) or int(hard_part) < required_nofile:
            errors.append(
                f"user@.service.d expected LimitNOFILE>={required_nofile}, got {nofile_raw!r}"
            )
    return errors


def _check_paper_farm_execution_unit(
    unit_path: Path,
    *,
    system_slice_dropin_dir: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    if not unit_path.is_file():
        return [f"Missing unit: {unit_path}"]

    layers: list[tuple[str, bytes]] = []
    layer_paths: list[Path] = [unit_path]
    dropin_dir = unit_path.parent / f"{unit_path.name}.d"
    if dropin_dir.is_dir():
        layer_paths.extend(sorted(dropin_dir.glob("*.conf")))

    for lp in layer_paths:
        raw = lp.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"CRLF line endings forbidden in {lp.name}")
        if b"%h" in raw:
            errors.append(f"System unit {lp.name} must not contain %h")
        if b"/mnt/z" in raw:
            errors.append(f"System unit {lp.name} must not reference /mnt/z")
        if lp != unit_path:
            drop_secs, _ = _parse_systemd_sections(raw, lp.name)
            for dk, _ in drop_secs.get("Service", []):
                if dk.startswith("Exec"):
                    errors.append(f"Paper drop-in {lp.name} must not override {dk}=")
        layers.append((lp.name, raw))

    svc_dict, env_map, _env_hist, merge_errs = _merge_systemd_service_layers(
        layers,
        protected_env_keys=PAPER_PROTECTED_ENV_KEYS,
    )
    errors.extend(merge_errs)

    unit_slice = svc_dict.get("Slice", "")
    if unit_slice and unit_slice != "system.slice":
        errors.append(
            f"{unit_path.name} Slice={unit_slice!r} moves unit out of system.slice "
            "(breaks preflight_resume.sh cgroup telemetry and system.slice.d ancestor protection)"
        )

    exec_start = svc_dict.get("ExecStart", "")
    if EXPECTED_RISK_SHA256 not in svc_dict.get("ExecStartPre", ""):
        errors.append(f"{unit_path.name} ExecStartPre missing immutable risk.py SHA-256")
    if re.search(r"\bLIVE_EXECUTION_ENABLED\s*=\s*(?!false\b)\S", exec_start, flags=re.IGNORECASE):
        errors.append(f"{unit_path.name} ExecStart must never set LIVE_EXECUTION_ENABLED != false")

    expected_cgroup = {
        "User": "sota",
        "CPUWeight": "500",
        "IOWeight": "1000",
        "MemoryMin": "512M",
        "MemoryLow": "1G",
        "MemoryHigh": "2G",
        "MemoryMax": "4G",
        "CPUQuota": "200%",
    }
    for k, want in expected_cgroup.items():
        if svc_dict.get(k) != want:
            errors.append(f"{unit_path.name} expected {k}={want}, got {svc_dict.get(k)!r}")

    mem_sizes = [
        _parse_size_bytes(svc_dict.get(k, ""))
        for k in ("MemoryMin", "MemoryLow", "MemoryHigh", "MemoryMax")
    ]
    if any(s is None for s in mem_sizes):
        errors.append(f"{unit_path.name} has unparseable Memory* cgroup limits")
    else:
        m_min, m_low, m_high, m_max = mem_sizes
        ordered = (
            m_min is not None
            and m_low is not None
            and m_high is not None
            and m_max is not None
            and m_min <= m_low <= m_high <= m_max
        )
        if not ordered:
            errors.append(
                f"{unit_path.name} MemoryMin <= MemoryLow <= MemoryHigh <= MemoryMax violated"
            )
        slice_dir = (
            system_slice_dropin_dir
            if system_slice_dropin_dir is not None
            else unit_path.parent / "system.slice.d"
        )
        errors.extend(
            _check_system_slice_protection(
                slice_dir,
                required_min_bytes=m_min,
                required_low_bytes=m_low,
            )
        )

    if env_map.get("LIVE_EXECUTION_ENABLED") != "false":
        errors.append(
            f"{unit_path.name} merged LIVE_EXECUTION_ENABLED must be 'false' "
            f"(got {env_map.get('LIVE_EXECUTION_ENABLED')!r})"
        )
    for t_key in PAPER_EXEC_THREAD_KEYS:
        if env_map.get(t_key) != "2":
            errors.append(f"{unit_path.name} must preserve {t_key}=2 (got {env_map.get(t_key)!r})")
        if not re.search(rf"(?:^|\s){re.escape(t_key)}=2(?:\s|$)", exec_start):
            errors.append(f"{unit_path.name} ExecStart must re-export {t_key}=2")
        if re.search(rf"(?:^|\s){re.escape(t_key)}=(?!2(?:\s|$))\S+", exec_start):
            errors.append(f"{unit_path.name} ExecStart overrides {t_key} away from 2")
    return errors


def _check_orca_serve_dropins(
    dropin_dir: Path,
    *,
    user_manager_dropin_dir: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    if not dropin_dir.is_dir():
        return [f"Missing orca-serve drop-in directory: {dropin_dir}"]

    loopback_name = "15-noesis-loopback-16768.conf"
    env_name = "30-tier0-sota-env.conf"
    conf_paths = sorted(dropin_dir.glob("*.conf"))
    conf_names = {p.name for p in conf_paths}
    for req_name in (loopback_name, env_name):
        if req_name not in conf_names:
            errors.append(f"Missing orca-serve drop-in: {dropin_dir / req_name}")
    if errors:
        return errors

    layers: list[tuple[str, bytes]] = []
    for p in conf_paths:
        raw = p.read_bytes()
        if b"\r\n" in raw:
            errors.append(f"CRLF forbidden in {p.name}")
        if b"alpaca-sota-mcp" in raw:
            errors.append(f"{p.name} must purge stale alpaca-sota-mcp/bin")
        if b"noesis/.venv/bin" in raw:
            errors.append(f"{p.name} must not leak prod noesis/.venv/bin in PATH")
        if b"0.0.0.0" in raw:
            errors.append(f"{p.name} must not contain wildcard IPv4 bind")
        if b"/mnt/z" in raw:
            errors.append(f"{p.name} must not reference /mnt/z")
        sections, _ = _parse_systemd_sections(raw, p.name)
        if any(k == "ExecStart" for k, _ in sections.get("Service", [])):
            errors.append(f"{p.name} must not override ExecStart=")
        layers.append((p.name, raw))

    svc_dict, env_map, env_history, merge_errs = _merge_systemd_service_layers(
        layers,
        protected_env_keys=ORCA_PROTECTED_ENV_KEYS,
        allowed_environment_files={
            loopback_name: frozenset({"%h/.config/environment.d/50-tier0-wsl-endpoints.conf"})
        },
    )
    errors.extend(merge_errs)

    for layer_name, ek, _ev in env_history:
        if ek == "<RESET>":
            errors.append(
                f"{layer_name}: bare Environment= reset forbidden (would clear loopback drop-in)"
            )
        elif ek in ORCA_LOOPBACK_KEYS and layer_name != loopback_name:
            errors.append(
                f"{layer_name}: must not override loopback key {ek!r} owned by {loopback_name}"
            )

    bind_host = env_map.get("ORCA_SERVE_BIND", "")
    bind_port_raw = env_map.get("ORCA_SERVE_PORT", "")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", bind_port_raw):
        errors.append(f"orca-serve merged invalid ORCA_SERVE_PORT={bind_port_raw!r}")
    else:
        errors.extend(
            validate_loopback_and_mac_broker_ports(
                [(bind_host, int(bind_port_raw))],
                platform_name="Linux",
            )
        )

    path_val = env_map.get("PATH", "")
    for seg in path_val.split(":"):
        norm_seg = posixpath.normpath(seg) if seg else ""
        if "alpaca-sota-mcp" in norm_seg:
            errors.append(f"orca-serve PATH must purge stale alpaca-sota-mcp segment: {seg!r}")
        if norm_seg.endswith("noesis/.venv/bin") or "/noesis/.venv/bin" in norm_seg:
            errors.append(f"orca-serve PATH must not leak prod noesis/.venv/bin: {seg!r}")

    for k, want in (
        ("MemoryHigh", "56G"),
        ("MemoryMax", "64G"),
        ("LimitNOFILE", "1048576"),
        ("TasksMax", "infinity"),
        ("CacheDirectory", "noesis/tmp"),
        ("CacheDirectoryMode", "0700"),
    ):
        if svc_dict.get(k) != want:
            errors.append(f"orca-serve drop-ins expected {k}={want}, got {svc_dict.get(k)!r}")

    user_mgr_dir = (
        user_manager_dropin_dir
        if user_manager_dropin_dir is not None
        else dropin_dir.parent / "user@.service.d"
    )
    errors.extend(_check_user_manager_nofile_dropins(user_mgr_dir, required_nofile=1048576))

    for k in PRIMARY_NATIVE_THREAD_KEYS:
        if env_map.get(k) != str(MULTI_MODE_PRIMARY_THREADS):
            errors.append(
                f"orca-serve drop-ins expected {k}={MULTI_MODE_PRIMARY_THREADS}, "
                f"got {env_map.get(k)!r}"
            )
    for k in SECONDARY_NATIVE_THREAD_KEYS:
        if env_map.get(k) != str(MULTI_MODE_SECONDARY_THREADS):
            errors.append(
                f"orca-serve drop-ins expected {k}={MULTI_MODE_SECONDARY_THREADS}, "
                f"got {env_map.get(k)!r}"
            )
    for k, want in (
        ("TIER0_COMPUTE_MODE", "multi"),
        ("TIER0_WSL_WORKER_SLOTS_DEFAULT", str(WSL_WORKER_SLOTS_DEFAULT)),
        ("TIER0_WSL_WORKER_SLOTS_BURST", str(WSL_WORKER_SLOTS_BURST)),
        ("TIER0_PYTEST_MAXPROCESSES", str(PYTEST_PARALLEL_MAX_WORKERS)),
        ("TMPDIR", "%h/.cache/noesis/tmp"),
        ("BASH_ENV", "/etc/profile.d/99-tier0-sota-runtime.sh"),
    ):
        if env_map.get(k) != want:
            errors.append(f"orca-serve drop-ins expected {k}={want}, got {env_map.get(k)!r}")
    return errors


def _strip_shell_comments(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )


def _check_profile_and_bootstrap_files(repo_root: Path) -> list[str]:
    errors: list[str] = []
    profile_path = repo_root / "ops" / "profile.d" / "99-tier0-sota-runtime.sh"
    wsl_boot_path = repo_root / "scripts" / "grand_reset" / "01_wsl_bootstrap.sh"
    boot_sh_path = repo_root / "scripts" / "bootstrap_env.sh"
    boot_ps1_path = repo_root / "scripts" / "bootstrap_env.ps1"

    for p in (profile_path, wsl_boot_path, boot_sh_path):
        if not p.is_file():
            errors.append(f"Missing runtime file: {p}")
            return errors
        if b"\r\n" in p.read_bytes():
            errors.append(f"CRLF forbidden in {p}")
    if not boot_ps1_path.is_file():
        errors.append(f"Missing runtime file: {boot_ps1_path}")
        return errors

    profile_code = _strip_shell_comments(profile_path.read_text(encoding="utf-8"))
    for k in PRIMARY_NATIVE_THREAD_KEYS:
        if f'_tier0_clamp_int "${{{k}:-}}" 12 12 16; {k}="$_tier0_val"' not in profile_code:
            errors.append(f"99-tier0-sota-runtime.sh missing 12T multi-mode clamp for {k}")
    for k in SECONDARY_NATIVE_THREAD_KEYS:
        if f'_tier0_clamp_int "${{{k}:-}}" 8 8 16; {k}="$_tier0_val"' not in profile_code:
            errors.append(f"99-tier0-sota-runtime.sh missing 8T multi-mode clamp for {k}")
    for required in (
        'if [ "$_tier0_mode" = "burst" ]; then',
        (
            '_tier0_clamp_int "${TIER0_WSL_WORKER_SLOTS_DEFAULT:-}" 4 4; '
            'TIER0_WSL_WORKER_SLOTS_DEFAULT="$_tier0_val"'
        ),
        (
            '_tier0_clamp_int "${TIER0_WSL_WORKER_SLOTS_BURST:-}" 6 6; '
            'TIER0_WSL_WORKER_SLOTS_BURST="$_tier0_val"'
        ),
        (
            '_tier0_clamp_int "${TIER0_PYTEST_MAXPROCESSES:-}" 8 8 16 24; '
            'TIER0_PYTEST_MAXPROCESSES="$_tier0_val"'
        ),
        '_tier0_default_tmp="$_tier0_home/.cache/noesis/tmp"',
    ):
        if required not in profile_code:
            errors.append(f"99-tier0-sota-runtime.sh missing {required!r}")
    if "alpaca-sota-mcp" in profile_path.read_text(encoding="utf-8"):
        errors.append("99-tier0-sota-runtime.sh must not reference stale alpaca-sota-mcp")

    wsl_txt = wsl_boot_path.read_text(encoding="utf-8")
    if "/mnt/z" in wsl_txt:
        errors.append("01_wsl_bootstrap.sh must not contain /mnt/z")

    # Parse the actual 99-tier0-sota-runtime.conf heredoc (detecting duplicate / overridden keys).
    hd_match = re.search(
        r'cat >"\$ENV_D_TMP" <<EOF\n(.*?)\nEOF',
        wsl_txt,
        flags=re.DOTALL,
    )
    if hd_match is None:
        errors.append("01_wsl_bootstrap.sh missing environment.d heredoc block")
    else:
        env_d_vals: dict[str, str] = {}
        seen_keys: set[str] = set()
        for raw_line in hd_match.group(1).splitlines():
            s = raw_line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            ek, ev = s.split("=", 1)
            if ek in seen_keys:
                errors.append(f"01_wsl_bootstrap.sh environment.d duplicate key: {ek!r}")
            seen_keys.add(ek)
            env_d_vals[ek] = ev
        for k in PRIMARY_NATIVE_THREAD_KEYS:
            if env_d_vals.get(k) != "12":
                errors.append(f"01_wsl_bootstrap.sh environment.d expected {k}=12")
        for k in SECONDARY_NATIVE_THREAD_KEYS:
            if env_d_vals.get(k) != "8":
                errors.append(f"01_wsl_bootstrap.sh environment.d expected {k}=8")
        for k, want in (
            ("TIER0_COMPUTE_MODE", "multi"),
            ("TIER0_WSL_WORKER_SLOTS_DEFAULT", "4"),
            ("TIER0_WSL_WORKER_SLOTS_BURST", "6"),
            ("TIER0_PYTEST_MAXPROCESSES", "8"),
            ("TMPDIR", "${HOME}/.cache/noesis/tmp"),
            ("BASH_ENV", "/etc/profile.d/99-tier0-sota-runtime.sh"),
        ):
            if env_d_vals.get(k) != want:
                errors.append(
                    f"01_wsl_bootstrap.sh environment.d expected {k}={want}, "
                    f"got {env_d_vals.get(k)!r}"
                )

    for bp in (boot_sh_path, boot_ps1_path):
        btxt = bp.read_text(encoding="utf-8")
        for k in SITECUSTOMIZE_PRIMARY_KEYS:
            if f'("{k}", "32" if _burst else "12")' not in btxt:
                errors.append(f"{bp.name} missing 12T sitecustomize default for {k}")

    return errors


def _check_parallel_pytest_helper(script_path: Path) -> list[str]:
    errors: list[str] = []
    if not script_path.is_file():
        return [f"Missing parallel pytest helper: {script_path}"]
    raw = script_path.read_bytes()
    if b"\r\n" in raw:
        errors.append(f"CRLF forbidden in {script_path.name}")
    code = _strip_shell_comments(raw.decode("utf-8"))
    for required in (
        "--dist worksteal",
        "--no-env-file",
        '-c "${REPO_ROOT}/pyproject.toml"',
        '"--rootdir=${REPO_ROOT}"',
        "-p no:xdist",
        "-p no:xdist.looponfail",
        "-p no:cacheprovider",
        'export TZ="UTC"',
        "WORKERS < 4 || WORKERS > 8",
        "unset PYTEST_ADDOPTS PYTEST_PLUGINS UV_ENV_FILE",
        'PYTHON*|COV*) unset "$_env_name" ;;',
        "unset INSPECT_LOG_DIR",
        "after_ddash=1",
        "validate_in_repo_positional_path",
        "ext2/ext3|ext4",
        "test-durations-delta.xml",
        ".test_durations",
        "is_smuggling_option_arg",
        "validate_pytest_token_stream",
    ):
        if required not in code:
            errors.append(f"{script_path.name} missing required guard token {required!r}")
    return errors


def _check_repo_wslconfig_hold(repo_root: Path) -> list[str]:
    errors: list[str] = []
    adr17 = repo_root / "docs" / "adr" / "ADR-0017.md"
    ps1 = repo_root / "scripts" / "grand_reset" / "01_disk_z_and_wsl_setup.ps1"
    bump_rx = re.compile(r"\b107\s*G(?:i?B)?\b", flags=re.IGNORECASE)
    if not adr17.is_file():
        errors.append("Missing docs/adr/ADR-0017.md")
    else:
        adr_txt = adr17.read_text(encoding="utf-8")
        if "80GB" not in adr_txt:
            errors.append("docs/adr/ADR-0017.md missing 80GB .wslconfig hold reference")
        if bump_rx.search(adr_txt):
            errors.append("docs/adr/ADR-0017.md must not silently encode 107 GiB .wslconfig bump")
    if not ps1.is_file():
        errors.append("Missing scripts/grand_reset/01_disk_z_and_wsl_setup.ps1")
    else:
        ps1_txt = ps1.read_text(encoding="utf-8")
        if bump_rx.search(ps1_txt):
            errors.append("01_disk_z_and_wsl_setup.ps1 must not silently hardcode 107 GiB bump")
    return errors


def _probe_local_mac_broker_ports() -> list[str]:
    """Fail-closed system-wide probe confirming zero listening broker ports on macOS."""
    if platform.system() != "Darwin":
        return []
    netstat_bin = shutil.which("netstat")
    if netstat_bin is None:
        return ["netstat unavailable on macOS; cannot verify MAC_BROKER_PORTS=0"]
    proc = subprocess.run(  # noqa: S603
        [netstat_bin, "-anv", "-p", "tcp"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [f"netstat probe failed with rc={proc.returncode}"]
    lines = [line.split() for line in proc.stdout.splitlines() if line.strip()]
    if lines and lines[0][:3] == ["Active", "Internet", "connections"]:
        lines.pop(0)
    header = ["Proto", "Recv-Q", "Send-Q", "Local", "Address", "Foreign", "Address", "(state)"]
    if not lines or lines[0][: len(header)] != header or len(lines) < 2:
        return ["netstat probe missing TCP header or rows"]

    states = {
        "CLOSED",
        "LISTEN",
        "SYN_SENT",
        "SYN_RCVD",
        "ESTABLISHED",
        "CLOSE_WAIT",
        "FIN_WAIT_1",
        "CLOSING",
        "LAST_ACK",
        "FIN_WAIT_2",
        "TIME_WAIT",
    }
    errors: list[str] = []
    for number, parts in enumerate(lines[1:], start=2):
        if (
            len(parts) < 6
            or parts[0] not in {"tcp", "tcp4", "tcp6", "tcp46"}
            or not all(q.isdecimal() for q in parts[1:3])
            or parts[5] not in states
        ):
            return [f"unreadable netstat TCP row {number}"]
        for endpoint in parts[3:5]:
            host, _, port = endpoint.rpartition(".")
            if host != "*":
                try:
                    ipaddress.ip_address(host)
                except ValueError:
                    return [f"unreadable netstat address on row {number}"]
            if port != "*" and not (re.fullmatch(r"[0-9]{1,5}", port) and int(port) <= 65535):
                return [f"unreadable netstat port on row {number}"]
        if parts[5] == "LISTEN":
            local_port = parts[3].rpartition(".")[2]
            if local_port == "*" or int(local_port) == 0:
                return [f"unreadable netstat listener port on row {number}"]
            if int(local_port) in FORBIDDEN_MAC_BROKER_PORTS:
                errors.append(
                    f"MAC_BROKER_PORTS=0 violated: active macOS listener on port {local_port}"
                )
    return errors


def audit_repository(
    repo_root: Path,
    *,
    wslconfig_path: Path | None = None,
    tmpdir_path: str | None = None,
    probe_mac_sockets: bool = False,
) -> ContractAuditResult:
    """Run all Item 1220 static and optional host-file contract checks fail-closed."""
    violations: list[str] = []
    checks: dict[str, bool] = {}

    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest() if risk_path.is_file() else ""
    risk_ok = risk_sha == EXPECTED_RISK_SHA256
    checks["risk_sha256"] = risk_ok
    if not risk_ok:
        violations.append(f"risk.py SHA-256 mismatch: {risk_sha!r} != {EXPECTED_RISK_SHA256!r}")

    unit_errs = _check_paper_farm_execution_unit(
        repo_root / "docker" / "systemd" / "tier0-paper-farm-execution.service"
    )
    checks["paper_farm_execution_service"] = not unit_errs
    violations.extend(unit_errs)

    orca_errs = _check_orca_serve_dropins(repo_root / "docker" / "systemd" / "orca-serve.service.d")
    checks["orca_serve_dropins"] = not orca_errs
    violations.extend(orca_errs)

    prof_errs = _check_profile_and_bootstrap_files(repo_root)
    checks["profile_and_bootstrap_12t"] = not prof_errs
    violations.extend(prof_errs)

    pytest_errs = _check_parallel_pytest_helper(
        repo_root / "scripts" / "run_parallel_pytest_item1220.sh"
    )
    checks["parallel_pytest_helper"] = not pytest_errs
    violations.extend(pytest_errs)

    wsl_hold_errs = _check_repo_wslconfig_hold(repo_root)
    if wslconfig_path is not None:
        if not wslconfig_path.is_file():
            wsl_hold_errs.append(f".wslconfig file not found: {wslconfig_path}")
        else:
            try:
                cfg_bytes = wslconfig_path.read_bytes()
                cfg_text = cfg_bytes.decode("utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                wsl_hold_errs.append(f".wslconfig must be valid UTF-8: {exc}")
            else:
                wsl_hold_errs.extend(validate_wslconfig_ram_hold(cfg_text))
    checks["wslconfig_80gb_hold"] = not wsl_hold_errs
    violations.extend(wsl_hold_errs)

    if tmpdir_path is not None:
        tmp_errs = validate_ext4_tmpdir(tmpdir_path)
        checks["ext4_tmpdir"] = not tmp_errs
        violations.extend(tmp_errs)

    if probe_mac_sockets:
        mac_errs = _probe_local_mac_broker_ports()
        checks["mac_broker_ports_zero"] = not mac_errs
        violations.extend(mac_errs)

    return ContractAuditResult(
        ok=len(violations) == 0,
        risk_sha256=risk_sha,
        wsl_worker_slots_default=WSL_WORKER_SLOTS_DEFAULT,
        wsl_worker_slots_burst=WSL_WORKER_SLOTS_BURST,
        multi_mode_primary_threads=MULTI_MODE_PRIMARY_THREADS,
        wslconfig_ram_hold_gb=WSLCONFIG_RAM_HOLD_GB,
        mac_broker_ports_policy=MAC_BROKER_PORTS_POLICY,
        checks=checks,
        violations=tuple(violations),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Item 1220 60-vCPU workstation & parallel runtime contract fail-closed."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the noesis repository root.",
    )
    parser.add_argument(
        "--wslconfig-path",
        type=Path,
        default=None,
        help="Optional path to a .wslconfig file to validate against the 80GB hold.",
    )
    parser.add_argument(
        "--tmpdir",
        type=str,
        default=None,
        help="Optional TMPDIR path to validate against ext4/non-9p constraints.",
    )
    parser.add_argument(
        "--probe-mac-sockets",
        action="store_true",
        help="On macOS, verify zero listening broker ports (MAC_BROKER_PORTS=0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    result = audit_repository(
        args.repo_root.resolve(),
        wslconfig_path=args.wslconfig_path,
        tmpdir_path=args.tmpdir,
        probe_mac_sockets=args.probe_mac_sockets,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        status = "PASS" if result.ok else "FAIL"
        print(
            f"[ITEM1220-CONTRACT {status}] "
            f"workers={result.wsl_worker_slots_default}/{result.wsl_worker_slots_burst} "
            f"threads={result.multi_mode_primary_threads} "
            f"wsl_hold={result.wslconfig_ram_hold_gb}GB "
            f"mac_broker_ports={result.mac_broker_ports_policy} "
            f"violations={len(result.violations)}"
        )
        for v in result.violations:
            print(f"  - {v}", file=sys.stderr)
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
