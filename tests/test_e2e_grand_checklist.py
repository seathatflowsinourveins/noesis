"""Offline 37-gate verification suite for scripts/grand_reset/verify_e2e_grand_checklist.sh.

Strictly offline, deterministic, zero live broker calls, zero paid API calls, and zero
private operator data. Executes the real, unmodified shell runner against synthetic
3-plane fixtures (Mac, WSL2 via mock SSH, and Windows via real Linux pwsh executing
the decoded PowerShell script bodies against a cmdlet-stub prelude + state.json).

Sanitization scope & limits:
Public-repo sanitization tests enforce structural pattern checks plus AST constant-folding
across the pinned PR file tuple, and optionally check an off-repo local denylist when
``E2E_SANITIZATION_DENYLIST_PATH`` is set (skipped cleanly when unset). Structural guards
cannot enumerate unseen opaque operator strings without an off-repo denylist.
"""

from __future__ import annotations

import ast
import base64
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "grand_reset" / "verify_e2e_grand_checklist.sh"
EXAMPLE_ENV_PATH = REPO_ROOT / "scripts" / "grand_reset" / "e2e_grand_checklist.example.env"
TEST_FILE_PATH = Path(__file__).resolve()
GIT_BIN = shutil.which("git") or "/usr/bin/git"
BASH_BIN = shutil.which("bash") or "/bin/bash"
PYTHON_BIN = sys.executable
SAFE_SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"


def _is_mise_shim_path(path: Path) -> bool:
    parts_lower = tuple(p.lower() for p in path.parts)
    for idx in range(len(parts_lower) - 1):
        if parts_lower[idx] == "mise" and parts_lower[idx + 1] == "shims":
            return True
    return False


PWSH_UNAVAILABLE_MARKER = "real Linux pwsh binary not available"
_PWSH_PROBE_TIMEOUT_S = 30
_PWSH_PROBE_MAX_ATTEMPTS = 2
_PWSH_PROBE_BACKOFF_S = 0.5
_PWSH_PROBE_DIAGNOSTICS_MAX = 32
_PWSH_PROBE_EXCERPT_CHARS = 240
# Bounded record of why the most recent resolution pass rejected each pwsh candidate.
_PWSH_PROBE_DIAGNOSTICS: list[str] = []


def _record_pwsh_probe_diagnostic(message: str) -> None:
    _PWSH_PROBE_DIAGNOSTICS.append(message)
    del _PWSH_PROBE_DIAGNOSTICS[:-_PWSH_PROBE_DIAGNOSTICS_MAX]


def _pwsh_probe_excerpt(raw: str | bytes | None) -> str:
    if raw is None:
        return "<none>"
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    return " ".join(text.split())[-_PWSH_PROBE_EXCERPT_CHARS:] or "<empty>"


def _pwsh_probe_diagnostics_summary() -> str:
    if not _PWSH_PROBE_DIAGNOSTICS:
        return "pwsh probe diagnostics: <none recorded>"
    return "pwsh probe diagnostics:\n" + "\n".join(f"  - {d}" for d in _PWSH_PROBE_DIAGNOSTICS)


def _pwsh_probe_env(probe_home: Path) -> dict[str, str]:
    """Private HOME and XDG state for one probe, with telemetry and the update check off."""
    xdg_dirs = {
        "XDG_CONFIG_HOME": probe_home / "xdg_config",
        "XDG_CACHE_HOME": probe_home / "xdg_cache",
        "XDG_DATA_HOME": probe_home / "xdg_data",
    }
    for xdg_dir in xdg_dirs.values():
        xdg_dir.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": SAFE_SYSTEM_PATH,
        "HOME": str(probe_home),
        "LANG": "C.UTF-8",
        **{name: str(xdg_dir) for name, xdg_dir in xdg_dirs.items()},
        "POWERSHELL_TELEMETRY_OPTOUT": "1",
        "POWERSHELL_UPDATECHECK": "Off",
    }


def _probe_pwsh_candidate(cand_str: str) -> bool:
    """Run one candidate in an isolated HOME; only a timeout earns a second attempt."""
    for attempt in range(1, _PWSH_PROBE_MAX_ATTEMPTS + 1):
        label = f"{cand_str} attempt {attempt}/{_PWSH_PROBE_MAX_ATTEMPTS}"
        try:
            # Workers probing at the same time must never share PowerShell cache state.
            with tempfile.TemporaryDirectory(
                prefix="e2e_pwsh_probe_", ignore_cleanup_errors=True
            ) as probe_home:
                probe = subprocess.run(
                    [cand_str, "-NoProfile", "-NonInteractive", "-Command", "exit 0"],
                    env=_pwsh_probe_env(Path(probe_home)),
                    capture_output=True,
                    text=True,
                    timeout=_PWSH_PROBE_TIMEOUT_S,
                    check=False,
                )
        except subprocess.TimeoutExpired as exc:
            _record_pwsh_probe_diagnostic(
                f"{label}: timed out after {_PWSH_PROBE_TIMEOUT_S}s; "
                f"stderr: {_pwsh_probe_excerpt(exc.stderr)}"
            )
            if attempt < _PWSH_PROBE_MAX_ATTEMPTS:
                time.sleep(_PWSH_PROBE_BACKOFF_S)
            continue
        except (OSError, subprocess.SubprocessError) as exc:
            _record_pwsh_probe_diagnostic(f"{label}: {type(exc).__name__}: {exc}")
            return False
        if probe.returncode == 0:
            return True
        _record_pwsh_probe_diagnostic(
            f"{label}: rc={probe.returncode}; stderr: {_pwsh_probe_excerpt(probe.stderr)}"
        )
        return False
    return False


def _resolve_pwsh_bin() -> str | None:
    """Locate a runnable non-shim Linux pwsh executable without hardcoding host user paths."""
    _PWSH_PROBE_DIAGNOSTICS.clear()
    candidates: list[Path] = []
    env_override = os.environ.get("E2E_PWSH_BIN", "").strip()
    if env_override:
        candidates.append(Path(env_override))

    which_pwsh = shutil.which("pwsh")
    if which_pwsh:
        which_path = Path(which_pwsh)
        if _is_mise_shim_path(which_path):
            mise_bin = shutil.which("mise")
            if mise_bin:
                try:
                    mise_out = subprocess.run(
                        [mise_bin, "which", "pwsh"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    resolved_mise = mise_out.stdout.strip()
                    if mise_out.returncode == 0 and resolved_mise:
                        candidates.append(Path(resolved_mise))
                    else:
                        _record_pwsh_probe_diagnostic(
                            f"mise which pwsh: rc={mise_out.returncode}; "
                            f"stderr: {_pwsh_probe_excerpt(mise_out.stderr)}"
                        )
                except (OSError, subprocess.SubprocessError) as exc:
                    _record_pwsh_probe_diagnostic(f"mise which pwsh: {type(exc).__name__}: {exc}")
        else:
            candidates.append(which_path)

    mise_installs = Path.home() / ".local" / "share" / "mise" / "installs"
    if mise_installs.is_dir():
        for pat in ("aqua-power-shell-power-shell/*/pwsh", "*/pwsh", "*/*/pwsh"):
            candidates.extend(sorted(mise_installs.glob(pat), reverse=True))
    for std_path in (
        Path("/usr/bin/pwsh"),
        Path("/usr/local/bin/pwsh"),
        Path("/opt/microsoft/powershell/7/pwsh"),
    ):
        candidates.append(std_path)

    seen: set[str] = set()
    for cand in candidates:
        if _is_mise_shim_path(cand):
            continue
        if not (cand.is_file() and os.access(cand, os.X_OK)):
            continue
        resolved = cand.resolve()
        if _is_mise_shim_path(resolved):
            continue
        cand_str = str(resolved)
        if cand_str in seen:
            continue
        seen.add(cand_str)
        if _probe_pwsh_candidate(cand_str):
            return cand_str
    if not seen:
        _record_pwsh_probe_diagnostic(
            "no executable non-shim pwsh candidate found "
            "(E2E_PWSH_BIN, PATH, mise installs, standard install paths)"
        )
    return None


PWSH_BIN: str | None = _resolve_pwsh_bin()


def _ensure_pwsh_bin() -> str | None:
    """Return the cached pwsh path, probing again while it is still unresolved.

    Import runs once per xdist worker under full collection load, so a slow first probe
    must not latch ``None`` for the rest of that worker's session.
    """
    global PWSH_BIN
    if PWSH_BIN is None:
        PWSH_BIN = _resolve_pwsh_bin()
    return PWSH_BIN


def _assert_no_pwsh_unavailable(proc: subprocess.CompletedProcess[str]) -> None:
    """Reject a fail-control that only failed because the fixture had no real pwsh."""
    for stream_name, stream in (("stderr", proc.stderr), ("stdout", proc.stdout)):
        assert PWSH_UNAVAILABLE_MARKER not in stream, (
            f"False-green guard: the fixture pwsh.exe reported no real Linux pwsh on "
            f"{stream_name}, so this run exercised no PowerShell gate logic.\n"
            f"{_pwsh_probe_diagnostics_summary()}\n{stream_name}:\n{stream}"
        )


EXPECTED_CANONICAL_GATES: tuple[str, ...] = (
    "mac_prerequisites_and_mirror_spec_sha256",
    "port_6768_open",
    "port_6770_open",
    "port_6771_closed_gated_on_6768_and_6770",
    "mac_broker_ports_zero",
    "mac_tailscale_6768_listener_and_peer",
    "mac_orca_environments_consolidated",
    "orca_status_ready_all_3_planes",
    "noesis_wsl_bots_reachable",
    "noesis_6_ssot_runtimes_via_mac",
    "windows_orca_zero_bots_option_a",
    "single_automation_host_invariant",
    "mac_6_ssot_runtimes",
    "mac_agy_manifest_18_of_18_x2",
    "mac_agy_hygiene_strict",
    "mac_agy_check_sh_15_of_15",
    "mac_ecosystem_head_and_parity",
    "mac_ecosystem_just_doctor",
    "mac_ecosystem_clean_install_layers",
    "mac_direct_sdk_wsl_evidence_and_omniroute_retired",
    "wsl_ssh_2222_connectivity",
    "wsl_to_mac_tailscale_6768_peer_reachable",
    "wsl_l_minus_1_hardware_cpu_ram_tmp_bbr",
    "wsl_l0_ext4_and_remote_doctor_11_of_11",
    "wsl_l0_systemd_orca_serve_supervisor_listeners",
    "wsl_sota_oom_zram_cgroup_and_ollama_caps",
    "wsl_direct_sdk_key_attribution_meter_and_omniroute_retired",
    "wsl_l1_ollama_embedding_only_and_clean_path",
    "wsl_l2_l3_runtimes_wrappers_codex_config",
    "wsl_l8_pinned_security_scanners_and_tools",
    "wsl_l5_plugins_7_of_7_and_zero_excluded",
    "wsl_l7_skills_8_of_8_symlinks_and_memory",
    "wsl_meta_l6_repos_manifest_hygiene_astgrep",
    "wsl_l10_agy_check_sh",
    "windows_phase3b_receipt_display_defender_vhdx",
    "windows_safety_paper_farm_keepup_shares_tailscale",
    "live_smoke_pr237_and_mac_to_6768",
)

SKILL_NAMES: tuple[str, ...] = (
    "orca-cli",
    "orchestration",
    "receiving-code-review",
    "requesting-code-review",
    "security-audit",
    "systematic-debugging",
    "test-driven-development",
    "verification-before-completion",
)

WIN_HOST_SYNTH = "100.64.0.10"
MAC_IP_SYNTH = "100.64.0.20"
STALE_RUNTIME_SYNTH = "00000000-0000-4000-8000-00000000dead"
LIVE_RUNTIME_SYNTH = "00000000-0000-4000-8000-000000001111"
SYNTH_POOL = "SYNTH-WSL-POOL-01"
SYNTH_PROJECT = "noesis"
SYNTH_KEY_ID = "synth-project-key-01"
SYNTH_BATCH_ID = "msgbatch_synth_0000000000000001"
SYNTH_REQUEST_ID = "req_synth_000000000001"
SYNTH_BIFROST_VERSION = "1.9.0-relayfree"
SYNTH_METER_SHA = "a" * 64
SYNTH_GRADE_SHA = "b" * 64
SYNTH_ISSUER_DIGEST = "c" * 64
SYNTH_ORCA_EXE_SHA = "d" * 64
SYNTH_ROLLBACK_SHA = "e" * 64


def _canonical_sha256(obj: dict[str, Any]) -> str:
    body = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _rebind_sha256(doc: dict[str, Any]) -> dict[str, Any]:
    payload = {k: v for k, v in doc.items() if k != "binding_sha256"}
    payload["binding_sha256"] = _canonical_sha256(payload)
    return payload


def _now_iso(offset_seconds: int = 0) -> str:
    dt = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=offset_seconds)
    return dt.isoformat()


def _write_exec(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fp = repo_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8", newline="\n")
        if rel.endswith(".sh"):
            fp.chmod(fp.stat().st_mode | stat.S_IXUSR)
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Synthetic Tester",
        "GIT_AUTHOR_EMAIL": "tester@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic Tester",
        "GIT_COMMITTER_EMAIL": "tester@example.invalid",
    }
    subprocess.run([GIT_BIN, "init", "-q", str(repo_dir)], check=True, env=git_env)
    subprocess.run([GIT_BIN, "-C", str(repo_dir), "add", "."], check=True, env=git_env)
    subprocess.run(
        [GIT_BIN, "-C", str(repo_dir), "commit", "-q", "-m", "synthetic init"],
        check=True,
        env=git_env,
    )
    head = subprocess.run(
        [GIT_BIN, "-C", str(repo_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=git_env,
    )
    return head.stdout.strip()


def _compute_skill_tree_sha(skill_dir: Path) -> str:
    files = sorted(f for f in skill_dir.rglob("*") if f.is_file())
    body = "".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(skill_dir).as_posix()}\n"
        for f in files
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _make_wsl_meter_receipt(
    *,
    batch_id: str = SYNTH_BATCH_ID,
    ended_utc: str | None = None,
    pool: str = SYNTH_POOL,
    meter_sha256: str = SYNTH_METER_SHA,
    grading_artifact_sha256: str = SYNTH_GRADE_SHA,
    request_id: str | None = SYNTH_REQUEST_ID,
    usage_totals: dict[str, int] | None = None,
    metered_usd: str = "0.004200",
    outstanding_usd: str = "0",
    paid_card_usd: str = "0",
    source_commits: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "batch_id": batch_id,
        "ended_utc": ended_utc or _now_iso(-120),
        "operator_record": "synth-rec/0001",
        "pool": pool,
        "model": "claude-synthetic-model",
        "source_commits": source_commits
        if source_commits is not None
        else {SYNTH_PROJECT: "1" * 40, "mac-sota-ecosystem": "2" * 40},
        "meter_sha256": meter_sha256,
        "usage_totals": usage_totals
        if usage_totals is not None
        else {"input": 1200, "output": 110, "write_1h": 0, "write_5m": 0, "read": 0},
        "metered_usd": metered_usd,
        "released_unspent_usd": "0.050000",
        "outstanding_usd": outstanding_usd,
        "paid_card_usd": paid_card_usd,
        "grading_artifact_sha256": grading_artifact_sha256,
    }
    if request_id is not None:
        doc["request_id"] = request_id
    if extra:
        doc.update(extra)
    return doc


def _make_mac_sdk_evidence(
    *,
    issued_at: str | None = None,
    receipt_ended_utc: str | None = None,
    plane: str = "mac",
    issuer_plane: str = "wsl",
    role: str = "coordinator",
    transport_mode: str = "direct_official_sdk",
    auth_mode: str = "api_key_only",
    consumer_relay_enabled: bool = False,
    wsl_retains_banked_keys: bool = True,
    mac_holds_banked_keys: bool = False,
    project_id: str = SYNTH_PROJECT,
    pool: str = SYNTH_POOL,
    key_id: str = SYNTH_KEY_ID,
    issuer_digest: str = SYNTH_ISSUER_DIGEST,
    meter_sha256: str = SYNTH_METER_SHA,
    grading_artifact_sha256: str = SYNTH_GRADE_SHA,
    request_id: str | None = SYNTH_REQUEST_ID,
    metered_usd: str = "0.004200",
    outstanding_usd: str = "0",
    paid_card_usd: str = "0",
    tamper_binding: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "plane": plane,
        "issuer_plane": issuer_plane,
        "role": role,
        "transport_mode": transport_mode,
        "auth_mode": auth_mode,
        "consumer_oauth_relay": consumer_relay_enabled,
        "wsl_retains_banked_keys": wsl_retains_banked_keys,
        "mac_holds_banked_keys": mac_holds_banked_keys,
        "issued_at": issued_at or _now_iso(-60),
        "project_id": project_id,
        "workspace_id": project_id,
        "issuer_digest": issuer_digest,
        "key_attribution": {
            "project_scope": project_id,
            "pool": pool,
            "key_id": key_id,
            "custody_plane": issuer_plane,
        },
        "meter_receipt": _make_wsl_meter_receipt(
            ended_utc=receipt_ended_utc or _now_iso(-120),
            pool=pool,
            meter_sha256=meter_sha256,
            grading_artifact_sha256=grading_artifact_sha256,
            request_id=request_id,
            metered_usd=metered_usd,
            outstanding_usd=outstanding_usd,
            paid_card_usd=paid_card_usd,
        ),
    }
    if request_id is not None:
        payload["request_id"] = request_id
    digest = _canonical_sha256(payload)
    payload["binding_sha256"] = ("f" * 64) if tamper_binding else digest
    return payload


def _make_wsl_attribution_doc(
    *,
    batch_id: str = SYNTH_BATCH_ID,
    issued_at: str | None = None,
    plane: str = "wsl",
    project_id: str = SYNTH_PROJECT,
    pool: str = SYNTH_POOL,
    key_id: str = SYNTH_KEY_ID,
    meter_sha256: str = SYNTH_METER_SHA,
    request_id: str | None = SYNTH_REQUEST_ID,
    consumer_relay_enabled: bool = False,
    tamper_binding: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "batch_id": batch_id,
        "plane": plane,
        "issued_at": issued_at or _now_iso(-60),
        "transport_mode": "direct_official_sdk",
        "auth_mode": "api_key_only",
        "consumer_oauth_relay": consumer_relay_enabled,
        "project_id": project_id,
        "workspace_id": project_id,
        "pool": pool,
        "meter_sha256": meter_sha256,
        "key_attribution": {
            "project_scope": project_id,
            "pool": pool,
            "key_id": key_id,
            "custody_plane": plane,
        },
    }
    if request_id is not None:
        payload["request_id"] = request_id
    digest = _canonical_sha256(payload)
    payload["binding_sha256"] = ("f" * 64) if tamper_binding else digest
    return payload


CURRENT_DOCTOR_CHECK_NAMES: tuple[str, ...] = (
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
)


def _current_doctor_stdout_script() -> str:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for chk in CURRENT_DOCTOR_CHECK_NAMES:
        lines.append(f"printf '[OK]   {chk}: synthetic=ok\\n'")
    lines.append("printf '[VERDICT: PASS] Noesis Remote Doctor (11/11 checks passed)\\n'")
    return "\n".join(lines) + "\n"


def _make_wsl_doctor_receipt(
    *,
    workspace_root: str,
    doctor_path: str,
    mount_fstype: str = "ext4",
    selection_method: str = "repo-remote",
    timestamp_utc: str | None = None,
    passed: int | bool = 11,
    failed: int = 0,
    tamper_digest: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "tier0.noesis-remote-doctor-receipt.v1",
        "verdict": "PASS",
        "passed": passed,
        "failed": failed,
        "timestamp_utc": timestamp_utc or _now_iso(-45),
        "workspace_root": workspace_root,
        "doctor_path": doctor_path,
        "mount_fstype": mount_fstype,
        "selection_method": selection_method,
    }
    if extra:
        payload.update(extra)
    digest = _canonical_sha256(payload)
    payload["receipt_sha256"] = ("0" * 64) if tamper_digest else digest
    return payload


def _default_state() -> dict[str, Any]:
    return {
        # Network ports
        "open_ports": {
            f"{WIN_HOST_SYNTH}:6768": True,
            f"{WIN_HOST_SYNTH}:6770": True,
            f"{WIN_HOST_SYNTH}:2222": True,
        },
        "port_6771_open": False,
        "wsl_to_mac_6768_ok": True,
        # Mac listeners & launchd
        "mac_broker_port_lsof": False,
        "mac_broker_port_netstat": False,
        "mac_serve_running": True,
        "mac_6768_wildcard": False,
        "mac_omniroute_listener": False,
        "mac_omniroute_launchd": False,
        "mac_bifrost_present": False,
        "mac_bifrost_wildcard": False,
        "mac_bifrost_mixed_non_loopback": False,
        "mac_bifrost_version": SYNTH_BIFROST_VERSION,
        "mac_bifrost_version_ok": True,
        "mac_bifrost_models_ok": True,
        "mac_bifrost_relay_http_code": 404,
        # Orca status / bots / automations / runtimes
        "mac_env_has_6771": False,
        "mac_orca_ver": "1.4.288",
        "wsl_orca_ver": "1.4.288",
        "win_orca_ver": "1.4.288",
        "win_app_running": True,
        "wsl_bots": ["BOT-ALPHA", "BOT-BETA", "BOT-GAMMA"],
        "win_local_bot_present": False,
        "win_enabled_auto": False,
        "wsl_enabled_auto_count": 2,
        "mac_wsl_auto_overlap": False,
        "mac_missing_runtime": False,
        "wsl_missing_runtime": False,
        "mac_just_doctor_ok": True,
        # WSL SSH & system state
        "wsl_uname": "Linux",
        "wsl_nproc_all": 16,
        "wsl_nproc": 16,
        "wsl_tmp_pct": 5,
        "wsl_tmp_kb": 4194304,
        "wsl_tcp_cc": "bbr",
        "wsl_qdisc": "fq",
        "wsl_workspaces_fstype": "ext4",
        "wsl_workspaces_source": "/dev/sdc",
        "wsl_mount_table": [],
        "wsl_orca_serve_active": "active",
        "wsl_gui_active": "inactive",
        "wsl_sup_cpu_weight": "500",
        "wsl_ss_has_6768": True,
        "wsl_ss_has_6771": False,
        "wsl_oomd_active": "active",
        "wsl_zram_active": True,
        "wsl_omniroute_listener": False,
        "wsl_omniroute_http": False,
        "wsl_omniroute_unit": False,
        "wsl_systemctl_sys_fail": False,
        "wsl_systemctl_user_fail": False,
        "wsl_optuna_8080_wildcard": False,
        "wsl_bifrost_present": False,
        "wsl_bifrost_wildcard": False,
        "wsl_bifrost_mixed_non_loopback": False,
        "wsl_bifrost_version": SYNTH_BIFROST_VERSION,
        "wsl_bifrost_version_ok": True,
        "wsl_bifrost_models_ok": True,
        "wsl_bifrost_relay_http_code": 404,
        "wsl_ollama_non_embed": False,
        "wsl_ollama_stale_venv": False,
        "wsl_ruff_ver": "0.17.6",
        "wsl_plugin_bad_ver": False,
        "wsl_cbm_ready": True,
        "wsl_xerj_ok": True,
        "wsl_ast_grep_ok": True,
        # Windows 51 receiver controls (evaluated by real Linux pwsh + cmdlet-stub prelude)
        "win_orca_exe_exists": True,
        "win_orca_authenticode": "Valid",
        "win_orca_signer": "CN=SignPath Foundation, O=SignPath Foundation",
        "win_orca_file_ver": "1.4.288",
        "win_orca_exe_sha": SYNTH_ORCA_EXE_SHA,
        "win_rollback_exists": True,
        "win_rollback_sha": SYNTH_ROLLBACK_SHA,
        "win_bots_dir_count": 0,
        "win_orca_proc_count": 1,
        "win_legacy_lnk_present": False,
        "win_defender_missing_vhdx": False,
        "win_orca_env_stale_rt": False,
        "win_orca_env_has_6771": False,
        "win_agy_verify_ok": True,
        "win_prek_ver": "0.5.12",
        "win_scheduled_task_access_denied": False,
        "win_smb_access_denied": False,
        "win_paper_farm_state": "Ready",
        "win_paper_farm_enabled": True,
        "win_resilient_task_present": False,
        "win_resilient_task_query_mode": "not_found",
        "win_keepup_state": "Disabled",
        "win_keepup_enabled": False,
        "win_cutover_state": "Ready",
        "win_cutover_triggers_enabled": 0,
        "win_unprotected_smb": False,
        # Tailscale serve --json
        "ts_serve_json": {
            "TCP": {
                "2222": {"TCPForward": "127.0.0.1:2222"},
                "6768": {"TCPForward": "127.0.0.1:6768"},
            },
            "Web": {
                "example-host.ts.net:3001": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3001"}}}
            },
            "AllowFunnel": None,
        },
        # Gate #37 Live Smoke
        "gh_pr_merged": True,
        "orca_repo_list_ok": True,
    }


class E2EFixtureEnv:
    """Self-contained synthetic 3-plane fixture driving the real bash checklist runner."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.state_path = root / "state.json"
        self.state: dict[str, Any] = _default_state()
        self.mac_bin = root / "mac_bin"
        self.mac_home = root / "mac_home"
        self.wsl_home = root / "wsl_home"
        self.wsl_bin = self.wsl_home / ".local" / "bin"
        self.win_bin = root / "win_bin"
        self.win_interop_root = root / "win_interop_empty"
        self.sysroot = root / "sysroot"
        self.config_path = root / "fixture.env"
        self.config_values: dict[str, str] = {}
        self.env_overrides: dict[str, str] = {}

        self._build_all()

    def save_state(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def make_wsl_receipt(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("meter_sha256", self.meter_sha256)
        kwargs.setdefault("grading_artifact_sha256", self.grade_sha256)
        return _make_wsl_meter_receipt(**kwargs)

    def make_mac_evidence(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("meter_sha256", self.meter_sha256)
        kwargs.setdefault("grading_artifact_sha256", self.grade_sha256)
        return _make_mac_sdk_evidence(**kwargs)

    def make_wsl_attribution(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("meter_sha256", self.meter_sha256)
        return _make_wsl_attribution_doc(**kwargs)

    @staticmethod
    def _write_config_file(path: Path, values: dict[str, str]) -> None:
        lines = [f'{k}="{v}"' for k, v in values.items()]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _build_all(self) -> None:
        self.save_state()
        self.mac_bin.mkdir(parents=True, exist_ok=True)
        self.mac_home.mkdir(parents=True, exist_ok=True)
        self.wsl_bin.mkdir(parents=True, exist_ok=True)
        self.win_bin.mkdir(parents=True, exist_ok=True)
        self.win_interop_root.mkdir(parents=True, exist_ok=True)
        (self.mac_bin / "python3").symlink_to(PYTHON_BIN)
        (self.wsl_bin / "python3").symlink_to(PYTHON_BIN)

        # 1. Mirror spec
        self.mirror_spec = self.mac_home / "mirror-spec.md"
        self.mirror_spec.write_text("# synthetic mirror spec\n", encoding="utf-8")
        mirror_sha = hashlib.sha256(self.mirror_spec.read_bytes()).hexdigest()

        # 2. Mac launchd plist & startup log
        self.mac_plist = (
            self.mac_home / "Library" / "LaunchAgents" / "com.stablyai.orca.serve.plist"
        )
        self.mac_plist.parent.mkdir(parents=True, exist_ok=True)
        self.mac_plist.write_text(
            json.dumps(
                {
                    "Label": "com.stablyai.orca.serve",
                    "ProgramArguments": [
                        "/usr/local/bin/orca",
                        "serve",
                        "--bind",
                        MAC_IP_SYNTH,
                        "--port",
                        "6768",
                        "--refuse-public",
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.mac_serve_log = (
            self.mac_home / "Library" / "Logs" / "Orca" / "com.stablyai.orca.serve.log"
        )
        self.mac_serve_log.parent.mkdir(parents=True, exist_ok=True)
        self.mac_serve_log.write_text(
            f"[serve] Starting Orca serve\n[serve] Listening on ws://{MAC_IP_SYNTH}:6768\n",
            encoding="utf-8",
        )

        # 3. Synthetic git repos (Mac & WSL)
        agy_files = {
            "scripts/verify_manifest.py": "import sys\nprint('18/18 PASS')\nsys.exit(0)\n",
            "scripts/audit_ecosystem_hygiene.py": (
                "import json\n"
                "print(json.dumps({\n"
                "  'summary': {'status': 'PASS', 'incomplete_coverage': False,\n"
                "              'severity_counts': {'HIGH': 0}},\n"
                "  'security_boundary': {'secrets_accessed': False},\n"
                "  'context_manifest_scorecard': {\n"
                "    'global_charter': {'within_45L_1600c': True}\n"
                "  },\n"
                "}))\n"
            ),
            "scripts/check.sh": "#!/usr/bin/env bash\necho '15/15 PASS'\nexit 0\n",
        }
        eco_files = {
            "scripts/sync_mac_manifest.py": "import sys\nsys.exit(0)\n",
            "scripts/check_upstream_drift.py": "import sys\nsys.exit(0)\n",
            "scripts/verify_clean_install_layers.sh": "#!/usr/bin/env bash\nexit 0\n",
        }
        self.mac_agy_repo = self.mac_home / "repos" / "agy-sota-convergence"
        self.mac_eco_repo = self.mac_home / "repos" / "mac-sota-ecosystem"
        self.wsl_agy_repo = self.wsl_home / "repos" / "agy-sota-convergence"
        self.wsl_eco_repo = self.wsl_home / "repos" / "mac-sota-ecosystem"

        agy_sha = _init_git_repo(self.mac_agy_repo, agy_files)
        eco_sha = _init_git_repo(self.mac_eco_repo, eco_files)
        shutil.copytree(self.mac_agy_repo, self.wsl_agy_repo)
        shutil.copytree(self.mac_eco_repo, self.wsl_eco_repo)

        # 4. WSL workspaces/noesis/scripts/remote/noesis_remote_doctor.sh + authenticated receipt
        self.wsl_workspaces = self.wsl_home / "workspaces"
        self.wsl_doctor = (
            self.wsl_workspaces / "noesis" / "scripts" / "remote" / "noesis_remote_doctor.sh"
        )
        _write_exec(self.wsl_doctor, _current_doctor_stdout_script())
        self.wsl_doctor_receipt = self.wsl_home / "remote-doctor-receipt.json"
        self.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(self.wsl_workspaces.resolve()),
                    doctor_path=str(self.wsl_doctor.resolve()),
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

        # 5. WSL ~/.codex/config.toml
        codex_cfg = self.wsl_home / ".codex" / "config.toml"
        codex_cfg.parent.mkdir(parents=True, exist_ok=True)
        codex_cfg.write_text(
            'service_tier = "priority"\n\n'
            "[features]\n"
            "mcp_lazy_stdio_startup = true\n"
            "fast_mode = true\n\n"
            "[agents.reviewer]\n"
            'model = "o3"\n\n'
            "[agents.explorer]\n"
            'model = "o4-mini"\n',
            encoding="utf-8",
        )

        # 6. WSL ~/.agents/skills (8 real dirs + 4 symlinks + empty gemini skill dirs)
        skills_root = self.wsl_home / ".agents" / "skills"
        self.skill_shas: dict[str, str] = {}
        for sk in SKILL_NAMES:
            sd = skills_root / sk
            sd.mkdir(parents=True, exist_ok=True)
            (sd / "SKILL.md").write_text(f"# {sk}\nSynthetic skill body\n", encoding="utf-8")
            self.skill_shas[sk] = _compute_skill_tree_sha(sd)
        for link_rel in (
            ".claude/skills",
            ".codex/skills",
            ".config/opencode/skills",
            ".pi/agent/skills",
        ):
            lp = self.wsl_home / link_rel
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.symlink_to(skills_root)
        (self.wsl_home / ".gemini" / "skills").mkdir(parents=True, exist_ok=True)
        (self.wsl_home / ".gemini" / "antigravity-cli" / "skills").mkdir(
            parents=True, exist_ok=True
        )

        # 7. WSL ~/.gemini/config/plugins (7 valid, 0 excluded)
        for p in (
            "agy-sota-practice",
            "context7",
            "parallel",
            "google-antigravity-sdk",
            "google-developer-knowledge",
            "general-research-rag",
            "chrome-devtools-plugin",
        ):
            (self.wsl_home / ".gemini" / "config" / "plugins" / p).mkdir(
                parents=True, exist_ok=True
            )

        # 8. Sysroot (/proc, /etc, /sys)
        (self.sysroot / "proc" / "self").mkdir(parents=True, exist_ok=True)
        (self.sysroot / "proc" / "4242").mkdir(parents=True, exist_ok=True)
        (self.sysroot / "etc" / "tmpfiles.d").mkdir(parents=True, exist_ok=True)
        (self.sysroot / "etc" / "modules-load.d").mkdir(parents=True, exist_ok=True)
        (self.sysroot / "sys" / "block" / "zram0").mkdir(parents=True, exist_ok=True)

        (self.sysroot / "proc" / "self" / "status").write_text(
            "Name:\tbash\nCpus_allowed_list:\t0-15\n", encoding="utf-8"
        )
        (self.sysroot / "proc" / "4242" / "status").write_text(
            "Name:\torca-ide\nCpus_allowed_list:\t0-15\n", encoding="utf-8"
        )
        orca_env_items = [
            "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1",
            "CLAUDE_CODE_SUBAGENT_MODEL=opus",
            "GIT_TERMINAL_PROMPT=0",
            "ORCA_TERMINAL_MEMORY_MAX=16G",
            "ORCA_TERMINAL_MEMORY_SWAP_MAX=0",
            "PATH=/usr/local/bin:/usr/bin:/bin",
        ]
        (self.sysroot / "proc" / "4242" / "environ").write_bytes(
            ("\x00".join(orca_env_items) + "\x00").encode("utf-8")
        )
        (self.sysroot / "proc" / "meminfo").write_text(
            "MemTotal:       33554432 kB\n", encoding="utf-8"
        )
        (self.sysroot / "etc" / "tmpfiles.d" / "99-tier0-review-tmp.conf").write_text(
            "D /tmp 1777 root root 1d\n", encoding="utf-8"
        )
        (self.sysroot / "etc" / "modules-load.d" / "99-bbr.conf").write_text(
            "tcp_bbr\nsch_fq\n", encoding="utf-8"
        )
        (self.sysroot / "sys" / "block" / "zram0" / "comp_algorithm").write_text(
            "[lzo-rle] zstd\n", encoding="utf-8"
        )

        # 9. Real fixture byte artifacts & evidence files (Gate #20 Mac, Gate #27 WSL, Gate #35)
        self.wsl_meter_path = self.wsl_home / "meter-artifact.jsonl"
        self.wsl_meter_path.write_text(
            '{"event":"meter","batch_id":"'
            + SYNTH_BATCH_ID
            + '","input":1200,"output":110,"metered_usd":"0.004200"}\n',
            encoding="utf-8",
        )
        self.meter_sha256 = hashlib.sha256(self.wsl_meter_path.read_bytes()).hexdigest()

        self.wsl_grade_path = self.wsl_home / "grading-artifact.json"
        self.wsl_grade_path.write_text(
            json.dumps({"grade": "PASS", "batch_id": SYNTH_BATCH_ID}, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.grade_sha256 = hashlib.sha256(self.wsl_grade_path.read_bytes()).hexdigest()

        self.mac_sdk_evidence = self.mac_home / "mac-sdk-evidence.json"
        self.mac_sdk_evidence.write_text(
            json.dumps(self.make_mac_evidence(), indent=2), encoding="utf-8"
        )
        self.mac_forbidden_banked_key = (
            self.mac_home / ".config" / "noesis" / "wsl-banked-keys.json"
        )

        self.wsl_meter_receipt = self.wsl_home / "terminal-grade.json"
        self.wsl_meter_receipt.write_text(
            json.dumps(self.make_wsl_receipt(), indent=2), encoding="utf-8"
        )
        self.wsl_attribution_path = self.wsl_home / "wsl-sdk-attribution.json"
        self.wsl_attribution_path.write_text(
            json.dumps(self.make_wsl_attribution(), indent=2), encoding="utf-8"
        )

        self.win_phase3b_receipt = self.wsl_home / "phase3b-finalize-receipt.json"
        self.win_phase3b_receipt.write_text(
            json.dumps(
                {
                    "ok": True,
                    "status": "passed",
                    "display": "Example Display 4K",
                    "orca_exe": "C:\\Program Files\\Orca\\Orca.exe",
                    "defender_exclusions": [
                        "Z:\\WSL\\Noesis-SOTA\\ext4.vhdx",
                        "Z:\\WSL\\swap\\swap.vhdx",
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 10. Install mock binaries (Mac plane, WSL plane, Windows cmdlet/tool shims)
        self._install_mac_mocks()
        self._install_win_mocks()
        self._install_wsl_mocks()

        # 11. Write fixture config file
        ts_sha = _canonical_sha256(self.state["ts_serve_json"])
        self.config_values = {
            "WIN_HOST": WIN_HOST_SYNTH,
            "WSL_SSH_USER": "operator",
            "WSL_SSH_TARGET": f"operator@{WIN_HOST_SYNTH}",
            "WSL_SSH_PORT": "2222",
            "ORCA_ENV_NOESIS": "noesis",
            "ORCA_ENV_WIN": WIN_HOST_SYNTH,
            "EXPECTED_NOESIS_ENDPOINT": f"ws://{WIN_HOST_SYNTH}:6768",
            "EXPECTED_WIN_ENDPOINT": f"ws://{WIN_HOST_SYNTH}:6770",
            "MAC_TAILSCALE_IPV4": MAC_IP_SYNTH,
            "MAC_ORCA_SERVE_PLIST": str(self.mac_plist),
            "MAC_ORCA_SERVE_LOG": str(self.mac_serve_log),
            "EXPECTED_WSL_BOTS_CSV": "BOT-ALPHA,BOT-BETA,BOT-GAMMA",
            "MAC_AGY_REPO": str(self.mac_agy_repo),
            "MAC_ECO_REPO": str(self.mac_eco_repo),
            "WSL_AGY_REPO": str(self.wsl_agy_repo),
            "WSL_ECO_REPO": str(self.wsl_eco_repo),
            "WSL_WORKSPACES_ROOT": str(self.wsl_workspaces),
            "WSL_REMOTE_DOCTOR_RECEIPT_PATH": str(self.wsl_doctor_receipt),
            "SDK_EVIDENCE_MAX_AGE_SECONDS": "86400",
            "MAX_RECEIPT_AGE_SECONDS": "86400",
            "MIRROR_SPEC_PATH": str(self.mirror_spec),
            "EXPECTED_MIRROR_SPEC_SHA256": mirror_sha,
            "EXPECTED_AGY_HEAD_SHA": agy_sha,
            "EXPECTED_MAC_ECO_HEAD_SHA": eco_sha,
            "MAC_SDK_EVIDENCE_PATH": str(self.mac_sdk_evidence),
            "WSL_SDK_METER_RECEIPT_PATH": str(self.wsl_meter_receipt),
            "WSL_SDK_ATTRIBUTION_PATH": str(self.wsl_attribution_path),
            "WSL_SDK_METER_PATH": str(self.wsl_meter_path),
            "WSL_SDK_GRADE_PATH": str(self.wsl_grade_path),
            "EXPECTED_SDK_PROJECT_ID": SYNTH_PROJECT,
            "EXPECTED_WSL_POOL": SYNTH_POOL,
            "EXPECTED_MAC_KEY_ID": SYNTH_KEY_ID,
            "EXPECTED_WSL_KEY_ID": SYNTH_KEY_ID,
            "EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST": SYNTH_ISSUER_DIGEST,
            "EXPECTED_WSL_METER_SHA256": self.meter_sha256,
            "MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV": str(self.mac_forbidden_banked_key),
            "EXPECTED_WSL_VCPUS": "16",
            "EXPECTED_WSL_CPU_LIST": "0-15",
            "MIN_WSL_MEM_KB": "16777216",
            "EXPECTED_SKILL_SHA_ORCA_CLI": self.skill_shas["orca-cli"],
            "EXPECTED_SKILL_SHA_ORCHESTRATION": self.skill_shas["orchestration"],
            "EXPECTED_SKILL_SHA_RECV_REVIEW": self.skill_shas["receiving-code-review"],
            "EXPECTED_SKILL_SHA_REQ_REVIEW": self.skill_shas["requesting-code-review"],
            "EXPECTED_SKILL_SHA_SEC_AUDIT": self.skill_shas["security-audit"],
            "EXPECTED_SKILL_SHA_SYS_DEBUG": self.skill_shas["systematic-debugging"],
            "EXPECTED_SKILL_SHA_TDD": self.skill_shas["test-driven-development"],
            "EXPECTED_SKILL_SHA_VERIF": self.skill_shas["verification-before-completion"],
            "WIN_INTEROP_ROOT": str(self.win_interop_root),
            "WIN_PHASE3B_RECEIPT_WSL": str(self.win_phase3b_receipt),
            "WIN_ORCA_EXE": "C:\\Program Files\\Orca\\Orca.exe",
            "WIN_ORCA_EXPECTED_SIGNER": "CN=SignPath Foundation",
            "EXPECTED_WIN_ORCA_EXE_SHA256": SYNTH_ORCA_EXE_SHA,
            "WIN_ORCA_ROLLBACK_PATH": "C:\\ProgramData\\Orca-Rollback\\orca-windows-setup.exe",
            "EXPECTED_WIN_ORCA_ROLLBACK_SHA256": SYNTH_ROLLBACK_SHA,
            "WIN_EXPECTED_DISPLAY": "Example Display 4K",
            "WIN_STALE_RUNTIME_ID": STALE_RUNTIME_SYNTH,
            "WIN_PWSH_EXE": str(self.wsl_bin / "pwsh.exe"),
            "WIN_TAILSCALE_EXE": str(self.wsl_bin / "tailscale.exe"),
            "WIN_AGY_REPO": "C:\\Workspaces\\agy-sota-convergence",
            "EXPECTED_WIN_PREK_VER": "0.5.12",
            "WIN_PAPER_FARM_TASK": "\\Noesis Paper Farm Observation",
            "WIN_PAPER_FARM_RESILIENT_TASK": "\\Noesis-Paper-Farm-Observe-Resilient",
            "WIN_KEEPUP_TASK": "\\Noesis Orca Mesh Keep-Up",
            "WIN_CUTOVER_TASK": "\\SOTA-WSL2-Cutover",
            "EXPECTED_TS_SERVE_TCP_COUNT": "2",
            "EXPECTED_TS_SERVE_WEB_COUNT": "1",
            "EXPECTED_TS_SERVE_SHA256": ts_sha,
        }
        self._write_config_file(self.config_path, self.config_values)

    def _install_mac_mocks(self) -> None:
        st = str(self.state_path)
        _write_exec(
            self.mac_bin / "nc",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = [a for a in sys.argv[1:] if not a.startswith("-")]
# skip timeout arg after -w
raw = sys.argv[1:]
cleaned = []
i = 0
while i < len(raw):
    if raw[i] == "-w":
        i += 2
        continue
    if raw[i].startswith("-"):
        i += 1
        continue
    cleaned.append(raw[i])
    i += 1
host, port = cleaned[0], cleaned[1]
if port == "6771":
    if s.get("port_6771_open"):
        print("Connection succeeded")
        sys.exit(0)
    print(f"nc: connectx to {{host}} port 6771 failed: Connection refused", file=sys.stderr)
    sys.exit(1)
if s.get("open_ports", {{}}).get(f"{{host}}:{{port}}", False):
    sys.exit(0)
print(f"nc: connect failed {{host}}:{{port}}: Connection refused", file=sys.stderr)
sys.exit(1)
""",
        )

        _write_exec(
            self.mac_bin / "lsof",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = " ".join(sys.argv[1:])
rows = ["COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME"]
if "-iTCP:6768" in args or "-iTCP " in args or args.endswith("-sTCP:LISTEN"):
    if s.get("mac_6768_wildcard"):
        rows.append("orca 1234 op 10u IPv4 0x1 0t0 TCP *:6768 (LISTEN)")
    else:
        rows.append("orca 1234 op 10u IPv4 0x1 0t0 TCP {MAC_IP_SYNTH}:6768 (LISTEN)")
if "-iTCP:6768" not in args:
    if s.get("mac_broker_port_lsof"):
        rows.append("ibgw 2222 op 11u IPv4 0x2 0t0 TCP 127.0.0.1:4001 (LISTEN)")
    if s.get("mac_omniroute_listener"):
        rows.append("omniroute 3333 op 12u IPv4 0x3 0t0 TCP 127.0.0.1:20128 (LISTEN)")
    if s.get("mac_bifrost_present"):
        addr = "0.0.0.0:8080" if s.get("mac_bifrost_wildcard") else "127.0.0.1:8080"
        rows.append(f"bifrost 4444 op 13u IPv4 0x4 0t0 TCP {{addr}} (LISTEN)")
        if s.get("mac_bifrost_mixed_non_loopback"):
            rows.append("bifrost 4444 op 14u IPv4 0x5 0t0 TCP 192.168.1.50:8080 (LISTEN)")
print("\\n".join(rows))
""",
        )

        _write_exec(
            self.mac_bin / "netstat",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
print("Active Internet connections (including servers)")
print("Proto Recv-Q Send-Q Local Address Foreign Address (state)")
addr6768 = "*.6768" if s.get("mac_6768_wildcard") else "{MAC_IP_SYNTH}.6768"
print(f"tcp4 0 0 {{addr6768}} *.* LISTEN")
if s.get("mac_broker_port_netstat"):
    print("tcp4 0 0 127.0.0.1.7496 *.* LISTEN")
""",
        )

        _write_exec(
            self.mac_bin / "plutil",
            """#!/usr/bin/env python3
import sys
print(open(sys.argv[-1], encoding="utf-8").read())
""",
        )

        _write_exec(
            self.mac_bin / "launchctl",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
if len(sys.argv) >= 2 and sys.argv[1] == "print":
    if s.get("mac_serve_running"):
        print("state = running\\npid = 12345\\n")
        sys.exit(0)
    print("state = not running\\n")
    sys.exit(0)
if len(sys.argv) >= 2 and sys.argv[1] == "list":
    print("PID\\tStatus\\tLabel")
    print("12345\\t0\\tcom.stablyai.orca.serve")
    if s.get("mac_omniroute_launchd"):
        print("22222\\t0\\tcom.example.omniroute")
    sys.exit(0)
sys.exit(0)
""",
        )

        _write_exec(
            self.mac_bin / "ifconfig",
            "#!/usr/bin/env bash\n"
            f"printf 'utun4: flags=8051\\n\\tinet {MAC_IP_SYNTH} --> {MAC_IP_SYNTH} "
            "netmask 0xffffffff\\n'\n",
        )

        _write_exec(
            self.mac_bin / "tailscale",
            f"#!/usr/bin/env bash\necho '{MAC_IP_SYNTH}'\n",
        )

        _write_exec(
            self.mac_bin / "shasum",
            """#!/usr/bin/env python3
import hashlib, sys
path = sys.argv[-1]
print(f"{hashlib.sha256(open(path, 'rb').read()).hexdigest()}  {path}")
""",
        )

        _write_exec(
            self.mac_bin / "curl",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
url = sys.argv[-1]
if ":8080/version" in url:
    if s.get("mac_bifrost_version_ok", True):
        print(json.dumps({{"version": s.get("mac_bifrost_version", {SYNTH_BIFROST_VERSION!r})}}))
        sys.exit(0)
    sys.exit(22)
if ":8080/v1/models" in url:
    if s.get("mac_bifrost_models_ok", True):
        print(json.dumps({{"object": "list", "data": []}}))
        sys.exit(0)
    sys.exit(22)
if ":8080/codex/v1/responses" in url:
    code = int(s.get("mac_bifrost_relay_http_code", 404))
    sys.stdout.write(str(code))
    sys.exit(0)
sys.exit(22)
""",
        )

        _write_exec(
            self.mac_bin / "just",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
sys.exit(0 if s.get("mac_just_doctor_ok", True) else 1)
""",
        )

        _write_exec(
            self.mac_bin / "gh",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
if s.get("gh_pr_merged", True):
    print(json.dumps({{"state": "MERGED", "mergedAt": "2026-12-03T12:00:00Z"}}))
else:
    print(json.dumps({{"state": "OPEN", "mergedAt": None}}))
""",
        )

        _write_exec(
            self.mac_bin / "orca",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = sys.argv[1:]
env_name = "mac"
if "--environment" in args:
    idx = args.index("--environment")
    env_name = args[idx + 1]
    args = args[:idx] + args[idx + 2:]

cmd = " ".join(a for a in args if a != "--json")
if cmd == "environment list":
    noesis_eps = [{{"endpoint": "ws://{WIN_HOST_SYNTH}:6768"}}]
    if s.get("mac_env_has_6771"):
        noesis_eps.append({{"endpoint": "ws://{WIN_HOST_SYNTH}:6771"}})
    print(json.dumps({{
        "ok": True,
        "result": {{
            "environments": [
                {{"name": "noesis", "endpoints": noesis_eps}},
                {{"name": "{WIN_HOST_SYNTH}", "endpoints": [{{"endpoint": "ws://{WIN_HOST_SYNTH}:6770"}}]}},
            ]
        }}
    }}))
elif cmd == "status":
    ver_map = {{
        "mac": s["mac_orca_ver"],
        "noesis": s["wsl_orca_ver"],
    }}
    ver = ver_map.get(env_name, s["win_orca_ver"])
    print(json.dumps({{
        "ok": True,
        "result": {{
            "runtime": {{
                "state": "ready",
                "reachable": True,
                "appVersion": ver,
                "runtimeId": "{LIVE_RUNTIME_SYNTH}",
            }},
            "graph": {{"state": "ready"}},
            "app": {{"running": bool(s.get("win_app_running", True))}},
        }}
    }}))
elif cmd == "bot list":
    if env_name == "{WIN_HOST_SYNTH}":
        bots = [{{"name": b, "server": "noesis", "client": None}} for b in s["wsl_bots"]]
        if s.get("win_local_bot_present"):
            bots.append({{"name": "WIN-ROGUE-BOT", "server": None, "client": None}})
    else:
        bots = [{{"name": b, "server": None, "client": None}} for b in s["wsl_bots"]]
    print(json.dumps({{"ok": True, "result": {{"bots": bots}}}}))
elif cmd == "automations list":
    if env_name == "{WIN_HOST_SYNTH}":
        autos = [{{"id": "win-1", "name": "win-job", "enabled": bool(s.get("win_enabled_auto"))}}]
    elif env_name == "noesis":
        cnt = int(s.get("wsl_enabled_auto_count", 2))
        autos = [
            {{"id": f"wsl-{{i}}", "name": f"wsl-job-{{i}}", "enabled": True}}
            for i in range(cnt)
        ]
    else:
        mac_id = "wsl-0" if s.get("mac_wsl_auto_overlap") else "mac-0"
        autos = [{{"id": mac_id, "name": "mac-job", "enabled": True}}]
    print(json.dumps({{"ok": True, "result": {{"automations": autos, "orphanCount": 0}}}}))
elif cmd == "agent installed":
    agents = ["antigravity", "claude", "claude-agent-teams", "codex", "opencode", "pi"]
    if env_name == "mac" and s.get("mac_missing_runtime"):
        agents = agents[:-1]
    if env_name == "noesis" and s.get("wsl_missing_runtime"):
        agents = agents[:-1]
    print(json.dumps({{"ok": True, "result": {{"agents": [{{"id": a}} for a in agents]}}}}))
elif cmd == "repo list":
    print(json.dumps({{"ok": bool(s.get("orca_repo_list_ok", True)), "result": {{"repos": []}}}}))
else:
    sys.exit(1)
""",
        )

        # Mock ssh: emulates OpenSSH space-joined remote login shell transport (/bin/sh -c)
        _write_exec(
            self.mac_bin / "ssh",
            f"""#!/usr/bin/env python3
import os, subprocess, sys
args = sys.argv[1:]
i = 0
while i < len(args):
    if args[i] in ("-o", "-p"):
        i += 2
        continue
    if args[i].startswith("-"):
        i += 1
        continue
    # target host
    i += 1
    break
remote_cmd = args[i:]
joined_cmd = " ".join(remote_cmd)
env = dict(os.environ)
env["HOME"] = {str(self.wsl_home)!r}
env["PATH"] = {str(self.wsl_bin)!r} + ":{SAFE_SYSTEM_PATH}"
proc = subprocess.run(["/bin/sh", "-c", joined_cmd], env=env)
sys.exit(proc.returncode)
""",
        )

    def _install_win_mocks(self) -> None:
        st = str(self.state_path)
        _write_exec(
            self.win_bin / "orca.exe",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
eps = [{{"endpoint": "ws://{WIN_HOST_SYNTH}:6768"}}]
if s.get("win_orca_env_has_6771"):
    eps.append({{"endpoint": "ws://{WIN_HOST_SYNTH}:6771"}})
rt = {STALE_RUNTIME_SYNTH!r} if s.get("win_orca_env_stale_rt") else {LIVE_RUNTIME_SYNTH!r}
print(json.dumps({{
    "ok": True,
    "result": {{
        "environments": [{{"name": "noesis", "runtimeId": rt, "endpoints": eps}}]
    }}
}}))
""",
        )

        _write_exec(
            self.win_bin / "python",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
if s.get("win_agy_verify_ok", True):
    print("18/18 PASS")
    sys.exit(0)
print("[FAIL] synthetic windows agy verify_manifest failed")
sys.exit(1)
""",
        )

        _write_exec(
            self.win_bin / "prek",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
print("prek " + s.get("win_prek_ver", "0.5.12"))
""",
        )

        _write_exec(
            self.win_bin / "schtasks.exe",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = sys.argv[1:]
tn = ""
for idx, tok in enumerate(args):
    if tok.upper() == "/TN" and idx + 1 < len(args):
        tn = args[idx + 1].lstrip("\\\\")
        break
want_xml = any(a.upper() == "/XML" for a in args)

if "Resilient" in tn:
    res_mode = s.get("win_resilient_task_query_mode", "not_found")
    if s.get("win_resilient_task_present") or res_mode == "exists":
        print(f"TaskName: \\\\{{tn}}")
        print("Status: Ready")
        sys.exit(0)
    if res_mode == "access_denied":
        print("ERROR: Access is denied.", file=sys.stderr)
        sys.exit(1)
    if res_mode == "unavailable":
        print("ERROR: The RPC server is unavailable.", file=sys.stderr)
        sys.exit(1)
    if res_mode == "not_found":
        print("ERROR: The system cannot find the file specified.", file=sys.stderr)
        sys.exit(1)
    print(f"ERROR: Unexpected query mode {{res_mode}}", file=sys.stderr)
    sys.exit(1)

if tn == "Noesis Paper Farm Observation":
    print(f"TaskName: \\\\{{tn}}")
    print(f"Status: {{s.get('win_paper_farm_state', 'Ready')}}")
    sys.exit(0)

if tn == "Noesis Orca Mesh Keep-Up":
    print(f"TaskName: \\\\{{tn}}")
    print(f"Status: {{s.get('win_keepup_state', 'Disabled')}}")
    sys.exit(0)

if tn == "SOTA-WSL2-Cutover":
    if want_xml:
        en_cnt = int(s.get("win_cutover_triggers_enabled", 0))
        trig_xml = "".join(
            "<LogonTrigger><Enabled>true</Enabled></LogonTrigger>" for _ in range(en_cnt)
        )
        if en_cnt == 0:
            trig_xml = "<LogonTrigger><Enabled>false</Enabled></LogonTrigger>"
        print(f"<Task><Triggers>{{trig_xml}}</Triggers></Task>")
        sys.exit(0)
    print(f"TaskName: \\\\{{tn}}")
    print(f"Status: {{s.get('win_cutover_state', 'Ready')}}")
    sys.exit(0)

print("ERROR: The system cannot find the file specified.", file=sys.stderr)
sys.exit(1)
""",
        )

        _write_exec(
            self.win_bin / "net.exe",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
print("Share name   Resource                        Remark")
print("-------------------------------------------------------------------------------")
print("ADMIN$       C:\\\\Windows                      Remote Admin")
print("IPC$                                         Remote IPC")
print("C$           C:\\\\                             Default share")
if s.get("win_unprotected_smb"):
    print("OpenShare    C:\\\\Public                       Synthetic Open Share")
print("The command completed successfully.")
sys.exit(0)
""",
        )

    def _install_wsl_mocks(self) -> None:
        st = str(self.state_path)
        _write_exec(
            self.wsl_bin / "uname",
            f"""#!/usr/bin/env python3
import json
print(json.load(open({st!r})).get("wsl_uname", "Linux"))
""",
        )

        _write_exec(
            self.wsl_bin / "nc",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
sys.exit(0 if s.get("wsl_to_mac_6768_ok", True) else 1)
""",
        )

        _write_exec(
            self.wsl_bin / "nproc",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
print(s["wsl_nproc_all"] if "--all" in sys.argv else s["wsl_nproc"])
""",
        )

        _write_exec(
            self.wsl_bin / "df",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
pct = s.get("wsl_tmp_pct", 5)
kb = s.get("wsl_tmp_kb", 4194304)
print("Filesystem 1024-blocks Used Available Capacity Mounted on")
print(f"tmpfs {{kb}} 1000 4000000 {{pct}}% /tmp")
""",
        )

        _write_exec(
            self.wsl_bin / "sysctl",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
key = sys.argv[-1]
if key == "net.ipv4.tcp_congestion_control":
    print(s.get("wsl_tcp_cc", "bbr"))
elif key == "net.core.default_qdisc":
    print(s.get("wsl_qdisc", "fq"))
else:
    sys.exit(1)
""",
        )

        ws_root_real = str(self.wsl_workspaces.resolve())
        _write_exec(
            self.wsl_bin / "findmnt",
            f"""#!/usr/bin/env python3
import json, os, re, sys

s = json.load(open({st!r}))
args = sys.argv[1:]
cols = ["FSTYPE"]
target = ""
i = 0
while i < len(args):
    tok = args[i]
    if tok in ("-o", "--output") and i + 1 < len(args):
        cols = [c.strip().upper() for c in args[i + 1].split(",") if c.strip()]
        i += 2
        continue
    if tok.startswith("-no") and len(tok) > 3:
        cols = [c.strip().upper() for c in tok[3:].split(",") if c.strip()]
        i += 1
        continue
    if tok == "-no" and i + 1 < len(args):
        cols = [c.strip().upper() for c in args[i + 1].split(",") if c.strip()]
        i += 2
        continue
    if tok in ("-T", "--target") and i + 1 < len(args):
        target = args[i + 1]
        i += 2
        continue
    if tok.startswith("--target="):
        target = tok.split("=", 1)[1]
        i += 1
        continue
    if not tok.startswith("-") and not target:
        target = tok
    i += 1

if not target:
    sys.stderr.write("findmnt: missing target\\n")
    sys.exit(1)

query = os.path.realpath(target) if os.path.exists(target) else os.path.normpath(target)
ws_real = {ws_root_real!r}

best_len = -1
chosen = None
for entry in s.get("wsl_mount_table", []):
    mt = os.path.normpath(str(entry.get("target", "")))
    if not mt:
        continue
    if query == mt or query.startswith(mt.rstrip("/") + "/") or mt == "/":
        if len(mt) > best_len:
            best_len = len(mt)
            chosen = (
                str(entry.get("fstype", "ext4")),
                str(entry.get("source", "/dev/sdc")),
                mt,
            )

if chosen is None:
    if query == ws_real or query.startswith(ws_real.rstrip("/") + "/"):
        chosen = (
            str(s.get("wsl_workspaces_fstype", "ext4")),
            str(s.get("wsl_workspaces_source", "/dev/sdc")),
            "/",
        )
    elif re.match(r"^/mnt/[A-Za-z](?:/|$)", query):
        drive = query.split("/")[2].upper()
        chosen = ("9p", f"{{drive}}:\\\\", f"/mnt/{{drive.lower()}}")
    else:
        chosen = ("ext4", "/dev/sdc", "/")

col_map = {{"FSTYPE": chosen[0], "SOURCE": chosen[1], "TARGET": chosen[2]}}
print(" ".join(col_map.get(c, "") for c in cols))
""",
        )

        _write_exec(
            self.wsl_bin / "systemctl",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = sys.argv[1:]
is_user = "--user" in args
if "is-active" in args:
    print(s.get("wsl_oomd_active", "active"))
    sys.exit(0 if s.get("wsl_oomd_active", "active") == "active" else 3)
if "list-units" in args:
    if is_user and s.get("wsl_systemctl_user_fail"):
        print("Failed to connect to bus: No such file or directory", file=sys.stderr)
        sys.exit(1)
    if (not is_user) and s.get("wsl_systemctl_sys_fail"):
        print("System has not been booted with systemd as init system", file=sys.stderr)
        sys.exit(1)
    if s.get("wsl_omniroute_unit"):
        print("omniroute.service loaded active running Legacy OmniRoute")
    sys.exit(0)
if "cat" in args and "ollama.service" in args:
    if s.get("wsl_ollama_stale_venv"):
        print("Environment=PATH=/opt/example/.venv/bin:/usr/bin")
    else:
        print("Environment=PATH=/usr/local/bin:/usr/bin")
    sys.exit(0)
if "show" in args:
    unit = next((a for a in args if a.endswith(".service")), args[-1])
    value_only = "--value" in args
    if unit == "orca-serve.service":
        props = {{
            "ActiveState": s.get("wsl_orca_serve_active", "active"),
            "MainPID": "4242",
            "LimitNOFILE": "1048576",
            "TasksMax": "infinity",
            "MemoryAccounting": "yes",
            "CPUAccounting": "yes",
            "ManagedOOMPreference": "avoid",
            "Environment": "ORCA_TERMINAL_PROCESS_CEILING=512",
        }}
    elif unit == "orca-wsl-gui.service":
        props = {{"ActiveState": s.get("wsl_gui_active", "inactive"), "UnitFileState": "masked"}}
    elif unit == "tier0-live-supervisor.service":
        props = {{
            "LoadState": "not-found" if is_user else "loaded",
            "ActiveState": "active",
            "CPUWeight": s.get("wsl_sup_cpu_weight", "500"),
            "MemoryMax": "4294967296",
            "OOMScoreAdjust": "-500",
            "MemoryMin": "536870912",
            "MemoryLow": "1073741824",
            "ManagedOOMPreference": "omit",
        }}
    elif unit == "tier0-paper-farm-execution.service":
        props = {{"OOMScoreAdjust": "-500", "ManagedOOMPreference": "omit"}}
    elif unit == "ollama.service":
        props = {{"Environment": "OLLAMA_MAX_LOADED_MODELS=1 LD_LIBRARY_PATH=/usr/lib/wsl/lib"}}
    else:
        props = {{}}
    req_keys = []
    for idx, tok in enumerate(args):
        if tok == "-p" and idx + 1 < len(args):
            req_keys.append(args[idx + 1])
    for k in req_keys:
        if value_only:
            print(props.get(k, ""))
        else:
            print(f"{{k}}={{props.get(k, '')}}")
    sys.exit(0)
sys.exit(0)
""",
        )

        _write_exec(
            self.wsl_bin / "ss",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
print("State  Recv-Q Send-Q Local Address:Port Peer Address:Port")
if s.get("wsl_ss_has_6768", True):
    print("LISTEN 0 128 127.0.0.1:6768 0.0.0.0:*")
if s.get("wsl_ss_has_6771"):
    print("LISTEN 0 128 0.0.0.0:6771 0.0.0.0:*")
if s.get("wsl_optuna_8080_wildcard"):
    print("LISTEN 0 128 0.0.0.0:8080 0.0.0.0:*")
else:
    print("LISTEN 0 128 127.0.0.1:8080 0.0.0.0:*")
if s.get("wsl_omniroute_listener"):
    print("LISTEN 0 128 127.0.0.1:20128 0.0.0.0:*")
if s.get("wsl_bifrost_present"):
    addr = "0.0.0.0:20129" if s.get("wsl_bifrost_wildcard") else "127.0.0.1:20129"
    print(f"LISTEN 0 128 {{addr}} 0.0.0.0:*")
    if s.get("wsl_bifrost_mixed_non_loopback"):
        print("LISTEN 0 128 192.168.1.50:20129 0.0.0.0:*")
""",
        )

        _write_exec(
            self.wsl_bin / "swapon",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
if s.get("wsl_zram_active", True):
    print("/dev/zram0 partition 100")
""",
        )

        _write_exec(
            self.wsl_bin / "curl",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
url = sys.argv[-1]
if ":20129/version" in url:
    if s.get("wsl_bifrost_version_ok", True):
        print(json.dumps({{"version": s.get("wsl_bifrost_version", {SYNTH_BIFROST_VERSION!r})}}))
        sys.exit(0)
    sys.exit(22)
if ":20129/v1/models" in url:
    if s.get("wsl_bifrost_models_ok", True):
        print(json.dumps({{"object": "list", "data": []}}))
        sys.exit(0)
    sys.exit(22)
if ":20129/codex/v1/responses" in url:
    code = int(s.get("wsl_bifrost_relay_http_code", 404))
    sys.stdout.write(str(code))
    sys.exit(0)
if ":20128/v1/models" in url:
    if s.get("wsl_omniroute_http"):
        print(json.dumps({{"object": "list", "data": []}}))
        sys.exit(0)
    sys.exit(7)
sys.exit(7)
""",
        )

        _write_exec(
            self.wsl_bin / "ollama",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
print("NAME ID SIZE MODIFIED")
print("nemotron-3.5-embed:8b-q8_0 abc 8GB 1d")
print("embeddinggemma-2:740m-q8_0 def 1GB 1d")
if s.get("wsl_ollama_non_embed"):
    print("qwen2.5:32b ghi 20GB 1d")
""",
        )

        _write_exec(
            self.wsl_bin / "orca-ide",
            f"""#!/usr/bin/env python3
import json
s = json.load(open({st!r}))
agents = ["antigravity", "claude", "claude-agent-teams", "codex", "opencode", "pi"]
if s.get("wsl_missing_runtime"):
    agents = agents[:-1]
print(json.dumps({{"ok": True, "result": {{"agents": [{{"id": a}} for a in agents]}}}}))
""",
        )

        _write_exec(
            self.wsl_bin / "agy",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = sys.argv[1:]
if args == ["--version"]:
    print("agy 2.0.0")
elif args[:2] == ["acp", "--help"]:
    print("usage: agy acp")
elif args[:2] == ["plugin", "validate"]:
    print(json.dumps({{"findings": []}}))
elif args[:2] == ["plugin", "list"]:
    pv = "9.9.9" if s.get("wsl_plugin_bad_ver") else "3.3.13"
    print(json.dumps([
        {{"name": "agy-sota-practice", "version": pv, "enabled": True}},
        {{"name": "chrome-devtools-plugin", "version": "1.10.1", "enabled": False}},
        {{"name": "context7", "version": "1.0.1", "enabled": True}},
        {{"name": "general-research-rag", "version": "1.0.0", "enabled": False}},
        {{"name": "google-antigravity-sdk", "version": "0.0.9", "enabled": False}},
        {{"name": "google-developer-knowledge", "version": "1.0.4", "enabled": False}},
        {{"name": "parallel", "version": "0.10.1", "enabled": True}},
    ]))
""",
        )

        # L8/L9/L10 pinned tool version shims
        tool_outputs = {
            "osv-scanner": "osv-scanner version: 2.7.1",
            "syft": "syft 1.57.2",
            "trivy": "Version: 0.76.2",
            "ty": "ty 0.0.113",
            "gitleaks": "v8.30.1",
            "zizmor": "zizmor 1.33.1",
            "actionlint": "1.7.12",
            "shellcheck": "ShellCheck\nversion: 0.11.0",
            "prek": "prek 0.5.12",
            "skillevaluator": "skillevaluator 1.2.1",
            "zensical": "zensical 0.1.4",
        }
        for tname, out in tool_outputs.items():
            _write_exec(self.wsl_bin / tname, f"#!/usr/bin/env bash\nprintf '%b\\n' {out!r}\n")

        _write_exec(
            self.wsl_bin / "ruff",
            f"""#!/usr/bin/env python3
import json
print("ruff " + json.load(open({st!r})).get("wsl_ruff_ver", "0.17.6"))
""",
        )

        _write_exec(
            self.wsl_bin / "ast-grep",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
if "--version" in sys.argv:
    print("ast-grep 0.51.3")
    sys.exit(0)
sys.exit(0 if s.get("wsl_ast_grep_ok", True) else 1)
""",
        )

        _write_exec(
            self.wsl_bin / "codebase-memory-mcp",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
args = " ".join(sys.argv[1:])
if "list_projects" in args:
    print(json.dumps({{
        "projects": [{{
            "name": "agy-synth",
            "root_path": {str(self.wsl_agy_repo)!r},
            "nodes": 100,
            "edges": 200,
            "size_bytes": 4096,
        }}]
    }}))
elif "index_status" in args:
    print(json.dumps({{
        "status": "ready" if s.get("wsl_cbm_ready", True) else "indexing",
        "root_path": {str(self.wsl_agy_repo)!r},
        "nodes": 100,
        "edges": 200,
    }}))
""",
        )

        _write_exec(
            self.wsl_bin / "xerj",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
sys.exit(0 if s.get("wsl_xerj_ok", True) else 1)
""",
        )

        _write_exec(
            self.wsl_bin / "tailscale.exe",
            f"""#!/usr/bin/env python3
import json, sys
s = json.load(open({st!r}))
assert sys.argv[1:] == ["serve", "status", "--json"], (
    f"Expected serve status --json, got {{sys.argv[1:]}}"
)
assert sys.stdin.read() == "", "tailscale.exe must not inherit bash -s stdin"
print(json.dumps(s["ts_serve_json"]))
""",
        )

        # Thin pwsh.exe wrapper: decodes UTF-16LE -EncodedCommand and executes the ACTUAL
        # PowerShell script body under real Linux pwsh preceded by a minimal cmdlet-stub
        # prelude backed by state.json (zero mock-verdict logic, zero E2E_GATE reliance).
        # Resolved per fixture build: a slow import-time probe must not latch "no pwsh".
        pwsh_bin_resolved = _ensure_pwsh_bin() or ""
        pwsh_probe_summary = "" if pwsh_bin_resolved else _pwsh_probe_diagnostics_summary()
        win_bin_str = str(self.win_bin)
        state_path_ps = st.replace("'", "''")
        self.pwsh_prelude_path = self.root / "pwsh_prelude.ps1"
        prelude_ps = (
            r"""$script:E2EState = Get-Content -LiteralPath '__STATE_PATH__' -Raw | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $env:USERPROFILE = 'C:\Users\operator' }
if ([string]::IsNullOrWhiteSpace($env:APPDATA)) {
  $env:APPDATA = "$($env:USERPROFILE)\AppData\Roaming"
}
if ([string]::IsNullOrWhiteSpace($env:PUBLIC)) { $env:PUBLIC = 'C:\ProgramData\ExamplePublic' }

function Join-Path {
  [CmdletBinding()]
  param(
    [Parameter(Mandatory = $true, Position = 0)] [string]$Path,
    [Parameter(Position = 1)] [string]$ChildPath = '',
    [Parameter(Position = 2, ValueFromRemainingArguments = $true)]
    [string[]]$AdditionalChildPath
  )
  if ($Path -match '^[A-Za-z]:[\\/]') {
    $parts = @($Path.TrimEnd('\', '/'))
    foreach ($seg in (@($ChildPath) + @($AdditionalChildPath))) {
      if (-not [string]::IsNullOrEmpty($seg)) { $parts += $seg.Trim('\', '/') }
    }
    if ($parts.Count -eq 1 -and $parts[0] -match '^[A-Za-z]:$') { return "$($parts[0])\" }
    return ($parts -join '\')
  }
  if ($AdditionalChildPath) {
    return (
      Microsoft.PowerShell.Management\Join-Path `
        -Path $Path -ChildPath $ChildPath -AdditionalChildPath $AdditionalChildPath
    )
  }
  return (Microsoft.PowerShell.Management\Join-Path -Path $Path -ChildPath $ChildPath)
}

function Test-Path {
  [CmdletBinding()]
  param(
    [Parameter(Position = 0)] [string]$Path,
    [string]$LiteralPath
  )
  $p = if ($LiteralPath) { $LiteralPath } else { $Path }
  if (-not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_EXE) -and $p -eq $env:E2E_WIN_ORCA_EXE) {
    return [bool]$script:E2EState.win_orca_exe_exists
  }
  if (
    -not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_ROLLBACK) -and
    $p -eq $env:E2E_WIN_ORCA_ROLLBACK
  ) {
    return [bool]$script:E2EState.win_rollback_exists
  }
  if ($p -like '*Orca WSL.lnk') {
    return [bool]$script:E2EState.win_legacy_lnk_present
  }
  if ($p -like '*verify_manifest.py') {
    return $true
  }
  if (
    $p -match '(?i)\.orca[\\/]bots' -or (
      -not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_BOTS_DIR) -and
      $p -eq $env:E2E_WIN_ORCA_BOTS_DIR
    )
  ) {
    return $true
  }
  return (Microsoft.PowerShell.Management\Test-Path -LiteralPath $p)
}

function Get-AuthenticodeSignature {
  [CmdletBinding()]
  param([string]$LiteralPath, [string]$FilePath)
  return [pscustomobject]@{
    Status = [string]$script:E2EState.win_orca_authenticode
    SignerCertificate = [pscustomobject]@{ Subject = [string]$script:E2EState.win_orca_signer }
  }
}

function Get-Item {
  [CmdletBinding()]
  param(
    [Parameter(Position = 0)] [string]$Path,
    [string]$LiteralPath
  )
  $p = if ($LiteralPath) { $LiteralPath } else { $Path }
  if (-not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_EXE) -and $p -eq $env:E2E_WIN_ORCA_EXE) {
    $ver = [string]$script:E2EState.win_orca_file_ver
    return [pscustomobject]@{
      VersionInfo = [pscustomobject]@{ ProductVersion = $ver; FileVersion = $ver }
    }
  }
  return (Microsoft.PowerShell.Management\Get-Item -LiteralPath $p)
}

function Get-FileHash {
  [CmdletBinding()]
  param(
    [Parameter(Position = 0)] [string]$Path,
    [string]$LiteralPath,
    [string]$Algorithm = 'SHA256'
  )
  $p = if ($LiteralPath) { $LiteralPath } else { $Path }
  if (-not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_EXE) -and $p -eq $env:E2E_WIN_ORCA_EXE) {
    return [pscustomobject]@{ Hash = [string]$script:E2EState.win_orca_exe_sha }
  }
  if (
    -not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_ROLLBACK) -and
    $p -eq $env:E2E_WIN_ORCA_ROLLBACK
  ) {
    return [pscustomobject]@{ Hash = [string]$script:E2EState.win_rollback_sha }
  }
  return (Microsoft.PowerShell.Utility\Get-FileHash -LiteralPath $p -Algorithm $Algorithm)
}

function Resolve-Path {
  [CmdletBinding()]
  param(
    [Parameter(Position = 0)] [string]$Path,
    [string]$LiteralPath
  )
  $p = if ($LiteralPath) { $LiteralPath } else { $Path }
  if ($p -match '^[A-Za-z]:[\\/]') {
    return [pscustomobject]@{ Path = $p }
  }
  return (Microsoft.PowerShell.Management\Resolve-Path -LiteralPath $p)
}

function Get-ChildItem {
  [CmdletBinding()]
  param(
    [Parameter(Position = 0)] [string]$Path,
    [string]$LiteralPath,
    [switch]$Force
  )
  $p = if ($LiteralPath) { $LiteralPath } else { $Path }
  if (
    $p -match '(?i)\.orca[\\/]bots' -or (
      -not [string]::IsNullOrWhiteSpace($env:E2E_WIN_ORCA_BOTS_DIR) -and
      $p -eq $env:E2E_WIN_ORCA_BOTS_DIR
    )
  ) {
    $cnt = [int]$script:E2EState.win_bots_dir_count
    $items = @()
    for ($i = 0; $i -lt $cnt; $i++) {
      $items += [pscustomobject]@{ Name = "win-local-bot-$i" }
    }
    return $items
  }
  return (Microsoft.PowerShell.Management\Get-ChildItem -LiteralPath $p -Force:$Force)
}

function Get-Process {
  [CmdletBinding()]
  param([string[]]$Name)
  if ($Name -contains 'Orca') {
    $cnt = [int]$script:E2EState.win_orca_proc_count
    $procs = @()
    for ($i = 0; $i -lt $cnt; $i++) {
      $procs += [pscustomobject]@{ Id = 1000 + $i; Name = 'Orca' }
    }
    return $procs
  }
  return @()
}

function Get-MpPreference {
  [CmdletBinding()]
  param()
  if ([bool]$script:E2EState.win_defender_missing_vhdx) {
    return [pscustomobject]@{ ExclusionPath = @($env:E2E_WIN_VHDX_EXT4) }
  }
  return [pscustomobject]@{ ExclusionPath = @($env:E2E_WIN_VHDX_EXT4, $env:E2E_WIN_VHDX_SWAP) }
}

function Get-ScheduledTask {
  [CmdletBinding()]
  param([string]$TaskPath, [string]$TaskName)
  if ([bool]$script:E2EState.win_scheduled_task_access_denied) {
    throw 'Access is denied (0x80070005)'
  }
  $pfName = if ($env:E2E_PAPER_FARM_TASK) { $env:E2E_PAPER_FARM_TASK.TrimStart('\') } else { '' }
  $kuName = if ($env:E2E_KEEPUP_TASK) { $env:E2E_KEEPUP_TASK.TrimStart('\') } else { '' }
  $ctName = if ($env:E2E_CUTOVER_TASK) { $env:E2E_CUTOVER_TASK.TrimStart('\') } else { '' }
  if ($TaskName -eq $pfName) {
    return [pscustomobject]@{
      State = [string]$script:E2EState.win_paper_farm_state
      Settings = [pscustomobject]@{ Enabled = [bool]$script:E2EState.win_paper_farm_enabled }
    }
  }
  if ($TaskName -eq $kuName) {
    return [pscustomobject]@{
      State = [string]$script:E2EState.win_keepup_state
      Settings = [pscustomobject]@{ Enabled = [bool]$script:E2EState.win_keepup_enabled }
    }
  }
  if ($TaskName -eq $ctName) {
    $enCnt = [int]$script:E2EState.win_cutover_triggers_enabled
    $trigs = @()
    for ($i = 0; $i -lt $enCnt; $i++) {
      $trigs += [pscustomobject]@{ Enabled = $true }
    }
    if ($enCnt -eq 0) {
      $trigs += [pscustomobject]@{ Enabled = $false }
    }
    return [pscustomobject]@{
      State = [string]$script:E2EState.win_cutover_state
      Triggers = $trigs
    }
  }
  throw "No MSFT_ScheduledTask objects found with property 'TaskName' equal to '$TaskName'."
}

function Get-SmbShare {
  [CmdletBinding()]
  param()
  if ([bool]$script:E2EState.win_smb_access_denied) {
    throw 'Access is denied (0x80070005)'
  }
  $shares = @(
    [pscustomobject]@{ Name = 'ADMIN$' },
    [pscustomobject]@{ Name = 'IPC$' },
    [pscustomobject]@{ Name = 'C$' }
  )
  if ([bool]$script:E2EState.win_unprotected_smb) {
    $shares += [pscustomobject]@{ Name = 'OpenShare' }
  }
  return $shares
}

function Get-SmbShareAccess {
  [CmdletBinding()]
  param([string]$Name)
  if ($Name -eq 'OpenShare') {
    return @([pscustomobject]@{ AccessControlType = 'Allow'; AccountName = 'Everyone' })
  }
  return @([pscustomobject]@{ AccessControlType = 'Allow'; AccountName = 'BUILTIN\Administrators' })
}
"""
        ).replace("__STATE_PATH__", state_path_ps)
        self.pwsh_prelude_path.write_text(prelude_ps, encoding="utf-8", newline="\n")
        prelude_path_str = str(self.pwsh_prelude_path)
        _write_exec(
            self.wsl_bin / "pwsh.exe",
            f"""#!/usr/bin/env python3
import base64, os, pathlib, subprocess, sys, tempfile

pwsh_bin = {pwsh_bin_resolved!r}
if not pwsh_bin:
    sys.stderr.write("FAIL: real Linux pwsh binary not available for TF-02 PowerShell execution\\n")
    sys.stderr.write({pwsh_probe_summary!r} + "\\n")
    sys.exit(1)

if "-EncodedCommand" not in sys.argv:
    sys.stderr.write("FAIL: pwsh.exe wrapper expected -EncodedCommand\\n")
    sys.exit(2)

b64 = sys.argv[sys.argv.index("-EncodedCommand") + 1]
ps_code = base64.b64decode(b64).decode("utf-16le")
prelude = pathlib.Path({prelude_path_str!r}).read_text(encoding="utf-8")

env = dict(os.environ)
env["PATH"] = {win_bin_str!r} + ":" + env.get("PATH", "")
env["POWERSHELL_TELEMETRY_OPTOUT"] = "1"
env["POWERSHELL_UPDATECHECK"] = "Off"

# HOME and WIN_USERPROFILE_WSL pass through untouched; only the PowerShell XDG state is
# private to this invocation, so parallel xdist runs never contend on a shared cache.
with tempfile.TemporaryDirectory(
    prefix="e2e_pwsh_xdg_", ignore_cleanup_errors=True
) as xdg_root:
    for xdg_name, xdg_sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_DATA_HOME", "data"),
    ):
        xdg_dir = pathlib.Path(xdg_root) / xdg_sub
        xdg_dir.mkdir()
        env[xdg_name] = str(xdg_dir)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".ps1", encoding="utf-8", delete=True
    ) as tmp_ps:
        tmp_ps.write(prelude + "\\n" + ps_code + "\\n")
        tmp_ps.flush()
        proc = subprocess.run(
            [pwsh_bin, "-NoProfile", "-NonInteractive", "-File", tmp_ps.name],
            env=env,
            check=False,
        )
sys.exit(proc.returncode)
""",
        )

    def run(
        self,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        *,
        use_config: bool = True,
        use_sysroot: bool = True,
        fixture_mode: bool = True,
        config_overrides: dict[str, str] | None = None,
        bash_compat: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.save_state()
        cmd = ["/bin/bash"]
        if bash_compat is not None:
            major, minor = _bash_version_tuple()
            if (bash_compat == "compat32" and (major, minor) >= (4, 0)) or (
                bash_compat == "compat42" and (major, minor) >= (4, 3)
            ):
                cmd.extend(["-O", bash_compat])
        cmd.append(str(SCRIPT_PATH))
        if use_config:
            cfg_to_use = self.config_path
            if config_overrides is not None:
                merged = dict(self.config_values)
                merged.update(config_overrides)
                cfg_to_use = self.root / "fixture_override.env"
                self._write_config_file(cfg_to_use, merged)
            cmd.extend(["--config", str(cfg_to_use)])
        if fixture_mode:
            cmd.append("--fixture-mode")
        if use_sysroot:
            cmd.extend(["--fixture-sysroot", str(self.sysroot)])
        if extra_args:
            cmd.extend(extra_args)

        run_env = {
            "PATH": f"{self.mac_bin}:{SAFE_SYSTEM_PATH}",
            "HOME": str(self.mac_home),
            "LANG": "C.UTF-8",
            "WIN_INTEROP_ROOT": str(self.win_interop_root),
        }
        run_env.update(self.env_overrides)
        if extra_env:
            run_env.update(extra_env)

        return subprocess.run(
            cmd,
            cwd=str(self.root),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )

    run_checklist = run


@pytest.fixture
def e2e_env(tmp_path: Path) -> E2EFixtureEnv:
    return E2EFixtureEnv(tmp_path)


# ---------------------------------------------------------------------------
# 1. Static Hygiene, 37-Gate Conservation & Public-Repo Sanitization Tests
# ---------------------------------------------------------------------------
def test_script_syntax_lf_and_shellcheck() -> None:
    raw_bytes = SCRIPT_PATH.read_bytes()
    assert b"\r\n" not in raw_bytes, "verify_e2e_grand_checklist.sh must use LF line endings"
    text = raw_bytes.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")

    bash_proc = subprocess.run(
        ["/bin/bash", "-n", str(SCRIPT_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bash_proc.returncode == 0, bash_proc.stderr or bash_proc.stdout

    sc = shutil.which("shellcheck")
    assert sc is not None, "shellcheck must be installed"
    sc_proc = subprocess.run(
        [sc, str(SCRIPT_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sc_proc.returncode == 0, sc_proc.stderr or sc_proc.stdout


def test_canonical_37_gate_conservation_and_unique_ids() -> None:
    proc = subprocess.run(
        ["/bin/bash", str(SCRIPT_PATH), "--list-gates"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 37, f"Expected exactly 37 canonical gates, got {len(lines)}"

    parsed_nums: list[int] = []
    parsed_ids: list[str] = []
    for ln in lines:
        m = re.fullmatch(r"#(\d{2}) ([a-z0-9_]+)", ln)
        assert m is not None, f"Unexpected --list-gates format: {ln!r}"
        parsed_nums.append(int(m.group(1)))
        parsed_ids.append(m.group(2))

    assert parsed_nums == list(range(1, 38))
    assert len(set(parsed_ids)) == 37
    assert tuple(parsed_ids) == EXPECTED_CANONICAL_GATES
    assert parsed_ids[19] == "mac_direct_sdk_wsl_evidence_and_omniroute_retired"
    assert parsed_ids[26] == "wsl_direct_sdk_key_attribution_meter_and_omniroute_retired"


_SANITIZATION_SCAN_TARGETS: tuple[Path, ...] = (SCRIPT_PATH, EXAMPLE_ENV_PATH, TEST_FILE_PATH)
_SANITIZATION_DENYLIST_ENV_VAR = "E2E_SANITIZATION_DENYLIST_PATH"
_NEGATIVE_CONTROL_HELPER_NAMES: frozenset[str] = frozenset({"_build_negative_control_samples"})

_ALLOWED_SYNTHETIC_CGNAT_IPS: frozenset[str] = frozenset({WIN_HOST_SYNTH, MAC_IP_SYNTH})
_CGNAT_CIDR_NETWORK = "100.64.0.0/10"
_CGNAT_CIDR_BASE = _CGNAT_CIDR_NETWORK.split("/", 1)[0]
_ALLOWED_HOME_PLACEHOLDERS: frozenset[str] = frozenset(
    {"example", "example_user", "operator", "user", "runner", "placeholder"}
)
_ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset({"example.com", "example.invalid"})
_ALLOWED_EXACT_EMAILS: frozenset[str] = frozenset({"12345+bot@users.noreply.github.com"})
_ALLOWED_TAILNET_HOSTS: frozenset[str] = frozenset({"example-host.ts.net", "example.ts.net"})

_CGNAT_IP_RX = re.compile(
    r"(?<![0-9.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\."
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![0-9])"
)
_HOME_PATH_RX = re.compile(
    r"(?:/[Uu]sers/|/home/|/mnt/[A-Za-z]/[Uu]sers/|[A-Za-z]:[/\\]+[Uu]sers[/\\]+)([A-Za-z0-9._-]+)"
)
_HEX_DIGEST_RX = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{64}|[0-9A-Fa-f]{40})(?![0-9A-Fa-f])")
_UUID_LITERAL_RX = re.compile(
    r"(?<![0-9A-Fa-f])"
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
    r"(?![0-9A-Fa-f])"
)
_SECRET_LITERAL_RX = re.compile(
    r"(?:"
    r"sk-(?:ant|proj|live|test)-[A-Za-z0-9_-]{12,}"
    r"|AIzaSy[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]{16,}-----END"
    r")"
)
_MSGBATCH_TOKEN_RX = re.compile(r"\bmsgbatch[_-]([A-Za-z0-9_-]{4,})\b", re.IGNORECASE)
_EMAIL_RX = re.compile(r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SSH_USER_IP_RX = re.compile(r"(?<![A-Za-z0-9._-])([A-Za-z0-9._-]+)@(\d{1,3}(?:\.\d{1,3}){3})\b")
_TAILNET_HOST_RX = re.compile(r"\b([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.ts\.net)\b", re.IGNORECASE)


def _is_synthetic_hex_digest(digest: str) -> bool:
    low = digest.lower()
    if len(set(low)) == 1:
        return True
    leading_zeros = len(low) - len(low.lstrip("0"))
    if leading_zeros >= len(low) - 4:
        return True
    for motif in ("deadbeef", "0123456789abcdef", "01234567", "abcdef", "cafe", "babe"):
        repeated = (motif * (len(low) // len(motif) + 1))[: len(low)]
        if low == repeated:
            return True
    return False


def _is_synthetic_uuid(val: str) -> bool:
    low = val.lower()
    if re.fullmatch(r"00000000-0000-[0-9a-f]000-[0-9a-f]000-00000000[0-9a-f]{4}", low):
        return True
    parts = low.split("-")
    return all(len(set(part)) == 1 for part in parts)


def _is_synthetic_msgbatch(payload: str) -> bool:
    low = payload.lower()
    return low.startswith(
        ("synth_", "synth-", "example_", "example-", "placeholder_", "dummy_", "test_")
    )


def _excluded_function_line_ranges(
    py_source: str,
    skip_fn_names: frozenset[str],
    *,
    source_name: str,
) -> tuple[tuple[int, int], ...]:
    tree = ast.parse(py_source, filename=source_name)
    ranges: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in skip_fn_names:
            assert node.end_lineno is not None, f"Missing end_lineno for {node.name}"
            ranges.append((node.lineno, node.end_lineno))
    return tuple(sorted(ranges))


def _find_private_data_violations(
    text: str,
    *,
    source_name: str,
    skip_line_ranges: tuple[tuple[int, int], ...] = (),
) -> list[str]:
    violations: list[str] = []

    def _is_skipped(lineno: int) -> bool:
        return any(lo <= lineno <= hi for lo, hi in skip_line_ranges)

    for m in _SECRET_LITERAL_RX.finditer(text):
        lineno = text.count("\n", 0, m.start()) + 1
        if _is_skipped(lineno):
            continue
        violations.append(f"{source_name}:{lineno}: [secret_literal] secret-like literal detected")

    for lineno, line in enumerate(text.splitlines(), start=1):
        if _is_skipped(lineno):
            continue
        for m in _CGNAT_IP_RX.finditer(line):
            ip = m.group(0)
            is_cidr_range = ip == _CGNAT_CIDR_BASE and line[m.end() : m.end() + 3] == "/10"
            if not is_cidr_range and ip not in _ALLOWED_SYNTHETIC_CGNAT_IPS:
                violations.append(
                    f"{source_name}:{lineno}: [cgnat_ip] non-allowlisted Tailscale CGNAT IPv4"
                )

        for m in _HOME_PATH_RX.finditer(line):
            user_seg = m.group(1)
            if user_seg.lower() not in _ALLOWED_HOME_PLACEHOLDERS:
                violations.append(
                    f"{source_name}:{lineno}: [home_path] non-placeholder user home directory"
                )

        for m in _HEX_DIGEST_RX.finditer(line):
            if not _is_synthetic_hex_digest(m.group(0)):
                violations.append(
                    f"{source_name}:{lineno}: [hex_digest] non-synthetic "
                    f"{len(m.group(0))}-hex digest literal"
                )

        for m in _UUID_LITERAL_RX.finditer(line):
            if not _is_synthetic_uuid(m.group(0)):
                violations.append(
                    f"{source_name}:{lineno}: [uuid_literal] non-synthetic UUID literal"
                )

        for m in _MSGBATCH_TOKEN_RX.finditer(line):
            if not _is_synthetic_msgbatch(m.group(1)):
                violations.append(
                    f"{source_name}:{lineno}: [batch_token] non-synthetic msgbatch_ identifier"
                )

        for m in _EMAIL_RX.finditer(line):
            full_email = f"{m.group(1)}@{m.group(2)}".lower()
            domain = m.group(2).lower()
            if full_email not in _ALLOWED_EXACT_EMAILS and domain not in _ALLOWED_EMAIL_DOMAINS:
                violations.append(
                    f"{source_name}:{lineno}: [private_email] non-placeholder email address"
                )

        for m in _SSH_USER_IP_RX.finditer(line):
            user_seg = m.group(1).lower()
            if user_seg not in _ALLOWED_HOME_PLACEHOLDERS:
                violations.append(
                    f"{source_name}:{lineno}: [ssh_user_target] non-placeholder SSH user@IP target"
                )

        for m in _TAILNET_HOST_RX.finditer(line):
            host = m.group(1).lower()
            if host not in _ALLOWED_TAILNET_HOSTS:
                violations.append(
                    f"{source_name}:{lineno}: [tailnet_host] non-placeholder .ts.net hostname"
                )

    return violations


def _fold_const_str_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_const_str_expr(node.left)
        right = _fold_const_str_expr(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and not node.keywords
    ):
        sep = _fold_const_str_expr(node.func.value)
        seq = node.args[0]
        if sep is not None and isinstance(seq, (ast.List, ast.Tuple)):
            parts: list[str] = []
            for elt in seq.elts:
                folded = _fold_const_str_expr(elt)
                if folded is None:
                    return None
                parts.append(folded)
            return sep.join(parts)
        return None
    if isinstance(node, ast.JoinedStr):
        jparts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                jparts.append(val.value)
            elif (
                isinstance(val, ast.FormattedValue)
                and val.conversion == -1
                and val.format_spec is None
            ):
                folded = _fold_const_str_expr(val.value)
                if folded is None:
                    return None
                jparts.append(folded)
            else:
                return None
        return "".join(jparts)
    return None


def _find_ast_folded_private_data_violations(
    py_source: str,
    *,
    source_name: str,
    skip_fn_names: frozenset[str] = _NEGATIVE_CONTROL_HELPER_NAMES,
) -> list[str]:
    """Fold constant string expressions in Python AST and run structural checks.

    Catches split-string evasion via BinOp(Add), sep.join([...]), and constant
    f-strings everywhere outside explicitly allowlisted negative-control helpers.
    """
    tree = ast.parse(py_source, filename=source_name)
    violations: list[str] = []
    seen: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in skip_fn_names:
            return
        if isinstance(node, (ast.BinOp, ast.Call, ast.JoinedStr)):
            folded = _fold_const_str_expr(node)
            if folded is not None:
                lineno = getattr(node, "lineno", 0)
                for hit in _find_private_data_violations(
                    folded, source_name=f"{source_name}:ast-line-{lineno}"
                ):
                    if hit not in seen:
                        seen.add(hit)
                        violations.append(hit)
                return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return violations


def _find_off_repo_denylist_violations(
    targets: tuple[Path, ...],
    denylist_path: Path,
) -> list[str]:
    """Scan targets against an optional off-repo newline-delimited denylist file."""
    terms = [
        ln.strip()
        for ln in denylist_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    violations: list[str] = []
    for target in targets:
        low_text = target.read_text(encoding="utf-8").lower()
        for idx, term in enumerate(terms, start=1):
            if term.lower() in low_text:
                violations.append(
                    f"{target.name}: [off_repo_denylist] matched denylist entry #{idx}"
                )
    return violations


def _build_negative_control_samples() -> dict[str, str]:
    """Explicitly isolated synthetic-reject sample generator for negative-control tests.

    All synthetic-reject split-string samples (including unmistakable synthetic CGNAT IP
    100.127.0.254 and synthetic secret-shaped tokens for Gate #20/#27 fail controls) live
    solely in this audited helper so AST constant-folding fails closed everywhere else.
    """
    synthetic_reject_cgnat_ip = ".".join(("100", "127", "0", "254"))
    bad_sha256 = hashlib.sha256(b"negative-control-sha256").hexdigest()
    bad_sha1 = hashlib.sha256(b"negative-control-sha1").hexdigest()[:40]
    uuid_seed = hashlib.sha256(b"negative-control-uuid").hexdigest()
    bad_uuid = (
        f"{uuid_seed[0:8]}-{uuid_seed[8:12]}-4{uuid_seed[13:16]}"
        f"-a{uuid_seed[17:20]}-{uuid_seed[20:32]}"
    )
    return {
        "cgnat_ip": synthetic_reject_cgnat_ip,
        "cgnat_addr_port": f"{synthetic_reject_cgnat_ip}.6768",
        "mac_home": "/".join(("", "Users", "realacct", "repo")),
        "linux_home": "/".join(("", "home", "realacct", "work")),
        "win_home_single": "\\".join(("C:", "Users", "realacct", "repo")),
        "win_home_doubled": "\\\\".join(("C:", "Users", "realacct", "repo")),
        "sha256": bad_sha256,
        "sha1": bad_sha1,
        "uuid": bad_uuid,
        "msgbatch": "msgbatch_" + "01AbCdEfGhIjKlMnOpQr",
        "msgbatch_synth_upper": "MSGBATCH_" + "01AbCdEfGhIjKlMnOpQr",
        "msgbatch_synth_hyphen": "msgbatch-" + "01AbCdEfGhIjKlMnOpQr",
        "api_key": "sk-" + "ant-" + "api03_ABCDEFGHIJKLMNOP123456",
        "raw_secret_mac": "sk-" + "ant-" + "syntheticsecretvalue12345",
        "raw_secret_wsl": "sk-" + "proj-" + "syntheticsecret12345",
        "email": "alice" + "@" + "corp-private.org",
        "noreply_email": "98765432+realhandle" + "@" + "users.noreply.github.com",
        "ssh_target": "realacct" + "@" + WIN_HOST_SYNTH,
        "tailnet_host": "private-node" + ".ts.net",
    }


def test_public_repo_sanitization_structural_guards() -> None:
    """Enforce structural private-data pattern checks and AST constant-folding on PR files.

    Scope & limits:
    - Enforces structural regex checks across the pinned ``_SANITIZATION_SCAN_TARGETS`` tuple
      (``SCRIPT_PATH``, ``EXAMPLE_ENV_PATH``, ``TEST_FILE_PATH``) so dropping self-scan fails CI.
    - Parses ``TEST_FILE_PATH`` with ``ast.parse`` and folds constant ``BinOp(Add)``,
      ``sep.join([...])``, and constant f-strings outside ``_build_negative_control_samples``
      so split-string evasion fails closed.
    - When ``E2E_SANITIZATION_DENYLIST_PATH`` points to an off-repo local denylist file, also
      enforces literal denylist checks across all targets (skipped cleanly when unset).
    - Structural guards alone cannot enumerate unseen opaque operator strings without an
      off-repo denylist.
    """
    assert _SANITIZATION_SCAN_TARGETS == (SCRIPT_PATH, EXAMPLE_ENV_PATH, TEST_FILE_PATH)
    assert TEST_FILE_PATH in _SANITIZATION_SCAN_TARGETS

    for target in _SANITIZATION_SCAN_TARGETS:
        assert target.is_file(), f"Missing tracked file: {target}"
        txt = target.read_text(encoding="utf-8")
        skip_ranges: tuple[tuple[int, int], ...] = ()
        if target == TEST_FILE_PATH:
            skip_ranges = _excluded_function_line_ranges(
                txt,
                _NEGATIVE_CONTROL_HELPER_NAMES,
                source_name=target.name,
            )
            assert len(skip_ranges) == len(_NEGATIVE_CONTROL_HELPER_NAMES), (
                f"Expected exact negative-control helper bounds, got {skip_ranges!r}"
            )
        violations = _find_private_data_violations(
            txt,
            source_name=target.name,
            skip_line_ranges=skip_ranges,
        )
        assert violations == [], (
            f"Private-data structural violations in {target.name}:\n" + "\n".join(violations)
        )
        if target.suffix == ".py":
            ast_violations = _find_ast_folded_private_data_violations(txt, source_name=target.name)
            assert ast_violations == [], (
                f"AST constant-folded private-data violations in {target.name}:\n"
                + "\n".join(ast_violations)
            )

    example_txt = EXAMPLE_ENV_PATH.read_text(encoding="utf-8")
    assert re.search(r"/mnt/[A-Za-z]/", example_txt) is None, (
        "e2e_grand_checklist.example.env must use neutral /path/to/... placeholders, "
        "not host /mnt/<drive>/ paths"
    )

    denylist_env = os.environ.get(_SANITIZATION_DENYLIST_ENV_VAR, "").strip()
    if denylist_env:
        denylist_path = Path(denylist_env)
        assert denylist_path.is_file(), f"Configured denylist path missing: {denylist_path}"
        deny_hits = _find_off_repo_denylist_violations(_SANITIZATION_SCAN_TARGETS, denylist_path)
        assert deny_hits == [], "Off-repo denylist violations:\n" + "\n".join(deny_hits)


def test_public_repo_sanitization_rejects_private_patterns_and_ast_evasion(
    tmp_path: Path,
) -> None:
    """Negative-control tests for structural regexes, AST folding, and off-repo denylist."""
    ok_mac_home = "/".join(("", "Users", "example", "repo"))
    ok_linux_home = "/".join(("", "home", "operator", "workspaces"))
    clean_sample = "\n".join(
        [
            f"WIN_HOST={WIN_HOST_SYNTH}",
            f"MAC_IP={MAC_IP_SYNTH}",
            f"MAC_NETSTAT={MAC_IP_SYNTH}.6768",
            "CIDR=100.64.0.0/10",
            f"MAC_REPO={ok_mac_home}",
            f"WSL_REPO={ok_linux_home}",
            "WIN_REPO=C:\\\\Users\\\\operator\\\\repo",
            "SHELL_REF=$HOME/workspaces",
            "PLACEHOLDER_REF=/Users/<user>/repo",
            "SYNTH_SHA64=" + ("0" * 62) + "01",
            "SYNTH_SHA40=" + ("1" * 40),
            "SYNTH_DEAD=" + ("deadbeef" * 8),
            "SYNTH_SEQ=" + ("01234567" * 8),
            f"SYNTH_UUID_A={STALE_RUNTIME_SYNTH}",
            "SYNTH_UUID_B=11111111-2222-3333-4444-555555555555",
            f"SYNTH_BATCH={SYNTH_BATCH_ID}",
            "SYNTH_BATCH_HYPHEN=msgbatch-synth-0001",
            "OK_EMAIL_1=tester@example.invalid",
            "OK_EMAIL_2=dev@example.com",
            "OK_EMAIL_3=12345+bot@users.noreply.github.com",
            "OK_USAGE=<user>@<host>",
            f"OK_SSH=operator@{WIN_HOST_SYNTH}",
            "OK_TS=example-host.ts.net",
        ]
    )
    assert _find_private_data_violations(clean_sample, source_name="clean") == []

    samples = _build_negative_control_samples()
    reject_cases: tuple[tuple[str, str], ...] = (
        ("[cgnat_ip]", f"HOST={samples['cgnat_ip']}"),
        ("[cgnat_ip]", f"NETSTAT={samples['cgnat_addr_port']}"),
        ("[home_path]", f"REPO={samples['mac_home']}"),
        ("[home_path]", f"REPO={samples['linux_home']}"),
        ("[home_path]", f"REPO={samples['win_home_single']}"),
        ("[home_path]", f"REPO={samples['win_home_doubled']}"),
        ("[hex_digest]", f"SHA256={samples['sha256']}"),
        ("[hex_digest]", f"SHA1={samples['sha1']}"),
        ("[uuid_literal]", f"RUNTIME_ID={samples['uuid']}"),
        ("[batch_token]", f"BATCH_ID={samples['msgbatch']}"),
        ("[batch_token]", f"BATCH_ID={samples['msgbatch_synth_upper']}"),
        ("[batch_token]", f"BATCH_ID={samples['msgbatch_synth_hyphen']}"),
        ("[secret_literal]", f"API_KEY={samples['api_key']}"),
        ("[private_email]", f"EMAIL={samples['email']}"),
        ("[private_email]", f"NOREPLY={samples['noreply_email']}"),
        ("[ssh_user_target]", f"SSH={samples['ssh_target']}"),
        ("[tailnet_host]", f"TAILNET={samples['tailnet_host']}"),
    )
    for expected_tag, sample in reject_cases:
        hits = _find_private_data_violations(sample, source_name="negative-control")
        assert any(expected_tag in h for h in hits), (
            f"Structural sanitizer failed to reject {expected_tag}; got {hits!r}"
        )

    # Verify AST folding catches split-string evasion outside _build_negative_control_samples
    evasion_py = (
        "def sneak():\n"
        '    ip = "100." + "127." + "0.254"\n'
        '    ip_port = ".".join(["100", "127", "0", "254", "6768"])\n'
        '    home = "\\\\".join(("C:", "Users", "realacct", "work"))\n'
        '    batch = "MSGBATCH" + "-" + "01AbCdEfGhIjKlMnOpQr"\n'
        "    return ip, ip_port, home, batch\n"
    )
    ast_hits = _find_ast_folded_private_data_violations(evasion_py, source_name="evasion.py")
    assert any("[cgnat_ip]" in h for h in ast_hits), f"AST guard missed split CGNAT IP: {ast_hits}"
    assert any("[home_path]" in h for h in ast_hits), f"AST guard missed split home: {ast_hits}"
    assert any("[batch_token]" in h for h in ast_hits), f"AST guard missed split batch: {ast_hits}"

    # Verify optional off-repo denylist helper catches opaque strings without leaking them
    sample_target = tmp_path / "sample_file.txt"
    sample_target.write_text("harmless line\nopaque-operator-token-xyz\n", encoding="utf-8")
    denylist_file = tmp_path / "denylist.txt"
    denylist_file.write_text("# comment\nopaque-operator-token-xyz\n", encoding="utf-8")
    deny_hits = _find_off_repo_denylist_violations((sample_target,), denylist_file)
    assert len(deny_hits) == 1
    assert "[off_repo_denylist]" in deny_hits[0]
    assert "opaque-operator-token-xyz" not in deny_hits[0]


def test_gate36_tailscale_stdin_isolated_and_example_env_wsl_noesis_repo() -> None:
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    assert '"$ts_bin" serve status --json < /dev/null' in script_txt
    assert 'WSL_NOESIS_REPO="${WSL_NOESIS_REPO:-/path/to/wsl/noesis}"' in script_txt
    assert "/mnt/z/noesis" not in script_txt

    example_txt = EXAMPLE_ENV_PATH.read_text(encoding="utf-8")
    assert 'WSL_NOESIS_REPO="/path/to/wsl/noesis"' in example_txt
    assert 'WIN_PHASE3B_RECEIPT_WSL="/path/to/wsl/phase3b-finalize-receipt.json"' in example_txt
    assert 'WSL_COLD_BACKUP_PATH=""' in example_txt
    assert 'WSL_REMOTE_DOCTOR_RECEIPT_PATH=""' in example_txt
    assert "/mnt/z/noesis" not in example_txt
    assert "/mnt/z/WSL" not in example_txt

    ls_proc = subprocess.run(
        [
            GIT_BIN,
            "-C",
            str(REPO_ROOT),
            "ls-files",
            "-s",
            "--",
            str(SCRIPT_PATH.relative_to(REPO_ROOT)),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ls_proc.stdout.startswith("100755 "), f"Unexpected git index mode: {ls_proc.stdout!r}"


def test_script_executable_bit_and_direct_invocation() -> None:
    assert os.access(SCRIPT_PATH, os.X_OK), "verify_e2e_grand_checklist.sh must be executable"
    proc = subprocess.run(
        [str(SCRIPT_PATH), "--list-gates"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Direct invocation failed (rc={proc.returncode}): {proc.stderr}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 37


def _bash_version_tuple() -> tuple[int, int]:
    proc = subprocess.run(
        ["/bin/bash", "-c", 'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"'],
        capture_output=True,
        text=True,
        check=True,
    )
    major_str, minor_str = proc.stdout.strip().split(".", 1)
    return int(major_str), int(minor_str)


def _extract_shell_quote_posix_fn() -> str:
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    match = re.search(r"(?ms)^shell_quote_posix\(\)\s*\{.*?^\}", script_txt)
    assert match is not None, "shell_quote_posix() definition missing from checklist script"
    return match.group(0)


@pytest.mark.parametrize("compat_mode", [None, "compat32", "compat42"])
def test_shell_quote_posix_single_quote_roundtrip_compat32_and_compat42(
    compat_mode: str | None,
) -> None:
    fn_def = _extract_shell_quote_posix_fn()
    major, minor = _bash_version_tuple()
    shopt_line = ""
    if compat_mode == "compat32" and (major, minor) >= (4, 0):
        shopt_line = "shopt -s compat32"
    elif compat_mode == "compat42" and (major, minor) >= (4, 3):
        shopt_line = "shopt -s compat42"

    samples = [
        "",
        "hello world",
        "/".join(("", "tmp", "o'brien", "cold_backup")),
        "'''",
        "'lead",
        "trail'",
        "a'b'c",
        '"',
        'say "hi"',
        "a\"'b",
        "\\",
        "C:\\Program Files\\Orca\\Orca.exe",
        "&",
        "a&b",
        "$HOME",
        "$HOME/o'brien",
    ]
    bash_code = f'{shopt_line}\nset -euo pipefail\n{fn_def}\nshell_quote_posix "$1"\n'
    for sample in samples:
        q_proc = subprocess.run(
            ["/bin/bash", "-c", bash_code, "--", sample],
            capture_output=True,
            text=True,
            check=False,
        )
        assert q_proc.returncode == 0, (
            f"shell_quote_posix failed under {compat_mode!r} for {sample!r}: {q_proc.stderr}"
        )
        quoted = q_proc.stdout
        sh_proc = subprocess.run(
            [
                "/bin/sh",
                "-c",
                f"{PYTHON_BIN} -c 'import json, sys; print(json.dumps(sys.argv[1:]))' {quoted}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sh_proc.returncode == 0, (
            f"/bin/sh roundtrip failed under {compat_mode!r} for {sample!r} "
            f"(quoted={quoted!r}): {sh_proc.stderr}"
        )
        assert json.loads(sh_proc.stdout) == [sample], (
            f"Roundtrip mismatch under {compat_mode!r}: expected {[sample]!r}, "
            f"got {sh_proc.stdout!r} (quoted={quoted!r})"
        )


def test_openssh_space_joined_transport_preserves_spaces_backslashes_and_empty_args(
    e2e_env: E2EFixtureEnv,
) -> None:
    # C30: Real OpenSSH concatenates remote args with spaces and invokes /bin/sh -c.
    # Verify all 37 gates (incl. #08, #11, #24, #35, #36) preserve spaces, backslashes, empty args.
    proc = e2e_env.run(
        ["--with-live-smoke"],
        config_overrides={
            "WSL_NOESIS_DOCTOR_PATH": "",
            "WIN_USERPROFILE_WSL": "",
            "WIN_ORCA_BOTS_DIR": "",
            "EXPECTED_TS_SERVE_SHA256": "",
        },
        extra_env={
            "WIN_PAPER_FARM_TASK": "\\Noesis Paper Farm Observation",
            "WIN_KEEPUP_TASK": "\\Noesis Orca Mesh Keep-Up",
            "WIN_ORCA_EXE": "C:\\Program Files\\Orca\\Orca.exe",
            "WIN_EXPECTED_DISPLAY": "Example Display 4K",
        },
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== E2E Gate Summary: PASS=37 HOLD=0 FAIL=0 SKIP=0 TOTAL=37 ===" in proc.stdout
    assert "FIXTURE_MODE=1 (NOT LIVE ACCEPTANCE EVIDENCE)" in proc.stdout


@pytest.mark.parametrize("bash_compat", [None, "compat32"])
def test_openssh_space_joined_transport_preserves_single_quotes_and_specials_compat32(
    e2e_env: E2EFixtureEnv,
    tmp_path: Path,
    bash_compat: str | None,
) -> None:
    # H7 / C30: Ordinary-entry OpenSSH transport preserves single quotes, spaces, backslashes,
    # and empty args under BOTH default Bash and Bash 3.2 compatibility mode (shopt -s compat32).
    cold_backup_dir = tmp_path / "cold'backup_9p"
    cold_canary = tmp_path / "cold_backup_transport_executed.flag"
    cold_doctor = cold_backup_dir / "scripts" / "remote" / "noesis_remote_doctor.sh"
    _write_exec(
        cold_doctor,
        f"#!/usr/bin/env bash\ntouch {str(cold_canary)!r}\nexit 99\n",
    )
    e2e_env.state["win_orca_signer"] = "CN=O'Brien's Orca Builder, O=Example"
    e2e_env.state["wsl_mount_table"] = [
        {"target": str(cold_backup_dir.resolve()), "fstype": "9p", "source": "Z:\\\\noesis"},
    ]
    proc = e2e_env.run(
        ["--with-live-smoke"],
        config_overrides={
            "WSL_NOESIS_DOCTOR_PATH": "",
            "WIN_USERPROFILE_WSL": "",
            "WIN_ORCA_BOTS_DIR": "",
            "EXPECTED_TS_SERVE_SHA256": "",
            "MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV": "",
        },
        extra_env={
            "WIN_ORCA_EXPECTED_SIGNER": "O'Brien's Orca",
            "WSL_COLD_BACKUP_PATH": str(cold_backup_dir),
            "WIN_PAPER_FARM_TASK": "\\Noesis Paper Farm Observation",
            "WIN_KEEPUP_TASK": "\\Noesis Orca Mesh Keep-Up",
            "WIN_ORCA_EXE": "C:\\Program Files\\Orca\\Orca.exe",
            "WIN_EXPECTED_DISPLAY": "Example Display 4K",
        },
        bash_compat=bash_compat,
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== E2E Gate Summary: PASS=37 HOLD=0 FAIL=0 SKIP=0 TOTAL=37 ===" in proc.stdout
    assert f"cold_backup_path={cold_backup_dir}" in proc.stdout
    assert f"cold_backup_realpath={cold_backup_dir.resolve()}" in proc.stdout
    assert "cold_backup_fstype=9p" in proc.stdout
    assert "cold_backup_executed=false" in proc.stdout
    assert not cold_canary.exists(), "Cold backup doctor MUST NEVER be executed"


@pytest.mark.parametrize("bash_compat", [None, "compat32"])
def test_gate20_empty_forbidden_paths_csv_bash32_guard_compat32(
    e2e_env: E2EFixtureEnv,
    bash_compat: str | None,
) -> None:
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    guarded_loop = 'for raw_forbidden_path in ${forbidden_paths[@]+"${forbidden_paths[@]}"}; do'
    assert guarded_loop in script_txt
    assert 'for raw_forbidden_path in "${forbidden_paths[@]}"; do' not in script_txt
    proc = e2e_env.run(
        ["--mac-only"],
        config_overrides={"MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV": ""},
        use_sysroot=False,
        bash_compat=bash_compat,
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #20 mac_direct_sdk_wsl_evidence_and_omniroute_retired" in proc.stdout


def test_live_mode_fail_closed_without_config_and_no_env_sysroot_bypass(tmp_path: Path) -> None:
    # TF-03: Strict hermetic live-mode run without --config or operator env vars.
    # PATH points ONLY to stub_bin containing logging fail-closed stubs + safe local coreutils;
    # zero real host binaries (lsof, netstat, tailscale, orca, ssh, curl, launchctl) execute.
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    invocations_log = tmp_path / "stub_invocations.log"

    host_tools = (
        "lsof",
        "netstat",
        "tailscale",
        "orca",
        "ssh",
        "curl",
        "launchctl",
        "nc",
        "ifconfig",
        "plutil",
        "jq",
        "gh",
        "shasum",
        "git",
    )
    for tool in host_tools:
        _write_exec(
            stub_bin / tool,
            f'#!{BASH_BIN}\nprintf "%s\\n" {tool!r} >> {str(invocations_log)!r}\nexit 1\n',
        )
    # Symlink only non-host-probing POSIX utilities required by bash control flow
    (stub_bin / "python3").symlink_to(PYTHON_BIN)
    for util in ("awk", "grep", "head", "tr", "id", "cat"):
        util_path = shutil.which(util)
        assert util_path is not None, f"Missing required POSIX utility: {util}"
        (stub_bin / util).symlink_to(util_path)

    hermetic_env = {
        "PATH": str(stub_bin),
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        "TAILSCALE_MAC_APP_BIN": str(tmp_path / "nonexistent-tailscale-app"),
        "WIN_INTEROP_ROOT": str(tmp_path / "empty-win-interop"),
    }

    proc = subprocess.run(
        [BASH_BIN, str(SCRIPT_PATH)],
        cwd=str(tmp_path),
        env=hermetic_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, f"Expected fail-closed exit 1, got {proc.returncode}"
    assert "[FAIL] #01 mac_prerequisites_and_mirror_spec_sha256" in proc.stdout
    assert "TOTAL=37" in proc.stdout
    assert "FIXTURE_MODE=1" not in proc.stdout
    logged_calls = (
        invocations_log.read_text(encoding="utf-8").splitlines() if invocations_log.exists() else []
    )
    assert "lsof" in logged_calls, "Expected Gate #05 to hit stubbed lsof, never host binary"
    assert "ssh" not in logged_calls, "SSH must fail closed on missing target before invoking ssh"

    # --fixture-sysroot without --fixture-mode fails closed with exit 2.
    bad_sr_no_mode = subprocess.run(
        [BASH_BIN, str(SCRIPT_PATH), "--fixture-sysroot", str(tmp_path / "nonexistent")],
        cwd=str(tmp_path),
        env=hermetic_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_sr_no_mode.returncode == 2
    assert "--fixture-mode" in bad_sr_no_mode.stderr

    # Bad --fixture-sysroot even with --fixture-mode fails closed with exit 2.
    bad_sr = subprocess.run(
        [
            BASH_BIN,
            str(SCRIPT_PATH),
            "--fixture-mode",
            "--fixture-sysroot",
            str(tmp_path / "nonexistent"),
        ],
        cwd=str(tmp_path),
        env=hermetic_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_sr.returncode == 2

    # Unsanctioned WSL_PROC_ROOT env var MUST NOT override /proc in live mode.
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "WSL_PROC_ROOT" not in script_txt
    assert "WSL_ETC_ROOT" not in script_txt
    assert "WSL_SYS_ROOT" not in script_txt


# ---------------------------------------------------------------------------
# 1b. CLI, Config Parsing, Numeric Bounds, PT-05 & A2 Departure Contract Tests
# ---------------------------------------------------------------------------
def test_cli_fixture_mode_and_sysroot_gating_exit_codes(e2e_env: E2EFixtureEnv) -> None:
    # --fixture-sysroot without --fixture-mode MUST exit 2
    proc = e2e_env.run(fixture_mode=False, use_sysroot=True)
    assert proc.returncode == 2
    assert "--fixture-sysroot requires explicit --fixture-mode" in proc.stderr

    # Fixture-mode pass MUST exit 3 (never 0) and emit unmistakable banner + footer
    ok_proc = e2e_env.run(["--mac-only"], use_sysroot=False, fixture_mode=True)
    assert ok_proc.returncode == 3
    assert "=== FIXTURE MODE — NOT LIVE ACCEPTANCE EVIDENCE ===" in ok_proc.stdout
    assert "FIXTURE_MODE=1 (NOT LIVE ACCEPTANCE EVIDENCE)" in ok_proc.stdout


def test_cli_config_cannot_inject_fixture_sysroot_or_reserved_keys_without_fixture_mode(
    e2e_env: E2EFixtureEnv, tmp_path: Path
) -> None:
    # Regression for Sentinel 593 F-1: a --config file setting FIXTURE_SYSROOT=<synthetic_dir>
    # WITHOUT --fixture-mode MUST fail closed with exit 2 and NEVER return Live acceptance PASS (0).
    injected_cfg = tmp_path / "injected_fixture_sysroot.env"
    merged = {**e2e_env.config_values, "FIXTURE_SYSROOT": str(e2e_env.sysroot)}
    e2e_env._write_config_file(injected_cfg, merged)

    proc = e2e_env.run(
        ["--config", str(injected_cfg)],
        use_config=False,
        use_sysroot=False,
        fixture_mode=False,
    )
    assert proc.returncode == 2, (
        f"Config-injected FIXTURE_SYSROOT without --fixture-mode must exit 2, "
        f"got {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "Reserved/internal config key FIXTURE_SYSROOT" in proc.stderr
    assert "=== E2E Gate Summary" not in proc.stdout

    # Same bypass attempted via E2E_CHECKLIST_CONFIG env var MUST also fail closed with exit 2.
    via_env_cfg = e2e_env.run(
        extra_env={"E2E_CHECKLIST_CONFIG": str(injected_cfg)},
        use_config=False,
        use_sysroot=False,
        fixture_mode=False,
    )
    assert via_env_cfg.returncode == 2
    assert "Reserved/internal config key FIXTURE_SYSROOT" in via_env_cfg.stderr

    # Other reserved/internal keys in --config MUST also fail closed with exit 2.
    for key, val in (
        ("FIXTURE_MODE", "1"),
        ("CLI_WIN_HOST", WIN_HOST_SYNTH),
        ("E2E_CHECKLIST_CONFIG", str(injected_cfg)),
        ("MAC_ONLY", "1"),
        ("MAC_LISTENER_ONLY", "1"),
        ("WITH_LIVE_SMOKE", "1"),
        ("PASS", "36"),
        ("FAIL", "0"),
        ("HOLD", "0"),
        ("SKIP", "0"),
        ("CANONICAL_GATE_IDS", "tampered"),
    ):
        reserved_cfg = tmp_path / f"reserved_{key.lower()}.env"
        reserved_cfg.write_text(f'{key}="{val}"\n', encoding="utf-8")
        res = e2e_env.run(
            ["--config", str(reserved_cfg)],
            use_config=False,
            use_sysroot=False,
            fixture_mode=False,
        )
        assert res.returncode == 2, f"Expected exit 2 for reserved key {key}, got {res.returncode}"
        assert f"Reserved/internal config key {key}" in res.stderr

    # Defense in depth: verify post-config fixture-sysroot guard remains after load_config_file.
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    load_idx = script_txt.index('load_config_file "$CONFIG_FILE"')
    post_guard_idx = script_txt.index("validate_fixture_sysroot_guard", load_idx)
    assert post_guard_idx > load_idx


def test_cli_mac_listener_only_failure_exits_nonzero(e2e_env: E2EFixtureEnv) -> None:
    e2e_env.state["mac_serve_running"] = False
    proc = e2e_env.run(["--mac-listener-only"], use_sysroot=False)
    assert proc.returncode == 1
    assert "[FAIL] #06 mac_tailscale_6768_listener_and_peer" in proc.stdout
    assert "=== E2E Gate Summary: PASS=2 HOLD=0 FAIL=1 SKIP=0 TOTAL=3 ===" in proc.stdout


@pytest.mark.parametrize("help_flag", ["-h", "--help"])
def test_cli_help_and_unknown_flag(tmp_path: Path, help_flag: str) -> None:
    proc = subprocess.run(
        [BASH_BIN, str(SCRIPT_PATH), help_flag],
        cwd=str(tmp_path),
        env={"PATH": SAFE_SYSTEM_PATH, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Usage: verify_e2e_grand_checklist.sh [OPTIONS]" in proc.stdout
    assert "Exit codes:" in proc.stdout
    assert "--fixture-mode" in proc.stdout

    bad = subprocess.run(
        [BASH_BIN, str(SCRIPT_PATH), "--nonexistent-unknown-flag"],
        cwd=str(tmp_path),
        env={"PATH": SAFE_SYSTEM_PATH, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "Unknown argument: --nonexistent-unknown-flag" in bad.stderr


def test_cli_config_errors_env_var_and_empty_env_does_not_unpin(
    e2e_env: E2EFixtureEnv, tmp_path: Path
) -> None:
    # 1. Missing --config file -> exit 2
    missing = e2e_env.run(
        ["--config", str(tmp_path / "does-not-exist.env")],
        use_config=False,
        use_sysroot=False,
    )
    assert missing.returncode == 2
    assert "Config file not found" in missing.stderr

    # 2. Malformed line (no '=') -> exit 2
    malformed_cfg = tmp_path / "malformed.env"
    malformed_cfg.write_text("NOT_A_KEY_VALUE_LINE\n", encoding="utf-8")
    malformed = e2e_env.run(
        ["--config", str(malformed_cfg)],
        use_config=False,
        use_sysroot=False,
    )
    assert malformed.returncode == 2
    assert "Malformed line" in malformed.stderr

    # 3. Invalid key name -> exit 2
    bad_key_cfg = tmp_path / "bad_key.env"
    bad_key_cfg.write_text("lowercase_bad_key=value\n", encoding="utf-8")
    bad_key = e2e_env.run(
        ["--config", str(bad_key_cfg)],
        use_config=False,
        use_sysroot=False,
    )
    assert bad_key.returncode == 2
    assert "Invalid config key" in bad_key.stderr

    # 4. E2E_CHECKLIST_CONFIG env var loads config when --config is omitted
    via_env = e2e_env.run(
        ["--mac-only"],
        extra_env={"E2E_CHECKLIST_CONFIG": str(e2e_env.config_path)},
        use_config=False,
        use_sysroot=False,
    )
    assert via_env.returncode == 3, f"stdout:\n{via_env.stdout}\nstderr:\n{via_env.stderr}"
    assert "=== E2E Gate Summary: PASS=20 HOLD=0 FAIL=0 SKIP=17 TOTAL=37 ===" in via_env.stdout

    # 5. Empty process env MUST NOT unpin a value loaded from --config
    doc = e2e_env.make_mac_evidence(key_id="unpinned-attempt-key")
    e2e_env.mac_sdk_evidence.write_text(json.dumps(doc), encoding="utf-8")
    unpin_attempt = e2e_env.run(
        ["--mac-only"],
        extra_env={"EXPECTED_MAC_KEY_ID": ""},
        use_sysroot=False,
    )
    assert unpin_attempt.returncode == 1
    assert "[FAIL] #20 mac_direct_sdk_wsl_evidence_and_omniroute_retired" in unpin_attempt.stdout
    assert "key_id='unpinned-attempt-key'" in unpin_attempt.stderr


@pytest.mark.parametrize(
    ("var_name", "bad_val"),
    [
        ("SDK_EVIDENCE_MAX_AGE_SECONDS", "0"),
        ("SDK_EVIDENCE_MAX_AGE_SECONDS", "-5"),
        ("SDK_EVIDENCE_MAX_AGE_SECONDS", "abc"),
        ("SDK_EVIDENCE_MAX_AGE_SECONDS", "604801"),
        ("MAX_RECEIPT_AGE_SECONDS", "0"),
        ("MAX_RECEIPT_AGE_SECONDS", "notanint"),
        ("SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS", "-1"),
        ("SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS", "301"),
        ("SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS", "xyz"),
    ],
)
def test_cli_invalid_numeric_age_and_clock_skew_exit_2(
    e2e_env: E2EFixtureEnv, var_name: str, bad_val: str
) -> None:
    proc = e2e_env.run(
        ["--mac-only"],
        extra_env={var_name: bad_val},
        use_sysroot=False,
    )
    assert proc.returncode == 2
    assert f"Invalid {var_name}={bad_val}" in proc.stderr


def test_pt05_usage_and_empty_fail_closed_defaults_truthfulness() -> None:
    script_txt = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "Deliberate public repo pins" in script_txt
    assert "default\n  empty and MUST be supplied locally via --config or env" in script_txt
    must_default_empty = (
        "EXPECTED_BIFROST_ADMITTED_VERSION",
        "SDK_EVIDENCE_MAX_AGE_SECONDS",
        "EXPECTED_MAC_KEY_ID",
        "EXPECTED_WSL_KEY_ID",
        "EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST",
        "EXPECTED_WSL_METER_SHA256",
        "WSL_SDK_METER_PATH",
        "WSL_SDK_GRADE_PATH",
        "MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV",
        "WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON",
        "WIN_PAPER_FARM_RESILIENT_TASK",
        "WIN_CUTOVER_TASK",
    )
    for var_name in must_default_empty:
        expected_assign = f'{var_name}="${{{var_name}:-}}"'
        assert expected_assign in script_txt, (
            f"PT-05 violation: {var_name} must default empty ({expected_assign})"
        )


def test_a2_pending_adr_omniroute_departure_notice() -> None:
    for path in (SCRIPT_PATH, EXAMPLE_ENV_PATH):
        txt = path.read_text(encoding="utf-8")
        assert "Pending-ADR Departure" in txt, f"Missing A2 notice in {path.name}"
        assert "FABLE 575" in txt, f"Missing FABLE 575 ADR lane reference in {path.name}"
        assert ":20128" in txt, f"Missing :20128 retirement reference in {path.name}"
        for adr_id in ("ADR-0018", "ADR-0034", "ADR-0002"):
            assert adr_id in txt, f"Missing legacy {adr_id} cross-reference in {path.name}"


# ---------------------------------------------------------------------------
# 2. Full 37-Gate & Mode-Split Passing Tests
# ---------------------------------------------------------------------------
def test_all_37_gates_pass_with_live_smoke(e2e_env: E2EFixtureEnv) -> None:
    proc = e2e_env.run(["--with-live-smoke"])
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== FIXTURE MODE — NOT LIVE ACCEPTANCE EVIDENCE ===" in proc.stdout
    assert "=== E2E Gate Summary: PASS=37 HOLD=0 FAIL=0 SKIP=0 TOTAL=37 ===" in proc.stdout
    assert "FIXTURE_MODE=1 (NOT LIVE ACCEPTANCE EVIDENCE)" in proc.stdout
    assert "Mac Bifrost: DEFERRED (absent)" in proc.stdout
    assert "WSL Bifrost: DEFERRED (absent)" in proc.stdout
    for idx, gate_id in enumerate(EXPECTED_CANONICAL_GATES, start=1):
        assert f"[PASS] #{idx:02d} {gate_id}" in proc.stdout


def test_default_36_gates_pass_and_gate_37_opt_in_skip(e2e_env: E2EFixtureEnv) -> None:
    proc = e2e_env.run()
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== E2E Gate Summary: PASS=36 HOLD=0 FAIL=0 SKIP=1 TOTAL=37 ===" in proc.stdout
    assert "FIXTURE_MODE=1 (NOT LIVE ACCEPTANCE EVIDENCE)" in proc.stdout
    assert (
        "[SKIP] #37 live_smoke_pr237_and_mac_to_6768 (opt-in via --with-live-smoke)" in proc.stdout
    )


def test_mac_listener_only_mode_preserves_3_early_gates(e2e_env: E2EFixtureEnv) -> None:
    proc = e2e_env.run(["--mac-listener-only"], use_sysroot=False)
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== E2E Gate Summary: PASS=3 HOLD=0 FAIL=0 SKIP=0 TOTAL=3 ===" in proc.stdout
    assert "[PASS] #01 mac_prerequisites_and_mirror_spec_sha256" in proc.stdout
    assert "[PASS] #05 mac_broker_ports_zero" in proc.stdout
    assert "[PASS] #06 mac_tailscale_6768_listener_and_peer" in proc.stdout


def test_mac_only_mode_runs_20_mac_gates_and_skips_remote_plus_smoke(
    e2e_env: E2EFixtureEnv,
) -> None:
    proc = e2e_env.run(["--mac-only"], use_sysroot=False)
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "=== E2E Gate Summary: PASS=20 HOLD=0 FAIL=0 SKIP=17 TOTAL=37 ===" in proc.stdout
    assert "Mac Bifrost: DEFERRED (absent)" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Gate #20 Pass & Fail Controls (Mac Direct Official SDK + WSL-Issued Evidence)
# ---------------------------------------------------------------------------
def test_gate20_pass_with_optional_bifrost_loopback_present(e2e_env: E2EFixtureEnv) -> None:
    e2e_env.state["mac_bifrost_present"] = True
    e2e_env.state["mac_bifrost_wildcard"] = False
    e2e_env.state["mac_bifrost_version"] = SYNTH_BIFROST_VERSION
    e2e_env.state["mac_bifrost_relay_http_code"] = 404
    proc = e2e_env.run(
        ["--mac-only"],
        extra_env={"EXPECTED_BIFROST_ADMITTED_VERSION": SYNTH_BIFROST_VERSION},
        use_sysroot=False,
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #20 mac_direct_sdk_wsl_evidence_and_omniroute_retired" in proc.stdout
    assert "Mac Bifrost: DEFERRED (absent)" not in proc.stdout


@pytest.mark.parametrize(
    ("case_name", "expected_detail"),
    [
        ("absent_evidence", "ABSENT Mac WSL-issued direct-SDK evidence"),
        ("malformed_json_evidence", "Invalid JSON in Mac evidence"),
        ("empty_file_evidence", "Invalid JSON in Mac evidence"),
        ("stale_issued_at", "issued_at is stale"),
        ("stale_meter_receipt", "meter_receipt.ended_utc is stale"),
        ("bare_wsl_only_receipt_rejected", "WSL-only receipts cannot stand in"),
        ("wrong_plane", "Mac evidence plane mismatch"),
        ("wrong_issuer_plane", "Mac evidence issuer_plane mismatch"),
        ("unauthorized_role", "not in permitted roles"),
        ("wrong_project", "project_id/workspace_id="),
        ("wrong_pool", "key_attribution.pool="),
        ("tampered_binding_sha256", "binding_sha256 mismatch"),
        ("wrong_issuer_digest", "issuer_digest="),
        ("mac_holds_banked_keys_flag", "mac_holds_banked_keys=false"),
        ("wsl_retains_banked_keys_false", "must attest wsl_retains_banked_keys"),
        ("banked_key_file_leaked_on_mac", "Raw WSL banked key file MUST NOT exist"),
        ("raw_secret_in_evidence", "Raw secret material detected"),
        ("consumer_oauth_relay_true", "consumer_oauth_relay must be false"),
        ("nonzero_outstanding_usd", "outstanding_usd must be 0"),
        ("nonzero_paid_card_usd", "paid_card_usd must be 0"),
        ("zero_metered_usd", "metered_usd must be > 0"),
        ("empty_key_pin", "EXPECTED_MAC_KEY_ID is unset/empty"),
        ("empty_issuer_digest", "EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST is unset/empty"),
        ("bad_meter_sha256", "meter_sha256 invalid"),
        ("embedded_meter_sha_mismatch", "EXPECTED_WSL_METER_SHA256"),
        (
            "bare_route_direct_without_transport_mode",
            "transport_mode=None != 'direct_official_sdk'",
        ),
        ("missing_provider_observables", "missing non-empty provider request observable"),
        ("missing_paid_card_usd", "missing explicit paid_card_usd"),
        ("negative_released_unspent_usd", "released_unspent_usd must be >= 0"),
        ("observation_timestamp_replacing_ended_utc", "missing timestamp meter_receipt.ended_utc"),
        ("pending_disposition_with_zero_outstanding", "not an affirmative terminal settled state"),
        ("missing_grading_artifact_sha256", "grading_artifact_sha256 invalid/missing"),
        ("partial_usage_totals", "usage_totals missing required counter"),
        ("embedded_receipt_proxy_and_consumer_relay", "consumer_oauth_relay must be false"),
        ("envelope_issued_before_receipt_ended", "precedes meter_receipt.ended_utc"),
        ("legacy_omniroute_listener_on_mac", "Legacy OmniRoute port"),
        ("legacy_omniroute_launchd_on_mac", "Legacy omniroute or consumer-OAuth relay LaunchAgent"),
        ("optional_bifrost_wildcard_8080", "non-loopback listener"),
        ("optional_bifrost_mixed_loopback_and_lan_8080", "non-loopback listener"),
        ("bifrost_unadmitted_present", "Unadmitted Mac Bifrost listener present"),
        ("bifrost_relay_route_open", "consumer-OAuth relay route"),
        ("bifrost_models_http_failure", "/v1/models failed"),
    ],
)
def test_gate20_fail_controls(e2e_env: E2EFixtureEnv, case_name: str, expected_detail: str) -> None:
    extra_env: dict[str, str] = {}
    config_overrides: dict[str, str] | None = None

    if case_name == "absent_evidence":
        e2e_env.mac_sdk_evidence.unlink()
    elif case_name == "malformed_json_evidence":
        e2e_env.mac_sdk_evidence.write_text("{not-valid-json", encoding="utf-8")
    elif case_name == "empty_file_evidence":
        e2e_env.mac_sdk_evidence.write_text("", encoding="utf-8")
    elif case_name == "stale_issued_at":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(issued_at=_now_iso(-100000))), encoding="utf-8"
        )
    elif case_name == "stale_meter_receipt":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(receipt_ended_utc=_now_iso(-100000))),
            encoding="utf-8",
        )
    elif case_name == "bare_wsl_only_receipt_rejected":
        # Two-plane boundary: bare WSL terminal-grade.json CANNOT stand in for Mac plane evidence.
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_wsl_receipt()), encoding="utf-8"
        )
    elif case_name == "wrong_plane":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(plane="wsl")), encoding="utf-8"
        )
    elif case_name == "wrong_issuer_plane":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(issuer_plane="mac")), encoding="utf-8"
        )
    elif case_name == "unauthorized_role":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(role="live_broker")), encoding="utf-8"
        )
    elif case_name == "wrong_project":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(project_id="other-project")), encoding="utf-8"
        )
    elif case_name == "wrong_pool":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(pool="WRONG-POOL")), encoding="utf-8"
        )
    elif case_name == "tampered_binding_sha256":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(tamper_binding=True)), encoding="utf-8"
        )
    elif case_name == "wrong_issuer_digest":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(issuer_digest="0" * 64)), encoding="utf-8"
        )
    elif case_name == "mac_holds_banked_keys_flag":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(mac_holds_banked_keys=True)), encoding="utf-8"
        )
    elif case_name == "wsl_retains_banked_keys_false":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(wsl_retains_banked_keys=False)), encoding="utf-8"
        )
    elif case_name == "banked_key_file_leaked_on_mac":
        e2e_env.mac_forbidden_banked_key.parent.mkdir(parents=True, exist_ok=True)
        e2e_env.mac_forbidden_banked_key.write_text("{}", encoding="utf-8")
    elif case_name == "raw_secret_in_evidence":
        doc = e2e_env.make_mac_evidence()
        doc["note"] = _build_negative_control_samples()["raw_secret_mac"]
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "consumer_oauth_relay_true":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(consumer_relay_enabled=True)), encoding="utf-8"
        )
    elif case_name == "nonzero_outstanding_usd":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(outstanding_usd="0.01")), encoding="utf-8"
        )
    elif case_name == "nonzero_paid_card_usd":
        doc = e2e_env.make_mac_evidence(paid_card_usd="0.50")
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "zero_metered_usd":
        doc = e2e_env.make_mac_evidence(metered_usd="0")
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "empty_key_pin":
        config_overrides = {"EXPECTED_MAC_KEY_ID": ""}
    elif case_name == "empty_issuer_digest":
        config_overrides = {"EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST": ""}
    elif case_name == "bad_meter_sha256":
        e2e_env.mac_sdk_evidence.write_text(
            json.dumps(e2e_env.make_mac_evidence(meter_sha256="not-a-sha")), encoding="utf-8"
        )
    elif case_name == "embedded_meter_sha_mismatch":
        doc = e2e_env.make_mac_evidence(meter_sha256="9" * 64)
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "bare_route_direct_without_transport_mode":
        doc = e2e_env.make_mac_evidence()
        doc.pop("transport_mode", None)
        doc["route"] = "direct"
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "missing_provider_observables":
        doc = e2e_env.make_mac_evidence(request_id=None)
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "missing_paid_card_usd":
        doc = e2e_env.make_mac_evidence()
        doc["meter_receipt"].pop("paid_card_usd", None)
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "negative_released_unspent_usd":
        doc = e2e_env.make_mac_evidence()
        doc["meter_receipt"]["released_unspent_usd"] = "-0.01"
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "observation_timestamp_replacing_ended_utc":
        doc = e2e_env.make_mac_evidence()
        doc["meter_receipt"].pop("ended_utc", None)
        doc["meter_receipt"]["recorded_at"] = _now_iso(-90)
        doc["meter_receipt"]["observed_utc"] = _now_iso(-90)
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "pending_disposition_with_zero_outstanding":
        doc = e2e_env.make_mac_evidence(outstanding_usd="0")
        doc["meter_receipt"]["disposition"] = "pending"
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "missing_grading_artifact_sha256":
        doc = e2e_env.make_mac_evidence()
        doc["meter_receipt"].pop("grading_artifact_sha256", None)
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "partial_usage_totals":
        doc = e2e_env.make_mac_evidence()
        doc["meter_receipt"]["usage_totals"] = {"input": 1200, "output": 110}
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "embedded_receipt_proxy_and_consumer_relay":
        doc = e2e_env.make_mac_evidence()
        doc["meter_receipt"]["consumer_oauth_relay"] = True
        doc["meter_receipt"]["proxy"] = "http://127.0.0.1:20128"
        e2e_env.mac_sdk_evidence.write_text(json.dumps(_rebind_sha256(doc)), encoding="utf-8")
    elif case_name == "envelope_issued_before_receipt_ended":
        doc = e2e_env.make_mac_evidence(issued_at=_now_iso(-3600), receipt_ended_utc=_now_iso(-60))
        e2e_env.mac_sdk_evidence.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "legacy_omniroute_listener_on_mac":
        e2e_env.state["mac_omniroute_listener"] = True
    elif case_name == "legacy_omniroute_launchd_on_mac":
        e2e_env.state["mac_omniroute_launchd"] = True
    elif case_name == "optional_bifrost_wildcard_8080":
        e2e_env.state["mac_bifrost_present"] = True
        e2e_env.state["mac_bifrost_wildcard"] = True
    elif case_name == "optional_bifrost_mixed_loopback_and_lan_8080":
        e2e_env.state["mac_bifrost_present"] = True
        e2e_env.state["mac_bifrost_wildcard"] = False
        e2e_env.state["mac_bifrost_mixed_non_loopback"] = True
    elif case_name == "bifrost_unadmitted_present":
        e2e_env.state["mac_bifrost_present"] = True
        e2e_env.state["mac_bifrost_wildcard"] = False
        config_overrides = {"EXPECTED_BIFROST_ADMITTED_VERSION": ""}
    elif case_name == "bifrost_relay_route_open":
        e2e_env.state["mac_bifrost_present"] = True
        e2e_env.state["mac_bifrost_wildcard"] = False
        e2e_env.state["mac_bifrost_relay_http_code"] = 200
        extra_env["EXPECTED_BIFROST_ADMITTED_VERSION"] = SYNTH_BIFROST_VERSION
    elif case_name == "bifrost_models_http_failure":
        e2e_env.state["mac_bifrost_present"] = True
        e2e_env.state["mac_bifrost_wildcard"] = False
        e2e_env.state["mac_bifrost_models_ok"] = False
        extra_env["EXPECTED_BIFROST_ADMITTED_VERSION"] = SYNTH_BIFROST_VERSION

    proc = e2e_env.run(
        ["--mac-only"],
        extra_env=extra_env,
        config_overrides=config_overrides,
        use_sysroot=False,
    )
    _assert_no_pwsh_unavailable(proc)
    assert proc.returncode == 1, f"Gate #20 unexpectedly returned {proc.returncode} for {case_name}"
    assert "[FAIL] #20 mac_direct_sdk_wsl_evidence_and_omniroute_retired" in proc.stdout
    assert expected_detail in (proc.stdout + proc.stderr), (
        f"Missing expected detail {expected_detail!r} for {case_name}; stderr:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 4. Gate #27 Pass & Fail Controls (WSL Direct Official SDK + Key Attribution + Meter Receipt)
# ---------------------------------------------------------------------------
def test_gate27_pass_with_attribution_file_and_optional_bifrost_loopback(
    e2e_env: E2EFixtureEnv,
) -> None:
    e2e_env.wsl_attribution_path.write_text(
        json.dumps(e2e_env.make_wsl_attribution(), indent=2), encoding="utf-8"
    )
    e2e_env.state["wsl_bifrost_present"] = True
    e2e_env.state["wsl_bifrost_wildcard"] = False
    e2e_env.state["wsl_bifrost_version"] = SYNTH_BIFROST_VERSION
    e2e_env.state["wsl_bifrost_relay_http_code"] = 404
    proc = e2e_env.run(
        extra_env={
            "WSL_SDK_ATTRIBUTION_PATH": str(e2e_env.wsl_attribution_path),
            "EXPECTED_WSL_KEY_ID": SYNTH_KEY_ID,
            "EXPECTED_WSL_METER_SHA256": e2e_env.meter_sha256,
            "EXPECTED_BIFROST_ADMITTED_VERSION": SYNTH_BIFROST_VERSION,
        }
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #27 wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" in proc.stdout
    assert "WSL Bifrost: DEFERRED (absent)" not in proc.stdout


def test_gate27_pass_with_complete_embedded_attribution_and_no_separate_file(
    e2e_env: E2EFixtureEnv,
) -> None:
    # C23: Complete embedded WSL key attribution + direct SDK route passes without separate file.
    embedded_receipt = e2e_env.make_wsl_receipt(
        extra={
            "plane": "wsl",
            "project_id": SYNTH_PROJECT,
            "transport_mode": "direct_official_sdk",
            "auth_mode": "api_key_only",
            "consumer_oauth_relay": False,
            "key_attribution": {
                "project_scope": SYNTH_PROJECT,
                "pool": SYNTH_POOL,
                "key_id": SYNTH_KEY_ID,
                "custody_plane": "wsl",
            },
        }
    )
    e2e_env.wsl_meter_receipt.write_text(
        json.dumps(_rebind_sha256(embedded_receipt), indent=2), encoding="utf-8"
    )
    proc = e2e_env.run(config_overrides={"WSL_SDK_ATTRIBUTION_PATH": ""})
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #27 wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" in proc.stdout


def test_gate27_pass_with_distinct_source_commits_and_distinct_plane_digests(
    e2e_env: E2EFixtureEnv,
) -> None:
    # C10 & C26: Distinct source_commits repo alongside matching separate attribution passes,
    # and distinct legitimate Mac vs WSL grading artifact digests pass while sharing pinned
    # EXPECTED_WSL_METER_SHA256.
    e2e_env.wsl_grade_path.write_text(
        json.dumps({"grade": "PASS", "repo": "other-repo"}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    distinct_wsl_grade_sha = hashlib.sha256(e2e_env.wsl_grade_path.read_bytes()).hexdigest()
    assert distinct_wsl_grade_sha != e2e_env.grade_sha256
    e2e_env.wsl_meter_receipt.write_text(
        json.dumps(
            e2e_env.make_wsl_receipt(
                source_commits={"other-repo": "1" * 40},
                grading_artifact_sha256=distinct_wsl_grade_sha,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    e2e_env.wsl_attribution_path.write_text(
        json.dumps(e2e_env.make_wsl_attribution(), indent=2),
        encoding="utf-8",
    )
    proc = e2e_env.run()
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #20 mac_direct_sdk_wsl_evidence_and_omniroute_retired" in proc.stdout
    assert "[PASS] #27 wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" in proc.stdout


@pytest.mark.parametrize(
    "case_name",
    [
        "absent_receipt",
        "malformed_json_receipt",
        "empty_file_receipt",
        "malformed_json_attribution",
        "stale_attribution_issued_at",
        "stale_ended_utc",
        "mismatched_pool",
        "mismatched_project_attribution",
        "bad_meter_sha256",
        "nonzero_outstanding_usd",
        "nonzero_paid_card_usd",
        "missing_paid_card_usd",
        "negative_released_unspent_usd",
        "observation_timestamp_replacing_ended_utc",
        "pending_disposition_with_zero_outstanding",
        "missing_grading_artifact_sha256",
        "partial_usage_totals",
        "zero_metered_usage",
        "consumer_oauth_relay_true",
        "raw_secret_in_receipt",
        "mismatched_attribution_meter_sha",
        "separate_attribution_conflicting_nested_pool",
        "plain_receipt_unmatched_required_key_no_attribution",
        "embedded_attribution_missing_direct_sdk_route",
        "embedded_attribution_conflicting_nested_pool",
        "legacy_omniroute_listener_on_wsl",
        "legacy_omniroute_http_on_wsl",
        "legacy_omniroute_unit_on_wsl",
        "systemd_enumeration_failed_both_buses",
        "optuna_8080_wildcard",
        "optional_bifrost_wildcard_20129",
        "optional_bifrost_mixed_loopback_and_lan_20129",
    ],
)
def test_gate27_fail_controls(e2e_env: E2EFixtureEnv, case_name: str) -> None:
    extra_env: dict[str, str] = {}
    config_overrides: dict[str, str] | None = None
    if case_name == "absent_receipt":
        e2e_env.wsl_meter_receipt.unlink()
    elif case_name == "malformed_json_receipt":
        e2e_env.wsl_meter_receipt.write_text("{not-valid-json", encoding="utf-8")
    elif case_name == "empty_file_receipt":
        e2e_env.wsl_meter_receipt.write_text("", encoding="utf-8")
    elif case_name == "malformed_json_attribution":
        e2e_env.wsl_attribution_path.write_text("{not-valid-json", encoding="utf-8")
    elif case_name == "stale_attribution_issued_at":
        e2e_env.wsl_attribution_path.write_text(
            json.dumps(e2e_env.make_wsl_attribution(issued_at=_now_iso(-100000))),
            encoding="utf-8",
        )
    elif case_name == "stale_ended_utc":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(e2e_env.make_wsl_receipt(ended_utc=_now_iso(-100000))), encoding="utf-8"
        )
    elif case_name == "mismatched_pool":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(e2e_env.make_wsl_receipt(pool="WRONG-POOL")), encoding="utf-8"
        )
    elif case_name == "mismatched_project_attribution":
        e2e_env.wsl_attribution_path.write_text(
            json.dumps(e2e_env.make_wsl_attribution(project_id="other-repo")),
            encoding="utf-8",
        )
    elif case_name == "bad_meter_sha256":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(e2e_env.make_wsl_receipt(meter_sha256="short-bad-sha")), encoding="utf-8"
        )
    elif case_name == "nonzero_outstanding_usd":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(e2e_env.make_wsl_receipt(outstanding_usd="0.0001")), encoding="utf-8"
        )
    elif case_name == "nonzero_paid_card_usd":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(e2e_env.make_wsl_receipt(paid_card_usd="0.50")), encoding="utf-8"
        )
    elif case_name == "missing_paid_card_usd":
        doc = e2e_env.make_wsl_receipt()
        doc.pop("paid_card_usd", None)
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "negative_released_unspent_usd":
        doc = e2e_env.make_wsl_receipt(extra={"released_unspent_usd": "-0.01"})
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "observation_timestamp_replacing_ended_utc":
        doc = e2e_env.make_wsl_receipt()
        doc.pop("ended_utc", None)
        doc["recorded_at"] = _now_iso(-90)
        doc["observed_utc"] = _now_iso(-90)
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "pending_disposition_with_zero_outstanding":
        doc = e2e_env.make_wsl_receipt(outstanding_usd="0", extra={"disposition": "pending"})
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "missing_grading_artifact_sha256":
        doc = e2e_env.make_wsl_receipt()
        doc.pop("grading_artifact_sha256", None)
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "partial_usage_totals":
        doc = e2e_env.make_wsl_receipt(usage_totals={"input": 1200, "output": 110})
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "zero_metered_usage":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(
                e2e_env.make_wsl_receipt(
                    usage_totals={"input": 0, "output": 0, "write_1h": 0, "write_5m": 0, "read": 0}
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "consumer_oauth_relay_true":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(e2e_env.make_wsl_receipt(extra={"consumer_oauth_relay": True})),
            encoding="utf-8",
        )
    elif case_name == "raw_secret_in_receipt":
        e2e_env.wsl_meter_receipt.write_text(
            json.dumps(
                e2e_env.make_wsl_receipt(
                    extra={"leak": _build_negative_control_samples()["raw_secret_wsl"]}
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "mismatched_attribution_meter_sha":
        e2e_env.wsl_attribution_path.write_text(
            json.dumps(e2e_env.make_wsl_attribution(meter_sha256="9" * 64)), encoding="utf-8"
        )
        extra_env["WSL_SDK_ATTRIBUTION_PATH"] = str(e2e_env.wsl_attribution_path)
    elif case_name == "separate_attribution_conflicting_nested_pool":
        attr_doc = e2e_env.make_wsl_attribution()
        attr_doc["key_attribution"]["pool"] = "WRONG-POOL"
        e2e_env.wsl_attribution_path.write_text(
            json.dumps(_rebind_sha256(attr_doc)), encoding="utf-8"
        )
    elif case_name == "plain_receipt_unmatched_required_key_no_attribution":
        config_overrides = {"WSL_SDK_ATTRIBUTION_PATH": ""}
        extra_env["EXPECTED_WSL_KEY_ID"] = "required-key-99"
    elif case_name == "embedded_attribution_missing_direct_sdk_route":
        config_overrides = {"WSL_SDK_ATTRIBUTION_PATH": ""}
        doc = e2e_env.make_wsl_receipt(
            extra={
                "project_id": SYNTH_PROJECT,
                "key_attribution": {
                    "project_scope": SYNTH_PROJECT,
                    "pool": SYNTH_POOL,
                    "key_id": SYNTH_KEY_ID,
                    "custody_plane": "wsl",
                },
            }
        )
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "embedded_attribution_conflicting_nested_pool":
        config_overrides = {"WSL_SDK_ATTRIBUTION_PATH": ""}
        doc = e2e_env.make_wsl_receipt(
            extra={
                "project_id": SYNTH_PROJECT,
                "transport_mode": "direct_official_sdk",
                "auth_mode": "api_key_only",
                "consumer_oauth_relay": False,
                "key_attribution": {
                    "project_scope": SYNTH_PROJECT,
                    "pool": "WRONG-POOL",
                    "key_id": SYNTH_KEY_ID,
                    "custody_plane": "wsl",
                },
            }
        )
        e2e_env.wsl_meter_receipt.write_text(json.dumps(doc), encoding="utf-8")
    elif case_name == "legacy_omniroute_listener_on_wsl":
        e2e_env.state["wsl_omniroute_listener"] = True
    elif case_name == "legacy_omniroute_http_on_wsl":
        e2e_env.state["wsl_omniroute_http"] = True
    elif case_name == "legacy_omniroute_unit_on_wsl":
        e2e_env.state["wsl_omniroute_unit"] = True
    elif case_name == "systemd_enumeration_failed_both_buses":
        e2e_env.state["wsl_systemctl_sys_fail"] = True
        e2e_env.state["wsl_systemctl_user_fail"] = True
    elif case_name == "optuna_8080_wildcard":
        e2e_env.state["wsl_optuna_8080_wildcard"] = True
    elif case_name == "optional_bifrost_wildcard_20129":
        e2e_env.state["wsl_bifrost_present"] = True
        e2e_env.state["wsl_bifrost_wildcard"] = True
    elif case_name == "optional_bifrost_mixed_loopback_and_lan_20129":
        e2e_env.state["wsl_bifrost_present"] = True
        e2e_env.state["wsl_bifrost_wildcard"] = False
        e2e_env.state["wsl_bifrost_mixed_non_loopback"] = True

    proc = e2e_env.run(extra_env=extra_env, config_overrides=config_overrides)
    _assert_no_pwsh_unavailable(proc)
    assert proc.returncode == 1, f"Gate #27 unexpectedly returned {proc.returncode} for {case_name}"
    assert "[FAIL] #27 wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" in proc.stdout


def test_gates_20_24_27_valid_empty_optionals_paired_with_fresh_receipts(
    e2e_env: E2EFixtureEnv,
) -> None:
    # Legitimately empty optional counters/publications (write_1h=0/write_5m=0/read=0, optional
    # Bifrost absent on Mac & WSL, empty cold backup ref) MUST pass only when paired with fresh,
    # valid, matching receipts — never allowing empty required settlement/metering fields.
    e2e_env.state["mac_bifrost_present"] = False
    e2e_env.state["wsl_bifrost_present"] = False
    proc = e2e_env.run(extra_env={"WSL_COLD_BACKUP_PATH": ""})
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #20 mac_direct_sdk_wsl_evidence_and_omniroute_retired" in proc.stdout
    assert "[PASS] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc.stdout
    assert "[PASS] #27 wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" in proc.stdout
    assert "cold_backup_path=none" in proc.stdout
    assert "cold_backup_executed=false" in proc.stdout


# ---------------------------------------------------------------------------
# 4b. Gate #24 Pass & Fail Controls (Ext4 Workspace + Path-Aware Doctor Mount,
#     Active-vs-Cold Isolation, and Authenticated Current Receipt Verification)
# ---------------------------------------------------------------------------
def test_gate24_pass_ext4_doctor_authenticated_receipt_and_non_executed_cold_backup(
    e2e_env: E2EFixtureEnv, tmp_path: Path
) -> None:
    cold_backup_dir = tmp_path / "cold_backup_9p"
    cold_canary = tmp_path / "cold_backup_executed.flag"
    cold_doctor = cold_backup_dir / "scripts" / "remote" / "noesis_remote_doctor.sh"
    _write_exec(
        cold_doctor,
        f"#!/usr/bin/env bash\ntouch {str(cold_canary)!r}\nexit 99\n",
    )
    e2e_env.state["wsl_mount_table"] = [
        {"target": str(cold_backup_dir.resolve()), "fstype": "9p", "source": "Z:\\\\noesis"},
    ]

    proc = e2e_env.run(extra_env={"WSL_COLD_BACKUP_PATH": str(cold_backup_dir)})
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc.stdout
    assert f"workspace_realpath={e2e_env.wsl_workspaces.resolve()}" in proc.stdout
    assert "workspace_fstype=ext4" in proc.stdout
    assert "selection_method=repo-remote" in proc.stdout
    assert f"doctor_realpath={e2e_env.wsl_doctor.resolve()}" in proc.stdout
    assert "doctor_fstype=ext4" in proc.stdout
    assert "cold_backup_fstype=9p" in proc.stdout
    assert "cold_backup_executed=false" in proc.stdout
    assert not cold_canary.exists(), "Cold backup doctor MUST NEVER be executed"


@pytest.mark.parametrize("bash_compat", [None, "compat32"])
def test_gate24_pass_ext4_doctor_single_quote_cold_backup_non_executed_compat32(
    e2e_env: E2EFixtureEnv,
    tmp_path: Path,
    bash_compat: str | None,
) -> None:
    cold_backup_dir = tmp_path / "cold'backup_9p"
    cold_canary = tmp_path / "cold_backup_sq_executed.flag"
    cold_doctor = cold_backup_dir / "scripts" / "remote" / "noesis_remote_doctor.sh"
    _write_exec(
        cold_doctor,
        f"#!/usr/bin/env bash\ntouch {str(cold_canary)!r}\nexit 99\n",
    )
    e2e_env.state["wsl_mount_table"] = [
        {"target": str(cold_backup_dir.resolve()), "fstype": "9p", "source": "Z:\\\\noesis"},
    ]

    proc = e2e_env.run(
        extra_env={"WSL_COLD_BACKUP_PATH": str(cold_backup_dir)},
        bash_compat=bash_compat,
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc.stdout
    assert f"workspace_realpath={e2e_env.wsl_workspaces.resolve()}" in proc.stdout
    assert "workspace_fstype=ext4" in proc.stdout
    assert f"doctor_realpath={e2e_env.wsl_doctor.resolve()}" in proc.stdout
    assert "doctor_fstype=ext4" in proc.stdout
    assert f"cold_backup_path={cold_backup_dir}" in proc.stdout
    assert f"cold_backup_realpath={cold_backup_dir.resolve()}" in proc.stdout
    assert "cold_backup_fstype=9p" in proc.stdout
    assert "cold_backup_executed=false" in proc.stdout
    assert not cold_canary.exists(), "Cold backup doctor MUST NEVER be executed"


@pytest.mark.parametrize("bash_compat", [None, "compat32"])
def test_gate24_fail_cold_backup_single_quote_symlink_probe_compat32(
    e2e_env: E2EFixtureEnv,
    tmp_path: Path,
    bash_compat: str | None,
) -> None:
    # Ordinary-entry symlink probe: WSL_COLD_BACKUP_PATH contains a single quote while
    # WSL_NOESIS_DOCTOR_PATH is a symlink without a single quote resolving inside it.
    # Under Bash <= 4.2 (compat32), corrupted shell_quote_posix caused L2193-2199 to fail open.
    cold_dir = tmp_path / "cold'backup_ext4"
    canary = tmp_path / "cold_backup_symlink_canary.flag"
    cold_doctor = cold_dir / "scripts" / "remote" / "noesis_remote_doctor.sh"
    _write_exec(
        cold_doctor,
        f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
        + _current_doctor_stdout_script().split("\n", 1)[1],
    )
    doctor_symlink = tmp_path / "doctor_symlink_ext4" / "noesis_remote_doctor.sh"
    doctor_symlink.parent.mkdir(parents=True, exist_ok=True)
    doctor_symlink.symlink_to(cold_doctor)
    e2e_env.wsl_doctor_receipt.write_text(
        json.dumps(
            _make_wsl_doctor_receipt(
                workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                doctor_path=str(cold_doctor.resolve()),
                selection_method="explicit-override",
            )
        ),
        encoding="utf-8",
    )

    proc = e2e_env.run(
        extra_env={
            "WSL_COLD_BACKUP_PATH": str(cold_dir),
            "WSL_NOESIS_DOCTOR_PATH": str(doctor_symlink),
        },
        bash_compat=bash_compat,
    )
    _assert_no_pwsh_unavailable(proc)
    assert proc.returncode != 0, (
        f"Gate #24 unexpectedly passed under {bash_compat!r} for single-quoted cold-backup symlink"
    )
    assert "[FAIL] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc.stdout
    assert not canary.exists(), (
        f"Cold-backup symlink doctor executed under {bash_compat!r} (canary_executed=True)"
    )
    assert "refusing execution" in (proc.stdout + proc.stderr)


def test_gate24_pass_inline_json_receipt_override_and_legacy_fallback_on_ext4(
    e2e_env: E2EFixtureEnv, tmp_path: Path
) -> None:
    # (1) Inline authenticated JSON receipt on stdout (no external receipt file required)
    inline_doc = _make_wsl_doctor_receipt(
        workspace_root=str(e2e_env.wsl_workspaces.resolve()),
        doctor_path=str(e2e_env.wsl_doctor.resolve()),
        selection_method="repo-remote",
    )
    _write_exec(
        e2e_env.wsl_doctor,
        f"#!/usr/bin/env bash\ncat <<'JSON'\n{json.dumps(inline_doc)}\nJSON\n",
    )
    proc_inline = e2e_env.run(config_overrides={"WSL_REMOTE_DOCTOR_RECEIPT_PATH": ""})
    assert proc_inline.returncode == 3, (
        f"stdout:\n{proc_inline.stdout}\nstderr:\n{proc_inline.stderr}"
    )
    assert "[PASS] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc_inline.stdout
    assert "selection_method=repo-remote" in proc_inline.stdout

    # (2) Explicit override on ext4
    override_doc_path = tmp_path / "ext4_override_doctor.sh"
    _write_exec(override_doc_path, _current_doctor_stdout_script())
    override_receipt = tmp_path / "override-receipt.json"
    override_receipt.write_text(
        json.dumps(
            _make_wsl_doctor_receipt(
                workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                doctor_path=str(override_doc_path.resolve()),
                selection_method="override",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    proc_override = e2e_env.run(
        extra_env={
            "WSL_NOESIS_DOCTOR_PATH": str(override_doc_path),
            "WSL_REMOTE_DOCTOR_RECEIPT_PATH": str(override_receipt),
        }
    )
    assert proc_override.returncode == 3, (
        f"stdout:\n{proc_override.stdout}\nstderr:\n{proc_override.stderr}"
    )
    assert "selection_method=override" in proc_override.stdout
    assert f"doctor_realpath={override_doc_path.resolve()}" in proc_override.stdout

    # (3) repo-legacy fallback (scripts/noesis_remote_doctor.sh on ext4)
    e2e_env.wsl_doctor.unlink()
    legacy_candidate = e2e_env.wsl_workspaces / "noesis" / "scripts" / "noesis_remote_doctor.sh"
    _write_exec(legacy_candidate, _current_doctor_stdout_script())
    legacy_receipt = tmp_path / "legacy-candidate-receipt.json"
    legacy_receipt.write_text(
        json.dumps(
            _make_wsl_doctor_receipt(
                workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                doctor_path=str(legacy_candidate.resolve()),
                selection_method="repo-legacy",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    proc_legacy = e2e_env.run(extra_env={"WSL_REMOTE_DOCTOR_RECEIPT_PATH": str(legacy_receipt)})
    assert proc_legacy.returncode == 3, (
        f"stdout:\n{proc_legacy.stdout}\nstderr:\n{proc_legacy.stderr}"
    )
    assert "selection_method=repo-legacy" in proc_legacy.stdout
    assert f"doctor_realpath={legacy_candidate.resolve()}" in proc_legacy.stdout


@pytest.mark.parametrize(
    ("shape_name", "passed_val", "extra_fields", "inline_json"),
    [
        (
            "shape_a_passed_11_failed_0",
            11,
            None,
            False,
        ),
        (
            "shape_b_all_counts_11_and_0",
            11,
            {
                "checks_passed": 11,
                "checks_total": 11,
                "total": 11,
                "checks_failed": 0,
                "skipped": 0,
                "checks_skipped": 0,
                "errors": 0,
            },
            False,
        ),
        (
            "shape_c_file_passed_true_checks_passed_11_with_checks_list",
            True,
            {
                "checks_passed": 11,
                "checks_total": 11,
                "errors": [],
                "checks": [
                    {"name": f"check_{idx + 1}", "passed": True, "ok": True, "status": "PASS"}
                    for idx in range(11)
                ],
            },
            False,
        ),
        (
            "shape_c_inline_passed_true_checks_passed_11_with_checks_list",
            True,
            {
                "checks_passed": 11,
                "checks_total": 11,
                "errors": [],
                "checks": [
                    {"name": f"check_{idx + 1}", "passed": True, "ok": True, "status": "PASS"}
                    for idx in range(11)
                ],
            },
            True,
        ),
    ],
)
def test_gate24_pass_consistent_11_of_11_receipt_shapes(
    e2e_env: E2EFixtureEnv,
    shape_name: str,
    passed_val: int | bool,
    extra_fields: dict[str, Any] | None,
    inline_json: bool,
) -> None:
    receipt = _make_wsl_doctor_receipt(
        workspace_root=str(e2e_env.wsl_workspaces.resolve()),
        doctor_path=str(e2e_env.wsl_doctor.resolve()),
        passed=passed_val,
        failed=0,
        extra=extra_fields,
    )
    config_overrides: dict[str, str] | None = None
    if inline_json:
        _write_exec(
            e2e_env.wsl_doctor,
            f"#!/usr/bin/env bash\ncat <<'JSON'\n{json.dumps(receipt)}\nJSON\n",
        )
        config_overrides = {"WSL_REMOTE_DOCTOR_RECEIPT_PATH": ""}
    else:
        e2e_env.wsl_doctor_receipt.write_text(json.dumps(receipt), encoding="utf-8")

    proc = e2e_env.run(config_overrides=config_overrides)
    assert proc.returncode == 3, (
        f"Gate #24 unexpectedly failed for {shape_name}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "=== E2E Gate Summary: PASS=36 HOLD=0 FAIL=0 SKIP=1 TOTAL=37 ===" in proc.stdout
    assert "[PASS] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc.stdout


@pytest.mark.parametrize(
    "case_name",
    [
        "active_doctor_directly_on_9p",
        "active_doctor_directly_on_drvfs_via_repo_fallback",
        "active_doctor_symlink_to_9p",
        "active_doctor_bind_mount_source_drvfs_bracket",
        "active_doctor_bind_mount_backing_9p_path",
        "doctor_override_pointing_to_cold_backup",
        "doctor_empty_output",
        "doctor_legacy_text_with_receipt",
        "doctor_legacy_text_without_receipt",
        "doctor_unauthenticated_text_only_without_receipt",
        "doctor_receipt_stale",
        "doctor_receipt_future",
        "doctor_receipt_mismatched_workspace",
        "doctor_receipt_mismatched_doctor_path",
        "doctor_receipt_mismatched_fstype",
        "doctor_receipt_bad_digest",
        "doctor_receipt_wrong_counts",
        "doctor_receipt_contradictory_passed_11_checks_passed_10",
        "doctor_receipt_contradictory_passed_11_checks_total_12",
        "doctor_receipt_contradictory_passed_11_total_12",
        "doctor_receipt_contradictory_passed_11_checks_failed_1",
        "doctor_receipt_contradictory_passed_11_skipped_1",
        "doctor_receipt_contradictory_passed_false_checks_passed_11",
        "doctor_receipt_contradictory_checks_list_mismatch",
        "doctor_inline_json_contradictory_passed_11_checks_total_12",
        "doctor_inline_json_stdout_contradictory_with_valid_receipt",
        "doctor_receipt_malformed_json_file",
        "doctor_stdout_malformed_json",
    ],
)
def test_gate24_fail_controls(e2e_env: E2EFixtureEnv, tmp_path: Path, case_name: str) -> None:
    extra_env: dict[str, str] = {}
    config_overrides: dict[str, str] | None = None
    canary = tmp_path / "forbidden_doctor_executed.flag"

    if case_name == "active_doctor_directly_on_9p":
        drvfs_dir = tmp_path / "drvfs_9p_mount"
        drvfs_doctor = drvfs_dir / "noesis" / "scripts" / "remote" / "noesis_remote_doctor.sh"
        _write_exec(
            drvfs_doctor,
            f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
            + _current_doctor_stdout_script().split("\n", 1)[1],
        )
        e2e_env.state["wsl_mount_table"] = [
            {"target": str(drvfs_dir.resolve()), "fstype": "9p", "source": "Z:\\\\"},
        ]
        extra_env["WSL_NOESIS_DOCTOR_PATH"] = str(drvfs_doctor)
    elif case_name == "active_doctor_directly_on_drvfs_via_repo_fallback":
        e2e_env.wsl_doctor.unlink()
        drvfs_repo = tmp_path / "drvfs_repo_mount" / "noesis"
        drvfs_doctor = drvfs_repo / "scripts" / "remote" / "noesis_remote_doctor.sh"
        _write_exec(
            drvfs_doctor,
            f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
            + _current_doctor_stdout_script().split("\n", 1)[1],
        )
        e2e_env.state["wsl_mount_table"] = [
            {"target": str(drvfs_repo.parent.resolve()), "fstype": "drvfs", "source": "Z:\\\\"},
        ]
        extra_env["WSL_NOESIS_REPO"] = str(drvfs_repo)
    elif case_name == "active_doctor_symlink_to_9p":
        drvfs_dir = tmp_path / "symlink_target_9p"
        drvfs_doctor = drvfs_dir / "noesis_remote_doctor.sh"
        _write_exec(
            drvfs_doctor,
            f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
            + _current_doctor_stdout_script().split("\n", 1)[1],
        )
        e2e_env.wsl_doctor.unlink()
        e2e_env.wsl_doctor.symlink_to(drvfs_doctor)
        e2e_env.state["wsl_mount_table"] = [
            {"target": str(drvfs_dir.resolve()), "fstype": "9p", "source": "Z:\\\\"},
        ]
    elif case_name == "active_doctor_bind_mount_source_drvfs_bracket":
        _write_exec(
            e2e_env.wsl_doctor,
            f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
            + _current_doctor_stdout_script().split("\n", 1)[1],
        )
        e2e_env.state["wsl_mount_table"] = [
            {
                "target": str(e2e_env.wsl_doctor.parent.resolve()),
                "fstype": "ext4",
                "source": "/dev/sdc[/mnt/z/noesis/scripts/remote]",
            },
        ]
    elif case_name == "active_doctor_bind_mount_backing_9p_path":
        backing_9p = tmp_path / "backing_9p_source"
        backing_9p.mkdir(parents=True, exist_ok=True)
        _write_exec(
            e2e_env.wsl_doctor,
            f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
            + _current_doctor_stdout_script().split("\n", 1)[1],
        )
        e2e_env.state["wsl_mount_table"] = [
            {"target": str(backing_9p.resolve()), "fstype": "9p", "source": "Z:\\\\noesis"},
            {
                "target": str(e2e_env.wsl_doctor.parent.resolve()),
                "fstype": "ext4",
                "source": str(backing_9p.resolve()),
            },
        ]
    elif case_name == "doctor_override_pointing_to_cold_backup":
        # Even if cold backup resides on ext4, active doctor override MUST NOT target it.
        cold_dir = tmp_path / "cold_backup_ext4"
        cold_doctor = cold_dir / "scripts" / "remote" / "noesis_remote_doctor.sh"
        _write_exec(
            cold_doctor,
            f"#!/usr/bin/env bash\ntouch {str(canary)!r}\n"
            + _current_doctor_stdout_script().split("\n", 1)[1],
        )
        extra_env["WSL_COLD_BACKUP_PATH"] = str(cold_dir)
        extra_env["WSL_NOESIS_DOCTOR_PATH"] = str(cold_doctor)
    elif case_name == "doctor_empty_output":
        _write_exec(e2e_env.wsl_doctor, "#!/usr/bin/env bash\nexit 0\n")
    elif case_name == "doctor_legacy_text_with_receipt":
        _write_exec(e2e_env.wsl_doctor, "#!/usr/bin/env bash\necho 'PASS=11 FAIL=0 (11/11)'\n")
    elif case_name == "doctor_legacy_text_without_receipt":
        _write_exec(e2e_env.wsl_doctor, "#!/usr/bin/env bash\necho 'PASS=11 FAIL=0 (11/11)'\n")
        config_overrides = {"WSL_REMOTE_DOCTOR_RECEIPT_PATH": ""}
    elif case_name == "doctor_unauthenticated_text_only_without_receipt":
        config_overrides = {"WSL_REMOTE_DOCTOR_RECEIPT_PATH": ""}
    elif case_name == "doctor_receipt_stale":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    timestamp_utc=_now_iso(-100000),
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_future":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    timestamp_utc=_now_iso(3600),
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_mismatched_workspace":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str((tmp_path / "wrong-workspace").resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_mismatched_doctor_path":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str((tmp_path / "other" / "noesis_remote_doctor.sh").resolve()),
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_mismatched_fstype":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    mount_fstype="9p",
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_bad_digest":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    tamper_digest=True,
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_wrong_counts":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=10,
                    failed=1,
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_passed_11_checks_passed_10":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=11,
                    failed=0,
                    extra={"checks_passed": 10, "checks_total": 11},
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_passed_11_checks_total_12":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=11,
                    failed=0,
                    extra={"checks_total": 12},
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_passed_11_total_12":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=11,
                    failed=0,
                    extra={"total": 12},
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_passed_11_checks_failed_1":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=11,
                    failed=0,
                    extra={"checks_failed": 1},
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_passed_11_skipped_1":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=11,
                    failed=0,
                    extra={"skipped": 1},
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_passed_false_checks_passed_11":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=False,
                    failed=0,
                    extra={"checks_passed": 11, "checks_total": 11},
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_receipt_contradictory_checks_list_mismatch":
        e2e_env.wsl_doctor_receipt.write_text(
            json.dumps(
                _make_wsl_doctor_receipt(
                    workspace_root=str(e2e_env.wsl_workspaces.resolve()),
                    doctor_path=str(e2e_env.wsl_doctor.resolve()),
                    passed=11,
                    failed=0,
                    extra={
                        "checks": [
                            {"name": f"check_{idx + 1}", "passed": True, "status": "PASS"}
                            for idx in range(10)
                        ]
                        + [{"name": "check_11", "passed": False, "status": "FAIL"}]
                    },
                )
            ),
            encoding="utf-8",
        )
    elif case_name == "doctor_inline_json_contradictory_passed_11_checks_total_12":
        inline_bad = _make_wsl_doctor_receipt(
            workspace_root=str(e2e_env.wsl_workspaces.resolve()),
            doctor_path=str(e2e_env.wsl_doctor.resolve()),
            passed=11,
            failed=0,
            extra={"checks_total": 12},
        )
        _write_exec(
            e2e_env.wsl_doctor,
            f"#!/usr/bin/env bash\ncat <<'JSON'\n{json.dumps(inline_bad)}\nJSON\n",
        )
        config_overrides = {"WSL_REMOTE_DOCTOR_RECEIPT_PATH": ""}
    elif case_name == "doctor_inline_json_stdout_contradictory_with_valid_receipt":
        inline_bad = _make_wsl_doctor_receipt(
            workspace_root=str(e2e_env.wsl_workspaces.resolve()),
            doctor_path=str(e2e_env.wsl_doctor.resolve()),
            passed=11,
            failed=0,
            extra={"checks_passed": 10, "checks_total": 11},
        )
        _write_exec(
            e2e_env.wsl_doctor,
            f"#!/usr/bin/env bash\ncat <<'JSON'\n{json.dumps(inline_bad)}\nJSON\n",
        )
    elif case_name == "doctor_receipt_malformed_json_file":
        e2e_env.wsl_doctor_receipt.write_text("{not-valid-json", encoding="utf-8")
    elif case_name == "doctor_stdout_malformed_json":
        _write_exec(e2e_env.wsl_doctor, "#!/usr/bin/env bash\necho '{not-valid-json'\n")
        config_overrides = {"WSL_REMOTE_DOCTOR_RECEIPT_PATH": ""}

    proc = e2e_env.run(extra_env=extra_env, config_overrides=config_overrides)
    _assert_no_pwsh_unavailable(proc)
    assert proc.returncode == 1, f"Gate #24 unexpectedly returned {proc.returncode} for {case_name}"
    assert "[FAIL] #24 wsl_l0_ext4_and_remote_doctor_11_of_11" in proc.stdout
    assert not canary.exists(), f"Forbidden doctor was executed in case {case_name}"


# ---------------------------------------------------------------------------
# 5. Windows 51 Receiver Controls (Gates #8, #11, #35, #36 CRITICAL FIX)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("gate_num", "gate_id", "case_name"),
    [
        (8, "orca_status_ready_all_3_planes", "authenticode_invalid"),
        (8, "orca_status_ready_all_3_planes", "signer_mismatch"),
        (8, "orca_status_ready_all_3_planes", "exe_sha_mismatch"),
        (8, "orca_status_ready_all_3_planes", "rollback_inside_orca_updater"),
        (11, "windows_orca_zero_bots_option_a", "win_bots_dir_non_empty"),
        (35, "windows_phase3b_receipt_display_defender_vhdx", "win_agy_18_of_18_fail"),
        (35, "windows_phase3b_receipt_display_defender_vhdx", "win_prek_ver_mismatch"),
        (35, "windows_phase3b_receipt_display_defender_vhdx", "win_legacy_lnk_present"),
        (
            36,
            "windows_safety_paper_farm_keepup_shares_tailscale",
            "paper_farm_disabled_without_hold_reason_fails",
        ),
        (
            36,
            "windows_safety_paper_farm_keepup_shares_tailscale",
            "paper_farm_ready_disabled_flag_fails",
        ),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "resilient_task_present_fails"),
        (
            36,
            "windows_safety_paper_farm_keepup_shares_tailscale",
            "resilient_task_access_denied_fails",
        ),
        (
            36,
            "windows_safety_paper_farm_keepup_shares_tailscale",
            "resilient_task_subsystem_unavailable_fails",
        ),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "keepup_ready_fails"),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "cutover_triggers_enabled_fails"),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "unprotected_smb_fails"),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "ts_funnel_enabled_fails"),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "ts_6771_present_fails"),
        (36, "windows_safety_paper_farm_keepup_shares_tailscale", "ts_serve_parity_count_fails"),
    ],
)
def test_windows_51_receiver_controls_fail_closed(
    e2e_env: E2EFixtureEnv, gate_num: int, gate_id: str, case_name: str
) -> None:
    extra_env: dict[str, str] = {}
    if case_name == "authenticode_invalid":
        e2e_env.state["win_orca_authenticode"] = "NotSigned"
    elif case_name == "signer_mismatch":
        e2e_env.state["win_orca_signer"] = "CN=Unknown Signer"
    elif case_name == "exe_sha_mismatch":
        e2e_env.state["win_orca_exe_sha"] = "0" * 64
    elif case_name == "rollback_inside_orca_updater":
        extra_env["WIN_ORCA_ROLLBACK_PATH"] = "C:\\ProgramData\\orca-updater\\orca-setup.exe"
    elif case_name == "win_bots_dir_non_empty":
        e2e_env.state["win_bots_dir_count"] = 1
    elif case_name == "win_agy_18_of_18_fail":
        e2e_env.state["win_agy_verify_ok"] = False
    elif case_name == "win_prek_ver_mismatch":
        e2e_env.state["win_prek_ver"] = "0.5.0"
    elif case_name == "win_legacy_lnk_present":
        e2e_env.state["win_legacy_lnk_present"] = True
    elif case_name == "paper_farm_disabled_without_hold_reason_fails":
        e2e_env.state["win_paper_farm_state"] = "Disabled"
        e2e_env.state["win_paper_farm_enabled"] = False
    elif case_name == "paper_farm_ready_disabled_flag_fails":
        e2e_env.state["win_paper_farm_state"] = "Ready"
        e2e_env.state["win_paper_farm_enabled"] = False
    elif case_name == "resilient_task_present_fails":
        e2e_env.state["win_resilient_task_present"] = True
    elif case_name == "resilient_task_access_denied_fails":
        e2e_env.state["win_resilient_task_query_mode"] = "access_denied"
    elif case_name == "resilient_task_subsystem_unavailable_fails":
        e2e_env.state["win_resilient_task_query_mode"] = "unavailable"
    elif case_name == "keepup_ready_fails":
        e2e_env.state["win_keepup_state"] = "Ready"
        e2e_env.state["win_keepup_enabled"] = True
    elif case_name == "cutover_triggers_enabled_fails":
        e2e_env.state["win_cutover_triggers_enabled"] = 1
    elif case_name == "unprotected_smb_fails":
        e2e_env.state["win_unprotected_smb"] = True
    elif case_name == "ts_funnel_enabled_fails":
        e2e_env.state["ts_serve_json"]["AllowFunnel"] = {"example-host.ts.net:443": True}
    elif case_name == "ts_6771_present_fails":
        e2e_env.state["ts_serve_json"]["TCP"]["6771"] = {"TCPForward": "127.0.0.1:6771"}
    elif case_name == "ts_serve_parity_count_fails":
        extra_env["EXPECTED_TS_SERVE_TCP_COUNT"] = "99"

    proc = e2e_env.run(extra_env=extra_env)
    _assert_no_pwsh_unavailable(proc)
    assert proc.returncode == 1, (
        f"Gate #{gate_num} unexpectedly returned {proc.returncode} for {case_name}"
    )
    assert f"[FAIL] #{gate_num:02d} {gate_id}" in proc.stdout


def test_ms_store_pwsh_resolution_via_userprofile_wsl(
    e2e_env: E2EFixtureEnv, tmp_path: Path
) -> None:
    # Verify MS Store AppData/Local/Microsoft/WindowsApps/pwsh.exe path discovery works cleanly.
    fake_profile = tmp_path / "win_profile"
    ms_store_pwsh = fake_profile / "AppData" / "Local" / "Microsoft" / "WindowsApps" / "pwsh.exe"
    ms_store_pwsh.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(e2e_env.wsl_bin / "pwsh.exe", ms_store_pwsh)
    (e2e_env.wsl_bin / "pwsh.exe").unlink()

    proc = e2e_env.run(
        config_overrides={"WIN_PWSH_EXE": "", "WIN_USERPROFILE_WSL": str(fake_profile)},
    )
    assert proc.returncode == 3, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "[PASS] #35 windows_phase3b_receipt_display_defender_vhdx" in proc.stdout
    assert "[PASS] #36 windows_safety_paper_farm_keepup_shares_tailscale" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Complete Fail-Closed Coverage for ALL 35 Remaining Gates
#    (#01..#19, #21..#26, #28..#37 — combined with #20 and #27 above = 37/37!)
# ---------------------------------------------------------------------------
REMAINING_35_GATE_CASES: list[tuple[int, str]] = [
    (idx, gate_id)
    for idx, gate_id in enumerate(EXPECTED_CANONICAL_GATES, start=1)
    if idx not in (20, 27)
]
assert len(REMAINING_35_GATE_CASES) == 35


@pytest.mark.parametrize(("gate_num", "gate_id"), REMAINING_35_GATE_CASES)
def test_remaining_35_gates_each_fail_closed(
    e2e_env: E2EFixtureEnv, gate_num: int, gate_id: str
) -> None:
    extra_args: list[str] = ["--with-live-smoke"] if gate_num == 37 else []
    extra_env: dict[str, str] = {}

    if gate_num == 1:
        extra_env["EXPECTED_MIRROR_SPEC_SHA256"] = "0" * 64
    elif gate_num == 2:
        e2e_env.state["open_ports"][f"{WIN_HOST_SYNTH}:6768"] = False
    elif gate_num == 3:
        e2e_env.state["open_ports"][f"{WIN_HOST_SYNTH}:6770"] = False
    elif gate_num == 4:
        e2e_env.state["port_6771_open"] = True
    elif gate_num == 5:
        e2e_env.state["mac_broker_port_lsof"] = True
    elif gate_num == 6:
        e2e_env.state["mac_serve_running"] = False
    elif gate_num == 7:
        e2e_env.state["mac_env_has_6771"] = True
    elif gate_num == 8:
        e2e_env.state["win_app_running"] = False
    elif gate_num == 9:
        e2e_env.state["wsl_bots"] = ["BOT-ALPHA"]
    elif gate_num == 10:
        e2e_env.state["wsl_missing_runtime"] = True
    elif gate_num == 11:
        e2e_env.state["win_local_bot_present"] = True
    elif gate_num == 12:
        e2e_env.state["mac_wsl_auto_overlap"] = True
    elif gate_num == 13:
        e2e_env.state["mac_missing_runtime"] = True
    elif gate_num == 14:
        extra_env["EXPECTED_AGY_HEAD_SHA"] = "f" * 40
    elif gate_num == 15:
        (e2e_env.mac_agy_repo / "scripts" / "audit_ecosystem_hygiene.py").write_text(
            "import json; print(json.dumps({'summary': {'status': 'FAIL'}}))\n",
            encoding="utf-8",
        )
    elif gate_num == 16:
        _write_exec(e2e_env.mac_agy_repo / "scripts" / "check.sh", "#!/usr/bin/env bash\nexit 1\n")
    elif gate_num == 17:
        extra_env["EXPECTED_MAC_ECO_HEAD_SHA"] = "f" * 40
    elif gate_num == 18:
        e2e_env.state["mac_just_doctor_ok"] = False
    elif gate_num == 19:
        _write_exec(
            e2e_env.mac_eco_repo / "scripts" / "verify_clean_install_layers.sh",
            "#!/usr/bin/env bash\nexit 1\n",
        )
    elif gate_num == 21:
        e2e_env.state["wsl_uname"] = "Darwin"
    elif gate_num == 22:
        e2e_env.state["wsl_to_mac_6768_ok"] = False
    elif gate_num == 23:
        e2e_env.state["wsl_tcp_cc"] = "cubic"
    elif gate_num == 24:
        e2e_env.state["wsl_workspaces_fstype"] = "9p"
    elif gate_num == 25:
        e2e_env.state["wsl_ss_has_6771"] = True
    elif gate_num == 26:
        e2e_env.state["wsl_oomd_active"] = "inactive"
    elif gate_num == 28:
        e2e_env.state["wsl_ollama_non_embed"] = True
    elif gate_num == 29:
        (e2e_env.wsl_home / ".codex" / "config.toml").write_text(
            'service_tier = "default"\n', encoding="utf-8"
        )
    elif gate_num == 30:
        e2e_env.state["wsl_ruff_ver"] = "0.1.0"
    elif gate_num == 31:
        e2e_env.state["wsl_plugin_bad_ver"] = True
    elif gate_num == 32:
        e2e_env.state["wsl_cbm_ready"] = False
    elif gate_num == 33:
        e2e_env.state["wsl_ast_grep_ok"] = False
    elif gate_num == 34:
        _write_exec(e2e_env.wsl_agy_repo / "scripts" / "check.sh", "#!/usr/bin/env bash\nexit 1\n")
    elif gate_num == 35:
        e2e_env.win_phase3b_receipt.write_text(
            json.dumps({"ok": False, "status": "failed"}), encoding="utf-8"
        )
    elif gate_num == 36:
        e2e_env.state["win_paper_farm_state"] = "Disabled"
        e2e_env.state["win_paper_farm_enabled"] = False
    elif gate_num == 37:
        e2e_env.state["gh_pr_merged"] = False
    else:
        pytest.fail(f"Unhandled gate_num={gate_num}")

    proc = e2e_env.run(extra_args=extra_args, extra_env=extra_env)
    _assert_no_pwsh_unavailable(proc)
    assert proc.returncode == 1, (
        f"Gate #{gate_num:02d} ({gate_id}) expected exit 1, got {proc.returncode}"
    )
    assert f"[FAIL] #{gate_num:02d} {gate_id}" in proc.stdout, (
        f"Expected [FAIL] #{gate_num:02d} {gate_id} in stdout:\n{proc.stdout}"
    )


# ---------------------------------------------------------------------------
# 7. pwsh Probe Isolation, Retry, Diagnostics & False-Green Guard (offline unit tests)
# ---------------------------------------------------------------------------
_THIS_MODULE = sys.modules[__name__]
_PWSH_UNAVAILABLE_LINE = "FAIL: real Linux pwsh binary not available for TF-02 PowerShell execution"


@pytest.fixture
def fake_pwsh_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pin discovery to one fake executable first; no real pwsh, mise or sleep is ever run."""
    fake = tmp_path / "fake_pwsh_bin" / "pwsh"
    fake.parent.mkdir()
    _write_exec(fake, "#!/bin/sh\nexit 97\n")
    monkeypatch.setenv("E2E_PWSH_BIN", str(fake))
    monkeypatch.setenv("HOME", str(tmp_path / "home_without_mise"))
    monkeypatch.setattr(shutil, "which", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_THIS_MODULE, "_PWSH_PROBE_DIAGNOSTICS", [])
    return fake.resolve()


def test_pwsh_probe_uses_fresh_isolated_home_and_disables_telemetry_and_update_check(
    fake_pwsh_candidate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_homes: list[Path] = []

    def _fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        # Asserted in here, while the per-probe TemporaryDirectory still exists.
        env = kwargs["env"]
        home = Path(env["HOME"])
        assert home.is_dir()
        assert home.name.startswith("e2e_pwsh_probe_")
        assert home != Path(tempfile.gettempdir())
        for xdg_name in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
            xdg_dir = Path(env[xdg_name])
            assert xdg_dir.is_dir()
            assert xdg_dir.parent == home
        assert env["POWERSHELL_TELEMETRY_OPTOUT"] == "1"
        assert env["POWERSHELL_UPDATECHECK"] == "Off"
        assert env["PATH"] == SAFE_SYSTEM_PATH
        assert kwargs["timeout"] == 30
        assert argv == [
            str(fake_pwsh_candidate),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "exit 0",
        ]
        probe_homes.append(home)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    assert _resolve_pwsh_bin() == str(fake_pwsh_candidate)
    assert _resolve_pwsh_bin() == str(fake_pwsh_candidate)
    assert len(probe_homes) == 2
    assert probe_homes[0] != probe_homes[1]
    assert not any(home.exists() for home in probe_homes)
    assert _PWSH_PROBE_DIAGNOSTICS == []


def test_pwsh_probe_retries_once_on_timeout_then_succeeds(
    fake_pwsh_candidate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe_homes: list[str] = []
    sleeps: list[float] = []

    def _fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        probe_homes.append(kwargs["env"]["HOME"])
        if len(probe_homes) == 1:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], stderr=b"cold start stalled")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(_THIS_MODULE, "time", types.SimpleNamespace(sleep=sleeps.append))

    assert _resolve_pwsh_bin() == str(fake_pwsh_candidate)
    assert len(probe_homes) == 2
    assert probe_homes[0] != probe_homes[1]
    assert sleeps == [0.5]
    assert len(_PWSH_PROBE_DIAGNOSTICS) == 1
    diagnostic = _PWSH_PROBE_DIAGNOSTICS[0]
    assert diagnostic.startswith(f"{fake_pwsh_candidate} attempt 1/2: timed out after 30s")
    assert "cold start stalled" in diagnostic


@pytest.mark.parametrize(
    ("failure_mode", "expected_calls", "expected_sleeps", "expected_fragments"),
    [
        (
            "timeout",
            2,
            [0.5],
            ("attempt 1/2: timed out after 30s", "attempt 2/2: timed out after 30s"),
        ),
        ("nonzero_exit", 1, [], ("attempt 1/2: rc=134; stderr:",)),
        ("os_error", 1, [], ("attempt 1/2: PermissionError:",)),
    ],
)
def test_pwsh_probe_records_bounded_diagnostics_when_every_candidate_fails(
    fake_pwsh_candidate: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
    expected_calls: int,
    expected_sleeps: list[float],
    expected_fragments: tuple[str, ...],
) -> None:
    fake_calls = 0
    sleeps: list[float] = []

    def _fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal fake_calls
        if argv[0] != str(fake_pwsh_candidate):
            # Any real pwsh installed on this host is rejected too, without being executed.
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="host pwsh rejected")
        fake_calls += 1
        if failure_mode == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], stderr=None)
        if failure_mode == "os_error":
            raise PermissionError("synthetic exec denial")
        return subprocess.CompletedProcess(
            argv, 134, stdout="", stderr="noise " * 2000 + "synthetic runtime abort"
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(_THIS_MODULE, "time", types.SimpleNamespace(sleep=sleeps.append))

    assert _resolve_pwsh_bin() is None
    assert fake_calls == expected_calls
    assert sleeps == expected_sleeps
    fake_diagnostics = [
        d for d in _PWSH_PROBE_DIAGNOSTICS if d.startswith(str(fake_pwsh_candidate))
    ]
    assert len(fake_diagnostics) == expected_calls
    for fragment, diagnostic in zip(expected_fragments, fake_diagnostics, strict=True):
        assert fragment in diagnostic
    if failure_mode == "nonzero_exit":
        assert fake_diagnostics[0].endswith("synthetic runtime abort")
    assert len(_PWSH_PROBE_DIAGNOSTICS) <= _PWSH_PROBE_DIAGNOSTICS_MAX
    assert all(len(d) < 600 for d in _PWSH_PROBE_DIAGNOSTICS)
    summary = _pwsh_probe_diagnostics_summary()
    assert summary.startswith("pwsh probe diagnostics:\n  - ")
    assert expected_fragments[0] in summary


def test_pwsh_probe_diagnostics_stay_bounded_and_name_a_host_without_candidates(
    fake_pwsh_candidate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del fake_pwsh_candidate
    for idx in range(_PWSH_PROBE_DIAGNOSTICS_MAX * 3):
        _record_pwsh_probe_diagnostic(f"synthetic diagnostic {idx}")
    assert len(_PWSH_PROBE_DIAGNOSTICS) == _PWSH_PROBE_DIAGNOSTICS_MAX
    assert (
        _PWSH_PROBE_DIAGNOSTICS[-1] == f"synthetic diagnostic {_PWSH_PROBE_DIAGNOSTICS_MAX * 3 - 1}"
    )

    def _unexpected_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        raise AssertionError(f"no candidate is executable, yet a probe ran: {argv}")

    monkeypatch.setattr(subprocess, "run", _unexpected_run)
    monkeypatch.setattr(os, "access", lambda *_args, **_kwargs: False)

    assert _resolve_pwsh_bin() is None
    assert len(_PWSH_PROBE_DIAGNOSTICS) == 1
    assert "no executable non-shim pwsh candidate found" in _PWSH_PROBE_DIAGNOSTICS[0]


def test_ensure_pwsh_bin_retries_an_import_time_miss_and_caches_the_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved_path = str(tmp_path / "resolved_pwsh")
    outcomes: list[str | None] = [None, resolved_path]
    resolve_calls = 0

    def _fake_resolve() -> str | None:
        nonlocal resolve_calls
        resolve_calls += 1
        return outcomes[resolve_calls - 1]

    monkeypatch.setattr(_THIS_MODULE, "PWSH_BIN", None)
    monkeypatch.setattr(_THIS_MODULE, "_resolve_pwsh_bin", _fake_resolve)

    assert _ensure_pwsh_bin() is None
    assert _ensure_pwsh_bin() == resolved_path
    assert _ensure_pwsh_bin() == resolved_path
    assert resolve_calls == 2
    assert resolved_path == PWSH_BIN


def test_pwsh_exe_wrapper_reports_probe_diagnostics_when_pwsh_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_THIS_MODULE, "_ensure_pwsh_bin", lambda: None)
    monkeypatch.setattr(
        _THIS_MODULE,
        "_PWSH_PROBE_DIAGNOSTICS",
        ["synthetic-pwsh attempt 2/2: timed out after 30s; stderr: <none>"],
    )
    env = E2EFixtureEnv(tmp_path)

    proc = subprocess.run(
        [PYTHON_BIN, str(env.wsl_bin / "pwsh.exe"), "-EncodedCommand", "AAAA"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr == (
        f"{_PWSH_UNAVAILABLE_LINE}\n"
        "pwsh probe diagnostics:\n"
        "  - synthetic-pwsh attempt 2/2: timed out after 30s; stderr: <none>\n"
    )
    with pytest.raises(AssertionError, match="False-green guard"):
        _assert_no_pwsh_unavailable(proc)


def test_pwsh_exe_wrapper_isolates_xdg_state_per_invocation_and_preserves_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_root = tmp_path / "fixture"
    fixture_root.mkdir()
    env_dump = tmp_path / "pwsh_env_dump.jsonl"
    fake_pwsh = tmp_path / "fake_pwsh_bin" / "pwsh"
    fake_pwsh.parent.mkdir()
    _write_exec(
        fake_pwsh,
        f"""#!/usr/bin/env python3
import json, os, sys
xdg_names = ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME")
names = ("HOME", "WIN_USERPROFILE_WSL", "POWERSHELL_TELEMETRY_OPTOUT", "POWERSHELL_UPDATECHECK")
record = {{name: os.environ.get(name) for name in names + xdg_names}}
record["xdg_dirs_exist"] = all(os.path.isdir(os.environ.get(name, "")) for name in xdg_names)
record["argv"] = sys.argv[1:4]
record["script"] = open(sys.argv[4], encoding="utf-8").read()
with open({str(env_dump)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(record) + "\\n")
sys.exit(7)
""",
    )
    monkeypatch.setattr(_THIS_MODULE, "_ensure_pwsh_bin", lambda: str(fake_pwsh))
    env = E2EFixtureEnv(fixture_root)
    caller_home = tmp_path / "caller_home"
    caller_home.mkdir()
    caller_profile = str(tmp_path / "caller_win_profile")
    encoded = base64.b64encode("Write-Output 'synthetic-body'".encode("utf-16le")).decode("ascii")

    for _ in range(2):
        proc = subprocess.run(
            [PYTHON_BIN, str(env.wsl_bin / "pwsh.exe"), "-EncodedCommand", encoded],
            env={
                "PATH": f"{env.wsl_bin}:{SAFE_SYSTEM_PATH}",
                "HOME": str(caller_home),
                "WIN_USERPROFILE_WSL": caller_profile,
                "LANG": "C.UTF-8",
            },
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 7, proc.stderr
        _assert_no_pwsh_unavailable(proc)
    records: list[dict[str, Any]] = [
        json.loads(line) for line in env_dump.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 2
    xdg_names = ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME")
    for record in records:
        assert record["HOME"] == str(caller_home)
        assert record["WIN_USERPROFILE_WSL"] == caller_profile
        assert record["POWERSHELL_TELEMETRY_OPTOUT"] == "1"
        assert record["POWERSHELL_UPDATECHECK"] == "Off"
        assert record["xdg_dirs_exist"] is True
        assert record["argv"] == ["-NoProfile", "-NonInteractive", "-File"]
        assert record["script"].endswith("Write-Output 'synthetic-body'\n")
        xdg_roots = {Path(record[name]).parent for name in xdg_names}
        assert len(xdg_roots) == 1
        (xdg_root,) = xdg_roots
        assert xdg_root.name.startswith("e2e_pwsh_xdg_")
        assert caller_home not in xdg_root.parents
        assert not xdg_root.exists()
    assert records[0]["XDG_CACHE_HOME"] != records[1]["XDG_CACHE_HOME"]


def test_pwsh_unavailable_fixture_trips_the_false_green_guard_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A worker without pwsh still gets exit 1 and "[FAIL] #36" from the real runner, which
    # is all the Gate #36 fail-controls used to assert. Only the guard tells the two apart.
    monkeypatch.setattr(_THIS_MODULE, "_ensure_pwsh_bin", lambda: None)
    env = E2EFixtureEnv(tmp_path)
    env.state["win_paper_farm_state"] = "Disabled"
    env.state["win_paper_farm_enabled"] = False

    proc = env.run()
    assert proc.returncode == 1
    assert "[FAIL] #36 windows_safety_paper_farm_keepup_shares_tailscale" in proc.stdout
    assert _PWSH_UNAVAILABLE_LINE in proc.stderr
    with pytest.raises(AssertionError, match="False-green guard"):
        _assert_no_pwsh_unavailable(proc)


@pytest.mark.parametrize("stream_name", ["stderr", "stdout"])
def test_assert_no_pwsh_unavailable_fails_loudly_on_the_unavailable_marker(
    stream_name: str,
) -> None:
    streams = {"stdout": "[FAIL] #35 windows_phase3b_receipt_display_defender_vhdx\n", "stderr": ""}
    streams[stream_name] += f"{_PWSH_UNAVAILABLE_LINE}\n"
    proc = subprocess.CompletedProcess(
        args=["bash"], returncode=1, stdout=streams["stdout"], stderr=streams["stderr"]
    )
    with pytest.raises(AssertionError, match="False-green guard") as exc_info:
        _assert_no_pwsh_unavailable(proc)
    assert f"no real Linux pwsh on {stream_name}" in str(exc_info.value)
    assert _PWSH_UNAVAILABLE_LINE in str(exc_info.value)


def test_assert_no_pwsh_unavailable_accepts_a_fail_control_that_ran_real_pwsh() -> None:
    proc = subprocess.CompletedProcess(
        args=["bash"],
        returncode=1,
        stdout="[FAIL] #35 windows_phase3b_receipt_display_defender_vhdx\n",
        stderr="FAIL: Phase3b receipt reports ok=false\n",
    )
    _assert_no_pwsh_unavailable(proc)
