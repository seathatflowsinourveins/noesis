#!/usr/bin/env python3
"""Official-CLI wrapper for Orca native multi-account inspection & rate-limit failover."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DEFAULT_DATA_ROOT = Path(
    os.environ.get("TIER0_DATA_ROOT", "").strip()
    or (r"Z:\sota-data" if os.name == "nt" else "/mnt/z/sota-data")
)
DEFAULT_MANIFEST_PATH = _DEFAULT_DATA_ROOT / "manifests" / "orca_account_failover_status.json"
DEFAULT_OMNIROUTE_BASE_URL = (
    os.environ.get("OMNIROUTE_BASE_URL", "").strip() or "http://127.0.0.1:20128"
)
FAILOVER_AGENTS = ("claude", "codex")
SUPPORTED_AGENTS = ("claude", "codex", "antigravity")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LINUX_GNOME_ORCA_PATH = Path("/usr/bin/orca")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CRED_KEY_PATTERN = r"(?:token|secret|key|password|authorization|cookie|bearer)"
_DOUBLE_QUOTED_CREDENTIAL_RE = re.compile(
    rf'(?i)("[^"]*{_CRED_KEY_PATTERN}[^"]*"\s*:\s*")((?:[^"\\]|\\.)*)(")'
)
_SINGLE_QUOTED_CREDENTIAL_RE = re.compile(
    rf"(?i)('[^']*{_CRED_KEY_PATTERN}[^']*'\s*:\s*')((?:[^'\\]|\\.)*)(')"
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~+/=-]+|"
    r"\b(?:sk|pk|ak|PK|AK)[-_A-Za-z0-9]{12,}\b|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b|"
    r"(?i:(?:access_token|refresh_token|api_key|secret_key|authorization|token))\s*[:=]\s*[^\s,;\"']+)"
)
_SAFE_ERROR_FIELDS = ("ok", "error", "code", "message")
_SAFE_NESTED_ERROR_SUBKEYS = ("code", "type", "message")


def _mask_email(raw: str | None) -> str:
    value = str(raw or "").strip()
    if not value or "@" not in value:
        return value
    local, domain = value.split("@", 1)
    masked_local = "*" * len(local) if len(local) <= 2 else f"{local[:2]}***"
    return f"{masked_local}@{domain}"


def _extract_pct(bucket: dict[str, Any] | None) -> float | None:
    if not isinstance(bucket, dict):
        return None
    raw = bucket.get("usedPercent")
    if isinstance(raw, (int, float)):
        return float(raw)
    return None


def _account_dedup_key(account: dict[str, Any]) -> str:
    for field in ("organizationUuid", "providerAccountId", "email", "id"):
        val = str(account.get(field) or "").strip()
        if val:
            return val
    return ""


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _parse_candidate_health(
    account_id: str,
    *,
    label: str,
    plan_type: str | None,
    rate_limits: dict[str, Any] | None,
    is_active: bool,
    threshold_pct: float,
    include_fable: bool,
) -> dict[str, Any]:
    rl = _as_dict(rate_limits)
    status = str(rl.get("status") or "unknown")
    usage_meta = _as_dict(rl.get("usageMetadata"))
    failure_kind = str(usage_meta.get("failureKind") or "")
    session_pct = _extract_pct(rl.get("session"))
    weekly_pct = _extract_pct(rl.get("weekly"))
    fable_pct = _extract_pct(rl.get("fableWeekly"))

    is_rate_limited = status == "error" and failure_kind == "rate-limited"
    over_threshold = any(
        pct is not None and pct >= threshold_pct
        for pct in (
            session_pct,
            weekly_pct,
            fable_pct if include_fable else None,
        )
    )
    needs_switch = bool(is_rate_limited or over_threshold)
    healthy = bool(status == "ok" and not needs_switch)

    return {
        "account_id": account_id,
        "label": label,
        "plan_type": str(plan_type or rl.get("planType") or ""),
        "status": status,
        "failure_kind": failure_kind,
        "session_used_pct": session_pct,
        "weekly_used_pct": weekly_pct,
        "fable_weekly_used_pct": fable_pct,
        "is_active": is_active,
        "needs_switch": needs_switch,
        "healthy": healthy,
    }


def _candidate_sort_key(cand: dict[str, Any]) -> tuple[int, float, float, int]:
    healthy_rank = 0 if cand["healthy"] else 1
    weekly_rank = cand["weekly_used_pct"] if cand["weekly_used_pct"] is not None else 999.0
    session_rank = cand["session_used_pct"] if cand["session_used_pct"] is not None else 999.0
    default_rank = 1 if cand["account_id"] == "system" else 0
    return (healthy_rank, weekly_rank, session_rank, default_rank)


def evaluate_antigravity_health(
    orca_payload: dict[str, Any],
    *,
    threshold_pct: float = 95.0,
) -> dict[str, Any]:
    """Evaluate Antigravity account readiness & rate-limit status from Orca JSON payload."""
    result = _as_dict(orca_payload.get("result"))
    section = _as_dict(result.get("antigravity"))
    rate_root = _as_dict(result.get("rateLimits"))
    active_id = (
        str(section.get("activeAccountId") or section.get("selectedAccountId") or "").strip()
        or None
    )
    accounts = _as_list(section.get("accounts"))
    rl_map: dict[str, dict[str, Any]] = {}
    for item in _as_list(rate_root.get("antigravityAccounts")):
        if isinstance(item, dict) and item.get("accountId"):
            rl_map[str(item["accountId"])] = _as_dict(item.get("rateLimits") or item)

    candidates: list[dict[str, Any]] = []
    seen_dedup_keys: set[str] = set()
    for acc in accounts:
        if not isinstance(acc, dict):
            continue
        acc_id = str(acc.get("id") or acc.get("accountId") or "").strip()
        if not acc_id:
            continue
        dedup_k = _account_dedup_key(acc)
        if dedup_k and dedup_k in seen_dedup_keys:
            continue
        if dedup_k:
            seen_dedup_keys.add(dedup_k)
        candidates.append(
            _parse_candidate_health(
                acc_id,
                label=_mask_email(acc.get("email") or acc.get("label")),
                plan_type=str(acc.get("planType") or ""),
                rate_limits=rl_map.get(acc_id),
                is_active=(acc_id == active_id),
                threshold_pct=threshold_pct,
                include_fable=False,
            )
        )

    active_health = next((c for c in candidates if c["is_active"]), None)
    signed_out = bool(section.get("chatAgySignedOut"))
    chat_uses_agy = bool(section.get("chatUsesAgy"))
    if active_health is not None:
        active_status = str(active_health["status"])
    elif signed_out or not accounts:
        active_status = "signed_out" if signed_out else "unconfigured"
    else:
        active_status = "configured"

    needs_switch = bool(active_health["needs_switch"]) if active_health else False
    alternates = sorted(
        [c for c in candidates if not c["is_active"]],
        key=_candidate_sort_key,
    )
    healthy_alternates = [c for c in alternates if c["healthy"]]
    recommended_target = healthy_alternates[0]["account_id"] if healthy_alternates else None

    return {
        "agent": "antigravity",
        "active_account_id": active_id,
        "active_label": active_health["label"] if active_health else "",
        "active_status": active_status,
        "active_session_used_pct": active_health["session_used_pct"] if active_health else None,
        "active_weekly_used_pct": active_health["weekly_used_pct"] if active_health else None,
        "active_fable_weekly_used_pct": None,
        "chat_uses_agy": chat_uses_agy,
        "chat_agy_signed_out": signed_out,
        "needs_switch": needs_switch,
        "recommended_target": recommended_target if needs_switch else None,
        "healthy_alternates_count": len(healthy_alternates),
        "candidates": candidates,
        "switched": False,
        "switch_result": None,
    }


def probe_omniroute_health(
    base_url: str = DEFAULT_OMNIROUTE_BASE_URL,
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Probe loopback OmniRoute `/v1/models` for combo availability (read-only, fail-soft)."""
    clean_base = str(base_url or DEFAULT_OMNIROUTE_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean_base)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _LOOPBACK_HOSTS:
        return {
            "base_url": clean_base,
            "reachable": False,
            "healthy": False,
            "total_models": 0,
            "combo_count": 0,
            "combos": [],
            "default_coding_combo_available": False,
            "latency_ms": None,
            "error": "non_loopback_base_url_refused",
        }

    models_url = f"{clean_base}/v1/models"
    req = urllib.request.Request(models_url, headers={"Accept": "application/json"})  # noqa: S310
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            raw_body = resp.read().decode("utf-8", errors="replace")
            status_code = getattr(resp, "status", 200)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "base_url": clean_base,
            "reachable": False,
            "healthy": False,
            "total_models": 0,
            "combo_count": 0,
            "combos": [],
            "default_coding_combo_available": False,
            "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
            "error": _redact_sensitive_text(str(exc)),
        }

    latency_ms = round((time.monotonic() - started) * 1000.0, 2)
    if int(status_code) >= 400:
        return {
            "base_url": clean_base,
            "reachable": True,
            "healthy": False,
            "total_models": 0,
            "combo_count": 0,
            "combos": [],
            "default_coding_combo_available": False,
            "latency_ms": latency_ms,
            "error": f"http_status={status_code}",
        }

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        return {
            "base_url": clean_base,
            "reachable": True,
            "healthy": False,
            "total_models": 0,
            "combo_count": 0,
            "combos": [],
            "default_coding_combo_available": False,
            "latency_ms": latency_ms,
            "error": f"invalid_json: {exc.msg}",
        }

    items = _as_list(_as_dict(payload).get("data"))
    combos = sorted(
        str(item["id"])
        for item in items
        if isinstance(item, dict) and item.get("owned_by") == "combo" and item.get("id")
    )
    total_models = len(items)
    combo_count = len(combos)
    return {
        "base_url": clean_base,
        "reachable": True,
        "healthy": bool(total_models > 0 and combo_count > 0),
        "total_models": total_models,
        "combo_count": combo_count,
        "combos": combos,
        "default_coding_combo_available": "auto/best-coding" in combos,
        "latency_ms": latency_ms,
        "error": None,
    }


def evaluate_agent_failover(
    orca_payload: dict[str, Any],
    agent: str,
    *,
    threshold_pct: float = 95.0,
    include_fable: bool = False,
) -> dict[str, Any]:
    """Evaluate active account health and pick the healthiest failover target if needed."""
    if agent == "antigravity":
        return evaluate_antigravity_health(orca_payload, threshold_pct=threshold_pct)
    result = _as_dict(orca_payload.get("result"))
    section = _as_dict(result.get(agent))
    rate_root = _as_dict(result.get("rateLimits"))
    active_id = str(section.get("activeAccountId") or "").strip() or None
    accounts = _as_list(section.get("accounts"))

    inactive_key = "inactiveClaudeAccounts" if agent == "claude" else "inactiveCodexAccounts"
    inactive_map: dict[str, dict[str, Any]] = {}
    for item in _as_list(rate_root.get(inactive_key)):
        if isinstance(item, dict) and item.get("accountId"):
            inactive_map[str(item["accountId"])] = _as_dict(item.get("rateLimits"))

    seen_dedup_keys: set[str] = set()
    active_entry: dict[str, Any] | None = None
    for acc in accounts:
        if isinstance(acc, dict) and str(acc.get("id") or "") == active_id:
            active_entry = acc
            break

    if active_entry is not None:
        dedup_k = _account_dedup_key(active_entry)
        if dedup_k:
            seen_dedup_keys.add(dedup_k)

    active_rl = _as_dict(rate_root.get(agent))
    active_rl_status = str(active_rl.get("status") or "")
    active_rl_meta = _as_dict(active_rl.get("usageMetadata"))
    active_rl_failure_kind = str(active_rl_meta.get("failureKind") or "")
    active_rl_is_system = str(active_rl_meta.get("authProvenance") or "") == "system"
    active_rl_is_unauthenticated = (
        active_rl_status == "error" and active_rl_failure_kind == "missing-credentials"
    )
    active_rl_is_live = active_rl_status == "ok" or (
        active_rl_status == "error"
        and not active_rl_is_unauthenticated
        and (active_rl_failure_kind == "rate-limited" or active_rl_is_system)
    )

    sys_rl_key = f"{agent}-system-default"
    sys_default_email: str | None = None
    has_system = False
    sys_default_doc = _as_dict(section.get("systemDefault"))
    if agent == "claude" and section.get("systemDefaultEmail"):
        sys_default_email = str(section.get("systemDefaultEmail"))
        has_system = True
    elif agent == "codex" and sys_default_doc.get("hasAuth"):
        sys_default_email = str(sys_default_doc.get("email") or "")
        has_system = True

    system_is_active = (
        active_id is None and not active_rl_is_unauthenticated and (has_system or active_rl_is_live)
    )
    norm_sys_email = (sys_default_email or "").strip().lower()
    sys_identity_ids = {
        val
        for val in (
            str(section.get("systemDefaultOrganizationUuid") or "").strip(),
            str(section.get("systemDefaultProviderAccountId") or "").strip(),
            str(sys_default_doc.get("organizationUuid") or "").strip(),
            str(sys_default_doc.get("providerAccountId") or "").strip(),
        )
        if val
    }
    if system_is_active:
        seen_dedup_keys.update(sys_identity_ids)
        if norm_sys_email:
            seen_dedup_keys.add(norm_sys_email)

    candidates: list[dict[str, Any]] = []
    if active_entry is not None and active_id is not None:
        candidates.append(
            _parse_candidate_health(
                active_id,
                label=_mask_email(active_entry.get("email")),
                plan_type=None,
                rate_limits=active_rl,
                is_active=True,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
            )
        )
    elif system_is_active:
        active_id = "system"
        candidates.append(
            _parse_candidate_health(
                "system",
                label=_mask_email(sys_default_email) or "system-default",
                plan_type=None,
                rate_limits=active_rl,
                is_active=True,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
            )
        )

    for acc in accounts:
        if not isinstance(acc, dict):
            continue
        acc_id = str(acc.get("id") or "").strip()
        if not acc_id or acc_id == active_id:
            continue
        if system_is_active:
            if bool(acc.get("runsOnSystemDefault")):
                continue
            acc_email = str(acc.get("email") or "").strip().lower()
            acc_org_ids = {
                str(acc.get(field) or "").strip()
                for field in ("organizationUuid", "providerAccountId")
                if str(acc.get(field) or "").strip()
            }
            if sys_identity_ids and (acc_org_ids & sys_identity_ids):
                continue
            if not sys_identity_ids and norm_sys_email and acc_email == norm_sys_email:
                continue
        dedup_k = _account_dedup_key(acc)
        if dedup_k and dedup_k in seen_dedup_keys:
            continue
        if dedup_k:
            seen_dedup_keys.add(dedup_k)
        candidates.append(
            _parse_candidate_health(
                acc_id,
                label=_mask_email(acc.get("email")),
                plan_type=None,
                rate_limits=inactive_map.get(acc_id),
                is_active=False,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
            )
        )

    active_email = (
        str(active_entry.get("email") or "").strip().lower() if active_entry is not None else ""
    )
    active_org_ids = (
        {
            str(active_entry.get(field) or "").strip()
            for field in ("organizationUuid", "providerAccountId")
            if str(active_entry.get(field) or "").strip()
        }
        if active_entry is not None
        else set()
    )
    active_is_system_alias = active_entry is not None and (
        bool(active_entry.get("runsOnSystemDefault"))
        or bool(sys_identity_ids and (active_org_ids & sys_identity_ids))
        or (not sys_identity_ids and bool(norm_sys_email) and active_email == norm_sys_email)
    )
    if has_system and not system_is_active and not active_is_system_alias:
        candidates.append(
            _parse_candidate_health(
                "system",
                label=_mask_email(sys_default_email) or "system-default",
                plan_type=None,
                rate_limits=inactive_map.get(sys_rl_key),
                is_active=False,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
            )
        )

    active_health = next((c for c in candidates if c["is_active"]), None)
    needs_switch = bool(active_health["needs_switch"]) if active_health else False
    alternates = sorted(
        [c for c in candidates if not c["is_active"]],
        key=_candidate_sort_key,
    )
    healthy_alternates = [c for c in alternates if c["healthy"]]
    recommended_target = healthy_alternates[0]["account_id"] if healthy_alternates else None

    return {
        "agent": agent,
        "active_account_id": active_id,
        "active_label": active_health["label"] if active_health else "",
        "active_status": active_health["status"] if active_health else "unavailable",
        "active_session_used_pct": active_health["session_used_pct"] if active_health else None,
        "active_weekly_used_pct": active_health["weekly_used_pct"] if active_health else None,
        "active_fable_weekly_used_pct": (
            active_health["fable_weekly_used_pct"] if active_health else None
        ),
        "needs_switch": needs_switch,
        "recommended_target": recommended_target if needs_switch else None,
        "healthy_alternates_count": len(healthy_alternates),
        "candidates": candidates,
        "switched": False,
        "switch_result": None,
    }


def _redact_sensitive_text(raw: str) -> str:
    """Mask emails, quoted JSON credentials, bearer/JWT tokens, and API key patterns."""
    redacted = _DOUBLE_QUOTED_CREDENTIAL_RE.sub(r"\1[REDACTED]\3", str(raw))
    redacted = _SINGLE_QUOTED_CREDENTIAL_RE.sub(r"\1[REDACTED]\3", redacted)
    redacted = _SECRET_TOKEN_RE.sub("[REDACTED]", redacted)
    return _EMAIL_RE.sub(lambda m: _mask_email(m.group(0)), redacted)


def _format_safe_json_error(data: Any, *, exit_code: int) -> str:
    """Format allowlisted JSON error metadata + exit code without dumping raw child stdout."""
    if not isinstance(data, dict):
        return f"exit={exit_code} non_object_json={type(data).__name__}"
    parts: list[str] = [f"exit={exit_code}"]
    for field in _SAFE_ERROR_FIELDS:
        if field in data and data[field] is not None:
            val = data[field]
            if isinstance(val, dict):
                subparts = [
                    f"{sub}={_redact_sensitive_text(str(val[sub]))}"
                    for sub in _SAFE_NESTED_ERROR_SUBKEYS
                    if sub in val and isinstance(val[sub], (str, int, float, bool))
                ]
                safe_val = "{" + ", ".join(subparts) + "}" if subparts else "<dict>"
            elif isinstance(val, (str, int, float, bool)):
                safe_val = _redact_sensitive_text(str(val))
            else:
                safe_val = f"<{type(val).__name__}>"
            parts.append(f"{field}={safe_val}")
    return " ".join(parts)


def _is_forbidden_gnome_orca(candidate: str) -> bool:
    """Reject Linux GNOME screen reader (/usr/bin/orca or symlink target) on POSIX."""
    if os.name == "nt":
        return False
    cand_path = Path(candidate)
    if cand_path == _LINUX_GNOME_ORCA_PATH:
        return True
    try:
        if cand_path.resolve() == _LINUX_GNOME_ORCA_PATH:
            return True
    except OSError:
        pass
    return False


def _resolve_orca_executable() -> str:
    """Resolve Orca CLI safely: ORCA_CLI_COMMAND -> orca-ide (POSIX) / orca (Windows)."""
    override = os.environ.get("ORCA_CLI_COMMAND", "").strip()
    if override:
        if _is_forbidden_gnome_orca(override):
            raise FileNotFoundError("Refused Linux GNOME screen reader /usr/bin/orca")
        resolved = shutil.which(override) or (override if Path(override).is_file() else None)
        if resolved is None:
            raise FileNotFoundError(f"ORCA_CLI_COMMAND executable not found: {override}")
        if _is_forbidden_gnome_orca(resolved):
            raise FileNotFoundError("Refused Linux GNOME screen reader /usr/bin/orca")
        return resolved

    lookup_name = "orca" if os.name == "nt" else "orca-ide"
    orca_exe = shutil.which(lookup_name)
    if orca_exe is None:
        raise FileNotFoundError(f"Orca CLI executable ({lookup_name}) not found on PATH")
    if _is_forbidden_gnome_orca(orca_exe):
        raise FileNotFoundError("Refused Linux GNOME screen reader /usr/bin/orca")
    return orca_exe


def _run_orca_json(args: list[str]) -> dict[str, Any]:
    orca_exe = _resolve_orca_executable()
    proc = subprocess.run(  # noqa: S603
        [orca_exe, *args, "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if proc.returncode != 0:
        raw_err = (proc.stderr or proc.stdout or "").strip()
        if raw_err:
            try:
                parsed_err = json.loads(raw_err)
            except json.JSONDecodeError:
                detail = f"exit={proc.returncode} {_redact_sensitive_text(raw_err)}"
            else:
                detail = _format_safe_json_error(parsed_err, exit_code=proc.returncode)
        else:
            detail = f"exit={proc.returncode}"
        raise RuntimeError(f"orca {' '.join(args)} failed: {detail}")
    data = json.loads(proc.stdout)
    if not isinstance(data, dict) or not data.get("ok"):
        detail = _format_safe_json_error(data, exit_code=proc.returncode)
        raise RuntimeError(f"orca {' '.join(args)} returned not ok: {detail}")
    return data


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _load_cached_manifest_readonly(
    manifest_path: Path,
    *,
    agents: list[str],
    threshold_pct: float,
    include_fable: bool,
) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    try:
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(cached, dict)
        or cached.get("schema_version") != "tier0.orca-account-failover.v1"
    ):
        return None
    cached_agents = cached.get("agents")
    if not isinstance(cached_agents, dict):
        return None
    filtered_agents = {
        agent: cached_agents[agent]
        for agent in agents
        if isinstance(cached_agents.get(agent), dict)
    }
    if not filtered_agents:
        return None
    return {
        "schema_version": "tier0.orca-account-failover.v1",
        "generated_at_utc": str(cached.get("generated_at_utc") or ""),
        "apply_requested": False,
        "threshold_pct": threshold_pct,
        "include_fable": include_fable,
        "source": "cached_manifest_readonly",
        "manifest_path": str(manifest_path),
        "agents": filtered_agents,
    }


def run_failover_check(
    *,
    agents: list[str],
    threshold_pct: float,
    include_fable: bool,
    apply: bool,
    manifest_path: Path | None,
    probe_omniroute: bool = True,
    omniroute_base_url: str = DEFAULT_OMNIROUTE_BASE_URL,
) -> dict[str, Any]:
    """Query `orca account list --json`, probe OmniRoute combos, and optionally fail over."""
    omniroute_status = probe_omniroute_health(omniroute_base_url) if probe_omniroute else None
    try:
        orca_data = _run_orca_json(["account", "list"])
    except FileNotFoundError:
        if not apply:
            fallback_path = manifest_path if manifest_path is not None else DEFAULT_MANIFEST_PATH
            cached_report = _load_cached_manifest_readonly(
                fallback_path,
                agents=agents,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
            )
            if cached_report is not None:
                if omniroute_status is not None:
                    cached_report["omniroute"] = omniroute_status
                return cached_report
        raise
    decisions: dict[str, dict[str, Any]] = {}
    for agent in agents:
        decision = evaluate_agent_failover(
            orca_data,
            agent,
            threshold_pct=threshold_pct,
            include_fable=include_fable,
        )
        if (
            apply
            and agent in FAILOVER_AGENTS
            and decision["needs_switch"]
            and decision["recommended_target"]
        ):
            target = str(decision["recommended_target"])
            select_res = _run_orca_json(
                ["account", "select", "--agent", agent, "--account", target]
            )
            decision["switched"] = True
            decision["switch_result"] = {
                "target_account_id": target,
                "ok": bool(select_res.get("ok")),
            }
        decisions[agent] = decision

    report: dict[str, Any] = {
        "schema_version": "tier0.orca-account-failover.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "apply_requested": apply,
        "threshold_pct": threshold_pct,
        "include_fable": include_fable,
        "agents": decisions,
    }
    if omniroute_status is not None:
        report["omniroute"] = omniroute_status
    if manifest_path is not None:
        _atomic_write_json(manifest_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Orca native multi-account health, OmniRoute probe & failover."""
    parser = argparse.ArgumentParser(
        description="Inspect Orca native OAuth headroom, OmniRoute combos, and fail over."
    )
    parser.add_argument(
        "--agent",
        choices=("claude", "codex", "antigravity", "all"),
        default="all",
        help="Target agent provider (default: all)",
    )
    parser.add_argument(
        "--threshold-pct",
        type=float,
        default=95.0,
        help="Used-percentage threshold to trigger failover (default: 95.0)",
    )
    parser.add_argument(
        "--include-fable",
        action="store_true",
        help="Also trigger failover on Claude Fable-specific weekly bucket exhaustion",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Call `orca account select` when active account needs failover (default: dry-run)",
    )
    parser.add_argument(
        "--omniroute-url",
        default=DEFAULT_OMNIROUTE_BASE_URL,
        help="Loopback OmniRoute base URL to probe /v1/models (default: http://127.0.0.1:20128)",
    )
    parser.add_argument(
        "--no-omniroute",
        action="store_true",
        help="Skip probing local OmniRoute /v1/models",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Manifest path to update atomically (empty string disables writing)",
    )
    args = parser.parse_args(argv)

    agents = list(SUPPORTED_AGENTS) if args.agent == "all" else [args.agent]
    manifest_path = Path(args.manifest) if args.manifest else None

    try:
        report = run_failover_check(
            agents=agents,
            threshold_pct=args.threshold_pct,
            include_fable=args.include_fable,
            apply=args.apply,
            manifest_path=manifest_path,
            probe_omniroute=not args.no_omniroute,
            omniroute_base_url=args.omniroute_url,
        )
    except Exception as exc:
        print(f"ORCA_ACCOUNT_FAILOVER_ERR: {_redact_sensitive_text(str(exc))}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        source_suffix = (
            f" source=cached_manifest_readonly({report.get('generated_at_utc', 'unknown')})"
            if report.get("source") == "cached_manifest_readonly"
            else ""
        )
        for agent_name, dec in report["agents"].items():
            action = (
                f"SWITCHED->{dec['switch_result']['target_account_id']}"
                if dec["switched"]
                else (
                    f"RECOMMEND->{dec['recommended_target']}"
                    if dec["recommended_target"]
                    else "KEEP"
                )
            )
            print(
                f"[{agent_name}] active={dec['active_account_id']} ({dec['active_label']}) "
                f"status={dec['active_status']} session={dec['active_session_used_pct']}% "
                f"weekly={dec['active_weekly_used_pct']}% "
                f"fable={dec['active_fable_weekly_used_pct']}% "
                f"alternates_ok={dec['healthy_alternates_count']} action={action}"
                f"{source_suffix}"
            )
        omni = report.get("omniroute")
        if isinstance(omni, dict):
            print(
                f"[omniroute] base={omni.get('base_url')} reachable={omni.get('reachable')} "
                f"healthy={omni.get('healthy')} models={omni.get('total_models')} "
                f"combos={omni.get('combo_count')} "
                f"best_coding={omni.get('default_coding_combo_available')} "
                f"error={omni.get('error')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
