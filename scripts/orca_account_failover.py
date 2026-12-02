#!/usr/bin/env python3
"""Official-CLI wrapper for Orca native multi-account inspection & rate-limit failover."""

from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_THRESHOLD_PCT = 82.0
DEFAULT_STRATEGY = "pre-reset-drain"
SUPPORTED_STRATEGIES: tuple[str, ...] = ("pre-reset-drain", "lowest-usage")
FAILOVER_AGENTS = ("claude", "codex")
SUPPORTED_AGENTS = ("claude", "codex", "antigravity")
SOTA_STOCK_COMBOS: tuple[str, ...] = (
    "auto/best-coding",
    "auto/pro-coding",
    "auto/best-reasoning",
)
NOESIS_SOTA_COMBO_PREFIX = "noesis/"
PLAYGROUND_FREE_PROVIDERS: frozenset[str] = frozenset(
    {
        "aihorde",
        "cloudflare-playground",
        "duckduckgo-web",
        "uncloseai",
        "veoaifree-web",
    }
)
_PINNED_WORKER_WARNING_REASON = (
    "Active Orca workers/sessions started before account switch retain their "
    "launch-time account profile; finish or respawn running sessions to pick up "
    "the newly selected account."
)
_TASK_TIER_ROUTING_POLICY: dict[str, dict[str, Any]] = {
    "trading-engine": {
        "tier": "trading-engine",
        "critical": True,
        "primary_plane": "native-oauth",
        "primary_route": "noesis/coding-sota",
        "omniroute_combo": "noesis/coding-sota",
        "cache_sticky_combos": ("noesis/anthropic-cached-1h", "noesis/openai-cached-24h"),
        "fallback_routes": (
            "noesis/anthropic-cached-1h",
            "noesis/openai-cached-24h",
            "auto/pro-coding",
            "auto/best-coding",
        ),
        "sticky_session_header": "X-Session-Id",
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": True,
    },
    "backtest-falsification": {
        "tier": "backtest-falsification",
        "critical": True,
        "primary_plane": "native-oauth",
        "primary_route": "noesis/openai-cached-24h",
        "omniroute_combo": "noesis/openai-cached-24h",
        "cache_sticky_combos": ("noesis/openai-cached-24h", "noesis/anthropic-cached-1h"),
        "fallback_routes": (
            "noesis/coding-sota",
            "noesis/anthropic-cached-1h",
            "auto/best-reasoning",
            "auto/pro-coding",
        ),
        "sticky_session_header": "X-Session-Id",
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": True,
    },
    "live-protection": {
        "tier": "live-protection",
        "critical": True,
        "primary_plane": "native-oauth",
        "primary_route": "noesis/anthropic-cached-1h",
        "omniroute_combo": "noesis/anthropic-cached-1h",
        "cache_sticky_combos": ("noesis/anthropic-cached-1h", "noesis/cross-family-eval"),
        "fallback_routes": (
            "noesis/coding-sota",
            "noesis/cross-family-eval",
            "auto/pro-coding",
        ),
        "sticky_session_header": "X-Session-Id",
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": True,
    },
    "adr-architecture": {
        "tier": "adr-architecture",
        "critical": True,
        "primary_plane": "native-oauth",
        "primary_route": "noesis/anthropic-cached-1h",
        "omniroute_combo": "noesis/anthropic-cached-1h",
        "cache_sticky_combos": ("noesis/anthropic-cached-1h", "noesis/openai-cached-24h"),
        "fallback_routes": (
            "noesis/coding-sota",
            "auto/best-reasoning",
            "auto/best-coding",
        ),
        "sticky_session_header": "X-Session-Id",
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": True,
    },
    "cross-family-eval": {
        "tier": "cross-family-eval",
        "critical": True,
        "primary_plane": "omniroute",
        "primary_route": "noesis/cross-family-eval",
        "omniroute_combo": "noesis/cross-family-eval",
        "cache_sticky_combos": (
            "noesis/cross-family-eval",
            "noesis/anthropic-cached-1h",
            "noesis/openai-cached-24h",
        ),
        "fallback_routes": (
            "noesis/coding-sota",
            "auto/best-reasoning",
            "auto/pro-coding",
        ),
        "sticky_session_header": "X-Session-Id",
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": True,
    },
    "routine-eval": {
        "tier": "routine-eval",
        "critical": False,
        "primary_plane": "omniroute",
        "primary_route": "noesis/coding-sota",
        "omniroute_combo": "noesis/coding-sota",
        "cache_sticky_combos": ("noesis/coding-sota", "noesis/openai-cached-24h"),
        "fallback_routes": ("auto/best-coding", "auto/best-reasoning"),
        "sticky_session_header": "X-Session-Id",
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": False,
    },
}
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
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return float(raw)
    return None


def _opt_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return float(raw)
    return None


def _opt_int(raw: Any, *, default: int = 0) -> int:
    if isinstance(raw, bool):
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and math.isfinite(raw):
        return int(raw)
    return default


def _normalize_timestamp_ms(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw) or raw <= 0:
            return None
        val = float(raw)
        if val < 1e11:
            val *= 1000.0
        return round(val)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            numeric = float(text)
        except ValueError:
            pass
        else:
            if not math.isfinite(numeric) or numeric <= 0:
                return None
            if numeric < 1e11:
                numeric *= 1000.0
            return round(numeric)
        iso_text = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso_text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        ts_ms = round(dt.timestamp() * 1000.0)
        return ts_ms if ts_ms > 0 else None
    return None


def _format_utc_ms(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    try:
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _extract_primary_reset_window(
    rl: dict[str, Any],
    *,
    include_fable: bool,
) -> tuple[int | None, str | None, str | None]:
    bucket_order = (
        ("weekly", "session", "fableWeekly", "monthly")
        if include_fable
        else ("weekly", "session", "monthly")
    )
    fallback_desc: str | None = None
    fallback_bucket: str | None = None
    for bucket_name in bucket_order:
        bucket = _as_dict(rl.get(bucket_name))
        if not bucket:
            continue
        desc_raw = bucket.get("resetDescription")
        desc = str(desc_raw).strip() if desc_raw is not None and str(desc_raw).strip() else None
        if fallback_desc is None and desc is not None:
            fallback_desc = desc
            fallback_bucket = bucket_name
        ts_ms = _normalize_timestamp_ms(bucket.get("resetsAt"))
        if ts_ms is not None:
            return (ts_ms, desc, bucket_name)
    return (None, fallback_desc, fallback_bucket)


def _parse_reset_credits(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    available_count = max(0, _opt_int(raw.get("availableCount"), default=0))
    total_earned_count = max(0, _opt_int(raw.get("totalEarnedCount"), default=0))
    next_expires_ms = _normalize_timestamp_ms(raw.get("nextExpiresAt"))
    if next_expires_ms is None:
        credit_expiries = [
            exp_ms
            for item in _as_list(raw.get("credits"))
            if isinstance(item, dict)
            and str(item.get("status") or "").lower() == "available"
            and (exp_ms := _normalize_timestamp_ms(item.get("expiresAt"))) is not None
        ]
        if credit_expiries:
            next_expires_ms = min(credit_expiries)
    return {
        "available_count": available_count,
        "total_earned_count": total_earned_count,
        "next_expires_at_ms": next_expires_ms,
        "next_expires_at_utc": _format_utc_ms(next_expires_ms),
    }


def _parse_extra_usage(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    unit_raw = raw.get("unit")
    currency_raw = raw.get("currencyCode")
    disabled_raw = raw.get("disabledReason")
    resets_ms = _normalize_timestamp_ms(raw.get("resetsAt"))
    return {
        "enabled": bool(raw.get("enabled")),
        "balance": _opt_float(raw.get("balance")),
        "unit": str(unit_raw).strip() if unit_raw is not None and str(unit_raw).strip() else None,
        "currency_code": (
            str(currency_raw).strip()
            if currency_raw is not None and str(currency_raw).strip()
            else None
        ),
        "unlimited": bool(raw.get("unlimited")),
        "disabled_reason": (
            str(disabled_raw).strip()
            if disabled_raw is not None and str(disabled_raw).strip()
            else None
        ),
        "spent": _opt_float(raw.get("spent")),
        "spend_limit": _opt_float(raw.get("spendLimit")),
        "spent_percent": _opt_float(raw.get("spentPercent")),
        "resets_at_ms": resets_ms,
        "resets_at_utc": _format_utc_ms(resets_ms),
    }


def _validate_strategy(strategy: str) -> str:
    if not isinstance(strategy, str) or strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Unsupported failover strategy: {strategy!r}; "
            f"expected one of {', '.join(SUPPORTED_STRATEGIES)}"
        )
    return strategy


def _validate_threshold_pct(threshold_pct: float) -> float:
    if isinstance(threshold_pct, bool) or not isinstance(threshold_pct, (int, float)):
        raise ValueError(
            f"threshold_pct must be a finite number in (0, 100], got {threshold_pct!r}"
        )
    val = float(threshold_pct)
    if not math.isfinite(val) or val <= 0.0 or val > 100.0:
        raise ValueError(f"threshold_pct must be in (0, 100], got {threshold_pct!r}")
    return val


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
    resets_at_ms, reset_description, reset_bucket = _extract_primary_reset_window(
        rl, include_fable=include_fable
    )
    reset_credits = _parse_reset_credits(rl.get("rateLimitResetCredits"))
    extra_usage = _parse_extra_usage(rl.get("extraUsage"))

    is_rate_limited = status == "error" and failure_kind == "rate-limited"
    is_stale_token = status == "error" and failure_kind == "stale-token"
    over_threshold = any(
        pct is not None and pct >= threshold_pct
        for pct in (
            session_pct,
            weekly_pct,
            fable_pct if include_fable else None,
        )
    )
    needs_switch = bool(is_rate_limited or is_stale_token or over_threshold)
    healthy = bool(status == "ok" and not needs_switch)

    return {
        "account_id": account_id,
        "label": label,
        "plan_type": str(plan_type or rl.get("planType") or ""),
        "status": status,
        "failure_kind": failure_kind,
        "is_stale_token": is_stale_token,
        "session_used_pct": session_pct,
        "weekly_used_pct": weekly_pct,
        "fable_weekly_used_pct": fable_pct,
        "resets_at_ms": resets_at_ms,
        "resets_at_utc": _format_utc_ms(resets_at_ms),
        "reset_description": reset_description,
        "reset_bucket": reset_bucket,
        "rate_limit_reset_credits": reset_credits,
        "extra_usage": extra_usage,
        "is_active": is_active,
        "needs_switch": needs_switch,
        "healthy": healthy,
    }


def _candidate_sort_key(
    cand: dict[str, Any],
    *,
    strategy: str = DEFAULT_STRATEGY,
) -> tuple[Any, ...]:
    _validate_strategy(strategy)
    healthy_rank = 0 if cand["healthy"] else 1
    weekly_rank = cand["weekly_used_pct"] if cand["weekly_used_pct"] is not None else 999.0
    session_rank = cand["session_used_pct"] if cand["session_used_pct"] is not None else 999.0
    default_rank = 1 if cand["account_id"] == "system" else 0
    resets_at_ms = cand.get("resets_at_ms")
    has_reset_rank = 0 if resets_at_ms is not None else 1
    reset_ts = float(resets_at_ms) if resets_at_ms is not None else float("inf")
    account_id_key = str(cand.get("account_id") or "")
    if strategy == "pre-reset-drain":
        return (
            healthy_rank,
            has_reset_rank,
            reset_ts,
            weekly_rank,
            session_rank,
            default_rank,
            account_id_key,
        )
    return (
        healthy_rank,
        weekly_rank,
        session_rank,
        default_rank,
        has_reset_rank,
        reset_ts,
        account_id_key,
    )


def _resolve_switch_decision(
    active_health: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    *,
    strategy: str,
) -> tuple[bool, str | None, str | None, list[dict[str, Any]]]:
    alternates = sorted(
        [c for c in candidates if not c["is_active"]],
        key=lambda cand: _candidate_sort_key(cand, strategy=strategy),
    )
    healthy_alternates = [c for c in alternates if c["healthy"]]
    best_alt = healthy_alternates[0] if healthy_alternates else None

    if active_health is not None and active_health["needs_switch"]:
        if active_health["status"] == "error" and active_health["failure_kind"] == "rate-limited":
            reason = "rate_limited"
        elif active_health["is_stale_token"]:
            reason = "stale_token"
        else:
            reason = "watermark_threshold"
        target = str(best_alt["account_id"]) if best_alt is not None else None
        return (True, reason, target, healthy_alternates)

    if (
        strategy == "pre-reset-drain"
        and active_health is not None
        and active_health["healthy"]
        and best_alt is not None
        and best_alt.get("resets_at_ms") is not None
    ):
        active_reset_ms = active_health.get("resets_at_ms")
        alt_reset_ms = int(best_alt["resets_at_ms"])
        if active_reset_ms is None or alt_reset_ms < int(active_reset_ms):
            return (True, "pre_reset_drain", str(best_alt["account_id"]), healthy_alternates)

    return (False, None, None, healthy_alternates)


def _summarize_candidates_telemetry(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    stale_accounts = [
        {
            "account_id": c["account_id"],
            "label": c["label"],
            "status": c["status"],
            "failure_kind": c["failure_kind"],
        }
        for c in candidates
        if c.get("is_stale_token")
    ]

    credits_by_account: list[dict[str, Any]] = []
    total_available_credits = 0
    credit_expiries: list[int] = []
    for c in candidates:
        credits_doc = c.get("rate_limit_reset_credits")
        if not isinstance(credits_doc, dict):
            continue
        avail = int(credits_doc.get("available_count") or 0)
        next_exp = credits_doc.get("next_expires_at_ms")
        total_available_credits += avail
        if isinstance(next_exp, int):
            credit_expiries.append(next_exp)
        credits_by_account.append(
            {
                "account_id": c["account_id"],
                "label": c["label"],
                "available_count": avail,
                "next_expires_at_ms": next_exp,
                "next_expires_at_utc": credits_doc.get("next_expires_at_utc"),
            }
        )
    soonest_credit_expiry = min(credit_expiries) if credit_expiries else None

    extra_by_account: list[dict[str, Any]] = []
    enabled_extra_count = 0
    for c in candidates:
        extra_doc = c.get("extra_usage")
        if not isinstance(extra_doc, dict):
            continue
        is_enabled = bool(extra_doc.get("enabled"))
        if is_enabled:
            enabled_extra_count += 1
        extra_by_account.append(
            {
                "account_id": c["account_id"],
                "label": c["label"],
                "enabled": is_enabled,
                "balance": extra_doc.get("balance"),
                "unit": extra_doc.get("unit"),
                "currency_code": extra_doc.get("currency_code"),
                "disabled_reason": extra_doc.get("disabled_reason"),
                "spent": extra_doc.get("spent"),
                "spend_limit": extra_doc.get("spend_limit"),
            }
        )

    return {
        "stale_accounts": stale_accounts,
        "stale_accounts_count": len(stale_accounts),
        "reset_credits_summary": {
            "total_available_count": total_available_credits,
            "accounts_with_credits": sum(
                1 for entry in credits_by_account if entry["available_count"] > 0
            ),
            "next_expires_at_ms": soonest_credit_expiry,
            "next_expires_at_utc": _format_utc_ms(soonest_credit_expiry),
            "by_account": credits_by_account,
        },
        "extra_usage_summary": {
            "enabled_accounts_count": enabled_extra_count,
            "accounts_reporting": len(extra_by_account),
            "by_account": extra_by_account,
        },
    }


def _build_pinned_worker_warning(
    *,
    active_account_id: str | None,
    target_account_id: str | None,
    applied: bool,
) -> dict[str, Any]:
    may_be_pinned = bool(
        target_account_id and active_account_id and target_account_id != active_account_id
    ) or bool(applied and target_account_id)
    return {
        "may_have_pinned_workers": may_be_pinned,
        "previous_account_id": active_account_id,
        "target_account_id": target_account_id if may_be_pinned else None,
        "applied": bool(applied and may_be_pinned),
        "reason": _PINNED_WORKER_WARNING_REASON if may_be_pinned else None,
    }


def select_sota_route_for_task_tier(tier: str) -> dict[str, Any]:
    """Map a task tier deterministically to a frontier native or cache-sticky OmniRoute route.

    Fails closed with ValueError on empty, non-string, or unknown tiers and guarantees
    zero downgrade to free/playground providers.
    """
    if not isinstance(tier, str) or not tier.strip():
        raise ValueError("Task tier must be a non-empty string")
    normalized = tier.strip().lower()
    spec = _TASK_TIER_ROUTING_POLICY.get(normalized)
    if spec is None:
        allowed = ", ".join(sorted(_TASK_TIER_ROUTING_POLICY))
        raise ValueError(f"Unknown task tier: {tier!r}; allowed tiers: {allowed}")
    forbidden = sorted(PLAYGROUND_FREE_PROVIDERS)
    return {
        "tier": spec["tier"],
        "critical": bool(spec["critical"]),
        "primary_plane": str(spec["primary_plane"]),
        "primary_route": str(spec["primary_route"]),
        "omniroute_combo": str(spec["omniroute_combo"]),
        "cache_sticky_combos": list(spec["cache_sticky_combos"]),
        "fallback_routes": list(spec["fallback_routes"]),
        "sticky_session_header": str(spec["sticky_session_header"]),
        "routing_mode": str(spec["routing_mode"]),
        "allow_playground_fallback": False,
        "banked_api_fallback_allowed": bool(spec["banked_api_fallback_allowed"]),
        "forbidden_providers": forbidden,
    }


def evaluate_antigravity_health(
    orca_payload: dict[str, Any],
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    strategy: str = DEFAULT_STRATEGY,
) -> dict[str, Any]:
    """Evaluate Antigravity account readiness & rate-limit status from Orca JSON payload."""
    threshold_pct = _validate_threshold_pct(threshold_pct)
    strategy = _validate_strategy(strategy)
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

    needs_switch, switch_reason, recommended_target, healthy_alternates = _resolve_switch_decision(
        active_health, candidates, strategy=strategy
    )
    telemetry = _summarize_candidates_telemetry(candidates)

    return {
        "agent": "antigravity",
        "strategy": strategy,
        "threshold_pct": threshold_pct,
        "active_account_id": active_id,
        "active_label": active_health["label"] if active_health else "",
        "active_status": active_status,
        "active_session_used_pct": active_health["session_used_pct"] if active_health else None,
        "active_weekly_used_pct": active_health["weekly_used_pct"] if active_health else None,
        "active_fable_weekly_used_pct": None,
        "active_resets_at_ms": active_health["resets_at_ms"] if active_health else None,
        "active_resets_at_utc": active_health["resets_at_utc"] if active_health else None,
        "active_reset_description": active_health["reset_description"] if active_health else None,
        "chat_uses_agy": chat_uses_agy,
        "chat_agy_signed_out": signed_out,
        "needs_switch": needs_switch,
        "switch_reason": switch_reason,
        "recommended_target": recommended_target if needs_switch else None,
        "healthy_alternates_count": len(healthy_alternates),
        "stale_accounts": telemetry["stale_accounts"],
        "stale_accounts_count": telemetry["stale_accounts_count"],
        "reset_credits_summary": telemetry["reset_credits_summary"],
        "extra_usage_summary": telemetry["extra_usage_summary"],
        "pinned_worker_warning": _build_pinned_worker_warning(
            active_account_id=active_id,
            target_account_id=recommended_target if needs_switch else None,
            applied=False,
        ),
        "candidates": candidates,
        "switched": False,
        "switch_result": None,
    }


def _omniroute_error_report(
    *,
    base_url: str,
    reachable: bool,
    latency_ms: float | None,
    error: str,
) -> dict[str, Any]:
    return {
        "base_url": base_url,
        "reachable": reachable,
        "healthy": False,
        "total_models": 0,
        "combo_count": 0,
        "combos": [],
        "default_coding_combo_available": False,
        "provider_model_counts": {},
        "banked_anthropic_ready": False,
        "banked_openai_ready": False,
        "sota_combos_present": [],
        "noesis_combos_present": [],
        "playground_only": False,
        "warnings": [],
        "latency_ms": latency_ms,
        "error": error,
    }


def probe_omniroute_health(
    base_url: str = DEFAULT_OMNIROUTE_BASE_URL,
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Probe loopback OmniRoute `/v1/models` for combo & provider readiness (read-only)."""
    clean_base = str(base_url or DEFAULT_OMNIROUTE_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean_base)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _LOOPBACK_HOSTS:
        return _omniroute_error_report(
            base_url=clean_base,
            reachable=False,
            latency_ms=None,
            error="non_loopback_base_url_refused",
        )

    models_url = f"{clean_base}/v1/models"
    req = urllib.request.Request(models_url, headers={"Accept": "application/json"})  # noqa: S310
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            raw_body = resp.read().decode("utf-8", errors="replace")
            status_code = getattr(resp, "status", 200)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return _omniroute_error_report(
            base_url=clean_base,
            reachable=False,
            latency_ms=round((time.monotonic() - started) * 1000.0, 2),
            error=_redact_sensitive_text(str(exc)),
        )

    latency_ms = round((time.monotonic() - started) * 1000.0, 2)
    if int(status_code) >= 400:
        return _omniroute_error_report(
            base_url=clean_base,
            reachable=True,
            latency_ms=latency_ms,
            error=f"http_status={status_code}",
        )

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        return _omniroute_error_report(
            base_url=clean_base,
            reachable=True,
            latency_ms=latency_ms,
            error=f"invalid_json: {exc.msg}",
        )

    items = _as_list(_as_dict(payload).get("data"))
    combos: list[str] = []
    raw_provider_counts: dict[str, int] = {}
    banked_anthropic_ready = False
    banked_openai_ready = False

    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "").strip()
        owner = str(item.get("owned_by") or "").strip().lower()
        if not owner and "/" in model_id:
            owner = model_id.split("/", 1)[0].strip().lower()
        provider_key = owner or "unknown"
        raw_provider_counts[provider_key] = raw_provider_counts.get(provider_key, 0) + 1
        if provider_key == "combo" and model_id:
            combos.append(model_id)
        elif provider_key == "anthropic" or model_id.lower().startswith("anthropic/"):
            banked_anthropic_ready = True
        elif provider_key == "openai" or model_id.lower().startswith("openai/"):
            banked_openai_ready = True

    combos = sorted(combos)
    provider_model_counts = dict(sorted(raw_provider_counts.items()))
    sota_combos_present = sorted(
        c for c in combos if c in SOTA_STOCK_COMBOS or c.startswith(NOESIS_SOTA_COMBO_PREFIX)
    )
    noesis_combos_present = sorted(c for c in combos if c.startswith(NOESIS_SOTA_COMBO_PREFIX))

    non_combo_providers = {
        provider
        for provider, count in provider_model_counts.items()
        if provider != "combo" and count > 0
    }
    non_playground_providers = [
        provider for provider in non_combo_providers if provider not in PLAYGROUND_FREE_PROVIDERS
    ]
    playground_only = bool(non_combo_providers and not non_playground_providers)

    warnings: list[str] = []
    if playground_only:
        warnings.append(
            "only_free_playground_providers_remaining: "
            "no frontier OAuth or banked API providers loaded"
        )
    if not banked_anthropic_ready:
        warnings.append(
            "banked_anthropic_provider_not_loaded: direct anthropic API fallback unavailable"
        )
    if not banked_openai_ready:
        warnings.append("banked_openai_provider_not_loaded: direct openai API fallback unavailable")
    if items and not noesis_combos_present:
        warnings.append(
            "noesis_cache_sticky_combos_not_configured: configure noesis/* combos in OmniRoute UI"
        )

    total_models = len(items)
    combo_count = len(combos)
    return {
        "base_url": clean_base,
        "reachable": True,
        "healthy": bool(total_models > 0 and combo_count > 0 and not playground_only),
        "total_models": total_models,
        "combo_count": combo_count,
        "combos": combos,
        "default_coding_combo_available": "auto/best-coding" in combos,
        "provider_model_counts": provider_model_counts,
        "banked_anthropic_ready": banked_anthropic_ready,
        "banked_openai_ready": banked_openai_ready,
        "sota_combos_present": sota_combos_present,
        "noesis_combos_present": noesis_combos_present,
        "playground_only": playground_only,
        "warnings": warnings,
        "latency_ms": latency_ms,
        "error": None,
    }


def evaluate_agent_failover(
    orca_payload: dict[str, Any],
    agent: str,
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    include_fable: bool = False,
    strategy: str = DEFAULT_STRATEGY,
) -> dict[str, Any]:
    """Evaluate active account health and pick the optimal failover target if needed."""
    threshold_pct = _validate_threshold_pct(threshold_pct)
    strategy = _validate_strategy(strategy)
    if agent == "antigravity":
        return evaluate_antigravity_health(
            orca_payload, threshold_pct=threshold_pct, strategy=strategy
        )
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
    needs_switch, switch_reason, recommended_target, healthy_alternates = _resolve_switch_decision(
        active_health, candidates, strategy=strategy
    )
    telemetry = _summarize_candidates_telemetry(candidates)

    return {
        "agent": agent,
        "strategy": strategy,
        "threshold_pct": threshold_pct,
        "active_account_id": active_id,
        "active_label": active_health["label"] if active_health else "",
        "active_status": active_health["status"] if active_health else "unavailable",
        "active_session_used_pct": active_health["session_used_pct"] if active_health else None,
        "active_weekly_used_pct": active_health["weekly_used_pct"] if active_health else None,
        "active_fable_weekly_used_pct": (
            active_health["fable_weekly_used_pct"] if active_health else None
        ),
        "active_resets_at_ms": active_health["resets_at_ms"] if active_health else None,
        "active_resets_at_utc": active_health["resets_at_utc"] if active_health else None,
        "active_reset_description": active_health["reset_description"] if active_health else None,
        "needs_switch": needs_switch,
        "switch_reason": switch_reason,
        "recommended_target": recommended_target if needs_switch else None,
        "healthy_alternates_count": len(healthy_alternates),
        "stale_accounts": telemetry["stale_accounts"],
        "stale_accounts_count": telemetry["stale_accounts_count"],
        "reset_credits_summary": telemetry["reset_credits_summary"],
        "extra_usage_summary": telemetry["extra_usage_summary"],
        "pinned_worker_warning": _build_pinned_worker_warning(
            active_account_id=active_id,
            target_account_id=recommended_target if needs_switch else None,
            applied=False,
        ),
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
    strategy: str = DEFAULT_STRATEGY,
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
    stale_accounts = [
        {"agent": agent_name, **entry}
        for agent_name, dec in filtered_agents.items()
        for entry in _as_list(dec.get("stale_accounts"))
        if isinstance(entry, dict)
    ]
    return {
        "schema_version": "tier0.orca-account-failover.v1",
        "generated_at_utc": str(cached.get("generated_at_utc") or ""),
        "apply_requested": False,
        "threshold_pct": threshold_pct,
        "strategy": str(cached.get("strategy") or strategy),
        "include_fable": include_fable,
        "source": "cached_manifest_readonly",
        "manifest_path": str(manifest_path),
        "stale_accounts": stale_accounts,
        "agents": filtered_agents,
    }


def run_failover_check(
    *,
    agents: list[str],
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    include_fable: bool = False,
    apply: bool = False,
    manifest_path: Path | None = None,
    probe_omniroute: bool = True,
    omniroute_base_url: str = DEFAULT_OMNIROUTE_BASE_URL,
    strategy: str = DEFAULT_STRATEGY,
) -> dict[str, Any]:
    """Query `orca account list --json`, probe OmniRoute combos, and optionally fail over."""
    threshold_pct = _validate_threshold_pct(threshold_pct)
    strategy = _validate_strategy(strategy)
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
                strategy=strategy,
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
            strategy=strategy,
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
            decision["pinned_worker_warning"] = _build_pinned_worker_warning(
                active_account_id=decision.get("active_account_id"),
                target_account_id=target,
                applied=True,
            )
        decisions[agent] = decision

    stale_accounts = [
        {"agent": agent_name, **entry}
        for agent_name, dec in decisions.items()
        for entry in _as_list(dec.get("stale_accounts"))
        if isinstance(entry, dict)
    ]
    reset_credits_total_available = sum(
        int(_as_dict(dec.get("reset_credits_summary")).get("total_available_count") or 0)
        for dec in decisions.values()
    )
    pinned_workers_affected_agents = [
        agent_name
        for agent_name, dec in decisions.items()
        if bool(_as_dict(dec.get("pinned_worker_warning")).get("may_have_pinned_workers"))
    ]

    report: dict[str, Any] = {
        "schema_version": "tier0.orca-account-failover.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "apply_requested": apply,
        "threshold_pct": threshold_pct,
        "strategy": strategy,
        "include_fable": include_fable,
        "stale_accounts": stale_accounts,
        "reset_credits_total_available": reset_credits_total_available,
        "pinned_workers_affected_agents": pinned_workers_affected_agents,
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
        default=DEFAULT_THRESHOLD_PCT,
        help=(
            f"Proactive used-percentage watermark to trigger rotation/failover "
            f"(default: {DEFAULT_THRESHOLD_PCT})"
        ),
    )
    parser.add_argument(
        "--strategy",
        choices=SUPPORTED_STRATEGIES,
        default=DEFAULT_STRATEGY,
        help=(
            "Account selection strategy: pre-reset-drain (default, drain soonest-resetting "
            "healthy account before long-horizon accounts) or lowest-usage"
        ),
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
            strategy=args.strategy,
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
                if dec.get("switched")
                else (
                    f"RECOMMEND->{dec['recommended_target']}"
                    if dec.get("recommended_target")
                    else "KEEP"
                )
            )
            reason_suffix = f" reason={dec['switch_reason']}" if dec.get("switch_reason") else ""
            reset_desc = dec.get("active_reset_description") or dec.get("active_resets_at_utc")
            reset_suffix = f" resets={reset_desc}" if reset_desc else ""
            stale_list = _as_list(dec.get("stale_accounts"))
            credits_summary = _as_dict(dec.get("reset_credits_summary"))
            extra_summary = _as_dict(dec.get("extra_usage_summary"))
            print(
                f"[{agent_name}] strategy={dec.get('strategy', report.get('strategy'))} "
                f"active={dec.get('active_account_id')} ({dec.get('active_label')}) "
                f"status={dec.get('active_status')} session={dec.get('active_session_used_pct')}% "
                f"weekly={dec.get('active_weekly_used_pct')}% "
                f"fable={dec.get('active_fable_weekly_used_pct')}%{reset_suffix} "
                f"alternates_ok={dec.get('healthy_alternates_count')} "
                f"stale={len(stale_list)} "
                f"reset_credits={credits_summary.get('total_available_count', 0)} "
                f"extra_enabled={extra_summary.get('enabled_accounts_count', 0)} "
                f"action={action}{reason_suffix}{source_suffix}"
            )
            if stale_list:
                stale_ids = ", ".join(
                    f"{entry.get('account_id')}({entry.get('label')})"
                    for entry in stale_list
                    if isinstance(entry, dict)
                )
                print(f"  [stale-token] {agent_name}: {stale_ids}")
            pinned = _as_dict(dec.get("pinned_worker_warning"))
            if pinned.get("may_have_pinned_workers"):
                print(
                    f"  [pinned-workers-warning] {agent_name}: "
                    f"prev={pinned.get('previous_account_id')} -> "
                    f"target={pinned.get('target_account_id')} "
                    f"applied={pinned.get('applied')} ({pinned.get('reason')})"
                )
        omni = report.get("omniroute")
        if isinstance(omni, dict):
            sota_combos = _as_list(omni.get("sota_combos_present"))
            warnings = _as_list(omni.get("warnings"))
            print(
                f"[omniroute] base={omni.get('base_url')} reachable={omni.get('reachable')} "
                f"healthy={omni.get('healthy')} models={omni.get('total_models')} "
                f"combos={omni.get('combo_count')} "
                f"best_coding={omni.get('default_coding_combo_available')} "
                f"banked_anthropic={omni.get('banked_anthropic_ready')} "
                f"banked_openai={omni.get('banked_openai_ready')} "
                f"sota_combos={','.join(str(c) for c in sota_combos) or 'none'} "
                f"error={omni.get('error')}"
            )
            for warning in warnings:
                print(f"  [omniroute-warning] {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
