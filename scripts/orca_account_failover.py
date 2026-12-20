#!/usr/bin/env python3
"""Official-CLI wrapper for Orca native multi-account inspection, failover & OmniRoute probe."""

from __future__ import annotations

import argparse
import contextlib
import http.client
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
    or (r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data"))
)
DEFAULT_MANIFEST_PATH = _DEFAULT_DATA_ROOT / "manifests" / "orca_account_failover_status.json"
_LITERAL_DEFAULT_OMNIROUTE_BASE_URL = "http://127.0.0.1:20128"
_LITERAL_DEFAULT_GATEWAY_BASE_URL = _LITERAL_DEFAULT_OMNIROUTE_BASE_URL
# Backwards-compatible alias kept aligned to live loopback OmniRoute :20128.
_LITERAL_DEFAULT_BIFROST_BASE_URL = _LITERAL_DEFAULT_OMNIROUTE_BASE_URL


def _resolve_default_gateway_base_url() -> str:
    """Resolve default gateway URL dynamically in strict env precedence before :20128 literal."""
    for env_key in (
        "BIFROST_BASE_URL",
        "NOESIS_GATEWAY_BASE_URL",
        "GATEWAY_BASE_URL",
        "OMNIROUTE_BASE_URL",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return _LITERAL_DEFAULT_OMNIROUTE_BASE_URL


DEFAULT_OMNIROUTE_BASE_URL = _resolve_default_gateway_base_url()
DEFAULT_GATEWAY_BASE_URL = DEFAULT_OMNIROUTE_BASE_URL
# Backwards-compatible alias (defaults to live loopback OmniRoute :20128 unless overridden).
DEFAULT_BIFROST_BASE_URL = DEFAULT_OMNIROUTE_BASE_URL
DEFAULT_THRESHOLD_PCT = 82.0
DEFAULT_FABLE_THRESHOLD_PCT = 50.0
DEFAULT_STRATEGY = "pre-reset-drain"
DEFAULT_MAX_SNAPSHOT_AGE_S = 86400.0
MAX_GATEWAY_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_OMNIROUTE_RESPONSE_BYTES = MAX_GATEWAY_RESPONSE_BYTES
SUPPORTED_STRATEGIES: tuple[str, ...] = ("pre-reset-drain", "lowest-usage")
FAILOVER_AGENTS = ("claude", "codex")
SUPPORTED_AGENTS = ("claude", "codex", "antigravity")
EXCLUDE_PREFIXES_ENV = "ORCA_ACCOUNT_EXCLUDE_PREFIXES"
# Owner-agnostic standing default: only the shared 'system' fallback is excluded in tracked
# source; host-specific standing exclusions are injected at runtime via
# ORCA_ACCOUNT_EXCLUDE_PREFIXES, --exclude-file, or --exclude.
MASTER_STANDING_EXCLUSIONS: frozenset[str] = frozenset({"system"})
_SYSTEM_TARGET_ALIASES: frozenset[str] = frozenset(
    {"system", "claude-system-default", "codex-system-default"}
)
_SAFE_EXCLUDE_PREFIX_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SAFE_HEALTH_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]{1,127}$")
_AGY_FAULT_KEYS: tuple[str, ...] = (
    "error",
    "failureKind",
    "authFailureAccount",
    "signedOutAt",
    "unverifiableOwner",
    "ownerNotSetUp",
)
# Antigravity meters two model groups per account, each with a weekly quota and a five-hour
# session window. Orca reports them as rows of ``rateLimits.buckets``: Gemini models
# (``gemini-weekly``, ``gemini-5h``) and third-party Claude/GPT models (``3p-weekly``,
# ``3p-5h``). The ids are the upstream service's own: Orca passes them through and drops a row
# the service marks disabled. A five-hour row has been seen missing wherever its group's weekly
# quota was used up. Reporting only: Antigravity is not in ``FAILOVER_AGENTS``. Switching it is
# left to Orca's built-in automatic account switching, a host setting that is off by default
# and that this script neither reads nor changes.
ANTIGRAVITY_WEEKLY_BUCKETS: tuple[str, ...] = ("gemini-weekly", "3p-weekly")
_ANTIGRAVITY_SESSION_BUCKETS: dict[str, tuple[str, ...]] = {
    "gemini-weekly": ("gemini-5h",),
    "3p-weekly": ("3p-5h",),
}
_ANTIGRAVITY_KNOWN_BUCKETS: frozenset[str] = frozenset(
    {"gemini-weekly", "gemini-5h", "3p-weekly", "3p-5h"}
)
# A bucket id outside the allowlist that still belongs to one of the two model groups means the
# quota layout changed, so the buckets this script knows no longer tell the whole story. The
# match is on the group name alone, so a new separator (``gemini_5h``) is caught too.
_ANTIGRAVITY_BUCKET_GROUP_PREFIXES: tuple[str, ...] = ("gemini", "3p")
# Member id of the headline ``session`` figure, judged beside the ``gemini-5h`` row. Orca builds
# the headline figures from the Gemini rows, so the figure belongs to this weekly bucket only.
_ANTIGRAVITY_HEADLINE_SESSION = "session"
_ANTIGRAVITY_HEADLINE_SESSION_BUCKET = "gemini-weekly"
# Weekly buckets whose five-hour row has been seen missing on the active account once the
# weekly quota was used up (``3p-5h``). For these a weekly figure at or over the watermark is
# conclusive without a session figure.
_ANTIGRAVITY_WEEKLY_CONCLUSIVE_WITHOUT_SESSION: frozenset[str] = frozenset({"3p-weekly"})
# A reading may be stamped slightly ahead of this machine's clock. Beyond this allowance it is
# not a reading this script can date, and it is never called fresh.
MAX_READING_CLOCK_SKEW_S = 300.0
# Keys this script adds for Antigravity buckets; any of them in a cached decision or candidate
# makes the replay downgrade apply.
_BUCKET_DECISION_KEYS: frozenset[str] = frozenset(
    {"bucket_report", "unknown_accounts", "unknown_accounts_count"}
)
_BUCKET_CANDIDATE_KEYS: frozenset[str] = frozenset(
    {
        "usage_state",
        "usage_unknown_reason",
        "reading_age_s",
        "quota_buckets",
        "headroom_buckets",
        "unrecognized_bucket_count",
    }
)
BUCKET_STATE_HEADROOM = "headroom"
BUCKET_STATE_EXHAUSTED = "exhausted"
BUCKET_STATE_UNKNOWN = "unknown"
_BUCKET_STATES: frozenset[str] = frozenset(
    {BUCKET_STATE_HEADROOM, BUCKET_STATE_EXHAUSTED, BUCKET_STATE_UNKNOWN}
)
# Reviewer families for cross-family pull request review, in tie-break order, each served by one
# native Orca agent on this host. Gemini capacity is the Antigravity ``gemini-weekly`` bucket
# only: ``3p-weekly`` meters Claude/GPT models and never counts as Gemini headroom.
REVIEWER_FAMILIES: tuple[str, ...] = ("claude", "openai", "gemini")
_REVIEWER_FAMILY_AGENTS: dict[str, str] = {
    "claude": "claude",
    "openai": "codex",
    "gemini": "antigravity",
}
_REVIEWER_FAMILY_ALIASES: dict[str, str] = {
    "claude": "claude",
    "anthropic": "claude",
    "openai": "openai",
    "codex": "openai",
    "gpt": "openai",
    "gemini": "gemini",
    "google": "gemini",
}
# Agents that run more than one model family are refused as an author family: Antigravity also
# runs Claude and GPT models, so "Antigravity wrote it" does not say which family did.
_REVIEWER_AMBIGUOUS_AUTHOR_AGENTS: frozenset[str] = frozenset({"antigravity", "agy"})
_REVIEWER_GEMINI_BUCKET = "gemini-weekly"
# The one bucket that meters a family, where a family is metered by bucket. A row offered for
# that family must name it: third-party headroom on an Antigravity account is not Gemini capacity.
_REVIEWER_FAMILY_BUCKETS: dict[str, str] = {"gemini": _REVIEWER_GEMINI_BUCKET}
REVIEWER_PICK_SCHEMA_VERSION = "tier0.orca-reviewer-pick.v1"
REVIEWER_PICK_SELECTED = "selected"
REVIEWER_PICK_NONE_AVAILABLE = "none_available"
REVIEWER_PICK_NONE_AVAILABLE_EXIT_CODE = 3
REVIEWER_PICK_REASON_SELECTED = "opposite_family_under_watermark"
# Another family has an account with a current reading at or over the watermark, and none has room.
REVIEWER_PICK_REASON_OVER_WATERMARK = "no_other_family_under_watermark"
# Other families have accounts, but not one of them has a reading that can be trusted.
REVIEWER_PICK_REASON_ALL_UNKNOWN = "other_family_readings_unknown"
_REVIEWER_PICK_ERROR_CODES: frozenset[str] = frozenset(
    {
        "reviewer_pick_payload_missing_result",
        "reviewer_pick_payload_missing_sections",
        "reviewer_pick_payload_invalid_accounts",
        "reviewer_pick_no_other_family_accounts",
    }
)
CACHED_MANIFEST_SOURCE = "cached_manifest_readonly"
_ACCOUNT_ID_PREFIX_LEN = 8
# Zero banned `auto/*` or `combo/*` stock slugs in active defaults/allowlists.
SOTA_STOCK_COMBOS: tuple[str, ...] = ()
_ALLOWLISTED_STOCK_COMBOS: frozenset[str] = frozenset()
_BANNED_COMBO_PREFIXES: tuple[str, ...] = ("auto/", "combo/")
NOESIS_SOTA_COMBO_PREFIX = "noesis/"
DEFAULT_NOESIS_CODING_COMBO = "noesis/coding-sota"
PLAYGROUND_FREE_PROVIDERS: frozenset[str] = frozenset(
    {
        "aihorde",
        "cloudflare-playground",
        "duckduckgo-web",
        "uncloseai",
        "veoaifree-web",
    }
)
LOCAL_SELF_HOSTED_PROVIDERS: frozenset[str] = frozenset(
    {
        "llamacpp",
        "lmstudio",
        "ollama",
        "vllm",
    }
)
PAID_ELIGIBLE_PROVIDERS: frozenset[str] = frozenset(
    {
        "anthropic",
        "azure",
        "bedrock",
        "deepseek",
        "gemini",
        "google",
        "mistral",
        "openai",
        "openrouter",
        "qwen",
        "vertex",
        "xai",
    }
)
NATIVE_LOGIN_OR_OAUTH_IDENTITIES: frozenset[str] = frozenset(
    {
        "agy",
        "antigravity",
        "claude",
        "codex",
        "codex-app-server",
        "copilot",
        "cursor",
        "devin-cli-agentic",
        "github-copilot",
        "iflow",
        "kiro",
    }
)
_PAID_MODEL_ID_PREFIXES: frozenset[str] = frozenset(
    {
        "agy",
        "anthropic",
        "antigravity",
        "azure",
        "bedrock",
        "claude",
        "codex",
        "cx",
        "gemini",
        "google",
        "openai",
        "vertex",
        "xai",
    }
)
_AUTH_REFRESH_FAILURE_KINDS: frozenset[str] = frozenset(
    {
        "auth-error",
        "delegated-refresh-required",
        "expired-token",
        "invalid-credentials",
        "invalid-token",
        "missing-credentials",
        "needs-reauth",
        "reauth-required",
        "stale-token",
        "token-expired",
        "unauthorized",
    }
)
_HEALTHY_AUTH_STATUSES: frozenset[str] = frozenset(
    {
        "active",
        "authenticated",
        "connected",
        "ok",
        "ready",
        "valid",
    }
)
_REFUSED_BASE_URL = "<refused>"
_PINNED_WORKER_WARNING_REASON = (
    "Active Orca workers/sessions started before account switch retain their "
    "launch-time account profile; finish or respawn running sessions to pick up "
    "the newly selected account."
)
_TASK_TIER_ROUTING_POLICY: dict[str, dict[str, Any]] = {
    "trading-engine": {
        "tier": "trading-engine",
        "critical": True,
        "primary_plane": "native-orca",
        "native_orca_agents": ("claude", "codex", "antigravity"),
        "primary_route": "orca-native/claude-codex",
        "gateway_plane": "bifrost",
        "gateway_route": "bifrost/anthropic-api",
        "fallback_routes": (
            "bifrost/anthropic-api",
            "bifrost/openai-api",
        ),
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": True,
        "local_self_hosted_fallback_allowed": False,
    },
    "backtest-falsification": {
        "tier": "backtest-falsification",
        "critical": True,
        "primary_plane": "native-orca",
        "native_orca_agents": ("codex", "claude", "antigravity"),
        "primary_route": "orca-native/codex-claude",
        "gateway_plane": "bifrost",
        "gateway_route": "bifrost/openai-api",
        "fallback_routes": (
            "bifrost/openai-api",
            "bifrost/anthropic-api",
        ),
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": True,
        "local_self_hosted_fallback_allowed": False,
    },
    "live-protection": {
        "tier": "live-protection",
        "critical": True,
        "primary_plane": "native-orca",
        "native_orca_agents": ("claude", "codex"),
        "primary_route": "orca-native/claude",
        "gateway_plane": "bifrost",
        "gateway_route": "bifrost/anthropic-api",
        "fallback_routes": (
            "bifrost/anthropic-api",
            "bifrost/openai-api",
        ),
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": True,
        "local_self_hosted_fallback_allowed": False,
    },
    "adr-architecture": {
        "tier": "adr-architecture",
        "critical": True,
        "primary_plane": "native-orca",
        "native_orca_agents": ("claude", "antigravity", "codex"),
        "primary_route": "orca-native/claude-agy",
        "gateway_plane": "bifrost",
        "gateway_route": "bifrost/anthropic-api",
        "fallback_routes": (
            "bifrost/anthropic-api",
            "bifrost/openai-api",
        ),
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": True,
        "local_self_hosted_fallback_allowed": False,
    },
    "cross-family-eval": {
        "tier": "cross-family-eval",
        "critical": True,
        "primary_plane": "bifrost-gateway",
        "native_orca_agents": ("codex", "claude", "antigravity"),
        "primary_route": "bifrost/cross-family-api",
        "gateway_plane": "bifrost",
        "gateway_route": "bifrost/cross-family-api",
        "fallback_routes": (
            "bifrost/anthropic-api",
            "bifrost/openai-api",
        ),
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": True,
        "local_self_hosted_fallback_allowed": False,
    },
    "routine-eval": {
        "tier": "routine-eval",
        "critical": False,
        "primary_plane": "bifrost-gateway",
        "native_orca_agents": ("antigravity", "codex"),
        "primary_route": "bifrost/ollama-vllm",
        "gateway_plane": "bifrost",
        "gateway_route": "bifrost/ollama-vllm",
        "fallback_routes": (
            "bifrost/ollama",
            "bifrost/vllm",
            "bifrost/openai-api",
        ),
        "routing_mode": "fill-first",
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": False,
        "local_self_hosted_fallback_allowed": True,
    },
}
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LINUX_GNOME_ORCA_PATH = Path("/usr/bin/orca")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PURE_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_CRED_KEY_PATTERN = r"(?:token|secret|key|password|authorization|cookie|bearer)"
_DOUBLE_QUOTED_CREDENTIAL_RE = re.compile(
    rf'(?i)("[^"]*{_CRED_KEY_PATTERN}[^"]*"\s*:\s*")((?:[^"\\]|\\.)*)(")'
)
_SINGLE_QUOTED_CREDENTIAL_RE = re.compile(
    rf"(?i)('[^']*{_CRED_KEY_PATTERN}[^']*'\s*:\s*')((?:[^'\\]|\\.)*)(')"
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:(?i:Bearer)\s+[A-Za-z0-9._~+/=-]+|"
    r"(?i:\b(?:sk|pk|ak)[-_A-Za-z0-9]{12,}\b)|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b|"
    r"(?i:(?:authorization|x-api-key|set-cookie|cookie|access_token|refresh_token|"
    r"api_key|api-key|secret_key|password|token))\s*[:=]\s*[^\r\n,;\"']+)"
)
_SECRET_LIKE_IDENT_RE = re.compile(
    r"(?i)(?:^|[-_/.])(?:sk|pk|ak|bearer|token|secret|apikey|api[-_]?key|"
    r"password|passwd|cookie|authorization|jwt|eyj)(?:[-_/.]|$)"
)
_SAFE_NOESIS_COMBO_RE = re.compile(r"^noesis/[a-z0-9]+(?:-[a-z0-9]+)*$")
_SAFE_PROVIDER_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,48}$")
_SAFE_ENUM_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
_SAFE_LABEL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,31}$")
_SAFE_MACHINE_ERR_RE = re.compile(r"^[a-z0-9_]+(?: [a-z0-9_]+=[A-Za-z0-9._-]+)*$")
_MASKED_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]{0,2}\*{1,3}@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_CONTENT_LENGTH_DIGITS_RE = re.compile(r"^[0-9]{1,19}$")


def _contains_secret_or_email(text: str) -> bool:
    return bool(
        _EMAIL_RE.search(text)
        or _SECRET_TOKEN_RE.search(text)
        or _SECRET_LIKE_IDENT_RE.search(text)
    )


def _sanitize_enum_token(raw: Any, *, max_len: int = 48) -> str | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val or len(val) > max_len:
        return None
    if not _SAFE_ENUM_TOKEN_RE.fullmatch(val):
        return None
    if _EMAIL_RE.search(val) or _SECRET_TOKEN_RE.search(val):
        return None
    return val


def _is_safe_provider_key(val: str) -> bool:
    if not val or not _SAFE_PROVIDER_KEY_RE.fullmatch(val):
        return False
    return not _contains_secret_or_email(val)


def _is_safe_noesis_combo(combo_id: str) -> bool:
    if len(combo_id) > 64 or not _SAFE_NOESIS_COMBO_RE.fullmatch(combo_id):
        return False
    if _contains_secret_or_email(combo_id):
        return False
    slug = combo_id[len(NOESIS_SOTA_COMBO_PREFIX) :]
    for part in slug.split("-"):
        if len(part) > 16:
            return False
        if (
            len(part) >= 12
            and any(ch.isdigit() for ch in part)
            and any(ch.isalpha() for ch in part)
        ):
            return False
    return True


def _is_allowlisted_combo_id(combo_id: str) -> bool:
    lowered = combo_id.strip().lower()
    if not lowered or lowered in {"auto", "combo"} or lowered.startswith(_BANNED_COMBO_PREFIXES):
        return False
    if combo_id in _ALLOWLISTED_STOCK_COMBOS:
        return True
    return _is_safe_noesis_combo(combo_id)


def _mask_email(raw: str | None) -> str:
    value = str(raw or "").strip()
    if not value:
        return ""
    if _PURE_EMAIL_RE.fullmatch(value):
        local, domain = value.split("@", 1)
        masked_local = "*" * len(local) if len(local) <= 2 else f"{local[:2]}***"
        return f"{masked_local}@{domain}"
    if _SAFE_LABEL_SLUG_RE.fullmatch(value) and not _contains_secret_or_email(value):
        return value
    return ""


def _extract_pct_strict(bucket: Any) -> tuple[float | None, bool]:
    """Return (bounded_pct, is_invalid) enforcing finite non-bool float in [0.0, 100.0]."""
    if bucket is None:
        return (None, False)
    if not isinstance(bucket, dict):
        return (None, True)
    if not bucket:
        return (None, False)
    if "usedPercent" not in bucket:
        return (None, True)
    raw = bucket.get("usedPercent")
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return (None, True)
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 100.0:
        return (None, True)
    return (val, False)


def _opt_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return float(raw)
    return None


def _parse_strict_nonneg_int(raw: Any) -> tuple[int | None, bool]:
    """Parse strict non-negative integer count; reject bool, strings, floats, NaN/Inf, negatives."""
    if raw is None:
        return (None, False)
    if isinstance(raw, bool):
        return (None, True)
    if isinstance(raw, int):
        return (raw, False) if raw >= 0 else (None, True)
    if isinstance(raw, float):
        if math.isfinite(raw) and raw >= 0.0 and raw.is_integer():
            return (int(raw), False)
        return (None, True)
    return (None, True)


def _parse_strict_bool(raw: Any) -> tuple[bool | None, bool]:
    """Parse strict boolean without truthy string coercion (never coerce 'false' to True)."""
    if raw is None:
        return (None, False)
    if isinstance(raw, bool):
        return (raw, False)
    return (None, True)


def _parse_strict_finite_float(
    raw: Any, *, allow_negative: bool = True
) -> tuple[float | None, bool]:
    if raw is None:
        return (None, False)
    if isinstance(raw, bool):
        return (None, True)
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        val = float(raw)
        if not allow_negative and val < 0.0:
            return (None, True)
        return (val, False)
    return (None, True)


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
    now_ms: int,
) -> tuple[int | None, int | None, str | None, bool]:
    """Return (resets_at_ms, future_resets_at_ms, reset_bucket, reset_window_expired).

    Only permits a bucket to supply a ranking reset timestamp if THAT SAME bucket has valid
    finite bounded utilization (`0.0 <= u <= 100.0`). Never reads or echoes untrusted upstream
    ``resetDescription`` free text.
    """
    bucket_order = (
        ("weekly", "session", "fableWeekly", "monthly")
        if include_fable
        else ("weekly", "session", "monthly")
    )
    for bucket_name in bucket_order:
        bucket = _as_dict(rl.get(bucket_name))
        if not bucket:
            continue
        bucket_pct, bucket_invalid = _extract_pct_strict(bucket)
        if bucket_invalid or bucket_pct is None:
            continue
        ts_ms = _normalize_timestamp_ms(bucket.get("resetsAt"))
        if ts_ms is not None:
            if ts_ms > now_ms:
                return (ts_ms, ts_ms, bucket_name, False)
            return (ts_ms, None, bucket_name, True)
    return (None, None, None, False)


def _parse_reset_credits(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return {
            "valid": False,
            "invalid_fields": ["rateLimitResetCredits"],
            "available_count": None,
            "total_earned_count": None,
            "next_expires_at_ms": None,
            "next_expires_at_utc": None,
        }
    invalid_fields: list[str] = []
    avail_val, avail_invalid = _parse_strict_nonneg_int(raw.get("availableCount"))
    if avail_invalid or ("availableCount" in raw and avail_val is None):
        invalid_fields.append("availableCount")
    earned_val, earned_invalid = _parse_strict_nonneg_int(raw.get("totalEarnedCount"))
    if earned_invalid or ("totalEarnedCount" in raw and earned_val is None):
        invalid_fields.append("totalEarnedCount")

    raw_next_exp = raw.get("nextExpiresAt")
    next_expires_ms = _normalize_timestamp_ms(raw_next_exp)
    if raw_next_exp is not None and next_expires_ms is None:
        invalid_fields.append("nextExpiresAt")

    if next_expires_ms is None and "credits" in raw and raw.get("credits") is not None:
        raw_credits = raw.get("credits")
        if not isinstance(raw_credits, list):
            invalid_fields.append("credits")
        else:
            credit_expiries: list[int] = []
            for item in raw_credits:
                if not isinstance(item, dict):
                    invalid_fields.append("credits")
                    continue
                if str(item.get("status") or "").lower() == "available":
                    raw_exp = item.get("expiresAt")
                    exp_ms = _normalize_timestamp_ms(raw_exp)
                    if raw_exp is not None and exp_ms is None:
                        invalid_fields.append("credits.expiresAt")
                    elif exp_ms is not None:
                        credit_expiries.append(exp_ms)
            if credit_expiries:
                next_expires_ms = min(credit_expiries)

    dedup_invalid = sorted(set(invalid_fields))
    valid = (len(dedup_invalid) == 0) and (avail_val is not None)
    return {
        "valid": valid,
        "invalid_fields": dedup_invalid,
        "available_count": avail_val if valid else None,
        "total_earned_count": (
            earned_val if (not earned_invalid and earned_val is not None) else None
        ),
        "next_expires_at_ms": next_expires_ms if valid else None,
        "next_expires_at_utc": _format_utc_ms(next_expires_ms) if valid else None,
    }


def _parse_extra_usage(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return {
            "valid": False,
            "invalid_fields": ["extraUsage"],
            "enabled": None,
            "balance": None,
            "unit": None,
            "currency_code": None,
            "unlimited": None,
            "disabled_reason": None,
            "spent": None,
            "spend_limit": None,
            "spent_percent": None,
            "resets_at_ms": None,
            "resets_at_utc": None,
        }
    invalid_fields: list[str] = []
    enabled_val, enabled_invalid = _parse_strict_bool(raw.get("enabled"))
    if enabled_invalid or ("enabled" in raw and enabled_val is None):
        invalid_fields.append("enabled")
    unlimited_val, unlimited_invalid = _parse_strict_bool(raw.get("unlimited"))
    if unlimited_invalid:
        invalid_fields.append("unlimited")
    balance_val, balance_invalid = _parse_strict_finite_float(raw.get("balance"))
    if balance_invalid:
        invalid_fields.append("balance")
    spent_val, spent_invalid = _parse_strict_finite_float(raw.get("spent"), allow_negative=False)
    if spent_invalid:
        invalid_fields.append("spent")
    spend_limit_val, spend_limit_invalid = _parse_strict_finite_float(
        raw.get("spendLimit"), allow_negative=False
    )
    if spend_limit_invalid:
        invalid_fields.append("spendLimit")
    spent_pct_val, spent_pct_invalid = _parse_strict_finite_float(
        raw.get("spentPercent"), allow_negative=False
    )
    if spent_pct_invalid:
        invalid_fields.append("spentPercent")
    raw_resets = raw.get("resetsAt")
    resets_ms = _normalize_timestamp_ms(raw_resets)
    if raw_resets is not None and resets_ms is None:
        invalid_fields.append("resetsAt")

    dedup_invalid = sorted(set(invalid_fields))
    valid = (len(dedup_invalid) == 0) and isinstance(enabled_val, bool)
    return {
        "valid": valid,
        "invalid_fields": dedup_invalid,
        "enabled": enabled_val if isinstance(enabled_val, bool) else None,
        "balance": balance_val,
        "unit": _sanitize_enum_token(raw.get("unit")),
        "currency_code": _sanitize_enum_token(raw.get("currencyCode")),
        "unlimited": unlimited_val if isinstance(unlimited_val, bool) else None,
        "disabled_reason": _sanitize_enum_token(raw.get("disabledReason")),
        "spent": spent_val,
        "spend_limit": spend_limit_val,
        "spent_percent": spent_pct_val,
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


def _validate_fable_threshold_pct(fable_threshold_pct: float) -> float:
    if isinstance(fable_threshold_pct, bool) or not isinstance(fable_threshold_pct, (int, float)):
        raise ValueError(
            f"fable_threshold_pct must be a finite number in (0, 50], got {fable_threshold_pct!r}"
        )
    val = float(fable_threshold_pct)
    if not math.isfinite(val) or val <= 0.0 or val > DEFAULT_FABLE_THRESHOLD_PCT:
        raise ValueError(f"fable_threshold_pct must be in (0, 50], got {fable_threshold_pct!r}")
    return val


def _parse_exclude_tokens(raw_text: str) -> tuple[str, ...]:
    """Split comma/whitespace-separated exclude prefixes, ignoring '#' comment lines."""
    tokens: list[str] = []
    for raw_line in raw_text.splitlines():
        body = raw_line.split("#", 1)[0].strip()
        if not body:
            continue
        for piece in re.split(r"[\s,]+", body):
            cleaned = piece.strip()
            if cleaned:
                tokens.append(cleaned)
    return tuple(tokens)


def _default_exclude_prefixes_from_env(env: dict[str, str] | None = None) -> tuple[str, ...]:
    source = os.environ if env is None else env
    raw = source.get(EXCLUDE_PREFIXES_ENV, "")
    if not isinstance(raw, str) or not raw.strip():
        return ()
    return _parse_exclude_tokens(raw)


def _load_exclude_prefixes_file(path: Path | str) -> tuple[str, ...]:
    file_path = Path(path).expanduser()
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read exclude-file {file_path}: {exc}") from exc
    return _parse_exclude_tokens(raw_text)


def _normalize_exclude_prefixes(
    exclude_prefixes: tuple[str, ...] | frozenset[str] | list[str] = (),
    *,
    enforce_master_exclusions: bool = True,
    allow_system_target: bool = False,
    env: dict[str, str] | None = None,
) -> frozenset[str]:
    prefixes: set[str] = set()
    if enforce_master_exclusions:
        prefixes.update(MASTER_STANDING_EXCLUSIONS)
        for env_tok in _default_exclude_prefixes_from_env(env=env):
            cleaned_env = env_tok.strip().lower()
            if not cleaned_env:
                continue
            if "@" in cleaned_env or not _SAFE_EXCLUDE_PREFIX_RE.fullmatch(cleaned_env):
                raise ValueError(
                    f"{EXCLUDE_PREFIXES_ENV} entry must be an account ID prefix or 'system' "
                    "(no emails or whitespace)"
                )
            prefixes.add(cleaned_env)
    if not allow_system_target:
        prefixes.add("system")
    else:
        prefixes.discard("system")
    for raw in exclude_prefixes:
        if not isinstance(raw, str):
            raise ValueError(f"exclude_prefixes entries must be str, got {type(raw).__name__}")
        cleaned = raw.strip().lower()
        if not cleaned:
            raise ValueError("exclude_prefixes entries must be non-empty")
        if "@" in cleaned or not _SAFE_EXCLUDE_PREFIX_RE.fullmatch(cleaned):
            raise ValueError(
                "exclude_prefixes entry must be an account ID prefix or 'system' "
                "(no emails or whitespace)"
            )
        prefixes.add(cleaned)
    return frozenset(prefixes)


def _target_exclusion_reason(
    account_id: str,
    excluded_prefixes: frozenset[str],
    *,
    allow_system_target: bool = False,
    runs_on_system_default: bool = False,
) -> str | None:
    acc_low = str(account_id or "").strip().lower()
    if not acc_low:
        return None
    if not allow_system_target and (acc_low in _SYSTEM_TARGET_ALIASES or runs_on_system_default):
        return "system_target_forbidden"
    if "system" in excluded_prefixes and (
        acc_low in _SYSTEM_TARGET_ALIASES or runs_on_system_default
    ):
        return "system_target_forbidden"
    for pref in excluded_prefixes:
        if pref == "system":
            continue
        if acc_low.startswith(pref):
            if pref in MASTER_STANDING_EXCLUSIONS:
                return "master_standing_exclusion"
            return "explicit_exclude_prefix"
    return None


def _has_antigravity_read_fault(mapping: dict[str, Any]) -> bool:
    for fk in _AGY_FAULT_KEYS:
        val = mapping.get(fk)
        if val is not None and val is not False and val != "":
            return True
    usage_meta = mapping.get("usageMetadata")
    if usage_meta is not None:
        if not isinstance(usage_meta, dict):
            return True
        for fk in _AGY_FAULT_KEYS:
            val = usage_meta.get(fk)
            if val is not None and val is not False and val != "":
                return True
    return False


def _validate_max_snapshot_age_s(max_snapshot_age_s: float) -> float:
    if isinstance(max_snapshot_age_s, bool) or not isinstance(max_snapshot_age_s, (int, float)):
        raise ValueError(
            f"max_snapshot_age_s must be a positive finite number, got {max_snapshot_age_s!r}"
        )
    val = float(max_snapshot_age_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"max_snapshot_age_s must be a positive finite number, got {max_snapshot_age_s!r}"
        )
    return val


def _resolve_eval_now_ms(now_ms: int | None) -> int:
    if now_ms is None:
        return round(time.time() * 1000.0)
    if isinstance(now_ms, bool) or not isinstance(now_ms, (int, float)):
        raise ValueError(
            f"now_ms must be a positive finite epoch millisecond timestamp, got {now_ms!r}"
        )
    val = float(now_ms)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"now_ms must be a positive finite epoch millisecond timestamp, got {now_ms!r}"
        )
    return round(val)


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


def _has_truthy_reauth_flag(mapping: dict[str, Any]) -> bool:
    for key in (
        "needs_reauth",
        "needsReauth",
        "reauthRequired",
        "reauth_required",
        "requiresReauth",
        "tokenExpired",
        "isStale",
        "stale",
    ):
        val = mapping.get(key)
        if val is True:
            return True
    return False


def _has_non_empty_error(mapping: dict[str, Any]) -> bool:
    for key in ("error", "authError", "lastError"):
        if key not in mapping:
            continue
        val = mapping.get(key)
        if val is None or val is False:
            continue
        if isinstance(val, str):
            if val.strip():
                return True
        elif isinstance(val, (dict, list)):
            if len(val) > 0:
                return True
        else:
            return True
    return False


def _extract_unhealthy_status_marker(
    mapping: dict[str, Any], *, keys: tuple[str, ...]
) -> str | None:
    for key in keys:
        raw = mapping.get(key)
        if isinstance(raw, str):
            val = raw.strip().lower()
            if val and val not in _HEALTHY_AUTH_STATUSES:
                return _sanitize_enum_token(val) or "unhealthy"
    return None


_OBSERVATION_TS_KEYS: tuple[str, ...] = ("updatedAt", "fetchedAt", "lastUpdatedAt", "observedAt")


def _scan_timestamp_sources(sources: list[dict[str, Any]]) -> tuple[list[int], bool]:
    valid_ts: list[int] = []
    for src in sources:
        for key in _OBSERVATION_TS_KEYS:
            if key in src:
                ts_ms = _normalize_timestamp_ms(src.get(key))
                if ts_ms is None:
                    return ([], True)
                valid_ts.append(ts_ms)
    return (valid_ts, False)


def _extract_snapshot_freshness(
    rl: dict[str, Any],
    usage_meta: dict[str, Any],
    account: dict[str, Any],
    *,
    now_ms: int,
    max_snapshot_age_s: float,
    include_fable: bool = False,
    wrapper: dict[str, Any] | None = None,
    root_context: dict[str, Any] | None = None,
) -> tuple[int | None, bool, str | None]:
    max_age_ms = round(max_snapshot_age_s * 1000.0)
    bucket_names = (
        ("weekly", "session", "monthly", "fableWeekly")
        if include_fable
        else ("weekly", "session", "monthly")
    )
    bucket_dicts = [b for name in bucket_names if isinstance((b := rl.get(name)), dict)]
    usage_sources: list[dict[str, Any]] = [*bucket_dicts, rl, usage_meta]
    if isinstance(wrapper, dict):
        usage_sources.append(wrapper)
        wrapper_meta = _as_dict(wrapper.get("usageMetadata"))
        if wrapper_meta:
            usage_sources.append(wrapper_meta)
    metadata_sources: list[dict[str, Any]] = [account]
    acc_meta = _as_dict(account.get("usageMetadata"))
    if acc_meta:
        metadata_sources.append(acc_meta)
    if isinstance(root_context, dict):
        metadata_sources.append(root_context)

    # Check ALL usage-telemetry timestamps (applicable buckets, rateLimits, usageMetadata, wrapper)
    # before accepting account-level or root-level metadata freshness.
    usage_ts, usage_invalid = _scan_timestamp_sources(usage_sources)
    if usage_invalid:
        return (None, True, "invalid_updated_at")
    if usage_ts:
        oldest_usage_ts = min(usage_ts)
        if (now_ms - oldest_usage_ts) > max_age_ms:
            return (oldest_usage_ts, True, "snapshot_expired")
        return (oldest_usage_ts, False, None)

    meta_ts, meta_invalid = _scan_timestamp_sources(metadata_sources)
    if meta_invalid:
        return (None, True, "invalid_updated_at")
    if meta_ts:
        oldest_meta_ts = min(meta_ts)
        if (now_ms - oldest_meta_ts) > max_age_ms:
            return (oldest_meta_ts, True, "snapshot_expired")
        return (oldest_meta_ts, False, None)
    return (None, False, None)


def _evaluate_bucket_watermarks(
    rl: dict[str, Any],
    usage_meta: dict[str, Any],
    account: dict[str, Any],
    *,
    bucket_pcts: tuple[tuple[str, float | None], ...],
    threshold_pct: float,
    now_ms: int,
    max_snapshot_age_s: float,
    snapshot_staleness_reason: str | None,
    wrapper: dict[str, Any] | None = None,
    root_context: dict[str, Any] | None = None,
    fable_threshold_pct: float | None = None,
) -> tuple[bool, bool, bool]:
    """Evaluate per-bucket watermark validity against snapshot age and reset boundaries.

    Returns ``(over_threshold, raw_over_threshold, any_bucket_reset_expired)``. A bucket's
    watermark signal is withheld once its declared quota window has ended (``resetsAt <= now_ms``)
    or its own/inherited observation timestamp is stale, while independently fresh current-period
    buckets still trigger ``over_threshold``.

    A bucket is dated by its own timestamp, else a shared usage timestamp (``rateLimits``,
    ``usageMetadata``, wrapper), else account/root metadata. Once the snapshot is already known
    stale, a bucket with no own or shared usage timestamp is withheld: a sibling bucket's own
    timestamp and account/root metadata do not say when that bucket's percentage was read.
    """
    max_age_ms = round(max_snapshot_age_s * 1000.0)
    shared_usage_sources: list[dict[str, Any]] = [rl, usage_meta]
    if isinstance(wrapper, dict):
        shared_usage_sources.append(wrapper)
        wrapper_meta = _as_dict(wrapper.get("usageMetadata"))
        if wrapper_meta:
            shared_usage_sources.append(wrapper_meta)
    metadata_sources: list[dict[str, Any]] = [account]
    acc_meta = _as_dict(account.get("usageMetadata"))
    if acc_meta:
        metadata_sources.append(acc_meta)
    if isinstance(root_context, dict):
        metadata_sources.append(root_context)

    shared_usage_ts, shared_usage_invalid = _scan_timestamp_sources(shared_usage_sources)
    meta_ts, meta_invalid = _scan_timestamp_sources(metadata_sources)
    any_ts_invalid = bool(
        snapshot_staleness_reason == "invalid_updated_at" or shared_usage_invalid or meta_invalid
    )

    over_threshold = False
    raw_over_threshold = False
    any_bucket_reset_expired = False

    for bucket_name, bucket_pct in bucket_pcts:
        if bucket_pct is None:
            continue
        is_fable_cap = bucket_name == "fableWeekly" and fable_threshold_pct is not None
        exceeds_watermark = (
            bucket_pct > fable_threshold_pct if is_fable_cap else bucket_pct >= threshold_pct
        )
        if exceeds_watermark:
            raw_over_threshold = True
        bucket_dict = _as_dict(rl.get(bucket_name))
        bucket_resets_ms = _normalize_timestamp_ms(bucket_dict.get("resetsAt"))
        bucket_reset_expired = bucket_resets_ms is not None and bucket_resets_ms <= now_ms
        if bucket_reset_expired:
            any_bucket_reset_expired = True

        bucket_own_ts, bucket_own_invalid = _scan_timestamp_sources([bucket_dict])
        if any_ts_invalid or bucket_own_invalid:
            bucket_stale = True
        elif bucket_own_ts:
            bucket_stale = (now_ms - min(bucket_own_ts)) > max_age_ms
        elif shared_usage_ts:
            bucket_stale = (now_ms - min(shared_usage_ts)) > max_age_ms
        elif snapshot_staleness_reason is not None:
            # Known-old snapshot and no usage timestamp applies to this bucket: its percentage
            # cannot be shown current, so it needs a refresh before it can trigger a switch.
            bucket_stale = True
        elif meta_ts:
            bucket_stale = (now_ms - min(meta_ts)) > max_age_ms
        else:
            bucket_stale = False

        if (not bucket_stale) and (not bucket_reset_expired) and exceeds_watermark:
            over_threshold = True

    return (over_threshold, raw_over_threshold, any_bucket_reset_expired)


def _recovery_action_for_auth_failure(agent: str, failure_kind: str) -> str:
    fk = failure_kind.lower()
    if fk == "delegated-refresh-required":
        return "codex_cli_refresh_or_reauth" if agent == "codex" else "delegated_cli_refresh"
    if fk == "missing-credentials":
        return "authenticate_in_orca"
    return "reauthenticate_in_orca"


def _extract_failure_kind(*mappings: dict[str, Any]) -> str:
    """Return the first valid failure kind across every source, failing closed on malformed ones.

    A populated (non-``None``) ``failureKind`` / ``failure_kind`` that is not a non-empty safe
    enum string (a dict, list, number, bool, or blank string) at ANY source yields
    ``invalid_failure_kind`` even when another source carries a valid marker, so a structured
    marker such as ``{"code": "stale-token"}`` can never be skipped as "no failure".
    """
    first_valid = ""
    for mapping in mappings:
        for key in ("failureKind", "failure_kind"):
            val = mapping.get(key)
            if val is None:
                continue
            sanitized = _sanitize_enum_token(val)
            if sanitized is None:
                return "invalid_failure_kind"
            if not first_valid:
                first_valid = sanitized
    return first_valid


def _parse_candidate_health(
    account_id: str,
    *,
    label: str,
    plan_type: str | None,
    rate_limits: dict[str, Any] | None,
    is_active: bool,
    threshold_pct: float,
    include_fable: bool,
    fable_threshold_pct: float | None = DEFAULT_FABLE_THRESHOLD_PCT,
    account: dict[str, Any] | None = None,
    agent: str = "",
    now_ms: int | None = None,
    max_snapshot_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
    root_context: dict[str, Any] | None = None,
    rate_limit_wrapper: dict[str, Any] | None = None,
    signals_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse one account's health into the published candidate document.

    ``signals_out``, when given, receives account-level facts the candidate document does not
    publish; the Antigravity per-bucket report reads them. The returned document is the same with
    or without it.
    """
    eval_now_ms = _resolve_eval_now_ms(now_ms)
    rl = _as_dict(rate_limits)
    acc = _as_dict(account)
    wrapper = _as_dict(rate_limit_wrapper)
    raw_status = str(rl.get("status") or wrapper.get("status") or "unknown").strip().lower()
    status = _sanitize_enum_token(raw_status) or "unknown"
    usage_meta = _as_dict(rl.get("usageMetadata"))
    wrapper_meta = _as_dict(wrapper.get("usageMetadata"))
    acc_meta = _as_dict(acc.get("usageMetadata"))

    failure_kind = _extract_failure_kind(
        usage_meta,
        rl,
        wrapper_meta,
        wrapper,
        acc_meta,
        acc,
    )
    failure_kind_lower = failure_kind.lower()

    session_pct, session_invalid = _extract_pct_strict(rl.get("session"))
    weekly_pct, weekly_invalid = _extract_pct_strict(rl.get("weekly"))
    fable_raw = rl.get("fableWeekly")
    fable_pct, fable_invalid = _extract_pct_strict(fable_raw)
    monthly_pct, monthly_invalid = _extract_pct_strict(rl.get("monthly"))

    fable_explicitly_malformed = fable_invalid and (
        include_fable
        or (fable_raw is not None and not isinstance(fable_raw, dict))
        or (isinstance(fable_raw, dict) and "usedPercent" in fable_raw)
    )
    has_invalid_usage = bool(
        session_invalid or weekly_invalid or monthly_invalid or fable_explicitly_malformed
    )
    applicable_pcts: tuple[float | None, ...] = (
        session_pct,
        weekly_pct,
        monthly_pct,
        fable_pct if include_fable else None,
    )
    has_valid_usage = any(pct is not None for pct in applicable_pcts)
    usage_telemetry_valid = (not has_invalid_usage) and has_valid_usage

    resets_at_ms, future_resets_at_ms, reset_bucket, primary_reset_window_expired = (
        _extract_primary_reset_window(rl, include_fable=include_fable, now_ms=eval_now_ms)
    )
    updated_at_ms, snapshot_stale, snapshot_staleness_reason = _extract_snapshot_freshness(
        rl,
        usage_meta,
        acc,
        now_ms=eval_now_ms,
        max_snapshot_age_s=max_snapshot_age_s,
        include_fable=include_fable,
        wrapper=wrapper or None,
        root_context=root_context,
    )
    applicable_buckets: tuple[tuple[str, float | None], ...] = (
        ("session", session_pct),
        ("weekly", weekly_pct),
        ("monthly", monthly_pct),
        ("fableWeekly", fable_pct if include_fable else None),
    )
    over_threshold, raw_over_threshold, any_bucket_reset_expired = _evaluate_bucket_watermarks(
        rl,
        usage_meta,
        acc,
        bucket_pcts=applicable_buckets,
        threshold_pct=threshold_pct,
        now_ms=eval_now_ms,
        max_snapshot_age_s=max_snapshot_age_s,
        snapshot_staleness_reason=snapshot_staleness_reason,
        wrapper=wrapper or None,
        root_context=root_context,
        fable_threshold_pct=fable_threshold_pct if include_fable else None,
    )
    reset_window_expired = bool(primary_reset_window_expired or any_bucket_reset_expired)
    reset_credits = _parse_reset_credits(rl.get("rateLimitResetCredits"))
    extra_usage = _parse_extra_usage(rl.get("extraUsage"))

    health_mappings = (acc, acc_meta, rl, usage_meta, wrapper, wrapper_meta)
    has_reauth_marker = any(_has_truthy_reauth_flag(m) for m in health_mappings)
    unhealthy_auth_status = next(
        (
            marker
            for m in health_mappings
            if (marker := _extract_unhealthy_status_marker(m, keys=("authStatus", "auth_status")))
            is not None
        ),
        None,
    )
    unhealthy_acc_status = _extract_unhealthy_status_marker(
        acc, keys=("status",)
    ) or _extract_unhealthy_status_marker(wrapper, keys=("status",))
    has_explicit_error = any(_has_non_empty_error(m) for m in health_mappings)
    has_non_empty_failure_kind = bool(failure_kind)

    is_rate_limited = failure_kind_lower == "rate-limited"
    is_delegated_refresh = failure_kind_lower == "delegated-refresh-required"
    is_stale_token = failure_kind_lower == "stale-token"
    is_auth_failure = bool(
        is_stale_token
        or is_delegated_refresh
        or failure_kind_lower in _AUTH_REFRESH_FAILURE_KINDS
        or has_reauth_marker
        or unhealthy_auth_status is not None
    )
    needs_switch = bool(is_rate_limited or is_auth_failure or over_threshold)
    needs_refresh = bool(snapshot_stale or reset_window_expired)
    healthy = bool(
        status == "ok"
        and not has_non_empty_failure_kind
        and not has_explicit_error
        and not has_reauth_marker
        and unhealthy_auth_status is None
        and unhealthy_acc_status is None
        and not over_threshold
        and not raw_over_threshold
        and usage_telemetry_valid
        and not snapshot_stale
    )

    telemetry_issues: list[str] = []
    if has_invalid_usage:
        telemetry_issues.append("invalid_usage_percent")
    elif not has_valid_usage and status == "ok":
        telemetry_issues.append("missing_usage_percent")
    if snapshot_stale and snapshot_staleness_reason:
        telemetry_issues.append(snapshot_staleness_reason)
    if reset_window_expired:
        telemetry_issues.append("expired_reset_window")
    if failure_kind == "invalid_failure_kind":
        telemetry_issues.append("invalid_failure_kind")
    if status == "ok" and (
        has_non_empty_failure_kind
        or has_explicit_error
        or has_reauth_marker
        or unhealthy_auth_status is not None
        or unhealthy_acc_status is not None
    ):
        telemetry_issues.append("contradictory_health_signals")

    effective_auth_failure_kind = (
        failure_kind
        if failure_kind
        else (unhealthy_auth_status or ("reauth-required" if has_reauth_marker else ""))
    )
    recovery_action = (
        _recovery_action_for_auth_failure(agent, effective_auth_failure_kind)
        if is_auth_failure
        else None
    )
    resets_at_utc = _format_utc_ms(resets_at_ms)
    if signals_out is not None:
        signals_out["account_ok"] = bool(
            status == "ok"
            and not has_non_empty_failure_kind
            and not has_explicit_error
            and not has_reauth_marker
            and unhealthy_auth_status is None
            and unhealthy_acc_status is None
        )
        signals_out["has_invalid_usage"] = has_invalid_usage
        signals_out["snapshot_staleness_reason"] = snapshot_staleness_reason
        # The reading dated by usage telemetry alone: the reading itself (rateLimits,
        # usageMetadata, the wrapper row) or, failing that, every reported bucket on its own.
        # Account and root metadata say when a record changed, not when usage was read, so they
        # never date a reading here, and one bucket's timestamp never dates another bucket.
        usage_bucket_names = (
            ("weekly", "session", "monthly", "fableWeekly")
            if include_fable
            else ("weekly", "session", "monthly")
        )
        reading_level_sources: list[dict[str, Any]] = [rl, usage_meta]
        if wrapper:
            reading_level_sources.append(wrapper)
        if wrapper_meta:
            reading_level_sources.append(wrapper_meta)
        reading_level_ts, _ = _scan_timestamp_sources(reading_level_sources)
        per_bucket_ts = [
            _scan_timestamp_sources([b])[0]
            for name in usage_bucket_names
            if isinstance((b := rl.get(name)), dict)
        ]
        own_bucket_ts = [ts for bucket_ts in per_bucket_ts for ts in bucket_ts]
        usage_reading_ts_ms: int | None = None
        if reading_level_ts:
            usage_reading_ts_ms = min([*reading_level_ts, *own_bucket_ts])
        elif per_bucket_ts and all(per_bucket_ts):
            usage_reading_ts_ms = min(own_bucket_ts)
        signals_out["usage_reading_ts_ms"] = usage_reading_ts_ms
        # The newest usage timestamp, so a reading stamped in the future is seen even when an
        # older timestamp beside it sets the age.
        all_usage_ts = [*reading_level_ts, *own_bucket_ts]
        signals_out["usage_reading_latest_ts_ms"] = max(all_usage_ts) if all_usage_ts else None

    return {
        "account_id": account_id,
        "label": label,
        "plan_type": _sanitize_enum_token(plan_type or rl.get("planType")) or "",
        "status": status,
        "failure_kind": failure_kind,
        "is_stale_token": is_stale_token,
        "is_auth_failure": is_auth_failure,
        "needs_reauth": bool(has_reauth_marker or unhealthy_auth_status is not None),
        "recovery_action": recovery_action,
        "session_used_pct": session_pct,
        "weekly_used_pct": weekly_pct,
        "monthly_used_pct": monthly_pct,
        "fable_weekly_used_pct": fable_pct,
        "usage_telemetry_valid": usage_telemetry_valid,
        "resets_at_ms": resets_at_ms,
        "resets_at_utc": resets_at_utc,
        "future_resets_at_ms": future_resets_at_ms,
        "reset_window_expired": reset_window_expired,
        "reset_description": resets_at_utc,
        "reset_bucket": reset_bucket,
        "updated_at_ms": updated_at_ms,
        "updated_at_utc": _format_utc_ms(updated_at_ms),
        "snapshot_stale": snapshot_stale,
        "needs_refresh": needs_refresh,
        "telemetry_issues": telemetry_issues,
        "rate_limit_reset_credits": reset_credits,
        "extra_usage": extra_usage,
        "is_active": is_active,
        "needs_switch": needs_switch,
        "healthy": healthy,
    }


def _evaluate_claude_fable_candidate_status(
    cand: dict[str, Any],
    rate_limits: dict[str, Any] | None,
    *,
    fable_threshold_pct: float,
    now_ms: int,
    max_snapshot_age_s: float,
) -> tuple[bool, bool]:
    """Return ``(fable_eligible, fable_over_cap)`` decoupled from general Opus health."""
    _validate_fable_threshold_pct(fable_threshold_pct)
    fable_pct = cand.get("fable_weekly_used_pct")
    if not isinstance(fable_pct, (int, float)) or isinstance(fable_pct, bool):
        return (False, False)
    fable_val = float(fable_pct)
    fable_over_cap = fable_val > fable_threshold_pct
    rl = _as_dict(rate_limits)
    fable_dict = _as_dict(rl.get("fableWeekly"))
    fable_resets_ms = _normalize_timestamp_ms(fable_dict.get("resetsAt"))
    fable_reset_expired = fable_resets_ms is not None and fable_resets_ms <= now_ms
    fable_own_ts, fable_own_invalid = _scan_timestamp_sources([fable_dict])
    fable_subbucket_stale = bool(
        fable_own_invalid
        or (fable_own_ts and (now_ms - min(fable_own_ts)) > round(max_snapshot_age_s * 1000.0))
    )
    extra_usage = cand.get("extra_usage")
    extra_usage_blocked = isinstance(extra_usage, dict) and (
        extra_usage.get("enabled") is True or extra_usage.get("valid") is not True
    )
    fable_eligible = bool(
        cand.get("healthy") is True
        and not cand.get("reset_window_expired")
        and not fable_reset_expired
        and not fable_subbucket_stale
        and not extra_usage_blocked
        and fable_val <= fable_threshold_pct
    )
    return (fable_eligible, fable_over_cap)


def _candidate_sort_key(
    cand: dict[str, Any],
    *,
    strategy: str = DEFAULT_STRATEGY,
) -> tuple[Any, ...]:
    _validate_strategy(strategy)
    healthy_rank = 0 if cand["healthy"] else 1
    weekly_rank = cand["weekly_used_pct"] if cand["weekly_used_pct"] is not None else 999.0
    session_rank = cand["session_used_pct"] if cand["session_used_pct"] is not None else 999.0
    monthly_rank = cand["monthly_used_pct"] if cand.get("monthly_used_pct") is not None else 999.0
    default_rank = 1 if cand["account_id"] == "system" else 0
    future_resets_at_ms = cand.get("future_resets_at_ms")
    has_future_reset_rank = 0 if future_resets_at_ms is not None else 1
    expired_reset_rank = 1 if cand.get("reset_window_expired") else 0
    reset_ts = float(future_resets_at_ms) if future_resets_at_ms is not None else float("inf")
    account_id_key = str(cand.get("account_id") or "")
    if strategy == "pre-reset-drain":
        return (
            healthy_rank,
            has_future_reset_rank,
            reset_ts,
            expired_reset_rank,
            weekly_rank,
            session_rank,
            monthly_rank,
            default_rank,
            account_id_key,
        )
    return (
        healthy_rank,
        weekly_rank,
        session_rank,
        monthly_rank,
        default_rank,
        has_future_reset_rank,
        reset_ts,
        expired_reset_rank,
        account_id_key,
    )


def _resolve_switch_decision(
    active_health: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    *,
    strategy: str,
    excluded_target_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[bool, str | None, str | None, list[dict[str, Any]]]:
    alternates = sorted(
        [c for c in candidates if not c["is_active"]],
        key=lambda cand: _candidate_sort_key(cand, strategy=strategy),
    )
    healthy_alternates = [
        c
        for c in alternates
        if c["healthy"] and str(c.get("account_id") or "") not in excluded_target_ids
    ]
    best_alt = healthy_alternates[0] if healthy_alternates else None

    if active_health is not None and active_health["needs_switch"]:
        fk = str(active_health.get("failure_kind") or "").lower()
        if fk == "rate-limited":
            reason = "rate_limited"
        elif fk == "delegated-refresh-required":
            reason = "delegated_refresh_required"
        elif active_health.get("is_stale_token"):
            reason = "stale_token"
        elif active_health.get("is_auth_failure"):
            reason = "auth_refresh_required"
        else:
            reason = "watermark_threshold"
        target = str(best_alt["account_id"]) if best_alt is not None else None
        return (True, reason, target, healthy_alternates)

    if (
        strategy == "pre-reset-drain"
        and active_health is not None
        and active_health["healthy"]
        and not active_health.get("reset_window_expired")
        and best_alt is not None
        and best_alt.get("future_resets_at_ms") is not None
    ):
        active_future_reset_ms = active_health.get("future_resets_at_ms")
        alt_future_reset_ms = int(best_alt["future_resets_at_ms"])
        if active_future_reset_ms is None or alt_future_reset_ms < int(active_future_reset_ms):
            return (True, "pre_reset_drain", str(best_alt["account_id"]), healthy_alternates)

    return (False, None, None, healthy_alternates)


def _summarize_candidates_telemetry(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    stale_accounts = [
        {
            "account_id": c["account_id"],
            "label": c["label"],
            "status": c["status"],
            "failure_kind": (
                c["failure_kind"] or ("reauth-required" if c.get("needs_reauth") else "auth-error")
            ),
            "recovery_action": c.get("recovery_action") or "reauthenticate_in_orca",
        }
        for c in candidates
        if c.get("is_auth_failure")
    ]
    stale_snapshots = [
        {
            "account_id": c["account_id"],
            "label": c["label"],
            "updated_at_ms": c.get("updated_at_ms"),
            "updated_at_utc": c.get("updated_at_utc"),
            "issues": list(c.get("telemetry_issues") or []),
        }
        for c in candidates
        if c.get("snapshot_stale") or c.get("reset_window_expired")
    ]

    credits_by_account: list[dict[str, Any]] = []
    invalid_credits_accounts: list[dict[str, Any]] = []
    total_available_credits = 0
    credit_expiries: list[int] = []
    for c in candidates:
        credits_doc = c.get("rate_limit_reset_credits")
        if not isinstance(credits_doc, dict):
            continue
        if not credits_doc.get("valid") or not isinstance(credits_doc.get("available_count"), int):
            invalid_credits_accounts.append(
                {
                    "account_id": c["account_id"],
                    "label": c["label"],
                    "invalid_fields": list(credits_doc.get("invalid_fields") or ["unknown"]),
                }
            )
            continue
        avail = int(credits_doc["available_count"])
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
    invalid_extra_accounts: list[dict[str, Any]] = []
    enabled_extra_count = 0
    for c in candidates:
        extra_doc = c.get("extra_usage")
        if not isinstance(extra_doc, dict):
            continue
        if not extra_doc.get("valid") or not isinstance(extra_doc.get("enabled"), bool):
            invalid_extra_accounts.append(
                {
                    "account_id": c["account_id"],
                    "label": c["label"],
                    "invalid_fields": list(extra_doc.get("invalid_fields") or ["unknown"]),
                }
            )
            continue
        is_enabled = bool(extra_doc["enabled"])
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
        "stale_snapshots": stale_snapshots,
        "stale_snapshots_count": len(stale_snapshots),
        "needs_refresh": len(stale_snapshots) > 0,
        "reset_credits_summary": {
            "total_available_count": total_available_credits,
            "accounts_with_credits": sum(
                1 for entry in credits_by_account if entry["available_count"] > 0
            ),
            "next_expires_at_ms": soonest_credit_expiry,
            "next_expires_at_utc": _format_utc_ms(soonest_credit_expiry),
            "by_account": credits_by_account,
            "invalid_accounts": invalid_credits_accounts,
            "invalid_accounts_count": len(invalid_credits_accounts),
        },
        "extra_usage_summary": {
            "enabled_accounts_count": enabled_extra_count,
            "accounts_reporting": len(extra_by_account),
            "by_account": extra_by_account,
            "invalid_accounts": invalid_extra_accounts,
            "invalid_accounts_count": len(invalid_extra_accounts),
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
    """Map a task tier deterministically to native Orca logins or loopback OmniRoute :20128 routes.

    Critical tiers target native Orca CLI logins (``claude``/``codex``/``antigravity``) with
    optional loopback OmniRoute ``:20128`` API-key / local Ollama / vLLM fallback routes. Enforces
    a strict canonical lowercase tier spelling contract (rejecting non-strings, empty strings,
    surrounding whitespace, mixed/uppercase spellings, and unknown tiers with ``ValueError``),
    hard-bans consumer-OAuth proxying, and guarantees zero downgrade to free/playground providers.
    """
    if not isinstance(tier, str) or not tier:
        raise ValueError("Task tier must be a non-empty canonical lowercase string")
    if tier != tier.strip() or tier != tier.lower():
        allowed = ", ".join(sorted(_TASK_TIER_ROUTING_POLICY))
        raise ValueError(
            f"Task tier must use canonical lowercase spelling without surrounding whitespace: "
            f"{tier!r}; allowed tiers: {allowed}"
        )
    spec = _TASK_TIER_ROUTING_POLICY.get(tier)
    if spec is None:
        allowed = ", ".join(sorted(_TASK_TIER_ROUTING_POLICY))
        raise ValueError(f"Unknown task tier: {tier!r}; allowed tiers: {allowed}")
    forbidden = sorted(PLAYGROUND_FREE_PROVIDERS)
    raw_default_url = _resolve_default_gateway_base_url()
    normalized_origin, url_err = _validate_loopback_base_url(raw_default_url)
    safe_gateway_url = (
        normalized_origin
        if (normalized_origin is not None and url_err is None)
        else _REFUSED_BASE_URL
    )
    return {
        "tier": spec["tier"],
        "critical": bool(spec["critical"]),
        "primary_plane": str(spec["primary_plane"]),
        "native_orca_agents": list(spec["native_orca_agents"]),
        "primary_route": str(spec["primary_route"]),
        "gateway_plane": str(spec["gateway_plane"]),
        "gateway_default_url": safe_gateway_url,
        "gateway_route": str(spec["gateway_route"]),
        "fallback_routes": list(spec["fallback_routes"]),
        "routing_mode": str(spec["routing_mode"]),
        "allow_playground_fallback": False,
        "allow_consumer_oauth_proxy": False,
        "banked_api_fallback_allowed": bool(spec["banked_api_fallback_allowed"]),
        "local_self_hosted_fallback_allowed": bool(spec["local_self_hosted_fallback_allowed"]),
        "forbidden_providers": forbidden,
    }


def _merge_wrapper_rate_limits(item: dict[str, Any]) -> dict[str, Any]:
    """Merge outer wrapper fields into nested rateLimits without erasing negative markers."""
    base_rl = dict(_as_dict(item.get("rateLimits")))
    for ts_key in ("updatedAt", "fetchedAt", "lastUpdatedAt", "observedAt"):
        if ts_key in item and ts_key not in base_rl:
            base_rl[ts_key] = item[ts_key]
    for err_key in ("error", "authError", "lastError"):
        if (
            err_key in item
            and _has_non_empty_error({err_key: item.get(err_key)})
            and not _has_non_empty_error({err_key: base_rl.get(err_key)})
        ):
            base_rl[err_key] = item[err_key]
    for fk_key in ("failureKind", "failure_kind"):
        raw_item_fk = item.get(fk_key)
        raw_base_fk = base_rl.get(fk_key)
        if raw_item_fk is not None and raw_base_fk is None:
            base_rl[fk_key] = raw_item_fk
    for flag_key in (
        "needs_reauth",
        "needsReauth",
        "reauthRequired",
        "reauth_required",
        "requiresReauth",
        "tokenExpired",
        "isStale",
        "stale",
    ):
        if item.get(flag_key) is True:
            base_rl[flag_key] = True
    for auth_key in ("authStatus", "auth_status"):
        if (
            _extract_unhealthy_status_marker(item, keys=(auth_key,)) is not None
            and _extract_unhealthy_status_marker(base_rl, keys=(auth_key,)) is None
        ):
            base_rl[auth_key] = item[auth_key]
    if _extract_unhealthy_status_marker(item, keys=("status",)) is not None:
        base_rl["status"] = item["status"]
    item_meta = _as_dict(item.get("usageMetadata"))
    if item_meta:
        merged_meta = dict(_as_dict(base_rl.get("usageMetadata")))
        for k, v in item_meta.items():
            if k in ("failureKind", "failure_kind"):
                # Never let a wrapper value replace a populated nested marker, valid or not.
                if v is not None and merged_meta.get(k) is None:
                    merged_meta[k] = v
            elif k not in merged_meta or merged_meta.get(k) in (None, "", False):
                merged_meta[k] = v
        base_rl["usageMetadata"] = merged_meta
    return base_rl


def _reading_age_s(reading_ts_ms: int | None, now_ms: int) -> float | None:
    """Seconds since a usage reading was taken (never negative), or ``None`` if undated."""
    if reading_ts_ms is None:
        return None
    return max(0.0, round((now_ms - reading_ts_ms) / 1000.0, 3))


def _reading_is_from_the_future(reading_ts_ms: list[int], now_ms: int) -> bool:
    """Whether any timestamp of a reading lies past the clock-skew allowance."""
    return bool(reading_ts_ms) and (max(reading_ts_ms) - now_ms) > MAX_READING_CLOCK_SKEW_S * 1000.0


def _duplicated_rate_limit_account_ids(rows: Any) -> set[str]:
    """Account ids that more than one row of a ``rateLimits`` account list claims.

    Two readings for one account cannot both be right, and nothing says which is: such an
    account is unknown, never the last row that happened to be listed.
    """
    seen: set[str] = set()
    duplicated: set[str] = set()
    for item in _as_list(rows):
        if isinstance(item, dict) and item.get("accountId"):
            account_key = str(item["accountId"])
            (duplicated if account_key in seen else seen).add(account_key)
    return duplicated


def _safe_bucket_state(raw: Any) -> str:
    """Allowlist a bucket state; anything else, including a non-string, reads as ``unknown``."""
    return raw if isinstance(raw, str) and raw in _BUCKET_STATES else BUCKET_STATE_UNKNOWN


def _bounded_pct(raw: Any) -> float | None:
    """A finite non-bool percentage in ``[0, 100]``, else ``None``."""
    if isinstance(raw, int) and not isinstance(raw, bool) and not 0 <= raw <= 100:
        return None  # also keeps an integer too large for a float out of ``_opt_float``
    val = _opt_float(raw)
    return val if val is not None and 0.0 <= val <= 100.0 else None


def _account_id_prefix(raw: Any) -> str:
    """First characters of an account id, for report lines that must not identify an account.

    Blank when the value is not a plain id: a non-string, anything that carries an ``@``, or
    anything shaped like a secret.
    """
    if not isinstance(raw, str):
        return ""
    value = raw.strip()
    if "@" in value or _contains_secret_or_email(value):
        return ""
    prefix = value[:_ACCOUNT_ID_PREFIX_LEN]
    return prefix if _SAFE_ENUM_TOKEN_RE.fullmatch(prefix) else ""


def _parse_antigravity_bucket_rows(
    rl: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], str | None, int]:
    """Index one account's Antigravity quota rows by allowlisted bucket id.

    Returns ``(rows, problem, unrecognized_count)``. Only ids in ``_ANTIGRAVITY_KNOWN_BUCKETS``
    are kept, and upstream ``name`` / ``group`` / ``windowName`` text is never read. ``problem``
    makes every bucket of the account unknown:

    * ``buckets_not_reported``: the reading has no ``buckets`` list. Its headline ``weekly`` /
      ``session`` figures cover the Gemini quota only and are not used to guess a bucket.
    * ``invalid_buckets``: a non-list value, a non-object row, a row whose ``id`` is not a
      string, or a repeated known id.
    * ``unrecognized_bucket``: an id outside the allowlist that starts with ``gemini`` or
      ``3p``. A new window in a known model group can limit the account in a way the known
      rows do not show. Other unknown ids are only counted.
    """
    raw = rl.get("buckets")
    if raw is None:
        return ({}, "buckets_not_reported", 0)
    if not isinstance(raw, list):
        return ({}, "invalid_buckets", 0)
    rows: dict[str, dict[str, Any]] = {}
    malformed = False
    unrecognized_in_known_group = False
    unrecognized = 0
    for item in raw:
        if not isinstance(item, dict):
            malformed = True
            continue
        bucket_id = item.get("id")
        if not isinstance(bucket_id, str):
            # A row that cannot be attributed to a bucket could be any of them.
            malformed = True
            unrecognized += 1
            continue
        if bucket_id not in _ANTIGRAVITY_KNOWN_BUCKETS:
            unrecognized += 1
            if bucket_id.strip().lower().startswith(_ANTIGRAVITY_BUCKET_GROUP_PREFIXES):
                unrecognized_in_known_group = True
            continue
        if bucket_id in rows:
            malformed = True
            continue
        rows[bucket_id] = item
    if malformed:
        return (rows, "invalid_buckets", unrecognized)
    if unrecognized_in_known_group:
        return (rows, "unrecognized_bucket", unrecognized)
    return (rows, None, unrecognized)


def _evaluate_antigravity_weekly_bucket(
    bucket_id: str,
    rows: dict[str, dict[str, Any]],
    *,
    account_problem: str | None,
    shared_reading_ts_ms: int | None,
    threshold_pct: float,
    now_ms: int,
    max_snapshot_age_s: float,
    is_active: bool = False,
    headline_session: Any = None,
) -> dict[str, Any]:
    """Classify one weekly bucket as ``headroom``, ``exhausted`` or ``unknown``.

    The bucket is judged with the session window of the same model group (``gemini-5h`` for
    ``gemini-weekly``, ``3p-5h`` for ``3p-weekly``), as ``session`` and ``weekly`` are for Claude
    and Codex, and never with a figure of the other group. The headline ``session`` figure of the
    reading is a session figure of the Gemini group only: for ``gemini-weekly`` it is judged
    beside the 5h row, and alone when the row is missing, so whichever is higher decides; it
    never reaches ``3p-weekly``.

    The active account is in use, so a bucket of it needs a session figure before it can be
    called ``headroom``; without one it is ``unknown`` (``session_window_not_reported``). Orca
    leaves the ``3p-5h`` row out once ``3p-weekly`` is used up, so for that bucket a weekly
    figure at or over the watermark is conclusive on its own and stays ``exhausted``. An
    inactive account that carries no session figure is judged on its weekly figure alone.

    ``headroom`` and ``exhausted`` both need a reading that is dated, no older than
    ``max_snapshot_age_s``, not stamped further ahead of the clock than
    ``MAX_READING_CLOCK_SKEW_S``, and in range. Everything else is ``unknown`` with a reason: an
    account-level problem (which makes both weekly buckets unknown), a missing or malformed row,
    an undated or stale reading, or a percentage at or above the watermark whose quota window has
    already ended (the same watermark, staleness and expired-window rules
    ``_evaluate_bucket_watermarks`` applies).
    """
    weekly_doc = _as_dict(rows.get(bucket_id))
    weekly_pct, weekly_invalid = _extract_pct_strict(rows.get(bucket_id))
    resets_at_ms = _normalize_timestamp_ms(weekly_doc.get("resetsAt"))
    members: list[tuple[str, dict[str, Any], float | None, bool]] = [
        (bucket_id, weekly_doc, weekly_pct, weekly_invalid)
    ]
    session_ids = _ANTIGRAVITY_SESSION_BUCKETS[bucket_id]
    session_figures: list[tuple[str, Any]] = [
        (session_id, rows[session_id]) for session_id in session_ids if session_id in rows
    ]
    if bucket_id == _ANTIGRAVITY_HEADLINE_SESSION_BUCKET and headline_session is not None:
        session_figures.append((_ANTIGRAVITY_HEADLINE_SESSION, headline_session))
    for member_id, session_raw in session_figures:
        session_pct, session_invalid = _extract_pct_strict(session_raw)
        members.append((member_id, _as_dict(session_raw), session_pct, session_invalid))
    session_pcts = [pct for _, _, pct, _ in members[1:] if pct is not None]

    own_ts, _ = _scan_timestamp_sources([weekly_doc])
    reading_ts_ms = min(own_ts) if own_ts else shared_reading_ts_ms
    max_age_ms = round(max_snapshot_age_s * 1000.0)
    state = BUCKET_STATE_UNKNOWN
    reason: str | None = None
    limiting_bucket: str | None = None
    if account_problem is not None:
        reason = account_problem
    elif any(invalid for _, _, _, invalid in members):
        reason = "invalid_usage_percent"
    elif weekly_pct is None:
        reason = "bucket_not_reported"
    elif (
        is_active
        and session_ids
        and not session_pcts
        and not (
            bucket_id in _ANTIGRAVITY_WEEKLY_CONCLUSIVE_WITHOUT_SESSION
            and weekly_pct >= threshold_pct
        )
    ):
        reason = "session_window_not_reported"
    else:
        for member_id, member_doc, member_pct, _ in members:
            if member_pct is None or reason is not None:
                continue
            member_own_ts, member_ts_invalid = _scan_timestamp_sources([member_doc])
            member_ts_ms = min(member_own_ts) if member_own_ts else shared_reading_ts_ms
            member_resets_ms = _normalize_timestamp_ms(member_doc.get("resetsAt"))
            if member_ts_invalid:
                reason = "invalid_updated_at"
            elif member_ts_ms is None:
                reason = "reading_age_unknown"
            elif _reading_is_from_the_future(member_own_ts, now_ms):
                reason = "reading_from_future"
            elif (now_ms - member_ts_ms) > max_age_ms:
                reason = "snapshot_expired"
            elif member_pct < threshold_pct:
                continue
            elif member_resets_ms is not None and member_resets_ms <= now_ms:
                reason = "expired_reset_window"
            else:
                limiting_bucket = limiting_bucket or member_id
        if reason is None:
            state = BUCKET_STATE_EXHAUSTED if limiting_bucket else BUCKET_STATE_HEADROOM
            reason = "watermark_threshold" if limiting_bucket else None
    return {
        "bucket": bucket_id,
        "state": state,
        "reason": reason,
        "used_pct": weekly_pct,
        "session_used_pct": max(session_pcts) if session_pcts else None,
        "limiting_bucket": limiting_bucket if state == BUCKET_STATE_EXHAUSTED else None,
        "resets_at_ms": resets_at_ms,
        "resets_at_utc": _format_utc_ms(resets_at_ms),
        "reset_window_expired": resets_at_ms is not None and resets_at_ms <= now_ms,
        "reading_updated_at_ms": reading_ts_ms,
        "reading_updated_at_utc": _format_utc_ms(reading_ts_ms),
        "reading_age_s": _reading_age_s(reading_ts_ms, now_ms),
    }


def _evaluate_antigravity_candidate_buckets(
    cand: dict[str, Any],
    signals: dict[str, Any],
    rl: dict[str, Any],
    *,
    usage_unknown_reason: str | None,
    threshold_pct: float,
    now_ms: int,
    max_snapshot_age_s: float,
    wrapper: dict[str, Any] | None,
) -> dict[str, Any]:
    """Read-only per-bucket verdicts for one Antigravity account (added candidate keys).

    The two weekly buckets are judged on their own figures, but one account-level problem makes
    both ``unknown``: absent, null or duplicated rate limits, a ``status`` other than ``ok``, any
    failure, error or re-auth marker, a malformed usage percentage, a snapshot the shared
    freshness check already calls stale, a reading stamped in the future, a missing or malformed
    ``buckets`` list, or an unrecognized bucket id in a known model group. ``unknown`` is never
    headroom. The reading is dated by the usage reading's own timestamps only, never by account
    metadata.
    """
    rows: dict[str, dict[str, Any]] = {}
    bucket_problem: str | None = None
    unrecognized = 0
    shared_reading_ts_ms: int | None = None
    usage_ts: list[int] = []
    if usage_unknown_reason is None:
        rows, bucket_problem, unrecognized = _parse_antigravity_bucket_rows(rl)
        usage_sources = [rl, _as_dict(rl.get("usageMetadata"))]
        if wrapper:
            usage_sources += [wrapper, _as_dict(wrapper.get("usageMetadata"))]
        usage_ts, _ = _scan_timestamp_sources(usage_sources)
        shared_reading_ts_ms = min(usage_ts) if usage_ts else None
    problems = (
        usage_unknown_reason,
        f"status_{cand['status']}" if cand["status"] != "ok" else None,
        None if signals.get("account_ok") else "account_unhealthy",
        "invalid_usage_percent" if signals.get("has_invalid_usage") else None,
        signals.get("snapshot_staleness_reason"),
        "reading_from_future" if _reading_is_from_the_future(usage_ts, now_ms) else None,
        bucket_problem,
    )
    account_problem = next((problem for problem in problems if problem is not None), None)
    quota_buckets = {
        bucket_id: _evaluate_antigravity_weekly_bucket(
            bucket_id,
            rows,
            account_problem=account_problem,
            shared_reading_ts_ms=shared_reading_ts_ms,
            threshold_pct=threshold_pct,
            now_ms=now_ms,
            max_snapshot_age_s=max_snapshot_age_s,
            is_active=cand["is_active"] is True,
            headline_session=rl.get("session"),
        )
        for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS
    }
    return {
        "usage_state": "unknown" if usage_unknown_reason is not None else "known",
        "usage_unknown_reason": usage_unknown_reason,
        "reading_age_s": _reading_age_s(shared_reading_ts_ms, now_ms),
        "quota_buckets": quota_buckets,
        "headroom_buckets": [
            bucket_id
            for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS
            if quota_buckets[bucket_id]["state"] == BUCKET_STATE_HEADROOM
        ],
        "unrecognized_bucket_count": unrecognized,
    }


def _summarize_antigravity_buckets(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-bucket roll-up across accounts, plus the accounts whose state is not known.

    Accounts appear here by the first characters of their id only, and with no label: this
    roll-up is for reading, and nothing selects an account from it. Every value is rebuilt from
    allowlisted states and guarded numbers, so it is safe to run over a replayed manifest.
    """
    active = next((cand for cand in candidates if cand.get("is_active") is True), None)

    def bucket_doc(cand: dict[str, Any], bucket_id: str) -> dict[str, Any]:
        return _as_dict(_as_dict(cand.get("quota_buckets")).get(bucket_id))

    bucket_report: dict[str, dict[str, Any]] = {}
    for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS:
        prefixes_by_state: dict[str, list[str]] = {
            BUCKET_STATE_HEADROOM: [],
            BUCKET_STATE_EXHAUSTED: [],
            BUCKET_STATE_UNKNOWN: [],
        }
        for cand in candidates:
            state = _safe_bucket_state(bucket_doc(cand, bucket_id).get("state"))
            prefixes_by_state[state].append(_account_id_prefix(cand.get("account_id")))
        active_doc = bucket_doc(active, bucket_id) if active is not None else None
        bucket_report[bucket_id] = {
            "bucket": bucket_id,
            "active_state": (
                _safe_bucket_state(active_doc.get("state")) if active_doc is not None else None
            ),
            "active_reason": (
                _sanitize_enum_token(active_doc.get("reason")) if active_doc is not None else None
            ),
            "active_used_pct": (
                _bounded_pct(active_doc.get("used_pct")) if active_doc is not None else None
            ),
            "active_reading_age_s": (
                _opt_float(active_doc.get("reading_age_s")) if active_doc is not None else None
            ),
            "headroom_account_id_prefixes": prefixes_by_state[BUCKET_STATE_HEADROOM],
            "headroom_count": len(prefixes_by_state[BUCKET_STATE_HEADROOM]),
            "exhausted_account_id_prefixes": prefixes_by_state[BUCKET_STATE_EXHAUSTED],
            "exhausted_count": len(prefixes_by_state[BUCKET_STATE_EXHAUSTED]),
            "unknown_account_id_prefixes": prefixes_by_state[BUCKET_STATE_UNKNOWN],
            "unknown_count": len(prefixes_by_state[BUCKET_STATE_UNKNOWN]),
        }
    unknown_accounts: list[dict[str, Any]] = []
    for cand in candidates:
        reasons = [
            f"{bucket_id}:{_sanitize_enum_token(doc.get('reason')) or 'unknown'}"
            for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS
            if _safe_bucket_state((doc := bucket_doc(cand, bucket_id)).get("state"))
            == BUCKET_STATE_UNKNOWN
        ]
        if reasons:
            unknown_accounts.append(
                {
                    "account_id_prefix": _account_id_prefix(cand.get("account_id")),
                    "is_active": cand.get("is_active") is True,
                    "reading_age_s": _opt_float(cand.get("reading_age_s")),
                    "reasons": reasons,
                }
            )
    return {
        "bucket_report": bucket_report,
        "unknown_accounts": unknown_accounts,
        "unknown_accounts_count": len(unknown_accounts),
    }


def evaluate_antigravity_health(
    orca_payload: dict[str, Any],
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    strategy: str = DEFAULT_STRATEGY,
    now_ms: int | None = None,
    max_snapshot_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
    exclude_prefixes: tuple[str, ...] | frozenset[str] | list[str] = (),
    enforce_master_exclusions: bool = True,
    allow_system_target: bool = False,
) -> dict[str, Any]:
    """Evaluate Antigravity account readiness & rate-limit status from Orca JSON payload.

    Besides the headline decision (unchanged, and never applied: Antigravity is not a failover
    agent here), each account's two weekly buckets are reported under ``quota_buckets`` and
    rolled up under ``bucket_report``. Each bucket is judged on its own figures, but an
    account-level problem or a malformed bucket list makes both ``unknown``. Also classifies
    clean Orca 1.4.312 ``#68348`` ``inactiveAntigravityReads`` ``not-read`` rows as
    ``standby_unread`` and detects expired post-reset cached windows with probe guidance.
    """
    threshold_pct = _validate_threshold_pct(threshold_pct)
    strategy = _validate_strategy(strategy)
    max_snapshot_age_s = _validate_max_snapshot_age_s(max_snapshot_age_s)
    eval_now_ms = _resolve_eval_now_ms(now_ms)
    effective_exclusions = _normalize_exclude_prefixes(
        exclude_prefixes,
        enforce_master_exclusions=enforce_master_exclusions,
        allow_system_target=allow_system_target,
    )

    result = _as_dict(orca_payload.get("result"))
    section = _as_dict(result.get("antigravity"))
    rate_root = _as_dict(result.get("rateLimits"))
    root_ctx: dict[str, Any] = {
        k: v
        for mapping in (result, section, rate_root)
        for k in ("updatedAt", "fetchedAt", "lastUpdatedAt", "observedAt")
        if k in mapping
        for v in (mapping[k],)
    }
    active_id = (
        str(section.get("activeAccountId") or section.get("selectedAccountId") or "").strip()
        or None
    )
    accounts = _as_list(section.get("accounts"))
    # The headline fields below still read the last row listed for an account, as before. The
    # per-bucket verdicts do not: an account with more than one row is unknown.
    duplicated_rl_ids = _duplicated_rate_limit_account_ids(rate_root.get("antigravityAccounts"))
    rl_map: dict[str, tuple[dict[str, Any], dict[str, Any] | None, str | None]] = {}
    for item in _as_list(rate_root.get("antigravityAccounts")):
        if isinstance(item, dict) and item.get("accountId"):
            acc_key = str(item["accountId"])
            if isinstance(item.get("rateLimits"), dict):
                rl_map[acc_key] = (_merge_wrapper_rate_limits(item), dict(item), None)
            elif "rateLimits" in item:
                # An explicit null (or any non-object) reading is unknown, not an empty quota.
                null_reason = (
                    "rate_limits_null" if item["rateLimits"] is None else "rate_limits_invalid"
                )
                rl_map[acc_key] = (dict(item), None, null_reason)
            else:
                rl_map[acc_key] = (dict(item), None, None)

    # Orca 1.4.312 Issue #68348: collect clean `inactiveAntigravityReads` `not-read` accounts.
    # Fail closed if any row (or account entry) carries auth/ownership/sign-out/error faults
    # or if duplicate rows disagree.
    agy_unread_targets: set[str] = set()
    agy_unread_faulted: set[str] = set()
    for acc_item in accounts:
        if not isinstance(acc_item, dict):
            continue
        a_id = str(acc_item.get("id") or acc_item.get("accountId") or "").strip()
        if a_id and (acc_item.get("hasAuth") is False or _has_antigravity_read_fault(acc_item)):
            agy_unread_faulted.add(a_id)
    raw_inactive_reads = rate_root.get("inactiveAntigravityReads")
    if isinstance(raw_inactive_reads, list):
        for read_item in raw_inactive_reads:
            if not isinstance(read_item, dict):
                continue
            r_id = str(read_item.get("accountId") or read_item.get("id") or "").strip()
            if not r_id:
                continue
            raw_r_status = read_item.get("status")
            is_clean_unread = (
                isinstance(raw_r_status, str)
                and raw_r_status.strip().lower() in ("not-read", "not_read")
                and not _has_antigravity_read_fault(read_item)
            )
            if is_clean_unread:
                agy_unread_targets.add(r_id)
            else:
                agy_unread_faulted.add(r_id)
    agy_unread_targets -= agy_unread_faulted

    candidates: list[dict[str, Any]] = []
    seen_dedup_keys: set[str] = set()
    standby_unread_prefixes: list[str] = []
    expired_reset_prefixes: list[str] = []
    excluded_target_ids: set[str] = set()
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
        rl_entry = rl_map.get(acc_id)
        signals: dict[str, Any] = {}
        cand = _parse_candidate_health(
            acc_id,
            label=_mask_email(acc.get("email") or acc.get("label")),
            plan_type=str(acc.get("planType") or ""),
            rate_limits=rl_entry[0] if rl_entry is not None else None,
            is_active=(acc_id == active_id),
            threshold_pct=threshold_pct,
            include_fable=False,
            account=acc,
            agent="antigravity",
            now_ms=eval_now_ms,
            max_snapshot_age_s=max_snapshot_age_s,
            root_context=root_ctx or None,
            rate_limit_wrapper=rl_entry[1] if rl_entry is not None else None,
            signals_out=signals,
        )
        cand.update(
            _evaluate_antigravity_candidate_buckets(
                cand,
                signals,
                rl_entry[0] if rl_entry is not None else {},
                usage_unknown_reason=(
                    "rate_limits_duplicated"
                    if acc_id in duplicated_rl_ids
                    else (rl_entry[2] if rl_entry is not None else "rate_limits_missing")
                ),
                threshold_pct=threshold_pct,
                now_ms=eval_now_ms,
                max_snapshot_age_s=max_snapshot_age_s,
                wrapper=rl_entry[1] if rl_entry is not None else None,
            )
        )
        has_live_rl_dict = rl_entry is not None and (
            rl_entry[1] is not None
            or bool(_as_list(rl_entry[0].get("buckets")))
            or any(isinstance(rl_entry[0].get(k), dict) for k in ("weekly", "session", "monthly"))
        )
        wrapper_has_fault = rl_entry is not None and _has_antigravity_read_fault(rl_entry[0])
        is_standby_unread = (
            acc_id != active_id
            and acc_id in agy_unread_targets
            and acc_id not in duplicated_rl_ids
            and not has_live_rl_dict
            and not wrapper_has_fault
            and (rl_entry is None or rl_entry[2] in (None, "rate_limits_null"))
        )
        expired_buckets: list[str] = []
        if rl_entry is not None:
            for b_row in _as_list(rl_entry[0].get("buckets")):
                if not isinstance(b_row, dict):
                    continue
                b_id = _sanitize_enum_token(b_row.get("id"))
                b_reset_ms = _normalize_timestamp_ms(b_row.get("resetsAt"))
                if b_id and b_reset_ms is not None and b_reset_ms <= eval_now_ms:
                    expired_buckets.append(b_id)
        has_expired_reset = bool(expired_buckets or cand.get("reset_window_expired"))
        excl_reason = (
            _target_exclusion_reason(
                acc_id,
                effective_exclusions,
                allow_system_target=allow_system_target,
                runs_on_system_default=bool(acc.get("runsOnSystemDefault")),
            )
            if acc_id != active_id
            else None
        )
        if excl_reason is not None:
            excluded_target_ids.add(acc_id)
        if is_standby_unread:
            standby_unread_prefixes.append(_account_id_prefix(acc_id))
        if has_expired_reset:
            expired_reset_prefixes.append(_account_id_prefix(acc_id))
        candidates.append(cand)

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
        active_health, candidates, strategy=strategy, excluded_target_ids=excluded_target_ids
    )
    excluded_targets_count = len(excluded_target_ids)
    telemetry = _summarize_candidates_telemetry(candidates)
    standby_unread_sorted = sorted(standby_unread_prefixes)
    expired_reset_sorted = sorted(expired_reset_prefixes)
    probe_guidance: list[str] = []
    if standby_unread_sorted:
        probe_guidance.append(
            "inactive_antigravity_standby_unread_issue_68348: "
            "inactive seats are not read until selected via orca account select"
        )
    if expired_reset_sorted:
        probe_guidance.append(
            "expired_post_reset_cached_windows: "
            "refresh via orca account list --json or select seat to clear stale post-reset cache"
        )
    if signed_out:
        probe_guidance.append("chat_agy_signed_out: sign in to Antigravity in Orca desktop")

    return {
        "agent": "antigravity",
        "strategy": strategy,
        "threshold_pct": threshold_pct,
        "fable_threshold_pct": None,
        "evaluated_at_ms": eval_now_ms,
        "evaluated_at_utc": _format_utc_ms(eval_now_ms),
        "active_account_id": active_id,
        "active_label": active_health["label"] if active_health else "",
        "active_status": active_status,
        "active_session_used_pct": active_health["session_used_pct"] if active_health else None,
        "active_weekly_used_pct": active_health["weekly_used_pct"] if active_health else None,
        "active_monthly_used_pct": active_health["monthly_used_pct"] if active_health else None,
        "active_fable_weekly_used_pct": None,
        "active_fable_eligible": None,
        "active_fable_over_cap": None,
        "fable_eligible_alternates_count": None,
        "fable_recommended_target": None,
        "active_resets_at_ms": active_health["resets_at_ms"] if active_health else None,
        "active_resets_at_utc": active_health["resets_at_utc"] if active_health else None,
        "active_reset_description": active_health["resets_at_utc"] if active_health else None,
        "chat_uses_agy": chat_uses_agy,
        "chat_agy_signed_out": signed_out,
        "needs_switch": needs_switch,
        "switch_reason": switch_reason,
        "recommended_target": recommended_target if needs_switch else None,
        "healthy_alternates_count": len(healthy_alternates),
        "excluded_targets_count": excluded_targets_count,
        "excluded_prefixes": sorted(effective_exclusions),
        "master_exclusions_enforced": enforce_master_exclusions,
        "allow_system_target": allow_system_target,
        "standby_unread_accounts": standby_unread_sorted,
        "standby_unread_count": len(standby_unread_sorted),
        "expired_reset_accounts": expired_reset_sorted,
        "expired_reset_accounts_count": len(expired_reset_sorted),
        "probe_guidance": probe_guidance,
        "needs_refresh": telemetry["needs_refresh"],
        "stale_snapshots": telemetry["stale_snapshots"],
        "stale_snapshots_count": telemetry["stale_snapshots_count"],
        "stale_accounts": telemetry["stale_accounts"],
        "stale_accounts_count": telemetry["stale_accounts_count"],
        "reset_credits_summary": telemetry["reset_credits_summary"],
        "extra_usage_summary": telemetry["extra_usage_summary"],
        **_summarize_antigravity_buckets(candidates),
        "pinned_worker_warning": _build_pinned_worker_warning(
            active_account_id=active_id,
            target_account_id=recommended_target if needs_switch else None,
            applied=False,
        ),
        "candidates": candidates,
        "switched": False,
        "switch_result": None,
    }


class _RedirectRefusedError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__("redirect_refused")
        self.status_code = status_code


class _NonFiniteJsonError(ValueError):
    pass


class _UnsupportedBoundedReadError(ValueError):
    pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler that refuses all HTTP 3xx responses without follow-up."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise _RedirectRefusedError(int(code))

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        with contextlib.suppress(Exception):
            fp.close()
        raise _RedirectRefusedError(int(code))

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _build_gateway_opener() -> urllib.request.OpenerDirector:
    """Build dedicated loopback gateway opener with env proxies and HTTP redirects disabled."""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )


_build_omniroute_opener = _build_gateway_opener


def _gateway_open(req: urllib.request.Request, *, timeout: float) -> Any:
    """Open loopback gateway request unconditionally via the dedicated no-proxy/no-redirect opener.

    Never inspects or delegates to global ``urllib.request.urlopen``; unit tests inject doubles
    at this private transport seam or run a local loopback HTTP server.
    """
    opener = _build_gateway_opener()
    return opener.open(req, timeout=timeout)


_omniroute_open = _gateway_open


def _reject_non_finite_json(token: str) -> Any:
    raise _NonFiniteJsonError(token)


def _extract_header_values(headers: Any, name: str) -> list[Any]:
    """Return every raw value of one response header (case-insensitive, duplicates kept)."""
    if headers is None:
        return []
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        return list(get_all(name) or [])
    if isinstance(headers, dict):
        target = name.lower()
        return [
            v
            for k, v in headers.items()
            if isinstance(k, str) and k.lower() == target and v is not None
        ]
    getter = getattr(headers, "get", None)
    if callable(getter):
        val = getter(name)
        return [val] if val is not None else []
    return []


def _parse_response_content_length(resp: Any) -> int | None:
    """Return the declared fixed body length, or ``None`` when the response has none.

    Parses ``Content-Length`` strictly (ASCII digits only; repeated values must all agree) and
    raises ``http.client.HTTPException`` on malformed, conflicting, or ``Transfer-Encoding``-mixed
    framing so the caller fails closed with a bounded protocol error.
    """
    if getattr(resp, "status", None) in (204, 304):
        return 0  # bodiless by definition; mirrors http.client
    headers = getattr(resp, "headers", None)
    if headers is None:
        info_fn = getattr(resp, "info", None)
        if callable(info_fn):
            headers = info_fn()
    cl_values = _extract_header_values(headers, "Content-Length")
    if not cl_values:
        return None
    te_values = _extract_header_values(headers, "Transfer-Encoding")
    if any(not isinstance(v, str) or v.strip() for v in te_values):
        raise http.client.HTTPException("conflicting_transfer_encoding_and_content_length")
    parsed_lengths: set[int] = set()
    for raw_val in cl_values:
        if isinstance(raw_val, bool):
            raise http.client.HTTPException("invalid_content_length")
        if isinstance(raw_val, int):
            if raw_val < 0:
                raise http.client.HTTPException("invalid_content_length")
            parsed_lengths.add(raw_val)
        elif isinstance(raw_val, str):
            for part in raw_val.split(","):
                token = part.strip(" \t")
                if not _CONTENT_LENGTH_DIGITS_RE.fullmatch(token):
                    raise http.client.HTTPException("invalid_content_length")
                parsed_lengths.add(int(token))
        else:
            raise http.client.HTTPException("invalid_content_length")
    if len(parsed_lengths) != 1:
        raise http.client.HTTPException("conflicting_content_length")
    return next(iter(parsed_lengths))


def _coerce_read_bytes(data: Any) -> bytes:
    if isinstance(data, str):
        return data.encode("utf-8", errors="replace")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    return b""


def _read_bounded_bytes(resp: Any, max_bytes: int) -> tuple[bytes, bool]:
    """Read a response body through sized ``resp.read(n)`` calls only, capped at ``max_bytes``.

    Loops until EOF or ``max_bytes + 1`` bytes (never an unbounded ``read()``), then checks the
    body against the declared ``Content-Length``: a sized ``HTTPResponse.read(n)`` returns short
    without raising when the peer closes early, so a short fixed-length body is raised here as
    ``http.client.IncompleteRead``. Returns ``(body, too_large)``.
    """
    expected_length = _parse_response_content_length(resp)
    if expected_length is not None and expected_length > max_bytes:
        return (b"", True)

    limit = max_bytes + 1
    chunks: list[bytes] = []
    total = 0
    while total < limit:
        try:
            data = resp.read(limit - total)
        except TypeError as exc:
            raise _UnsupportedBoundedReadError("bounded_read_unsupported") from exc
        chunk = _coerce_read_bytes(data)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)

    if total > max_bytes:
        return (b"", True)
    if expected_length is not None and total < expected_length:
        raise http.client.IncompleteRead(b"", expected_length - total)
    return (b"".join(chunks), False)


def _validate_loopback_base_url(base_url: Any) -> tuple[str | None, str | None]:
    """Validate and normalize a loopback gateway origin before any network I/O."""
    if not isinstance(base_url, str):
        return (None, "invalid_base_url")
    raw = base_url.strip()
    if not raw:
        return (None, "invalid_base_url")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw) or "\\" in raw:
        return (None, "invalid_base_url")
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return (None, "invalid_base_url")

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return (None, "non_loopback_base_url_refused")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return (None, "refused_url_components")
    if parsed.query or parsed.fragment or "?" in raw or "#" in raw or ";" in parsed.path:
        return (None, "refused_url_components")
    if parsed.path not in {"", "/"}:
        return (None, "refused_url_components")
    if not parsed.netloc:
        return (None, "invalid_base_url")

    if parsed.netloc.startswith("["):
        if "]" not in parsed.netloc:
            return (None, "invalid_base_url")
        after_bracket = parsed.netloc.split("]", 1)[1]
        if after_bracket and (not after_bracket.startswith(":") or len(after_bracket) == 1):
            return (None, "invalid_base_url")
    elif parsed.netloc.endswith(":"):
        return (None, "invalid_base_url")

    try:
        port = parsed.port
    except ValueError:
        return (None, "invalid_base_url")
    if port is not None and not (1 <= port <= 65535):
        return (None, "invalid_base_url")

    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        return (None, "non_loopback_base_url_refused")

    host_fmt = f"[{host}]" if ":" in host else host
    port_fmt = f":{port}" if port is not None else ""
    return (f"{scheme}://{host_fmt}{port_fmt}", None)


def _is_conflicting_owner_and_model_id(raw_owner: str, id_prefix: str) -> bool:
    if not raw_owner or not id_prefix:
        return False
    eligible_owners = PAID_ELIGIBLE_PROVIDERS | LOCAL_SELF_HOSTED_PROVIDERS
    protected_prefixes = (
        _PAID_MODEL_ID_PREFIXES | PAID_ELIGIBLE_PROVIDERS | NATIVE_LOGIN_OR_OAUTH_IDENTITIES
    )
    if raw_owner in PLAYGROUND_FREE_PROVIDERS and (
        id_prefix in protected_prefixes or id_prefix in eligible_owners
    ):
        return True
    if raw_owner in NATIVE_LOGIN_OR_OAUTH_IDENTITIES:
        if id_prefix == raw_owner:
            return False
        return bool(
            id_prefix in eligible_owners
            or id_prefix in PLAYGROUND_FREE_PROVIDERS
            or id_prefix in _PAID_MODEL_ID_PREFIXES
        )
    if raw_owner not in eligible_owners and (
        id_prefix in _PAID_MODEL_ID_PREFIXES or id_prefix in PAID_ELIGIBLE_PROVIDERS
    ):
        return True
    if raw_owner in eligible_owners and id_prefix in PLAYGROUND_FREE_PROVIDERS:
        return True
    if raw_owner in {"anthropic", "openai"} and id_prefix in {"anthropic", "openai"}:
        return raw_owner != id_prefix
    return bool(raw_owner in LOCAL_SELF_HOSTED_PROVIDERS and id_prefix in {"anthropic", "openai"})


def _infer_gateway_kind(base_url: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(base_url)
    except ValueError:
        return "bifrost"
    return "omniroute" if parsed.port == 20128 else "bifrost"


def _gateway_error_report(
    *,
    base_url: str,
    reachable: bool,
    latency_ms: float | None,
    error: str,
    http_status: int | None = None,
    health_endpoint_ok: bool | None = None,
    health_http_status: int | None = None,
    gateway_kind: str | None = None,
) -> dict[str, Any]:
    return {
        "gateway_kind": gateway_kind or _infer_gateway_kind(base_url),
        "base_url": base_url,
        "reachable": reachable,
        "healthy": False,
        "http_status": http_status,
        "health_endpoint_ok": health_endpoint_ok,
        "health_http_status": health_http_status,
        "availability_scope": "catalog_only",
        "consumer_oauth_proxying_allowed": False,
        "total_models": 0,
        "invalid_model_rows": 0,
        "conflicting_model_rows": 0,
        "rejected_combo_ids_count": 0,
        "combo_count": 0,
        "combos": [],
        "default_coding_combo_available": False,
        "provider_model_counts": {},
        "verified_paid_providers": [],
        "local_self_hosted_providers": [],
        "eligible_providers": [],
        "banked_anthropic_ready": False,
        "banked_openai_ready": False,
        "local_ollama_ready": False,
        "local_vllm_ready": False,
        "sota_combos_present": [],
        "noesis_combos_present": [],
        "playground_only": False,
        "warnings": [],
        "latency_ms": latency_ms,
        "error": error,
    }


def _fetch_loopback_response(
    url: str,
    *,
    normalized_origin: str,
    timeout_s: float,
    started: float,
    health_endpoint_ok: bool | None = None,
    health_http_status: int | None = None,
) -> tuple[int, bytes, dict[str, Any] | None]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})  # noqa: S310
    status_code = 0
    try:
        with _gateway_open(req, timeout=timeout_s) as resp:
            status_code = int(getattr(resp, "status", 200))
            if 300 <= status_code < 400:
                return (
                    status_code,
                    b"",
                    _gateway_error_report(
                        base_url=normalized_origin,
                        reachable=True,
                        latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                        error="redirect_refused",
                        http_status=status_code,
                        health_endpoint_ok=health_endpoint_ok,
                        health_http_status=health_http_status,
                    ),
                )
            if status_code >= 400:
                return (
                    status_code,
                    b"",
                    _gateway_error_report(
                        base_url=normalized_origin,
                        reachable=True,
                        latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                        error=f"http_status_{status_code}",
                        http_status=status_code,
                        health_endpoint_ok=health_endpoint_ok,
                        health_http_status=health_http_status,
                    ),
                )
            raw_bytes, too_large = _read_bounded_bytes(resp, MAX_GATEWAY_RESPONSE_BYTES)
    except _RedirectRefusedError as exc:
        return (
            exc.status_code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=True,
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error="redirect_refused",
                http_status=exc.status_code,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )
    except _UnsupportedBoundedReadError:
        return (
            status_code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=True,
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error="bounded_read_unsupported",
                http_status=status_code or None,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )
    except urllib.error.HTTPError as exc:
        code = int(getattr(exc, "code", 0) or 0)
        with contextlib.suppress(Exception):
            exc.close()
        if 300 <= code < 400:
            return (
                code,
                b"",
                _gateway_error_report(
                    base_url=normalized_origin,
                    reachable=True,
                    latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                    error="redirect_refused",
                    http_status=code,
                    health_endpoint_ok=health_endpoint_ok,
                    health_http_status=health_http_status,
                ),
            )
        return (
            code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=True,
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error=f"http_status_{code}" if code else "http_error",
                http_status=code or None,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )
    except http.client.IncompleteRead:
        return (
            status_code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=True,
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error="incomplete_read",
                http_status=status_code or None,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )
    except (OSError, ValueError) as exc:
        # URLError wraps open failures. A later read failure cannot erase a received status.
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        timed_out = isinstance(reason, TimeoutError)
        if status_code:
            error = "body_timeout" if timed_out else "body_read_failed"
        else:
            error = "request_timeout" if timed_out else "connection_failed"
        return (
            status_code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=bool(status_code),
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error=error,
                http_status=status_code or None,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )
    except http.client.HTTPException:
        return (
            status_code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=True,
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error="http_protocol_error",
                http_status=status_code or None,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )

    if too_large:
        return (
            status_code,
            b"",
            _gateway_error_report(
                base_url=normalized_origin,
                reachable=True,
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                error="response_too_large",
                http_status=status_code,
                health_endpoint_ok=health_endpoint_ok,
                health_http_status=health_http_status,
            ),
        )
    return (status_code, raw_bytes, None)


_POSITIVE_HEALTH_STATUSES: frozenset[str] = frozenset({"ok", "healthy", "ready", "up"})
_POSITIVE_HEALTH_PLAINTEXT: frozenset[str] = frozenset({"ok", "healthy"})


def probe_bifrost_health(
    base_url: str | None = None,
    *,
    timeout_s: float = 3.0,
    probe_health_endpoint: bool = True,
    health_path: str | None = None,
) -> dict[str, Any]:
    """Probe loopback OmniRoute (`:20128` `/api/health`) or Bifrost (`/health`) + `/v1/models`.

    Uses a dedicated no-proxy, no-redirect loopback-only opener with a 2 MiB response byte cap,
    strict finite JSON parsing, conflicting owner/model-ID rejection, and zero secret echoing.
    """
    effective_base_url = _resolve_default_gateway_base_url() if base_url is None else base_url
    normalized_origin, url_err = _validate_loopback_base_url(effective_base_url)
    if normalized_origin is None or url_err is not None:
        return _gateway_error_report(
            base_url=_REFUSED_BASE_URL,
            reachable=False,
            latency_ms=None,
            error=url_err or "invalid_base_url",
            http_status=None,
        )

    gw_kind = _infer_gateway_kind(normalized_origin)
    effective_health_path = (
        health_path
        if health_path is not None
        else ("/api/health" if gw_kind == "omniroute" else "/health")
    )
    if (
        not isinstance(effective_health_path, str)
        or not _SAFE_HEALTH_PATH_RE.fullmatch(effective_health_path)
        or ".." in effective_health_path
    ):
        return _gateway_error_report(
            base_url=normalized_origin,
            reachable=False,
            latency_ms=None,
            error="invalid_health_path",
            http_status=None,
            gateway_kind=gw_kind,
        )

    started = time.monotonic()
    health_endpoint_ok: bool | None = None
    health_http_status: int | None = None
    health_diagnostic: str | None = None

    if probe_health_endpoint:
        h_status, h_bytes, h_err = _fetch_loopback_response(
            f"{normalized_origin}{effective_health_path}",
            normalized_origin=normalized_origin,
            timeout_s=timeout_s,
            started=started,
        )
        if h_err is not None:
            if h_status == 404:
                health_endpoint_ok = False
                health_http_status = 404
                health_diagnostic = "health_endpoint_not_found"
            else:
                h_err["health_endpoint_ok"] = False
                h_err["health_http_status"] = h_status or None
                return h_err
        else:
            health_http_status = h_status
            h_text = h_bytes.decode("utf-8", errors="replace").strip()
            if not h_text:
                health_endpoint_ok = False
                health_diagnostic = "health_endpoint_empty_body"
            elif h_text.startswith("{") or h_text.startswith("["):
                try:
                    h_payload = json.loads(h_text, parse_constant=_reject_non_finite_json)
                except _NonFiniteJsonError:
                    return _gateway_error_report(
                        base_url=normalized_origin,
                        reachable=True,
                        latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                        error="invalid_json_non_finite",
                        http_status=h_status,
                        health_endpoint_ok=False,
                        health_http_status=h_status,
                    )
                except json.JSONDecodeError:
                    return _gateway_error_report(
                        base_url=normalized_origin,
                        reachable=True,
                        latency_ms=round((time.monotonic() - started) * 1000.0, 2),
                        error="invalid_json",
                        http_status=h_status,
                        health_endpoint_ok=False,
                        health_http_status=h_status,
                    )
                if isinstance(h_payload, dict):
                    explicitly_false = (
                        h_payload.get("ok") is False or h_payload.get("healthy") is False
                    )
                    if explicitly_false:
                        health_endpoint_ok = False
                        health_diagnostic = "health_endpoint_unhealthy"
                    elif "status" in h_payload and h_payload.get("status") is not None:
                        raw_status_field = h_payload.get("status")
                        if (
                            isinstance(raw_status_field, str)
                            and raw_status_field.strip().lower() in _POSITIVE_HEALTH_STATUSES
                        ):
                            health_endpoint_ok = True
                        else:
                            health_endpoint_ok = False
                            health_diagnostic = "health_endpoint_not_ready"
                    elif h_payload.get("ok") is True or h_payload.get("healthy") is True:
                        health_endpoint_ok = True
                    else:
                        health_endpoint_ok = False
                        health_diagnostic = "health_endpoint_unrecognized_body"
                else:
                    health_endpoint_ok = False
                    health_diagnostic = "health_endpoint_unrecognized_body"
            elif h_text.lower() in _POSITIVE_HEALTH_PLAINTEXT:
                health_endpoint_ok = True
            else:
                health_endpoint_ok = False
                health_diagnostic = "health_endpoint_unrecognized_body"

    status_code, raw_bytes, models_err = _fetch_loopback_response(
        f"{normalized_origin}/v1/models",
        normalized_origin=normalized_origin,
        timeout_s=timeout_s,
        started=started,
        health_endpoint_ok=health_endpoint_ok,
        health_http_status=health_http_status,
    )
    if models_err is not None:
        return models_err

    latency_ms = round((time.monotonic() - started) * 1000.0, 2)
    raw_body = raw_bytes.decode("utf-8", errors="replace")
    try:
        payload = json.loads(raw_body, parse_constant=_reject_non_finite_json)
    except _NonFiniteJsonError:
        return _gateway_error_report(
            base_url=normalized_origin,
            reachable=True,
            latency_ms=latency_ms,
            error="invalid_json_non_finite",
            http_status=status_code,
            health_endpoint_ok=health_endpoint_ok,
            health_http_status=health_http_status,
        )
    except json.JSONDecodeError:
        return _gateway_error_report(
            base_url=normalized_origin,
            reachable=True,
            latency_ms=latency_ms,
            error="invalid_json",
            http_status=status_code,
            health_endpoint_ok=health_endpoint_ok,
            health_http_status=health_http_status,
        )

    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("data"), list)
        or (
            "object" in payload
            and (not isinstance(payload["object"], str) or payload["object"] != "list")
        )
    ):
        return _gateway_error_report(
            base_url=normalized_origin,
            reachable=True,
            latency_ms=latency_ms,
            error="invalid_catalog_shape",
            http_status=status_code,
            health_endpoint_ok=health_endpoint_ok,
            health_http_status=health_http_status,
        )

    items = payload["data"]
    combos: list[str] = []
    raw_provider_counts: dict[str, int] = {}
    banked_anthropic_ready = False
    banked_openai_ready = False
    local_ollama_ready = False
    local_vllm_ready = False
    valid_models = 0
    invalid_model_rows = 0
    conflicting_model_rows = 0
    rejected_combo_ids_count = 0
    native_login_rows_seen = 0

    for item in items:
        if not isinstance(item, dict):
            invalid_model_rows += 1
            continue
        if "object" in item:
            raw_obj = item["object"]
            if not isinstance(raw_obj, str) or raw_obj != "model":
                invalid_model_rows += 1
                continue
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            invalid_model_rows += 1
            continue
        model_id = raw_id.strip()

        raw_owner_field = item.get("owned_by")
        if raw_owner_field is not None and not isinstance(raw_owner_field, str):
            invalid_model_rows += 1
            continue
        raw_owner = (raw_owner_field or "").strip().lower()
        id_prefix = model_id.split("/", 1)[0].strip().lower() if "/" in model_id else ""

        if _is_conflicting_owner_and_model_id(raw_owner, id_prefix):
            conflicting_model_rows += 1
            continue

        # Require explicit, positive, non-empty `owned_by` attribution; never infer paid/local
        # API readiness from model ID prefix alone when `owned_by` is absent.
        if not raw_owner:
            provider_key = "unknown"
        elif _is_safe_provider_key(raw_owner):
            provider_key = raw_owner
        else:
            provider_key = "invalid_owner"

        valid_models += 1
        raw_provider_counts[provider_key] = raw_provider_counts.get(provider_key, 0) + 1

        if raw_owner in NATIVE_LOGIN_OR_OAUTH_IDENTITIES:
            native_login_rows_seen += 1
        elif raw_owner == "combo":
            if _is_allowlisted_combo_id(model_id):
                combos.append(model_id)
            else:
                rejected_combo_ids_count += 1
        elif raw_owner == "anthropic":
            banked_anthropic_ready = True
        elif raw_owner == "openai":
            banked_openai_ready = True
        elif raw_owner == "ollama":
            local_ollama_ready = True
        elif raw_owner == "vllm":
            local_vllm_ready = True

    combos = sorted(combos)
    provider_model_counts = dict(sorted(raw_provider_counts.items()))
    sota_combos_present = sorted(c for c in combos if _is_safe_noesis_combo(c))
    noesis_combos_present = list(sota_combos_present)

    non_combo_providers = {
        provider
        for provider, count in provider_model_counts.items()
        if provider != "combo" and count > 0
    }
    verified_paid_providers = sorted(
        provider for provider in non_combo_providers if provider in PAID_ELIGIBLE_PROVIDERS
    )
    local_self_hosted_providers = sorted(
        provider for provider in non_combo_providers if provider in LOCAL_SELF_HOSTED_PROVIDERS
    )
    eligible_providers = sorted(set(verified_paid_providers) | set(local_self_hosted_providers))
    playground_only = bool(
        non_combo_providers
        and not eligible_providers
        and all(
            provider in PLAYGROUND_FREE_PROVIDERS or provider in {"unknown", "invalid_owner"}
            for provider in non_combo_providers
        )
        and any(provider in PLAYGROUND_FREE_PROVIDERS for provider in non_combo_providers)
    )

    warnings: list[str] = []
    if probe_health_endpoint and health_endpoint_ok is not True:
        diag = health_diagnostic or "health_endpoint_unhealthy"
        warnings.append(
            f"gateway_health_endpoint_unhealthy ({diag}): "
            f"loopback {effective_health_path} did not confirm positive healthy status"
        )
    if playground_only:
        warnings.append(
            "only_free_playground_providers_remaining: "
            "no paid API-key or local self-hosted providers loaded"
        )
    if native_login_rows_seen > 0 and not eligible_providers:
        warnings.append(
            "native_login_identity_excluded_from_gateway: "
            "consumer OAuth/native CLI identities do not satisfy gateway API-key readiness"
        )
    if not eligible_providers:
        warnings.append(
            "no_verified_paid_provider: "
            "catalog lacks any verified paid API-key or local Ollama/vLLM provider"
        )
    if conflicting_model_rows > 0:
        warnings.append(f"conflicting_model_rows_rejected: count={conflicting_model_rows}")
    if not banked_anthropic_ready:
        warnings.append(
            "banked_anthropic_provider_not_loaded: direct anthropic API fallback unavailable"
        )
    if not banked_openai_ready:
        warnings.append("banked_openai_provider_not_loaded: direct openai API fallback unavailable")

    combo_count = len(combos)
    health_gate_ok = (health_endpoint_ok is True) if probe_health_endpoint else True
    healthy = bool(
        valid_models > 0 and len(eligible_providers) > 0 and not playground_only and health_gate_ok
    )
    return {
        "gateway_kind": gw_kind,
        "base_url": normalized_origin,
        "reachable": True,
        "healthy": healthy,
        "http_status": status_code,
        "health_endpoint_ok": health_endpoint_ok,
        "health_http_status": health_http_status,
        "health_endpoint_path": effective_health_path if probe_health_endpoint else None,
        "availability_scope": "catalog_only",
        "consumer_oauth_proxying_allowed": False,
        "total_models": valid_models,
        "invalid_model_rows": invalid_model_rows,
        "conflicting_model_rows": conflicting_model_rows,
        "rejected_combo_ids_count": rejected_combo_ids_count,
        "combo_count": combo_count,
        "combos": combos,
        "default_coding_combo_available": DEFAULT_NOESIS_CODING_COMBO in noesis_combos_present,
        "provider_model_counts": provider_model_counts,
        "verified_paid_providers": verified_paid_providers,
        "local_self_hosted_providers": local_self_hosted_providers,
        "eligible_providers": eligible_providers,
        "banked_anthropic_ready": banked_anthropic_ready,
        "banked_openai_ready": banked_openai_ready,
        "local_ollama_ready": local_ollama_ready,
        "local_vllm_ready": local_vllm_ready,
        "sota_combos_present": sota_combos_present,
        "noesis_combos_present": noesis_combos_present,
        "playground_only": playground_only,
        "warnings": warnings,
        "latency_ms": latency_ms,
        "error": None,
    }


probe_gateway_health = probe_bifrost_health
_DEFAULT_PROBE_GATEWAY_HEALTH = probe_gateway_health


def probe_omniroute_health(
    base_url: str | None = None,
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Backwards-compatible alias delegating to the hardened loopback Bifrost/gateway probe."""
    return probe_bifrost_health(
        base_url,
        timeout_s=timeout_s,
        probe_health_endpoint=False,
    )


_DEFAULT_PROBE_OMNIROUTE_HEALTH = probe_omniroute_health


def evaluate_agent_failover(
    orca_payload: dict[str, Any],
    agent: str,
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    fable_threshold_pct: float | None = DEFAULT_FABLE_THRESHOLD_PCT,
    include_fable: bool = False,
    strategy: str = DEFAULT_STRATEGY,
    now_ms: int | None = None,
    max_snapshot_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
    exclude_prefixes: tuple[str, ...] | frozenset[str] | list[str] = (),
    enforce_master_exclusions: bool = True,
    allow_system_target: bool = False,
    signals_by_account_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate active account health and pick the optimal failover target if needed.

    ``signals_by_account_out``, when given, receives for each Claude or Codex candidate (keyed
    by its ``account_id``) the facts the candidate document does not publish; the reviewer picker
    reads them. An ``account_id`` that two candidates share gets no entry, so neither can borrow
    the other's facts. The returned decision is the same with or without it.
    """
    threshold_pct = _validate_threshold_pct(threshold_pct)
    validated_fable_cap = (
        _validate_fable_threshold_pct(fable_threshold_pct)
        if fable_threshold_pct is not None
        else None
    )
    strategy = _validate_strategy(strategy)
    max_snapshot_age_s = _validate_max_snapshot_age_s(max_snapshot_age_s)
    eval_now_ms = _resolve_eval_now_ms(now_ms)
    effective_exclusions = _normalize_exclude_prefixes(
        exclude_prefixes,
        enforce_master_exclusions=enforce_master_exclusions,
        allow_system_target=allow_system_target,
    )

    if agent == "antigravity":
        return evaluate_antigravity_health(
            orca_payload,
            threshold_pct=threshold_pct,
            strategy=strategy,
            now_ms=eval_now_ms,
            max_snapshot_age_s=max_snapshot_age_s,
            exclude_prefixes=exclude_prefixes,
            enforce_master_exclusions=enforce_master_exclusions,
            allow_system_target=allow_system_target,
        )
    result = _as_dict(orca_payload.get("result"))
    section = _as_dict(result.get(agent))
    rate_root = _as_dict(result.get("rateLimits"))
    root_ctx: dict[str, Any] = {
        k: v
        for mapping in (result, section, rate_root)
        for k in ("updatedAt", "fetchedAt", "lastUpdatedAt", "observedAt")
        if k in mapping
        for v in (mapping[k],)
    }
    active_id = str(section.get("activeAccountId") or "").strip() or None
    accounts = _as_list(section.get("accounts"))

    inactive_key = "inactiveClaudeAccounts" if agent == "claude" else "inactiveCodexAccounts"
    inactive_map: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for item in _as_list(rate_root.get(inactive_key)):
        if isinstance(item, dict) and item.get("accountId"):
            inactive_map[str(item["accountId"])] = (_merge_wrapper_rate_limits(item), dict(item))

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
    active_rl_status = str(active_rl.get("status") or "").strip().lower()
    active_rl_meta = _as_dict(active_rl.get("usageMetadata"))
    active_rl_failure_kind = (
        str(active_rl_meta.get("failureKind") or active_rl.get("failureKind") or "").strip().lower()
    )
    active_rl_is_system = str(active_rl_meta.get("authProvenance") or "") == "system"
    active_rl_is_unauthenticated = (
        active_rl_status == "error" and active_rl_failure_kind == "missing-credentials"
    )
    active_rl_is_live = active_rl_status == "ok" or (
        active_rl_status == "error"
        and not active_rl_is_unauthenticated
        and (
            active_rl_failure_kind in {"rate-limited", "stale-token", "delegated-refresh-required"}
            or active_rl_is_system
        )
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

    shared_signal_keys: set[str] = set()

    def _signals_for(account_key: str) -> dict[str, Any] | None:
        if signals_by_account_out is None:
            return None
        if account_key in signals_by_account_out:
            shared_signal_keys.add(account_key)
            return {}
        signals_by_account_out[account_key] = {}
        return signals_by_account_out[account_key]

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
                fable_threshold_pct=validated_fable_cap,
                account=active_entry,
                agent=agent,
                now_ms=eval_now_ms,
                max_snapshot_age_s=max_snapshot_age_s,
                root_context=root_ctx or None,
                signals_out=_signals_for(active_id),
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
                fable_threshold_pct=validated_fable_cap,
                account=sys_default_doc or None,
                agent=agent,
                now_ms=eval_now_ms,
                max_snapshot_age_s=max_snapshot_age_s,
                root_context=root_ctx or None,
                signals_out=_signals_for("system"),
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
        inactive_entry = inactive_map.get(acc_id)
        candidates.append(
            _parse_candidate_health(
                acc_id,
                label=_mask_email(acc.get("email")),
                plan_type=None,
                rate_limits=inactive_entry[0] if inactive_entry is not None else None,
                is_active=False,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
                fable_threshold_pct=validated_fable_cap,
                account=acc,
                agent=agent,
                now_ms=eval_now_ms,
                max_snapshot_age_s=max_snapshot_age_s,
                root_context=root_ctx or None,
                rate_limit_wrapper=inactive_entry[1] if inactive_entry is not None else None,
                signals_out=_signals_for(acc_id),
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
        sys_inactive_entry = inactive_map.get(sys_rl_key)
        candidates.append(
            _parse_candidate_health(
                "system",
                label=_mask_email(sys_default_email) or "system-default",
                plan_type=None,
                rate_limits=sys_inactive_entry[0] if sys_inactive_entry is not None else None,
                is_active=False,
                threshold_pct=threshold_pct,
                include_fable=include_fable,
                fable_threshold_pct=validated_fable_cap,
                account=sys_default_doc or None,
                agent=agent,
                now_ms=eval_now_ms,
                max_snapshot_age_s=max_snapshot_age_s,
                root_context=root_ctx or None,
                rate_limit_wrapper=(
                    sys_inactive_entry[1] if sys_inactive_entry is not None else None
                ),
                signals_out=_signals_for("system"),
            )
        )

    if signals_by_account_out is not None:
        for shared_key in shared_signal_keys:
            signals_by_account_out.pop(shared_key, None)

    runs_on_sys_by_id = {
        str(acc.get("id") or "").strip(): bool(acc.get("runsOnSystemDefault"))
        for acc in accounts
        if isinstance(acc, dict) and str(acc.get("id") or "").strip()
    }
    rl_by_cand_id: dict[str, dict[str, Any] | None] = {}
    if active_id is not None:
        rl_by_cand_id[active_id] = active_rl
    for acc_id_key, (inact_rl, _) in inactive_map.items():
        if acc_id_key == sys_rl_key:
            rl_by_cand_id["system"] = inact_rl
        else:
            rl_by_cand_id[acc_id_key] = inact_rl

    excluded_target_ids: set[str] = set()
    for cand in candidates:
        cand_id = str(cand.get("account_id") or "")
        excl_reason = (
            _target_exclusion_reason(
                cand_id,
                effective_exclusions,
                allow_system_target=allow_system_target,
                runs_on_system_default=runs_on_sys_by_id.get(cand_id, False),
            )
            if not cand.get("is_active")
            else None
        )
        if excl_reason is not None:
            excluded_target_ids.add(cand_id)
    excluded_targets_count = len(excluded_target_ids)

    active_health = next((c for c in candidates if c["is_active"]), None)
    needs_switch, switch_reason, recommended_target, healthy_alternates = _resolve_switch_decision(
        active_health, candidates, strategy=strategy, excluded_target_ids=excluded_target_ids
    )
    telemetry = _summarize_candidates_telemetry(candidates)

    effective_fable_cap = (
        validated_fable_cap if validated_fable_cap is not None else DEFAULT_FABLE_THRESHOLD_PCT
    )
    if agent == "claude":
        fable_status_by_id: dict[str, tuple[bool, bool]] = {
            str(c.get("account_id") or ""): _evaluate_claude_fable_candidate_status(
                c,
                rl_by_cand_id.get(str(c.get("account_id") or "")),
                fable_threshold_pct=effective_fable_cap,
                now_ms=eval_now_ms,
                max_snapshot_age_s=max_snapshot_age_s,
            )
            for c in candidates
        }
        fable_alternates = [
            c
            for c in healthy_alternates
            if fable_status_by_id.get(str(c.get("account_id") or ""), (False, False))[0]
        ]
        active_fable_pair = (
            fable_status_by_id.get(str(active_health.get("account_id") or ""), (False, False))
            if active_health is not None
            else (False, False)
        )
        active_fable_eligible: bool | None = active_fable_pair[0]
        active_fable_over_cap: bool | None = active_fable_pair[1]
        fable_eligible_alternates_count: int | None = len(fable_alternates)
        fable_recommended_target: str | None = (
            str(fable_alternates[0]["account_id"])
            if (not active_fable_eligible and fable_alternates)
            else None
        )
    else:
        active_fable_eligible = None
        active_fable_over_cap = None
        fable_eligible_alternates_count = None
        fable_recommended_target = None

    return {
        "agent": agent,
        "strategy": strategy,
        "threshold_pct": threshold_pct,
        "fable_threshold_pct": effective_fable_cap if agent == "claude" else None,
        "evaluated_at_ms": eval_now_ms,
        "evaluated_at_utc": _format_utc_ms(eval_now_ms),
        "active_account_id": active_id,
        "active_label": active_health["label"] if active_health else "",
        "active_status": active_health["status"] if active_health else "unavailable",
        "active_session_used_pct": active_health["session_used_pct"] if active_health else None,
        "active_weekly_used_pct": active_health["weekly_used_pct"] if active_health else None,
        "active_monthly_used_pct": active_health["monthly_used_pct"] if active_health else None,
        "active_fable_weekly_used_pct": (
            active_health["fable_weekly_used_pct"] if active_health else None
        ),
        "active_fable_eligible": active_fable_eligible,
        "active_fable_over_cap": active_fable_over_cap,
        "fable_eligible_alternates_count": fable_eligible_alternates_count,
        "fable_recommended_target": fable_recommended_target,
        "active_resets_at_ms": active_health["resets_at_ms"] if active_health else None,
        "active_resets_at_utc": active_health["resets_at_utc"] if active_health else None,
        "active_reset_description": active_health["resets_at_utc"] if active_health else None,
        "needs_switch": needs_switch,
        "switch_reason": switch_reason,
        "recommended_target": recommended_target if needs_switch else None,
        "healthy_alternates_count": len(healthy_alternates),
        "excluded_targets_count": excluded_targets_count,
        "excluded_prefixes": sorted(effective_exclusions),
        "master_exclusions_enforced": enforce_master_exclusions,
        "allow_system_target": allow_system_target,
        "needs_refresh": telemetry["needs_refresh"],
        "stale_snapshots": telemetry["stale_snapshots"],
        "stale_snapshots_count": telemetry["stale_snapshots_count"],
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


class ReviewerPickInputError(RuntimeError):
    """The account list cannot support a reviewer pick; carries one fixed machine error code."""

    def __init__(self, code: str) -> None:
        if code not in _REVIEWER_PICK_ERROR_CODES:
            raise ValueError(f"Unknown reviewer pick error code: {code!r}")
        super().__init__(code)
        self.code = code


def _normalize_reviewer_family(raw: Any) -> str:
    """Map an author family name to ``claude``, ``openai`` or ``gemini``; refuse anything else."""
    key = raw.strip().lower() if isinstance(raw, str) else None
    if key in _REVIEWER_AMBIGUOUS_AUTHOR_AGENTS:
        raise ValueError(
            f"{key} is an agent, not a model family: it also runs Claude and GPT models. "
            "Pass the model family that wrote the pull request: claude, openai or gemini"
        )
    family = _REVIEWER_FAMILY_ALIASES.get(key) if key is not None else None
    if family is None:
        # The value is not echoed: whatever was passed by mistake stays out of stderr and logs.
        raise ValueError(
            f"Unknown model family; expected one of {', '.join(sorted(_REVIEWER_FAMILY_ALIASES))}"
        )
    return family


def _reviewer_author_family_arg(raw: str) -> str:
    """argparse ``type`` for ``--pick-reviewer-for``: the refusal text reaches the user."""
    try:
        return _normalize_reviewer_family(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _classify_native_reviewer_candidate(
    cand: dict[str, Any], signals: dict[str, Any] | None, *, now_ms: int
) -> tuple[str, str | None]:
    """Picker verdict ``(state, reason)`` for one Claude or Codex account.

    Stricter than the failover ``healthy`` flag, which it reads and never changes. A reading
    must be dated by usage telemetry (not by account or root metadata), no older than the age
    limit and not stamped further ahead of the clock than ``MAX_READING_CLOCK_SKEW_S`` before it
    can say anything, ``headroom`` or ``exhausted``. ``headroom`` also needs a valid weekly
    percentage; a session figure alone is not room. Everything else is ``unknown``.
    """
    if signals is None:
        return (BUCKET_STATE_UNKNOWN, "reading_age_unknown")
    if cand.get("is_auth_failure"):
        return (BUCKET_STATE_UNKNOWN, "auth_failure")
    staleness = signals.get("snapshot_staleness_reason")
    if staleness == "invalid_updated_at":
        return (BUCKET_STATE_UNKNOWN, "invalid_updated_at")
    latest_ts_ms = signals.get("usage_reading_latest_ts_ms")
    if signals.get("usage_reading_ts_ms") is None or latest_ts_ms is None:
        return (BUCKET_STATE_UNKNOWN, "reading_age_unknown")
    if _reading_is_from_the_future([latest_ts_ms], now_ms):
        return (BUCKET_STATE_UNKNOWN, "reading_from_future")
    if staleness is not None:
        return (BUCKET_STATE_UNKNOWN, _sanitize_enum_token(staleness) or "snapshot_expired")
    if str(cand.get("failure_kind") or "").lower() == "rate-limited":
        return (BUCKET_STATE_EXHAUSTED, "rate_limited")
    if not signals.get("account_ok"):
        status = cand.get("status")
        return (BUCKET_STATE_UNKNOWN, f"status_{status}" if status != "ok" else "account_unhealthy")
    if signals.get("has_invalid_usage"):
        return (BUCKET_STATE_UNKNOWN, "invalid_usage_percent")
    if cand.get("needs_switch") is True:
        return (BUCKET_STATE_EXHAUSTED, "watermark_threshold")
    if cand.get("weekly_used_pct") is None:
        return (BUCKET_STATE_UNKNOWN, "weekly_not_reported")
    if cand.get("healthy") is True:
        return (BUCKET_STATE_HEADROOM, None)
    if cand.get("reset_window_expired"):
        return (BUCKET_STATE_UNKNOWN, "expired_reset_window")
    return (BUCKET_STATE_UNKNOWN, "account_unhealthy")


def _reviewer_section_is_present(agent: str, section: Any) -> bool:
    """Whether an agent section has the keys every Orca account list carries.

    ``accounts`` must be a list and the active-account key must exist (its value may be null:
    no account is active). A section without that key has been reshaped, and reading it as
    "no account is active" would skip the checks that apply to the account in use.
    """
    if not isinstance(section, dict) or not isinstance(section.get("accounts"), list):
        return False
    active_keys = (
        ("activeAccountId", "selectedAccountId") if agent == "antigravity" else ("activeAccountId",)
    )
    return any(key in section for key in active_keys)


def _reviewer_account_list_is_well_formed(agent: str, section: dict[str, Any]) -> bool:
    """Whether an agent section lists accounts the evaluators can attribute readings to.

    Every entry of ``accounts`` must be an object with a non-blank string id, and an active
    account id, when one is given, must name a listed account. Otherwise rows would be dropped
    without a trace, or the active account's reading would be judged as nobody's.
    """
    listed_ids: set[str] = set()
    for acc in section["accounts"]:
        if not isinstance(acc, dict):
            return False
        raw_id = acc.get("id")
        if raw_id is None and agent == "antigravity":
            raw_id = acc.get("accountId")
        if not isinstance(raw_id, str) or not raw_id or raw_id != raw_id.strip():
            return False
        listed_ids.add(raw_id)
    active_raw = section.get("activeAccountId")
    if not active_raw and agent == "antigravity":
        active_raw = section.get("selectedAccountId")
    if active_raw is None or active_raw == "":
        return True
    return isinstance(active_raw, str) and active_raw.strip() in listed_ids


def build_reviewer_family_headroom(
    orca_payload: dict[str, Any],
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    now_ms: int | None = None,
    max_snapshot_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate this host's accounts for a reviewer pick: one row per account, per model family.

    Takes the ``orca account list --json`` payload and evaluates all three agents itself, always
    with Claude's Fable weekly bucket included (a reviewer may run on that model), so a caller
    cannot hand in a looser evaluation. Each row carries the picker's own verdict:

    * Claude and Codex: ``_classify_native_reviewer_candidate``.
    * Antigravity: the state of the ``gemini-weekly`` bucket (``3p-weekly`` is not Gemini
      capacity). When Orca reports the Antigravity chat as signed out, or reports that flag as
      anything but a boolean, every row is ``unknown``.
    * Any agent: an account that more than one rate-limit row claims is ``unknown``.

    ``used_pct`` is the highest valid percentage among the buckets the verdict covers, so one
    number below the watermark means every one of them is. Rows carry the full ``account_id``
    (a later ``orca account select`` needs it) and no label. Only accounts Orca lists on this
    machine appear; nothing about other machines is modelled.

    Raises ``ReviewerPickInputError`` when the payload has no ``result`` object, when
    ``rateLimits``, an agent section, its ``accounts`` list or its active-account key is
    missing, or when an account entry has no usable id or the active id names no listed
    account: a reshaped or empty account list must not read as "no account has room".
    """
    threshold_pct = _validate_threshold_pct(threshold_pct)
    max_snapshot_age_s = _validate_max_snapshot_age_s(max_snapshot_age_s)
    eval_now_ms = _resolve_eval_now_ms(now_ms)
    result = orca_payload.get("result") if isinstance(orca_payload, dict) else None
    if not isinstance(result, dict):
        raise ReviewerPickInputError("reviewer_pick_payload_missing_result")
    sections_present = isinstance(result.get("rateLimits"), dict) and all(
        _reviewer_section_is_present(agent, result.get(agent)) for agent in SUPPORTED_AGENTS
    )
    if not sections_present:
        raise ReviewerPickInputError("reviewer_pick_payload_missing_sections")
    if not all(
        _reviewer_account_list_is_well_formed(agent, result[agent]) for agent in SUPPORTED_AGENTS
    ):
        raise ReviewerPickInputError("reviewer_pick_payload_invalid_accounts")
    # ``None`` (the key is absent or null) and ``False`` are signed in; ``True`` is signed out;
    # any other value is not a sign-in state this script can read.
    agy_signed_out_raw = result["antigravity"].get("chatAgySignedOut")
    agy_sign_in_problem: str | None = None
    if agy_signed_out_raw is True:
        agy_sign_in_problem = "chat_agy_signed_out"
    elif agy_signed_out_raw is not None and agy_signed_out_raw is not False:
        agy_sign_in_problem = "chat_agy_sign_in_state_invalid"

    headroom: dict[str, list[dict[str, Any]]] = {}
    for family in REVIEWER_FAMILIES:
        agent = _REVIEWER_FAMILY_AGENTS[family]
        signals_by_account: dict[str, dict[str, Any]] = {}
        decision = evaluate_agent_failover(
            orca_payload,
            agent,
            threshold_pct=threshold_pct,
            fable_threshold_pct=None,
            include_fable=True,
            now_ms=eval_now_ms,
            max_snapshot_age_s=max_snapshot_age_s,
            signals_by_account_out=signals_by_account,
        )
        # Claude and Codex: an account that more than one inactive row claims is unknown here.
        # The failover decision above still reads the last row listed, as it always has.
        duplicated_rl_ids = (
            set()
            if agent == "antigravity"
            else _duplicated_rate_limit_account_ids(
                result["rateLimits"].get(
                    "inactiveClaudeAccounts" if agent == "claude" else "inactiveCodexAccounts"
                )
            )
        )
        rows: list[dict[str, Any]] = []
        for cand in decision["candidates"]:
            state: str
            reason: str | None
            if agent == "antigravity":
                doc = _as_dict(_as_dict(cand.get("quota_buckets")).get(_REVIEWER_GEMINI_BUCKET))
                state = _safe_bucket_state(doc.get("state"))
                reason = _sanitize_enum_token(doc.get("reason"))
                if agy_sign_in_problem is not None:
                    state, reason = BUCKET_STATE_UNKNOWN, agy_sign_in_problem
                raw_pcts = [doc.get("used_pct"), doc.get("session_used_pct")]
                bucket: str | None = _REVIEWER_GEMINI_BUCKET
                reading_age_s = _opt_float(doc.get("reading_age_s"))
            else:
                account_key = str(cand.get("account_id"))
                signals = signals_by_account.get(account_key)
                state, reason = _classify_native_reviewer_candidate(
                    cand, signals, now_ms=eval_now_ms
                )
                rate_limit_keys = {account_key}
                if account_key == "system":
                    rate_limit_keys.add(f"{agent}-system-default")
                if rate_limit_keys & duplicated_rl_ids:
                    state, reason = BUCKET_STATE_UNKNOWN, "rate_limits_duplicated"
                raw_pcts = [
                    cand.get("session_used_pct"),
                    cand.get("weekly_used_pct"),
                    cand.get("monthly_used_pct"),
                    cand.get("fable_weekly_used_pct"),
                ]
                bucket = None
                reading_age_s = _reading_age_s(
                    signals.get("usage_reading_ts_ms") if signals is not None else None,
                    eval_now_ms,
                )
            pcts = [pct for raw in raw_pcts if (pct := _bounded_pct(raw)) is not None]
            rows.append(
                {
                    "agent": agent,
                    "account_id": cand.get("account_id"),
                    "is_active": cand.get("is_active") is True,
                    "bucket": bucket,
                    "used_pct": max(pcts) if pcts else None,
                    "state": state,
                    "reason": reason,
                    "reading_age_s": reading_age_s,
                }
            )
        headroom[family] = rows
    return headroom


def _judge_reviewer_row(
    row: Any, *, required_bucket: str | None, threshold_pct: float, max_reading_age_s: float
) -> tuple[str, str | None, float | None]:
    """Verdict ``(state, reason, used_pct)`` the picker gives one headroom row.

    A row is ``headroom`` only with a usable ``account_id``, a ``headroom`` state, a reading
    age that is a finite non-negative number no greater than ``max_reading_age_s``, and a
    ``used_pct`` that is a finite number in ``[0, 100]`` below ``threshold_pct``. ``exhausted``
    needs the same dated reading. When the family is metered by one bucket
    (``required_bucket``), the row must name exactly that bucket. Everything else is
    ``unknown`` with a reason.
    """
    if not isinstance(row, dict):
        return (BUCKET_STATE_UNKNOWN, "invalid_row", None)
    account_id = row.get("account_id")
    if (
        not isinstance(account_id, str)
        or not account_id.strip()
        or _contains_secret_or_email(account_id)
    ):
        return (BUCKET_STATE_UNKNOWN, "invalid_account_id", None)
    if required_bucket is not None and row.get("bucket") != required_bucket:
        return (BUCKET_STATE_UNKNOWN, "bucket_mismatch", None)
    state = _safe_bucket_state(row.get("state"))
    if state == BUCKET_STATE_UNKNOWN:
        return (state, _sanitize_enum_token(row.get("reason")) or "state_unknown", None)
    age, age_invalid = _parse_strict_finite_float(row.get("reading_age_s"), allow_negative=False)
    if age is None or age_invalid:
        return (BUCKET_STATE_UNKNOWN, "reading_age_unknown", None)
    if age > max_reading_age_s:
        return (BUCKET_STATE_UNKNOWN, "snapshot_expired", None)
    if state == BUCKET_STATE_EXHAUSTED:
        return (state, _sanitize_enum_token(row.get("reason")) or "watermark_threshold", None)
    pct, pct_invalid = _parse_strict_finite_float(row.get("used_pct"), allow_negative=False)
    if pct is None or pct_invalid or pct > 100.0:
        return (BUCKET_STATE_UNKNOWN, "invalid_usage_percent", None)
    if pct >= threshold_pct:
        return (BUCKET_STATE_EXHAUSTED, "watermark_threshold", pct)
    return (BUCKET_STATE_HEADROOM, None, pct)


def pick_opposite_family_reviewer(
    author_family: str,
    family_headroom: dict[str, list[dict[str, Any]]],
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    max_reading_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
) -> dict[str, Any]:
    """Choose which other model family, and which account, should review a pull request.

    Pure selection: nothing is launched, selected or written. The author's own family is never a
    candidate. An account counts only on the terms of ``_judge_reviewer_row``; an unknown state,
    an undated or stale reading and a missing, non-finite or out-of-range percentage are
    rejected, never treated as room. A Gemini row must name the ``gemini-weekly`` bucket, so a
    caller cannot offer another bucket of an Antigravity account as Gemini capacity; the
    ``bucket`` of a pick is that bucket for Gemini and ``None`` for Claude and OpenAI.

    With no eligible account in any other family the decision is ``none_available``, and the
    reason says why: ``no_other_family_under_watermark`` when at least one other-family account
    has a current reading at or over the watermark, ``other_family_readings_unknown`` when
    other families have accounts but none has a reading that can be trusted. When no other
    family has any account at all there is nothing to decide and ``ReviewerPickInputError`` is
    raised, so an empty account list never reads as "everyone is over the line".

    Order: within a family the active account first (no account selection needed), then the
    lowest ``used_pct``; across families the same two keys, then ``REVIEWER_FAMILIES`` order.

    ``required_model_family`` repeats the reviewer family as a constraint on the launch: the
    Antigravity agent also runs Claude and GPT models, and a Gemini pick is only an
    opposite-family review if a Gemini model is started on it.
    """
    threshold_pct = _validate_threshold_pct(threshold_pct)
    max_reading_age_s = _validate_max_snapshot_age_s(max_reading_age_s)
    author = _normalize_reviewer_family(author_family)
    if not isinstance(family_headroom, dict):
        raise ValueError("family_headroom must map each model family to a list of account rows")

    families: dict[str, dict[str, Any]] = {}
    best: tuple[tuple[int, float, int], str, dict[str, Any]] | None = None
    other_family_accounts = 0
    other_family_over_watermark = 0
    for priority, family in enumerate(REVIEWER_FAMILIES):
        eligible: list[tuple[tuple[int, float, str], dict[str, Any]]] = []
        over_watermark = 0
        unknown_reasons: dict[str, int] = {}
        family_rows = _as_list(family_headroom.get(family))
        for row in family_rows:
            state, reason, pct = _judge_reviewer_row(
                row,
                required_bucket=_REVIEWER_FAMILY_BUCKETS.get(family),
                threshold_pct=threshold_pct,
                max_reading_age_s=max_reading_age_s,
            )
            if state == BUCKET_STATE_HEADROOM and pct is not None:
                active_rank = 0 if row.get("is_active") is True else 1
                eligible.append(((active_rank, pct, row["account_id"]), {**row, "used_pct": pct}))
            elif state == BUCKET_STATE_EXHAUSTED:
                over_watermark += 1
            else:
                key = reason or "state_unknown"
                unknown_reasons[key] = unknown_reasons.get(key, 0) + 1
        if eligible:
            family_state = BUCKET_STATE_HEADROOM
        elif over_watermark:
            family_state = BUCKET_STATE_EXHAUSTED
        else:
            family_state = BUCKET_STATE_UNKNOWN
        families[family] = {
            "agent": _REVIEWER_FAMILY_AGENTS[family],
            "is_author_family": family == author,
            "state": family_state,
            "account_count": len(family_rows),
            "eligible_count": len(eligible),
            "over_watermark_count": over_watermark,
            "unknown_count": sum(unknown_reasons.values()),
            "unknown_reasons": dict(sorted(unknown_reasons.items())),
        }
        if family == author:
            continue
        other_family_accounts += len(family_rows)
        other_family_over_watermark += over_watermark
        if not eligible:
            continue
        (best_active_rank, best_pct, _), best_row = min(eligible, key=lambda entry: entry[0])
        rank = (best_active_rank, best_pct, priority)
        if best is None or rank < best[0]:
            best = (rank, family, best_row)

    if other_family_accounts == 0:
        raise ReviewerPickInputError("reviewer_pick_no_other_family_accounts")
    base: dict[str, Any] = {
        "schema_version": REVIEWER_PICK_SCHEMA_VERSION,
        "author_family": author,
        "threshold_pct": threshold_pct,
    }
    if best is None:
        return {
            **base,
            "decision": REVIEWER_PICK_NONE_AVAILABLE,
            "reason": (
                REVIEWER_PICK_REASON_OVER_WATERMARK
                if other_family_over_watermark
                else REVIEWER_PICK_REASON_ALL_UNKNOWN
            ),
            "reviewer_family": None,
            "agent": None,
            "required_model_family": None,
            "account_id": None,
            "bucket": None,
            "used_pct": None,
            "reading_age_s": None,
            "is_active": None,
            "requires_account_select": None,
            "families": families,
        }
    _, reviewer_family, chosen = best
    chosen_is_active = chosen.get("is_active") is True
    return {
        **base,
        "decision": REVIEWER_PICK_SELECTED,
        "reason": REVIEWER_PICK_REASON_SELECTED,
        "reviewer_family": reviewer_family,
        "agent": _REVIEWER_FAMILY_AGENTS[reviewer_family],
        "required_model_family": reviewer_family,
        "account_id": chosen["account_id"],
        "bucket": _REVIEWER_FAMILY_BUCKETS.get(reviewer_family),
        "used_pct": chosen["used_pct"],
        "reading_age_s": _opt_float(chosen.get("reading_age_s")),
        "is_active": chosen_is_active,
        "requires_account_select": not chosen_is_active,
        "families": families,
    }


def _redact_sensitive_text(raw: str) -> str:
    """Mask emails, quoted JSON credentials, bearer/JWT tokens, and API key patterns."""
    redacted = _DOUBLE_QUOTED_CREDENTIAL_RE.sub(r"\1[REDACTED]\3", str(raw))
    redacted = _SINGLE_QUOTED_CREDENTIAL_RE.sub(r"\1[REDACTED]\3", redacted)
    redacted = _SECRET_TOKEN_RE.sub("[REDACTED]", redacted)
    return _EMAIL_RE.sub(lambda m: _mask_email(m.group(0)), redacted)


def _format_safe_json_error(data: Any, *, exit_code: int) -> str:
    """Emit strictly validated machine error/code fields + exit_code; never echo message text."""
    parts: list[str] = [f"exit_code={int(exit_code)}"]
    if not isinstance(data, dict):
        parts.append("error=non_object_json")
        return " ".join(parts)

    raw_err = data.get("error")
    err_code: str | None = None
    nested_code: str | None = None
    if isinstance(raw_err, str):
        err_code = _sanitize_enum_token(raw_err, max_len=32)
    elif isinstance(raw_err, dict):
        err_code = _sanitize_enum_token(raw_err.get("type"), max_len=32)
        raw_nested = raw_err.get("code")
        if isinstance(raw_nested, int) and not isinstance(raw_nested, bool):
            nested_code = str(raw_nested)
        elif isinstance(raw_nested, str):
            nested_code = _sanitize_enum_token(raw_nested, max_len=32)
    if err_code:
        parts.append(f"error={err_code}")

    raw_code = data.get("code")
    code_str: str | None = None
    if isinstance(raw_code, int) and not isinstance(raw_code, bool):
        code_str = str(raw_code)
    elif isinstance(raw_code, str):
        code_str = _sanitize_enum_token(raw_code, max_len=32)
    elif nested_code:
        code_str = nested_code
    if code_str:
        parts.append(f"code={code_str}")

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
    try:
        proc = subprocess.run(  # noqa: S603
            [orca_exe, *args, "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("orca_cli_timeout") from exc
    if proc.returncode != 0:
        detail = f"exit_code={int(proc.returncode)}"
        raw_err = (proc.stderr or proc.stdout or "").strip()
        if raw_err:
            try:
                parsed_err = json.loads(raw_err, parse_constant=_reject_non_finite_json)
            except (json.JSONDecodeError, _NonFiniteJsonError):
                pass
            else:
                if isinstance(parsed_err, dict):
                    detail = _format_safe_json_error(parsed_err, exit_code=proc.returncode)
        raise RuntimeError(f"orca_cli_failed {detail}")
    try:
        data = json.loads(proc.stdout, parse_constant=_reject_non_finite_json)
    except (json.JSONDecodeError, _NonFiniteJsonError) as exc:
        raise RuntimeError(f"orca_cli_invalid_json exit_code={int(proc.returncode)}") from exc
    if not isinstance(data, dict) or not data.get("ok"):
        detail = _format_safe_json_error(data, exit_code=proc.returncode)
        raise RuntimeError(f"orca_cli_not_ok {detail}")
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


def _sanitize_cached_label(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    val = raw.strip()
    if not val:
        return ""
    if _PURE_EMAIL_RE.fullmatch(val):
        return _mask_email(val)
    if _contains_secret_or_email(val):
        return ""
    if _MASKED_EMAIL_RE.fullmatch(val):
        return val
    return _mask_email(val)


def _scrub_cached_free_text(node: Any) -> Any:
    """Deep-copy a cached JSON tree, re-applying the label policy to free text at every depth.

    Every ``*label`` key goes through ``_sanitize_cached_label`` and every ``*description*`` key
    is blanked (reset descriptions are rebuilt afterwards from validated timestamps), so summary
    rows such as ``reset_credits_summary.by_account`` can never replay a raw cached label.
    """
    if isinstance(node, dict):
        scrubbed: dict[str, Any] = {}
        for key, val in node.items():
            lowered = key.lower() if isinstance(key, str) else ""
            if lowered.endswith("label"):
                scrubbed[key] = _sanitize_cached_label(val)
            elif "description" in lowered:
                scrubbed[key] = None
            else:
                scrubbed[key] = _scrub_cached_free_text(val)
        return scrubbed
    if isinstance(node, list):
        return [_scrub_cached_free_text(item) for item in node]
    return node


def _cached_object_rows(raw_rows: Any) -> list[dict[str, Any]]:
    """Keep only the object rows of a cached collection; anything else is dropped fail-closed."""
    return [row for row in _as_list(raw_rows) if isinstance(row, dict)]


def _rebuild_cached_timestamp_pair(doc: dict[str, Any], ms_key: str, utc_key: str) -> None:
    """Rebuild a cached ``*_ms`` / ``*_utc`` pair in place from one validated timestamp."""
    if ms_key not in doc and utc_key not in doc:
        return
    ts_ms = _normalize_timestamp_ms(doc.get(ms_key))
    if ts_ms is None:
        ts_ms = _normalize_timestamp_ms(doc.get(utc_key))
    doc[ms_key] = ts_ms
    doc[utc_key] = _format_utc_ms(ts_ms)


def _sanitize_cached_failure_kind(raw: Any) -> str:
    if raw is None or raw == "":
        return ""
    return _sanitize_enum_token(raw) or "invalid_failure_kind"


def _sanitize_cached_extra_usage_doc(doc: dict[str, Any]) -> None:
    """Re-apply the live enum policy to cached extra-usage strings (legacy v1 stored them raw)."""
    for enum_key in ("unit", "currency_code", "disabled_reason"):
        if enum_key in doc:
            doc[enum_key] = _sanitize_enum_token(doc[enum_key])
    _rebuild_cached_timestamp_pair(doc, "resets_at_ms", "resets_at_utc")


def _downgrade_cached_bucket_doc(bucket_id: str, raw: Any) -> dict[str, Any]:
    """Rebuild one cached weekly-bucket verdict as ``unknown``: a replay is not a reading.

    The verdict the manifest stored is kept under ``cached_state`` for reference only. Ages are
    dropped, because the stored ones were measured when the manifest was written; the reading's
    absolute timestamp stays, re-validated, so its real age can still be worked out.
    """
    doc = _as_dict(raw)
    resets_at_ms = _normalize_timestamp_ms(doc.get("resets_at_ms"))
    reading_ts_ms = _normalize_timestamp_ms(doc.get("reading_updated_at_ms"))
    return {
        "bucket": bucket_id,
        "state": BUCKET_STATE_UNKNOWN,
        "reason": CACHED_MANIFEST_SOURCE,
        "cached_state": _safe_bucket_state(doc.get("state")),
        "used_pct": _bounded_pct(doc.get("used_pct")),
        "session_used_pct": _bounded_pct(doc.get("session_used_pct")),
        "limiting_bucket": None,
        "resets_at_ms": resets_at_ms,
        "resets_at_utc": _format_utc_ms(resets_at_ms),
        "reset_window_expired": None,
        "reading_updated_at_ms": reading_ts_ms,
        "reading_updated_at_utc": _format_utc_ms(reading_ts_ms),
        "reading_age_s": None,
    }


def _downgrade_cached_candidate_buckets(cand: dict[str, Any]) -> None:
    """Replace a cached candidate's per-bucket keys in place with their replay-safe form."""
    raw_buckets = _as_dict(cand.get("quota_buckets"))
    cand["quota_buckets"] = {
        bucket_id: _downgrade_cached_bucket_doc(bucket_id, raw_buckets.get(bucket_id))
        for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS
    }
    cand["headroom_buckets"] = []
    cand["usage_state"] = "unknown"
    cand["usage_unknown_reason"] = CACHED_MANIFEST_SOURCE
    cand["reading_age_s"] = None
    unrecognized, unrecognized_invalid = _parse_strict_nonneg_int(
        cand.get("unrecognized_bucket_count")
    )
    cand["unrecognized_bucket_count"] = (
        unrecognized if unrecognized is not None and not unrecognized_invalid else 0
    )


def _sanitize_cached_agent_decision(raw_dec: dict[str, Any]) -> dict[str, Any]:
    """Re-apply the live label, enum and timestamp policy to one cached v1 agent decision.

    Legacy v1 writers stored upstream strings verbatim (labels, statuses, plan types, failure
    kinds, extra-usage units, reset descriptions), so replay re-validates each of them; labels
    and descriptions are scrubbed at every depth, including both ``by_account`` summaries.

    A decision that carries any per-bucket key, on itself or on a candidate, has every bucket
    verdict downgraded to ``unknown`` (reason ``cached_manifest_readonly``) and its roll-up
    rebuilt from the downgraded rows, so a manifest of any age can never show old headroom as
    current. A decision without those keys gains none.
    """
    dec: dict[str, Any] = _scrub_cached_free_text(raw_dec)
    active_ts_ms = _normalize_timestamp_ms(dec.get("active_resets_at_ms"))
    if active_ts_ms is None:
        active_ts_ms = _normalize_timestamp_ms(dec.get("active_resets_at_utc"))
    if active_ts_ms is None:
        active_ts_ms = _normalize_timestamp_ms(dec.get("activeResetsAt"))
    active_ts_utc = _format_utc_ms(active_ts_ms)
    if (
        "active_resets_at_ms" in dec
        or "active_resets_at_utc" in dec
        or "active_reset_description" in dec
        or "activeResetDescription" in dec
        or "reset_description" in dec
        or "resetDescription" in dec
    ):
        dec["active_resets_at_ms"] = active_ts_ms
        dec["active_resets_at_utc"] = active_ts_utc
        dec["active_reset_description"] = active_ts_utc
    for alias_key in ("activeResetDescription", "reset_description", "resetDescription"):
        if alias_key in dec:
            dec[alias_key] = active_ts_utc
    if "active_status" in dec:
        dec["active_status"] = _sanitize_enum_token(dec["active_status"]) or "unknown"

    if "candidates" in dec:
        candidates = _cached_object_rows(dec["candidates"])
        for cand in candidates:
            cand_ts_ms = _normalize_timestamp_ms(cand.get("resets_at_ms"))
            if cand_ts_ms is None:
                cand_ts_ms = _normalize_timestamp_ms(cand.get("resets_at_utc"))
            if cand_ts_ms is None:
                cand_ts_ms = _normalize_timestamp_ms(cand.get("resetsAt"))
            cand_ts_utc = _format_utc_ms(cand_ts_ms)
            cand["resets_at_ms"] = cand_ts_ms
            cand["resets_at_utc"] = cand_ts_utc
            cand["reset_description"] = cand_ts_utc
            if "resetDescription" in cand:
                cand["resetDescription"] = cand_ts_utc
            _rebuild_cached_timestamp_pair(cand, "updated_at_ms", "updated_at_utc")
            if "status" in cand:
                cand["status"] = _sanitize_enum_token(cand["status"]) or "unknown"
            if "plan_type" in cand:
                cand["plan_type"] = _sanitize_enum_token(cand["plan_type"]) or ""
            if "failure_kind" in cand:
                cand["failure_kind"] = _sanitize_cached_failure_kind(cand["failure_kind"])
            credits_doc = cand.get("rate_limit_reset_credits")
            if isinstance(credits_doc, dict):
                _rebuild_cached_timestamp_pair(
                    credits_doc, "next_expires_at_ms", "next_expires_at_utc"
                )
            extra_doc = cand.get("extra_usage")
            if isinstance(extra_doc, dict):
                _sanitize_cached_extra_usage_doc(extra_doc)
        dec["candidates"] = candidates

    if "stale_accounts" in dec:
        stale_accounts = _cached_object_rows(dec["stale_accounts"])
        for stale in stale_accounts:
            if "status" in stale:
                stale["status"] = _sanitize_enum_token(stale["status"]) or "unknown"
            if "failure_kind" in stale:
                stale["failure_kind"] = _sanitize_cached_failure_kind(stale["failure_kind"])
            if stale.get("recovery_action") is not None:
                stale["recovery_action"] = (
                    _sanitize_enum_token(stale["recovery_action"]) or "reauthenticate_in_orca"
                )
        dec["stale_accounts"] = stale_accounts

    if "stale_snapshots" in dec:
        stale_snapshots = _cached_object_rows(dec["stale_snapshots"])
        for snap in stale_snapshots:
            _rebuild_cached_timestamp_pair(snap, "updated_at_ms", "updated_at_utc")
        dec["stale_snapshots"] = stale_snapshots

    for summary_key in ("reset_credits_summary", "extra_usage_summary"):
        if summary_key not in dec:
            continue
        summary = dict(_as_dict(dec[summary_key]))
        for rows_key in ("by_account", "invalid_accounts"):
            if rows_key in summary:
                summary[rows_key] = _cached_object_rows(summary[rows_key])
        by_account = _as_list(summary.get("by_account"))
        if summary_key == "reset_credits_summary":
            for doc in (summary, *by_account):
                _rebuild_cached_timestamp_pair(doc, "next_expires_at_ms", "next_expires_at_utc")
        else:
            for row in by_account:
                _sanitize_cached_extra_usage_doc(row)
        dec[summary_key] = summary

    pinned = dec.get("pinned_worker_warning")
    if isinstance(pinned, dict):
        may_pin = bool(pinned.get("may_have_pinned_workers"))
        pinned["may_have_pinned_workers"] = may_pin
        pinned["reason"] = _PINNED_WORKER_WARNING_REASON if may_pin else None

    bucket_candidates = [cand for cand in _as_list(dec.get("candidates")) if isinstance(cand, dict)]
    if not _BUCKET_DECISION_KEYS.isdisjoint(dec) or any(
        not _BUCKET_CANDIDATE_KEYS.isdisjoint(cand) for cand in bucket_candidates
    ):
        for cand in bucket_candidates:
            _downgrade_cached_candidate_buckets(cand)
        dec.update(_summarize_antigravity_buckets(bucket_candidates))

    return dec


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
        cached = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite_json,
        )
    except (OSError, json.JSONDecodeError, _NonFiniteJsonError):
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
        agent: _sanitize_cached_agent_decision(cached_agents[agent])
        for agent in agents
        if isinstance(cached_agents.get(agent), dict)
    }
    if not filtered_agents:
        return None

    cached_threshold = _opt_float(cached.get("threshold_pct"))
    effective_threshold = (
        cached_threshold
        if cached_threshold is not None and 0.0 < cached_threshold <= 100.0
        else threshold_pct
    )
    raw_cached_strategy = cached.get("strategy")
    if isinstance(raw_cached_strategy, str) and raw_cached_strategy.strip() in SUPPORTED_STRATEGIES:
        effective_strategy = raw_cached_strategy.strip()
    else:
        effective_strategy = "legacy"
    cached_include_fable = cached.get("include_fable")
    effective_include_fable = (
        cached_include_fable if isinstance(cached_include_fable, bool) else include_fable
    )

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
        "threshold_pct": effective_threshold,
        "strategy": effective_strategy,
        "include_fable": effective_include_fable,
        "source": "cached_manifest_readonly",
        "manifest_path": str(manifest_path),
        "stale_accounts": stale_accounts,
        "agents": filtered_agents,
    }


def run_failover_check(
    *,
    agents: list[str],
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    fable_threshold_pct: float = DEFAULT_FABLE_THRESHOLD_PCT,
    include_fable: bool = False,
    apply: bool = False,
    manifest_path: Path | None = None,
    probe_gateway: bool | None = None,
    gateway_base_url: str | None = None,
    probe_omniroute: bool = True,
    omniroute_base_url: str | None = None,
    strategy: str = DEFAULT_STRATEGY,
    now_ms: int | None = None,
    max_snapshot_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
    exclude_prefixes: tuple[str, ...] | frozenset[str] | list[str] = (),
    enforce_master_exclusions: bool = True,
    allow_system_target: bool = False,
) -> dict[str, Any]:
    """Query `orca account list --json`, probe loopback OmniRoute :20128, and fail over."""
    threshold_pct = _validate_threshold_pct(threshold_pct)
    fable_threshold_pct = _validate_fable_threshold_pct(fable_threshold_pct)
    strategy = _validate_strategy(strategy)
    max_snapshot_age_s = _validate_max_snapshot_age_s(max_snapshot_age_s)
    eval_now_ms = _resolve_eval_now_ms(now_ms)
    effective_exclusions = _normalize_exclude_prefixes(
        exclude_prefixes,
        enforce_master_exclusions=enforce_master_exclusions,
        allow_system_target=allow_system_target,
    )
    should_probe_gateway = probe_gateway if probe_gateway is not None else probe_omniroute
    effective_gateway_url = (
        gateway_base_url
        if gateway_base_url is not None
        else (
            omniroute_base_url
            if omniroute_base_url is not None
            else _resolve_default_gateway_base_url()
        )
    )
    gateway_status: dict[str, Any] | None = None
    if should_probe_gateway:
        try:
            if probe_gateway_health is not _DEFAULT_PROBE_GATEWAY_HEALTH:
                gateway_status = probe_gateway_health(effective_gateway_url)
            elif probe_omniroute_health is not _DEFAULT_PROBE_OMNIROUTE_HEALTH:
                gateway_status = probe_omniroute_health(effective_gateway_url)
            else:
                gateway_status = probe_bifrost_health(effective_gateway_url)
        except Exception:
            norm_url, _ = _validate_loopback_base_url(effective_gateway_url)
            gateway_status = _gateway_error_report(
                base_url=norm_url if norm_url is not None else _REFUSED_BASE_URL,
                reachable=False,
                latency_ms=None,
                error="gateway_probe_failed",
                http_status=None,
            )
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
                if gateway_status is not None:
                    cached_report["gateway"] = gateway_status
                    cached_report["omniroute"] = gateway_status
                return cached_report
        raise
    decisions: dict[str, dict[str, Any]] = {}
    for agent in agents:
        decision = evaluate_agent_failover(
            orca_data,
            agent,
            threshold_pct=threshold_pct,
            fable_threshold_pct=fable_threshold_pct,
            include_fable=include_fable,
            strategy=strategy,
            now_ms=eval_now_ms,
            max_snapshot_age_s=max_snapshot_age_s,
            exclude_prefixes=exclude_prefixes,
            enforce_master_exclusions=enforce_master_exclusions,
            allow_system_target=allow_system_target,
        )
        if (
            apply
            and agent in FAILOVER_AGENTS
            and decision["needs_switch"]
            and decision["recommended_target"]
        ):
            target = str(decision["recommended_target"])
            agent_accounts = _as_list(
                _as_dict(_as_dict(orca_data.get("result")).get(agent)).get("accounts")
            )
            target_runs_on_sys = any(
                isinstance(acc, dict)
                and str(acc.get("id") or "").strip() == target
                and bool(acc.get("runsOnSystemDefault"))
                for acc in agent_accounts
            )
            if (
                _target_exclusion_reason(
                    target,
                    effective_exclusions,
                    allow_system_target=allow_system_target,
                    runs_on_system_default=target_runs_on_sys,
                )
                is not None
            ):
                raise RuntimeError("orca_cli_refused_excluded_target")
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
        "evaluated_at_ms": eval_now_ms,
        "evaluated_at_utc": _format_utc_ms(eval_now_ms),
        "apply_requested": apply,
        "threshold_pct": threshold_pct,
        "fable_threshold_pct": fable_threshold_pct,
        "strategy": strategy,
        "include_fable": include_fable,
        "master_exclusions_enforced": enforce_master_exclusions,
        "allow_system_target": allow_system_target,
        "excluded_prefixes": sorted(effective_exclusions),
        "stale_accounts": stale_accounts,
        "reset_credits_total_available": reset_credits_total_available,
        "pinned_workers_affected_agents": pinned_workers_affected_agents,
        "agents": decisions,
    }
    if gateway_status is not None:
        report["gateway"] = gateway_status
        report["omniroute"] = gateway_status
    if manifest_path is not None:
        _atomic_write_json(manifest_path, report)
    return report


def run_reviewer_pick(
    author_family: str,
    *,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    now_ms: int | None = None,
    max_snapshot_age_s: float = DEFAULT_MAX_SNAPSHOT_AGE_S,
) -> dict[str, Any]:
    """Read `orca account list --json` once and pick an opposite-family reviewer.

    Selection only: it never calls `orca account select`, never writes the manifest, and never
    falls back to a cached manifest (an old reading must not choose a reviewer). Claude accounts
    are always evaluated with the Fable weekly bucket included. Raises
    ``ReviewerPickInputError`` when the account list is incomplete or holds no account of any
    family other than the author's.
    """
    author = _normalize_reviewer_family(author_family)
    threshold_pct = _validate_threshold_pct(threshold_pct)
    max_snapshot_age_s = _validate_max_snapshot_age_s(max_snapshot_age_s)
    eval_now_ms = _resolve_eval_now_ms(now_ms)
    orca_data = _run_orca_json(["account", "list"])
    pick = pick_opposite_family_reviewer(
        author,
        build_reviewer_family_headroom(
            orca_data,
            threshold_pct=threshold_pct,
            now_ms=eval_now_ms,
            max_snapshot_age_s=max_snapshot_age_s,
        ),
        threshold_pct=threshold_pct,
        max_reading_age_s=max_snapshot_age_s,
    )
    pick["evaluated_at_ms"] = eval_now_ms
    pick["evaluated_at_utc"] = _format_utc_ms(eval_now_ms)
    return pick


def _format_cli_error_code(exc: Exception) -> str:
    if isinstance(exc, ReviewerPickInputError):
        return exc.code
    if isinstance(exc, FileNotFoundError):
        return "orca_cli_not_found"
    if isinstance(exc, ValueError):
        return "invalid_arguments"
    if isinstance(exc, RuntimeError):
        msg = str(exc).strip()
        if msg.startswith("orca_cli_") and _SAFE_MACHINE_ERR_RE.fullmatch(msg):
            return msg
        return "runtime_error"
    return "internal_error"


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Orca native multi-account health, OmniRoute :20128 probe & failover."""
    parser = argparse.ArgumentParser(
        description=(
            "Inspect Orca native multi-account headroom, optional loopback OmniRoute :20128 "
            "(/api/health + /v1/models) gateway readiness, and fail over."
        )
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
        "--fable-threshold-pct",
        type=float,
        default=DEFAULT_FABLE_THRESHOLD_PCT,
        help=(
            "Decoupled Claude Fable-only weekly utilization ceiling "
            f"(default: {DEFAULT_FABLE_THRESHOLD_PCT}; Opus stays unthrottled)"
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
        help=(
            "Also trigger failover on Claude Fable-specific weekly bucket exceeding "
            "--fable-threshold-pct"
        ),
    )
    parser.add_argument(
        "--exclude",
        dest="exclude_prefixes",
        action="append",
        default=[],
        help="Account ID prefix to exclude from failover targets (repeatable).",
    )
    parser.add_argument(
        "--exclude-file",
        dest="exclude_file",
        default=None,
        help=(
            "Optional local file of account ID prefixes to exclude (comma/newline separated, "
            "'#' comments ignored; combined with --exclude and ORCA_ACCOUNT_EXCLUDE_PREFIXES)."
        ),
    )
    parser.add_argument(
        "--allow-system-target",
        action="store_true",
        help="Explicitly allow 'system' default as a failover target (default: forbidden).",
    )
    parser.add_argument(
        "--no-master-exclusions",
        action="store_true",
        help=(
            "Disable standing exclusions loaded from MASTER_STANDING_EXCLUSIONS and "
            "ORCA_ACCOUNT_EXCLUDE_PREFIXES."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Call `orca account select` when active account needs failover (default: dry-run)",
    )
    parser.add_argument(
        "--gateway-url",
        "--bifrost-url",
        "--omniroute-url",
        dest="gateway_url",
        default=None,
        help=(
            "Loopback OmniRoute/gateway base URL to probe /api/health (or /health) and /v1/models "
            "(default: BIFROST_BASE_URL -> NOESIS_GATEWAY_BASE_URL -> GATEWAY_BASE_URL -> "
            "OMNIROUTE_BASE_URL -> http://127.0.0.1:20128; legacy alias: --bifrost-url)"
        ),
    )
    parser.add_argument(
        "--no-gateway",
        "--no-bifrost",
        "--no-omniroute",
        dest="no_gateway",
        action="store_true",
        help="Skip probing local loopback OmniRoute/gateway (/api/health and /v1/models)",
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
    parser.add_argument(
        "--pick-reviewer-for",
        metavar="AUTHOR_FAMILY",
        type=_reviewer_author_family_arg,
        default=None,
        help=(
            "Selection only: print as JSON which other model family (claude, openai or gemini) "
            "and which account on this host should review a pull request written by the model "
            "family AUTHOR_FAMILY, then exit. AUTHOR_FAMILY is claude, openai or gemini (also "
            "accepted: anthropic for claude; codex and gpt for openai; google for gemini). "
            "antigravity and agy are refused: that agent runs models of all three families. "
            "Launches nothing, selects no account and writes no manifest; Claude's Fable weekly "
            "bucket always counts. Exit codes: 0 a reviewer was selected; "
            f"{REVIEWER_PICK_NONE_AVAILABLE_EXIT_CODE} none available (the reason says whether "
            "other families are over the watermark or their readings are unknown); 2 the "
            "command line was refused (an unknown AUTHOR_FAMILY, an agent name, or --apply); "
            "1 any other error, including an out-of-range --threshold-pct, an incomplete "
            "account list or no account in any other family"
        ),
    )
    args = parser.parse_args(argv)

    if args.pick_reviewer_for is not None:
        if args.apply:
            parser.error("--pick-reviewer-for is selection only and cannot be used with --apply")
        try:
            pick = run_reviewer_pick(args.pick_reviewer_for, threshold_pct=args.threshold_pct)
        except Exception as exc:
            print(f"ORCA_ACCOUNT_FAILOVER_ERR: {_format_cli_error_code(exc)}", file=sys.stderr)
            return 1
        print(json.dumps(pick, indent=2))
        if pick["decision"] == REVIEWER_PICK_SELECTED:
            return 0
        return REVIEWER_PICK_NONE_AVAILABLE_EXIT_CODE

    agents = list(SUPPORTED_AGENTS) if args.agent == "all" else [args.agent]
    manifest_path = Path(args.manifest) if args.manifest else None

    try:
        cli_excludes = list(args.exclude_prefixes)
        if args.exclude_file:
            cli_excludes.extend(_load_exclude_prefixes_file(args.exclude_file))
        report = run_failover_check(
            agents=agents,
            threshold_pct=args.threshold_pct,
            fable_threshold_pct=args.fable_threshold_pct,
            include_fable=args.include_fable,
            apply=args.apply,
            manifest_path=manifest_path,
            probe_gateway=not args.no_gateway,
            gateway_base_url=args.gateway_url,
            strategy=args.strategy,
            exclude_prefixes=tuple(cli_excludes),
            enforce_master_exclusions=not args.no_master_exclusions,
            allow_system_target=args.allow_system_target,
        )
    except Exception as exc:
        print(f"ORCA_ACCOUNT_FAILOVER_ERR: {_format_cli_error_code(exc)}", file=sys.stderr)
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
            reset_desc = dec.get("active_resets_at_utc")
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
            # Bucket and reading lines name an account by an id prefix only, never by a label.
            # On a cached replay every state is already "unknown" and the lines say so.
            cached_suffix = f" source={CACHED_MANIFEST_SOURCE}" if source_suffix else ""
            bucket_report = _as_dict(dec.get("bucket_report"))
            for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS:
                bucket_doc = bucket_report.get(bucket_id)
                if not isinstance(bucket_doc, dict):
                    continue
                counts = [
                    _parse_strict_nonneg_int(bucket_doc.get(f"{state}_count"))[0]
                    for state in (
                        BUCKET_STATE_HEADROOM,
                        BUCKET_STATE_EXHAUSTED,
                        BUCKET_STATE_UNKNOWN,
                    )
                ]
                print(
                    f"  [bucket] {agent_name} {bucket_id}: "
                    f"active={_safe_bucket_state(bucket_doc.get('active_state'))} "
                    f"used={_bounded_pct(bucket_doc.get('active_used_pct'))}% "
                    f"reading_age_s={_opt_float(bucket_doc.get('active_reading_age_s'))} "
                    f"headroom={counts[0]} exhausted={counts[1]} unknown={counts[2]}"
                    f"{cached_suffix}"
                )
            for cand in _as_list(dec.get("candidates")):
                quota_buckets = (
                    _as_dict(cand.get("quota_buckets")) if isinstance(cand, dict) else {}
                )
                if not quota_buckets:
                    continue
                bucket_parts: list[str] = []
                for bucket_id in ANTIGRAVITY_WEEKLY_BUCKETS:
                    doc = _as_dict(quota_buckets.get(bucket_id))
                    state = _safe_bucket_state(doc.get("state"))
                    reason = _sanitize_enum_token(doc.get("reason"))
                    detail = f" {reason}" if state == BUCKET_STATE_UNKNOWN and reason else ""
                    if "cached_state" in doc:
                        detail += f" cached_state={_safe_bucket_state(doc.get('cached_state'))}"
                    bucket_parts.append(
                        f"{bucket_id}={state}({_bounded_pct(doc.get('used_pct'))}%{detail})"
                    )
                unrecognized_count = _parse_strict_nonneg_int(
                    cand.get("unrecognized_bucket_count")
                )[0]
                print(
                    f"  [reading] {agent_name} {_account_id_prefix(cand.get('account_id'))} "
                    f"active={cand.get('is_active') is True} "
                    f"reading_age_s={_opt_float(cand.get('reading_age_s'))} "
                    f"unrecognized_buckets={unrecognized_count or 0} "
                    f"{' '.join(bucket_parts)}{cached_suffix}"
                )
            pinned = _as_dict(dec.get("pinned_worker_warning"))
            if pinned.get("may_have_pinned_workers"):
                print(
                    f"  [pinned-workers-warning] {agent_name}: "
                    f"prev={pinned.get('previous_account_id')} -> "
                    f"target={pinned.get('target_account_id')} "
                    f"applied={pinned.get('applied')} ({pinned.get('reason')})"
                )
        gw = report.get("gateway") or report.get("omniroute")
        if isinstance(gw, dict):
            warnings = _as_list(gw.get("warnings"))
            print(
                f"[gateway] kind={gw.get('gateway_kind', 'bifrost')} base={gw.get('base_url')} "
                f"http_status={gw.get('http_status')} "
                f"reachable={gw.get('reachable')} health_ok={gw.get('health_endpoint_ok')} "
                f"healthy={gw.get('healthy')} models={gw.get('total_models')} "
                f"banked_anthropic={gw.get('banked_anthropic_ready')} "
                f"banked_openai={gw.get('banked_openai_ready')} "
                f"local_ollama={gw.get('local_ollama_ready')} "
                f"local_vllm={gw.get('local_vllm_ready')} "
                f"error={gw.get('error')}"
            )
            for warning in warnings:
                print(f"  [gateway-warning] {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
