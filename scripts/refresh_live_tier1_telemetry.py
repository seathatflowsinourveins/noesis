#!/usr/bin/env python3
"""Strictly read-only ADR-0029 Tier-1 live account telemetry refresher.

Authenticates via runtime `fnox exec --profile live --no-defaults` using
`~/.config/fnox/live-age.txt` (`ALPACA_LIVE_API_KEY`, `ALPACA_LIVE_SECRET_KEY`),
verifies the live environment and pinned `risk.py` digest via
`tier0_sota.live.runner.verify_live_environment()`, opens the read-only live
client through `tier0_sota.live.paper_farm.build_live_venue_coordinator()`,
reads ONLY `get_account`, `get_all_positions`, and `get_orders(OPEN)`,
computes Rule-612 reference stops via `tier0_sota.risk`, asserts zero
secret/UUID/ID leaks, and atomically updates:
  ${TIER0_DATA_ROOT:-$HOME/sota-data}/manifests/live_account_tier1_telemetry_manifest.json

NEVER submits, replaces, or cancels any order. NEVER writes keys or account IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

from tier0_sota import engine
from tier0_sota.live import paper_farm, runner
from tier0_sota.risk import (
    DAILY_DRAWDOWN_BREAKER_PCT,
    MAX_STOP_LOSS_PCT,
    MIN_EXIT_RATE_RESERVE_FRACTION,
    compute_capped_stop_price,
    quantize_rule_612,
)

ET_TZ = ZoneInfo("America/New_York")
AFTER_HOURS_MAX_LOSS_PCT = Decimal("0.015")
AFTER_HOURS_COLLAR_BPS = Decimal("35")
PROTECTIVE_STOP_TYPES = frozenset({"stop", "stop_limit", "trailing_stop"})
DEFAULT_SUPERVISOR_MAX_AGE_SECS = 60.0
RISK_KERNEL_PATH = Path(__file__).resolve().parent.parent / "src" / "tier0_sota" / "risk.py"

_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_ALPACA_KEY_RE = re.compile(r"\b(?:PK|AK)[A-Z0-9]{12,}\b")
_IBKR_DU_RE = re.compile(r"\bDU[0-9]{5,}\b")
_NINE_DIGIT_RE = re.compile(r"(?<![0-9a-fA-F])\b[0-9]{9}\b(?![0-9a-fA-F])")
_FORBIDDEN_FIELDS = (
    '"account_number"',
    '"account_id"',
    '"broker_order_id"',
    '"broker_stop_order_id"',
    '"order_uuid"',
    '"api_key"',
    '"secret_key"',
    '"client_order_id"',
    '"guard_client_order_id"',
    '"native_stop_order_ids"',
    '"lifecycle_id"',
)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(Decimal(str(val)))


def _to_qty(val: Any) -> int | float:
    if val is None or val == "":
        return 0
    d = Decimal(str(val))
    if d == d.to_integral_value():
        return int(d)
    return float(d)


def _enum_str(val: Any) -> str:
    if val is None:
        return ""
    raw = getattr(val, "value", val)
    return str(raw).lower()


def _compute_rule_612_stops(ref_price: Decimal, side: Literal["LONG", "SHORT"]) -> dict[str, Any]:
    collar_mult = Decimal("1") - (AFTER_HOURS_COLLAR_BPS / Decimal("10000"))
    if side == "SHORT":
        collar_mult = Decimal("1") + (AFTER_HOURS_COLLAR_BPS / Decimal("10000"))

    stop_150 = compute_capped_stop_price(ref_price, side, max_loss_pct=AFTER_HOURS_MAX_LOSS_PCT)
    limit_150 = quantize_rule_612(stop_150 * collar_mult, side=side, is_stop=False)
    stop_200 = compute_capped_stop_price(ref_price, side, max_loss_pct=MAX_STOP_LOSS_PCT)
    limit_200 = quantize_rule_612(stop_200 * collar_mult, side=side, is_stop=False)

    return {
        "reference_price": float(ref_price),
        "AFTER_HOURS": {
            "order_mode": "STOP_LIMIT",
            "outside_rth": True,
            "limit_collar_bps": float(AFTER_HOURS_COLLAR_BPS),
            "profile_max_loss_pct": float(AFTER_HOURS_MAX_LOSS_PCT),
            "stop_price_profile_150bps": float(stop_150),
            "limit_price_profile_150bps": float(limit_150),
            "hard_cap_max_loss_pct": float(MAX_STOP_LOSS_PCT),
            "stop_price_hard_cap_200bps": float(stop_200),
            "limit_price_hard_cap_200bps": float(limit_200),
        },
        "RTH": {
            "order_mode": "STOP_MARKET",
            "outside_rth": False,
            "limit_collar_bps": 0.0,
            "hard_cap_max_loss_pct": float(MAX_STOP_LOSS_PCT),
            "stop_price": float(stop_200),
        },
    }


def _assert_sanitized(payload_text: str) -> None:
    if _UUID_RE.search(payload_text):
        raise ValueError("Sanitization failure: UUID detected in manifest payload")
    if _ALPACA_KEY_RE.search(payload_text):
        raise ValueError("Sanitization failure: Alpaca key pattern detected in manifest payload")
    if _IBKR_DU_RE.search(payload_text):
        raise ValueError("Sanitization failure: IBKR DU* pattern detected in manifest payload")
    if _NINE_DIGIT_RE.search(payload_text):
        raise ValueError("Sanitization failure: 9-digit raw ID detected in manifest payload")
    for field in _FORBIDDEN_FIELDS:
        if field in payload_text:
            raise ValueError(f"Sanitization failure: forbidden field {field} in manifest payload")


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _parse_utc_age_secs(raw_ts: Any, now_utc: datetime) -> float | None:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw_ts)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return (now_utc - dt.astimezone(UTC)).total_seconds()


def _safe_decimal(val: Any, default: Decimal = Decimal("0")) -> Decimal:
    if val is None or isinstance(val, bool) or val == "":
        return default
    try:
        return Decimal(str(val))
    except (InvalidOperation, ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool) or val == "":
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _is_fresh_live_coverage(
    doc: dict[str, Any] | None,
    *,
    now_utc: datetime,
    active_session: str,
    max_age_secs: float,
) -> tuple[bool, float | None]:
    if doc is None:
        return False, None
    age = _parse_utc_age_secs(doc.get("generated_at_utc"), now_utc)
    rounded_age = round(age, 3) if age is not None else None
    if doc.get("schema_version") != "tier0.lossless-coverage.v1":
        return False, rounded_age
    if doc.get("environment") != "LIVE":
        return False, rounded_age
    if doc.get("paper_only") is not False:
        return False, rounded_age
    if doc.get("complete") is not True:
        return False, rounded_age
    if doc.get("orders_unreadable_accounts"):
        return False, rounded_age
    if active_session == "CLOSED" or doc.get("session") != active_session:
        return False, rounded_age
    if age is None or not (-5.0 <= age <= max_age_secs):
        return False, rounded_age
    return True, rounded_age


def _is_fresh_live_exec_status(
    doc: dict[str, Any] | None,
    *,
    now_utc: datetime,
    max_age_secs: float,
) -> tuple[bool, float | None]:
    if doc is None:
        return False, None
    age = _parse_utc_age_secs(doc.get("generated_at_utc"), now_utc)
    rounded_age = round(age, 3) if age is not None else None
    if doc.get("paper_only") is not False:
        return False, rounded_age
    if str(doc.get("status") or "").upper() == "STOPPED":
        return False, rounded_age
    if age is None or not (-5.0 <= age <= max_age_secs):
        return False, rounded_age
    return True, rounded_age


def _sanitize_entry_hold(raw_hold: Any) -> dict[str, Any]:
    if not isinstance(raw_hold, Mapping):
        return {"held": False, "cause": None, "positions": []}
    positions = [str(p) for p in (raw_hold.get("positions") or ()) if isinstance(p, str)]
    holds_total_raw = raw_hold.get("holds_total")
    holds_total = (
        holds_total_raw
        if isinstance(holds_total_raw, int) and not isinstance(holds_total_raw, bool)
        else None
    )
    return {
        "held": bool(raw_hold.get("held", False)),
        "cause": str(raw_hold["cause"]) if raw_hold.get("cause") is not None else None,
        "since_utc": str(raw_hold["since_utc"])
        if isinstance(raw_hold.get("since_utc"), str)
        else None,
        "positions": positions,
        "holds_total": holds_total,
        "last_cleared_utc": str(raw_hold["last_cleared_utc"])
        if isinstance(raw_hold.get("last_cleared_utc"), str)
        else None,
    }


def _build_live_supervisor_lookups(
    *,
    live_dir: Path,
    now_utc: datetime,
    active_session: str,
    max_supervisor_age_secs: float,
) -> dict[str, Any]:
    cov_doc = _read_json_dict(live_dir / "lossless_coverage_manifest.json")
    exec_doc = _read_json_dict(live_dir / "paper_farm_execution_status.json")
    cov_fresh, cov_age_secs = _is_fresh_live_coverage(
        cov_doc,
        now_utc=now_utc,
        active_session=active_session,
        max_age_secs=max_supervisor_age_secs,
    )
    exec_fresh, exec_age_secs = _is_fresh_live_exec_status(
        exec_doc,
        now_utc=now_utc,
        max_age_secs=max_supervisor_age_secs,
    )

    cov_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    if cov_fresh and cov_doc is not None:
        raw_table = cov_doc.get("share_protection_table")
        if isinstance(raw_table, list):
            for row in raw_table:
                if not isinstance(row, Mapping):
                    continue
                acct = str(row.get("account") or "").strip().upper()
                if acct and acct != "ALPACA_LIVE1":
                    continue
                sym = str(row.get("symbol") or "").strip().upper()
                side = str(row.get("side") or "LONG").strip().upper()
                if sym and ((sym, side) not in cov_by_key or acct == "ALPACA_LIVE1"):
                    cov_by_key[(sym, side)] = row

    exec_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    if exec_fresh and exec_doc is not None:
        raw_active = exec_doc.get("active_positions")
        if isinstance(raw_active, list):
            for row in raw_active:
                if not isinstance(row, Mapping):
                    continue
                acct = str(row.get("account") or "").strip().upper()
                if acct and acct != "ALPACA_LIVE1":
                    continue
                sym = str(row.get("symbol") or "").strip().upper()
                side = str(row.get("side") or "LONG").strip().upper()
                if sym and ((sym, side) not in exec_by_key or acct == "ALPACA_LIVE1"):
                    exec_by_key[(sym, side)] = row

    raw_hold = None
    if cov_fresh and cov_doc is not None and isinstance(cov_doc.get("entry_hold"), Mapping):
        raw_hold = cov_doc.get("entry_hold")
    elif exec_fresh and exec_doc is not None and isinstance(exec_doc.get("entry_hold"), Mapping):
        raw_hold = exec_doc.get("entry_hold")

    return {
        "cov_doc": cov_doc,
        "exec_doc": exec_doc,
        "cov_fresh": cov_fresh,
        "cov_age_secs": cov_age_secs,
        "exec_fresh": exec_fresh,
        "exec_age_secs": exec_age_secs,
        "cov_by_key": cov_by_key,
        "exec_by_key": exec_by_key,
        "entry_hold": _sanitize_entry_hold(raw_hold),
    }


def _check_resting_stops_rule_612(
    protective_orders: Sequence[Mapping[str, Any]],
    *,
    avg_entry_d: Decimal,
    side: Literal["LONG", "SHORT"],
) -> bool:
    if not protective_orders:
        return False
    if avg_entry_d <= Decimal("0"):
        return True
    for o in protective_orders:
        sp = o.get("stop_price")
        if sp is None:
            return False
        sp_d = Decimal(str(sp))
        loss_pct = (
            (avg_entry_d - sp_d) / avg_entry_d
            if side == "LONG"
            else (sp_d - avg_entry_d) / avg_entry_d
        )
        if loss_pct > MAX_STOP_LOSS_PCT:
            return False
    return True


def _safe_nonneg_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        parsed = int(str(val).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0, parsed)


def _extract_live_rate_budget_utilization(
    *,
    cov_doc: Mapping[str, Any] | None,
    exec_doc: Mapping[str, Any] | None,
    broker_ratelimit_headers: Mapping[str, Any] | None,
) -> dict[str, Any]:
    cov_rb_raw = cov_doc.get("rate_budget") if isinstance(cov_doc, Mapping) else None
    cov_rb = cov_rb_raw.get("ALPACA_LIVE1") if isinstance(cov_rb_raw, Mapping) else None
    raw_exec_rb_root = (
        exec_doc.get("rate_budget_live_rpm") if isinstance(exec_doc, Mapping) else None
    )
    exec_rb_root: Mapping[str, Any] = (
        raw_exec_rb_root if isinstance(raw_exec_rb_root, Mapping) else {}
    )
    raw_exec_pa = exec_rb_root.get("per_account")
    exec_rb = raw_exec_pa.get("ALPACA_LIVE1") if isinstance(raw_exec_pa, Mapping) else None
    cov_m: Mapping[str, Any] = cov_rb if isinstance(cov_rb, Mapping) else {}
    exec_m: Mapping[str, Any] = exec_rb if isinstance(exec_rb, Mapping) else {}

    max_rpm = _safe_nonneg_int(cov_m.get("max_rpm"))
    if max_rpm is None:
        max_rpm = _safe_nonneg_int(exec_m.get("max_rpm"))
    if max_rpm is None:
        max_rpm = engine.EXECUTION_VENUE_PROFILES[engine.LIVE_TIERED_VENUE_ID].max_rpm

    exit_reserve_rpm = _safe_nonneg_int(cov_m.get("exit_reserve_rpm"))
    if exit_reserve_rpm is None:
        exit_reserve_rpm = _safe_nonneg_int(exec_m.get("exit_reserve_rpm"))
    if exit_reserve_rpm is None:
        exit_reserve_rpm = max(0, (max_rpm + 9) // 10) if max_rpm > 0 else 0

    entry_modify_rpm_budget = _safe_nonneg_int(cov_m.get("entry_modify_rpm_budget"))
    if entry_modify_rpm_budget is None:
        entry_modify_rpm_budget = _safe_nonneg_int(exec_m.get("entry_modify_budget_rpm"))
    if entry_modify_rpm_budget is None:
        entry_modify_rpm_budget = max(0, max_rpm - exit_reserve_rpm)

    used_rpm_60s = _safe_nonneg_int(exec_m.get("used_rpm_60s"))
    if used_rpm_60s is None:
        used_rpm_60s = _safe_nonneg_int(cov_m.get("used_rpm_60s"))
    if used_rpm_60s is None:
        used_rpm_60s = _safe_nonneg_int(exec_rb_root.get("alpaca_used_rpm_60s"))

    util_pct = _to_float(exec_m.get("utilization_pct"))
    if util_pct is None and used_rpm_60s is not None and max_rpm > 0:
        util_pct = round((used_rpm_60s / float(max_rpm)) * 100.0, 2)

    hdrs = {str(k).lower(): v for k, v in (broker_ratelimit_headers or {}).items()}
    broker_limit = _safe_nonneg_int(
        hdrs.get("x-ratelimit-limit")
        or exec_m.get("broker_ratelimit_limit")
        or cov_m.get("broker_ratelimit_limit")
    )
    broker_remaining = _safe_nonneg_int(
        hdrs.get("x-ratelimit-remaining")
        or exec_m.get("broker_ratelimit_remaining")
        or cov_m.get("broker_ratelimit_remaining")
    )
    broker_reset = _safe_nonneg_int(hdrs.get("x-ratelimit-reset"))
    util_vs_broker = (
        round((used_rpm_60s / float(broker_limit)) * 100.0, 2)
        if used_rpm_60s is not None and broker_limit is not None and broker_limit > 0
        else None
    )
    return {
        "venue_profile": engine.LIVE_TIERED_VENUE_ID,
        "max_rpm": max_rpm,
        "exit_reserve_rpm": exit_reserve_rpm,
        "entry_modify_rpm_budget": entry_modify_rpm_budget,
        "used_rpm_60s": used_rpm_60s,
        "utilization_pct": util_pct,
        "broker_ratelimit_limit": broker_limit,
        "broker_ratelimit_remaining": broker_remaining,
        "broker_ratelimit_reset": broker_reset,
        "utilization_vs_broker_limit_pct": util_vs_broker,
    }


def _extract_micro_live_summary(
    *,
    cov_doc: Mapping[str, Any] | None,
    exec_doc: Mapping[str, Any] | None,
) -> dict[str, Any]:
    exec_m = exec_doc if isinstance(exec_doc, Mapping) else {}
    cov_m = cov_doc if isinstance(cov_doc, Mapping) else {}
    raw_enabled = exec_m.get("micro_live_1share_enabled")
    if not isinstance(raw_enabled, bool):
        raw_enabled = cov_m.get("micro_live_1share_enabled")
    enabled = bool(raw_enabled) if isinstance(raw_enabled, bool) else False
    max_qty = (
        _safe_nonneg_int(exec_m.get("micro_live_max_qty"))
        or _safe_nonneg_int(cov_m.get("micro_live_max_qty"))
        or 1
    )

    raw_exec_rb_root = exec_m.get("rate_budget_live_rpm")
    raw_exec_pa = (
        raw_exec_rb_root.get("per_account") if isinstance(raw_exec_rb_root, Mapping) else None
    )
    exec_rb = raw_exec_pa.get("ALPACA_LIVE1") if isinstance(raw_exec_pa, Mapping) else None
    raw_counters = exec_rb.get("counters") if isinstance(exec_rb, Mapping) else None
    counters: Mapping[str, Any] = raw_counters if isinstance(raw_counters, Mapping) else {}
    cooldowns = exec_m.get("reentry_cooldowns")
    rev_cands = exec_m.get("reverse_candidates")
    return {
        "enabled": enabled,
        "max_qty": max(1, max_qty),
        "entries_submitted": _safe_int(
            exec_m.get("orders_submitted_total")
            if exec_m.get("orders_submitted_total") is not None
            else counters.get("orders_submitted"),
            0,
        ),
        "fills_confirmed": _safe_int(
            exec_m.get("fills_confirmed_total")
            if exec_m.get("fills_confirmed_total") is not None
            else counters.get("fills"),
            0,
        ),
        "auto_reverses_dispatched_total": _safe_int(
            exec_m.get("auto_reverses_dispatched_total")
            if exec_m.get("auto_reverses_dispatched_total") is not None
            else counters.get("reverses"),
            0,
        ),
        "rapid_reentries_admitted_total": _safe_int(
            exec_m.get("rapid_reentries_admitted_total")
            if exec_m.get("rapid_reentries_admitted_total") is not None
            else counters.get("reentries"),
            0,
        ),
        "reentry_cooldown_blocks_total": _safe_int(exec_m.get("reentry_cooldown_blocks_total"), 0),
        "adverse_below_entry_cuts_total": _safe_int(
            exec_m.get("adverse_below_entry_cuts_total")
            if exec_m.get("adverse_below_entry_cuts_total") is not None
            else counters.get("adverse_below_entry_cuts"),
            0,
        ),
        "active_reentry_cooldowns_count": len(cooldowns) if isinstance(cooldowns, Mapping) else 0,
        "reverse_candidates_count": len(rev_cands) if isinstance(rev_cands, (list, Mapping)) else 0,
    }


def _summarize_movers_for_tier1(manifest_dir: Path) -> dict[str, Any]:
    doc = _read_json_dict(manifest_dir / "live_whole_market_movers_manifest.json")
    if doc is None:
        return {
            "present": False,
            "ranked_count": 0,
            "early_long_count": 0,
            "early_short_count": 0,
            "extreme_mover_eligible_count": 0,
            "macro_regime": None,
            "macro_regime_label": None,
        }
    entries = [r for r in (doc.get("entries") or ()) if isinstance(r, Mapping)]
    early_rows = [
        r for r in (doc.get("early_stage_ignition_movers") or ()) if isinstance(r, Mapping)
    ]
    full_rows = [r for r in (doc.get("full_market_top_movers") or ()) if isinstance(r, Mapping)]
    by_sym: dict[str, dict[str, Any]] = {}
    for row in (*full_rows, *early_rows, *entries):
        sym = str(row.get("symbol") or "").strip().upper()
        if sym:
            by_sym.setdefault(sym, {}).update(dict(row))
    early_long = 0
    early_short = 0
    eligible = 0
    for row in by_sym.values():
        side_up = str(row.get("side") or "BUY").strip().upper()
        is_short = side_up in {"SELL", "SHORT"}
        stage_up = " ".join(
            str(row.get(k) or "") for k in ("stage", "setup_archetype", "potential_category")
        ).upper()
        if (
            row.get("early_ignition_detected")
            or row.get("premarket_ignition")
            or "EARLY" in stage_up
            or "IGNITION" in stage_up
            or "REVERSAL" in stage_up
            or "AVWAP" in stage_up
        ):
            if is_short:
                early_short += 1
            else:
                early_long += 1
        if row.get("extreme_mover_eligible") is True:
            eligible += 1
    raw_macro = doc.get("macro_regime")
    macro: Mapping[str, Any] = raw_macro if isinstance(raw_macro, Mapping) else {}
    return {
        "present": True,
        "generated_at_utc": str(doc.get("generated_at_utc") or "") or None,
        "ranked_count": _safe_int(doc.get("ranked_count"), len(entries)),
        "early_long_count": early_long,
        "early_short_count": early_short,
        "extreme_mover_eligible_count": eligible,
        "macro_regime": macro.get("regime") if isinstance(macro.get("regime"), int) else None,
        "macro_regime_label": (
            str(macro.get("regime_label")) if isinstance(macro.get("regime_label"), str) else None
        ),
    }


def _parse_iso_utc(raw_ts: Any) -> datetime | None:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    cleaned = raw_ts.strip()
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(UTC)


def _detect_compounding_loop_held(
    systemd_unit_dir: Path | None = None,
) -> tuple[bool, str | None]:
    """Observe whether tier0-compounding-loop is held by ConditionPathExists or disabled timer."""
    unit_dir = systemd_unit_dir if systemd_unit_dir is not None else Path("/etc/systemd/system")
    unit_files: list[Path] = []
    base_svc = unit_dir / "tier0-compounding-loop.service"
    if base_svc.is_file():
        unit_files.append(base_svc)
    dropin_dir = unit_dir / "tier0-compounding-loop.service.d"
    if dropin_dir.is_dir():
        unit_files.extend(sorted(p for p in dropin_dir.glob("*.conf") if p.is_file()))

    conditions: list[tuple[bool, bool, str]] = []
    for unit_path in unit_files:
        try:
            text = unit_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        in_unit = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("[") and line.endswith("]"):
                in_unit = line == "[Unit]"
                continue
            if not in_unit or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() != "ConditionPathExists":
                continue
            val = val.strip()
            if val == "":
                conditions.clear()
                continue
            triggering = False
            negated = False
            while val and val[0] in ("|", "!"):
                if val[0] == "|":
                    triggering = True
                elif val[0] == "!":
                    negated = True
                val = val[1:]
            if val:
                conditions.append((triggering, negated, val))

    if conditions:
        triggering_results: list[bool] = []
        for triggering, negated, cond_path in conditions:
            exists = Path(cond_path).exists()
            ok = (not exists) if negated else exists
            if triggering:
                triggering_results.append(ok)
            elif not ok:
                return True, "condition_path_exists_unmet"
        if triggering_results and not any(triggering_results):
            return True, "condition_path_exists_unmet"

    timer_file = unit_dir / "tier0-compounding-loop.timer"
    wants_dir = unit_dir / "timers.target.wants"
    if (
        timer_file.is_file()
        and wants_dir.is_dir()
        and not (wants_dir / "tier0-compounding-loop.timer").exists()
    ):
        return True, "timer_disabled"

    return False, None


def _summarize_compounding_for_tier1(
    manifest_dir: Path,
    *,
    now_utc: datetime | None = None,
    compounding_unit_held: bool | None = None,
    systemd_unit_dir: Path | None = None,
) -> dict[str, Any]:
    doc = _read_json_dict(manifest_dir / "nonstop_compounding_loop_status.json")
    if doc is None:
        return {
            "present": False,
            "overall_verdict": None,
            "raw_overall_verdict": None,
            "stale": False,
            "held": False,
            "stale_age_secs": None,
            "cycles_completed": 0,
        }
    ref_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    raw_totals = doc.get("compounding_totals")
    totals: Mapping[str, Any] = raw_totals if isinstance(raw_totals, Mapping) else {}
    completed_str = str(doc.get("completed_at_utc") or "") or None
    next_str = str(doc.get("next_scheduled_utc") or "") or None
    interval_secs = _safe_nonneg_int(doc.get("interval_secs"))
    raw_verdict = (
        str(doc.get("overall_verdict")) if isinstance(doc.get("overall_verdict"), str) else None
    )

    completed_dt = _parse_iso_utc(completed_str)
    next_dt = _parse_iso_utc(next_str)
    overdue_secs: float | None
    if next_dt is not None:
        overdue_secs = (ref_now - next_dt).total_seconds()
        overdue = overdue_secs > 0.0
    elif completed_dt is not None:
        expected_interval = max(interval_secs or 0, 3600)
        overdue_secs = (ref_now - completed_dt).total_seconds() - float(expected_interval)
        overdue = overdue_secs > 0.0
    else:
        overdue_secs = None
        overdue = True

    held_reason: str | None = None
    if doc.get("held") is True or doc.get("unit_held") is True:
        held = True
        held_reason = "manifest_held"
    elif compounding_unit_held is not None:
        held = bool(compounding_unit_held)
        held_reason = "systemd_unit_held" if held else None
    else:
        held, held_reason = _detect_compounding_loop_held(systemd_unit_dir)

    stale = bool(overdue or held)
    if held:
        effective_verdict: str | None = "HELD"
    elif overdue:
        effective_verdict = "STALE"
    else:
        effective_verdict = raw_verdict

    stale_age_secs: float | None
    if overdue and overdue_secs is not None:
        stale_age_secs = round(max(0.0, overdue_secs), 1)
    elif held and completed_dt is not None:
        stale_age_secs = round(max(0.0, (ref_now - completed_dt).total_seconds()), 1)
    elif not stale:
        stale_age_secs = 0.0
    else:
        stale_age_secs = None

    return {
        "present": True,
        "schema_version": str(doc.get("schema_version") or "") or None,
        "completed_at_utc": completed_str,
        "next_scheduled_utc": next_str,
        "interval_secs": interval_secs,
        "iteration": _safe_int(doc.get("iteration"), 0),
        "raw_overall_verdict": raw_verdict,
        "overall_verdict": effective_verdict,
        "stale": stale,
        "held": held,
        "held_reason": held_reason,
        "stale_age_secs": stale_age_secs,
        "cycles_completed": _safe_int(totals.get("cycles_completed"), 0),
        "optuna_trials_total": _safe_int(totals.get("optuna_trials_total"), 0),
        "mlflow_runs_logged": _safe_int(totals.get("mlflow_runs_logged"), 0),
        "tca_rows_calibrated": _safe_int(totals.get("tca_rows_calibrated"), 0),
        "xerj_lessons_pushed": _safe_int(totals.get("xerj_lessons_pushed"), 0),
    }


def build_tier1_telemetry_manifest_from_snapshot(
    *,
    account: Any,
    raw_positions: Sequence[Any],
    raw_orders: Sequence[Any],
    manifest_dir: Path,
    now_utc: datetime | None = None,
    active_session: str | None = None,
    risk_sha: str | None = None,
    max_supervisor_age_secs: float = DEFAULT_SUPERVISOR_MAX_AGE_SECS,
    broker_ratelimit_headers: Mapping[str, Any] | None = None,
    compounding_unit_held: bool | None = None,
    systemd_unit_dir: Path | None = None,
) -> dict[str, Any]:
    """Reconcile broker snapshot with fresh live supervisor coverage & stop telemetry."""
    ref_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    now_et = ref_now.astimezone(ET_TZ)
    sess = (
        active_session
        if active_session is not None
        else engine.classify_us_equity_session_et(
            int(ref_now.timestamp() * 1_000_000_000) if now_utc is not None else time.time_ns()
        )
    )
    resolved_risk_sha = (
        risk_sha
        if risk_sha is not None
        else hashlib.sha256(RISK_KERNEL_PATH.read_bytes()).hexdigest()
    )
    live_dir = runner.live_manifest_dir_for(manifest_dir)
    sup = _build_live_supervisor_lookups(
        live_dir=live_dir,
        now_utc=ref_now,
        active_session=sess,
        max_supervisor_age_secs=max_supervisor_age_secs,
    )
    cov_doc: dict[str, Any] | None = sup["cov_doc"]
    exec_doc: dict[str, Any] | None = sup["exec_doc"]
    cov_fresh: bool = sup["cov_fresh"]
    exec_fresh: bool = sup["exec_fresh"]
    cov_by_key: dict[tuple[str, str], Mapping[str, Any]] = sup["cov_by_key"]
    exec_by_key: dict[tuple[str, str], Mapping[str, Any]] = sup["exec_by_key"]

    sanitized_orders: list[dict[str, Any]] = []
    for order in raw_orders:
        qty_d = Decimal(str(getattr(order, "qty", None) or "0"))
        filled_d = Decimal(str(getattr(order, "filled_qty", None) or "0"))
        rem_d = max(Decimal("0"), qty_d - filled_d)
        sanitized_orders.append(
            {
                "symbol": str(getattr(order, "symbol", "")),
                "side": _enum_str(getattr(order, "side", "")),
                "type": _enum_str(getattr(order, "type", "")),
                "order_class": _enum_str(getattr(order, "order_class", "")) or "simple",
                "status": _enum_str(getattr(order, "status", "")),
                "qty": _to_qty(qty_d),
                "filled_qty": _to_qty(filled_d),
                "remaining_qty": _to_qty(rem_d),
                "stop_price": _to_float(getattr(order, "stop_price", None)),
                "limit_price": _to_float(getattr(order, "limit_price", None)),
                "trail_price": _to_float(getattr(order, "trail_price", None)),
                "trail_percent": _to_float(getattr(order, "trail_percent", None)),
                "extended_hours": bool(getattr(order, "extended_hours", False)),
                "time_in_force": _enum_str(getattr(order, "time_in_force", "")),
            }
        )
    sanitized_orders.sort(key=lambda x: (x["symbol"], x["side"], x["type"]))

    sanitized_positions: list[dict[str, Any]] = []
    total_open_shares = Decimal("0")
    total_protected_shares = Decimal("0")
    total_native_resting_protected_shares = Decimal("0")
    total_natively_protected_shares = Decimal("0")
    total_synthetically_supervised_shares = Decimal("0")
    total_protective_orders = 0

    for pos in sorted(raw_positions, key=lambda x: str(getattr(x, "symbol", ""))):
        sym = str(getattr(pos, "symbol", "")).strip().upper()
        broker_side = _enum_str(getattr(pos, "side", ""))
        side: Literal["LONG", "SHORT"] = "SHORT" if broker_side == "short" else "LONG"
        qty_signed_d = Decimal(str(getattr(pos, "qty", "0")))
        qty_abs_d = abs(qty_signed_d)
        avg_entry_d = Decimal(str(getattr(pos, "avg_entry_price", "0")))
        current_px_d = Decimal(str(getattr(pos, "current_price", "0")))

        exit_side = "sell" if side == "LONG" else "buy"
        sym_exit_orders = [
            o for o in sanitized_orders if o["symbol"].upper() == sym and o["side"] == exit_side
        ]
        protective_orders = [o for o in sym_exit_orders if o["type"] in PROTECTIVE_STOP_TYPES]
        other_exit_orders = [o for o in sym_exit_orders if o["type"] not in PROTECTIVE_STOP_TYPES]

        prot_qty_sum = sum(
            (Decimal(str(o["remaining_qty"])) for o in protective_orders),
            Decimal("0"),
        )
        ext_prot_qty_sum = sum(
            (Decimal(str(o["remaining_qty"])) for o in protective_orders if o["extended_hours"]),
            Decimal("0"),
        )
        native_resting_protected_d = min(qty_abs_d, prot_qty_sum)
        native_resting_unprotected_d = max(Decimal("0"), qty_abs_d - native_resting_protected_d)
        native_ext_protected_d = min(qty_abs_d, ext_prot_qty_sum)

        whole_shares_d = qty_abs_d.to_integral_value(rounding=ROUND_FLOOR)
        cov_row = cov_by_key.get((sym, side)) if cov_fresh else None
        cov_whole_raw = cov_row.get("whole_shares") if cov_row is not None else None
        cov_matched = (
            cov_row is not None
            and cov_whole_raw is not None
            and _safe_decimal(cov_whole_raw, Decimal("-1")) == whole_shares_d
        )

        if cov_matched and cov_row is not None:
            cov_native_d = max(
                Decimal("0"), _safe_decimal(cov_row.get("natively_protected_shares"), Decimal("0"))
            )
            cov_synth_d = max(
                Decimal("0"),
                _safe_decimal(cov_row.get("synthetically_supervised_shares"), Decimal("0")),
            )
            if sess == "RTH":
                eff_native_d = min(whole_shares_d, max(native_resting_protected_d, cov_native_d))
            else:
                eff_native_d = min(whole_shares_d, cov_native_d)
            eff_synth_d = min(max(Decimal("0"), whole_shares_d - eff_native_d), cov_synth_d)
            protected_d = min(qty_abs_d, eff_native_d + eff_synth_d)
            unprotected_d = max(Decimal("0"), qty_abs_d - protected_d)
            ext_protected_d = (
                min(qty_abs_d, native_ext_protected_d + eff_synth_d)
                if eff_synth_d > Decimal("0")
                else native_ext_protected_d
            )
        else:
            cov_row = None
            eff_native_d = native_resting_protected_d
            eff_synth_d = Decimal("0")
            protected_d = native_resting_protected_d
            unprotected_d = native_resting_unprotected_d
            ext_protected_d = native_ext_protected_d

        total_open_shares += qty_abs_d
        total_protected_shares += protected_d
        total_native_resting_protected_shares += native_resting_protected_d
        total_natively_protected_shares += eff_native_d
        total_synthetically_supervised_shares += eff_synth_d
        total_protective_orders += len(protective_orders)

        exec_pos = exec_by_key.get((sym, side)) if exec_fresh else None
        active_stop_d = (
            _safe_decimal(exec_pos.get("active_stop"), Decimal("-1"))
            if exec_pos is not None
            else Decimal("-1")
        )

        if protective_orders and native_resting_unprotected_d == Decimal("0"):
            r612_compliant = _check_resting_stops_rule_612(
                protective_orders, avg_entry_d=avg_entry_d, side=side
            )
        elif (
            unprotected_d == Decimal("0")
            and eff_synth_d > Decimal("0")
            and exec_pos is not None
            and active_stop_d > Decimal("0")
        ):
            resting_ok = (
                _check_resting_stops_rule_612(protective_orders, avg_entry_d=avg_entry_d, side=side)
                if protective_orders
                else True
            )
            if resting_ok and avg_entry_d > Decimal("0"):
                loss_pct = (
                    (avg_entry_d - active_stop_d) / avg_entry_d
                    if side == "LONG"
                    else (active_stop_d - avg_entry_d) / avg_entry_d
                )
                r612_compliant = loss_pct <= MAX_STOP_LOSS_PCT
            else:
                r612_compliant = resting_ok
        else:
            r612_compliant = False

        rec_stops: dict[str, Any] = {}
        if avg_entry_d > Decimal("0"):
            rec_stops["from_avg_entry"] = _compute_rule_612_stops(avg_entry_d, side)
        if current_px_d > Decimal("0"):
            rec_stops["from_current_price"] = _compute_rule_612_stops(current_px_d, side)

        if cov_matched and cov_row is not None and cov_row.get("mode"):
            raw_cov_mode = str(cov_row["mode"])
            if eff_native_d == Decimal("0") and eff_synth_d == Decimal("0"):
                supervision_mode = (
                    raw_cov_mode
                    if raw_cov_mode.startswith("UNPROTECTED")
                    else "UNPROTECTED:NO_COVERAGE_SHARES"
                )
            else:
                supervision_mode = raw_cov_mode
        elif native_resting_unprotected_d == Decimal("0") and protective_orders:
            supervision_mode = "NATIVE_BROKER_STOP"
        elif native_resting_protected_d > Decimal("0"):
            supervision_mode = "NATIVE_RESTING_PARTIAL"
        else:
            supervision_mode = "UNPROTECTED:NO_SUPERVISOR_COVERAGE"

        if cov_matched and cov_row is not None and cov_row.get("unprotected_reason") is not None:
            unprotected_reason = cov_row.get("unprotected_reason")
        elif unprotected_d > Decimal("0"):
            unprotected_reason = "NO_SUPERVISOR_COVERAGE"
        else:
            unprotected_reason = None

        fault_code = (
            cov_row.get("protection_fault_code") if cov_matched and cov_row is not None else None
        ) or (exec_pos.get("protection_fault_code") if exec_pos is not None else None)
        cov_fault_cnt = (
            cov_row.get("protection_fault_count") if cov_matched and cov_row is not None else None
        )
        raw_fault_cnt = (
            cov_fault_cnt
            if cov_fault_cnt is not None
            else (exec_pos.get("protection_fault_count") if exec_pos is not None else 0)
        )
        fault_count = _safe_int(raw_fault_cnt, 0)

        sanitized_positions.append(
            {
                "symbol": sym,
                "side": side,
                "broker_side": broker_side,
                "qty": _to_qty(qty_abs_d),
                "qty_signed": _to_qty(qty_signed_d),
                "avg_entry_price": float(avg_entry_d),
                "current_price": float(current_px_d),
                "market_value": _to_float(getattr(pos, "market_value", None)),
                "cost_basis": _to_float(getattr(pos, "cost_basis", None)),
                "unrealized_pl": _to_float(getattr(pos, "unrealized_pl", None)),
                "unrealized_plpc": _to_float(getattr(pos, "unrealized_plpc", None)),
                "protected_shares": _to_qty(protected_d),
                "unprotected_shares": _to_qty(unprotected_d),
                "native_resting_protected_shares": _to_qty(native_resting_protected_d),
                "native_resting_unprotected_shares": _to_qty(native_resting_unprotected_d),
                "natively_protected_shares": _to_qty(eff_native_d),
                "synthetically_supervised_shares": _to_qty(eff_synth_d),
                "resting_protective_stop_orders_count": len(protective_orders),
                "extended_hours_protective_stop_shares": _to_qty(ext_protected_d),
                "native_extended_hours_protective_stop_shares": _to_qty(native_ext_protected_d),
                "other_open_exit_orders_count": len(other_exit_orders),
                "existing_stops_rule_612_compliant": r612_compliant,
                "supervision_mode": supervision_mode,
                "unprotected_reason": unprotected_reason,
                "protection_fault_code": str(fault_code) if fault_code is not None else None,
                "protection_fault_count": fault_count,
                "active_stop": _to_float(exec_pos.get("active_stop"))
                if exec_pos is not None
                else None,
                "initial_stop": _to_float(exec_pos.get("initial_stop"))
                if exec_pos is not None
                else None,
                "lock_tier": _safe_int(exec_pos.get("lock_tier"), 0) if exec_pos is not None else 0,
                "peak_favorable_px": _to_float(exec_pos.get("peak_favorable_px"))
                if exec_pos is not None
                else None,
                "fast_sell_armed": bool(exec_pos.get("fast_sell_armed", False))
                if exec_pos is not None
                else False,
                "exit_triggered": bool(exec_pos.get("exit_triggered", False))
                if exec_pos is not None
                else (
                    bool(cov_row.get("exit_in_flight", False))
                    if cov_matched and cov_row is not None
                    else False
                ),
                "execution_mechanism": (
                    str(exec_pos.get("execution_mechanism") or "") or None
                    if exec_pos is not None
                    else None
                ),
                "trailing_schedule": (
                    str(exec_pos.get("trailing_schedule") or "") or None
                    if exec_pos is not None
                    else None
                ),
                "adverse_below_entry_cut_armed": bool(
                    exec_pos.get("adverse_below_entry_cut_armed")
                    or exec_pos.get("adverse_below_entry_armed")
                )
                if exec_pos is not None
                else False,
                "adverse_below_entry_trigger_px": _to_float(
                    exec_pos.get("adverse_below_entry_trigger_px")
                )
                if exec_pos is not None
                else None,
                "effective_non_noise_min_trail_pct": _to_float(
                    exec_pos.get("effective_non_noise_min_trail_pct")
                    if exec_pos.get("effective_non_noise_min_trail_pct") is not None
                    else (
                        exec_pos.get("non_noise_min_trail_pct")
                        if exec_pos.get("non_noise_min_trail_pct") is not None
                        else exec_pos.get("min_trailing_pct")
                    )
                )
                if exec_pos is not None
                else None,
                "rapid_reentry_ready": bool(exec_pos.get("rapid_reentry_ready", False))
                if exec_pos is not None
                else False,
                "reentry_eligible_after_utc": (
                    str(exec_pos.get("reentry_eligible_after_utc"))
                    if exec_pos is not None
                    and isinstance(exec_pos.get("reentry_eligible_after_utc"), str)
                    else None
                ),
                "rule_612_recommended_stops": rec_stops,
            }
        )

    total_unprotected_shares = max(Decimal("0"), total_open_shares - total_protected_shares)
    total_native_resting_unprotected_shares = max(
        Decimal("0"), total_open_shares - total_native_resting_protected_shares
    )
    all_protected = total_unprotected_shares == Decimal("0")
    acct_dict = vars(account) if hasattr(account, "__dict__") else {}
    rate_budget_utilization = _extract_live_rate_budget_utilization(
        cov_doc=cov_doc if cov_fresh else cov_doc,
        exec_doc=exec_doc if exec_fresh else exec_doc,
        broker_ratelimit_headers=broker_ratelimit_headers,
    )
    micro_live_1share = _extract_micro_live_summary(
        cov_doc=cov_doc,
        exec_doc=exec_doc,
    )
    market_scanner_summary = _summarize_movers_for_tier1(manifest_dir)
    compounding_loop_summary = _summarize_compounding_for_tier1(
        manifest_dir,
        now_utc=ref_now,
        compounding_unit_held=compounding_unit_held,
        systemd_unit_dir=systemd_unit_dir,
    )

    return {
        "schema_version": "tier0.live-account-tier1-telemetry.v1",
        "generated_at_utc": ref_now.isoformat(),
        "generated_at_et": now_et.isoformat(),
        "active_session": sess,
        "tier": "TIER_1_READ_ONLY_TELEMETRY",
        "adr_reference": "ADR-0029",
        "venue_profile": engine.LIVE_TIERED_VENUE_ID,
        "fnox_profile": "live",
        "read_only": True,
        "orders_placed": 0,
        "orders_cancelled": 0,
        "orders_replaced": 0,
        "live_execution_enabled": False,
        "tier3_autonomous_entry_enabled": False,
        "risk_kernel_sha256": resolved_risk_sha,
        "risk_bounds": {
            "max_stop_loss_pct": float(MAX_STOP_LOSS_PCT),
            "after_hours_initial_max_loss_pct": float(AFTER_HOURS_MAX_LOSS_PCT),
            "after_hours_order_mode": "STOP_LIMIT",
            "after_hours_limit_collar_bps": float(AFTER_HOURS_COLLAR_BPS),
            "rth_order_mode": "STOP_MARKET",
            "rth_limit_collar_bps": 0.0,
            "daily_drawdown_breaker_pct": float(DAILY_DRAWDOWN_BREAKER_PCT),
            "min_exit_rate_reserve_fraction": float(MIN_EXIT_RATE_RESERVE_FRACTION),
        },
        "forbidden_ports_verified_absent": sorted(engine.FORBIDDEN_LIVE_IBKR_PORTS),
        "account": {
            "status": _enum_str(getattr(account, "status", "")).upper(),
            "currency": str(getattr(account, "currency", "USD")),
            "equity": _to_float(getattr(account, "equity", None)),
            "last_equity": _to_float(getattr(account, "last_equity", None)),
            "buying_power": _to_float(getattr(account, "buying_power", None)),
            "cash": _to_float(getattr(account, "cash", None)),
            "long_market_value": _to_float(getattr(account, "long_market_value", None)),
            "short_market_value": _to_float(getattr(account, "short_market_value", None)),
            "shorting_enabled": bool(getattr(account, "shorting_enabled", False)),
            "pattern_day_trader": bool(acct_dict.get("pattern_day_trader", False)),
            "daytrade_count": int(acct_dict.get("daytrade_count") or 0),
            "trading_blocked": bool(getattr(account, "trading_blocked", False)),
            "account_blocked": bool(getattr(account, "account_blocked", False)),
            "multiplier": str(getattr(account, "multiplier", "")),
        },
        "lossless_coverage_audit": {
            "live_open_positions_count": len(sanitized_positions),
            "live_total_open_shares": _to_qty(total_open_shares),
            "live_protected_shares_count": _to_qty(total_protected_shares),
            "live_unprotected_shares_count": _to_qty(total_unprotected_shares),
            "all_live_shares_protected": all_protected,
            "native_resting_protected_shares": _to_qty(total_native_resting_protected_shares),
            "native_resting_unprotected_shares": _to_qty(total_native_resting_unprotected_shares),
            "natively_protected_shares": _to_qty(total_natively_protected_shares),
            "synthetically_supervised_shares": _to_qty(total_synthetically_supervised_shares),
            "open_orders_count": len(sanitized_orders),
            "open_protective_stop_orders_count": total_protective_orders,
        },
        "live_open_positions_count": len(sanitized_positions),
        "live_total_open_shares": _to_qty(total_open_shares),
        "live_protected_shares_count": _to_qty(total_protected_shares),
        "live_unprotected_shares_count": _to_qty(total_unprotected_shares),
        "all_live_shares_protected": all_protected,
        "native_resting_protected_shares": _to_qty(total_native_resting_protected_shares),
        "native_resting_unprotected_shares": _to_qty(total_native_resting_unprotected_shares),
        "natively_protected_shares": _to_qty(total_natively_protected_shares),
        "synthetically_supervised_shares": _to_qty(total_synthetically_supervised_shares),
        "supervisor_reconciliation": {
            "lossless_coverage_present": cov_doc is not None,
            "lossless_coverage_fresh": cov_fresh,
            "lossless_coverage_complete": bool(
                cov_doc is not None and cov_doc.get("complete") is True
            ),
            "lossless_coverage_age_secs": sup["cov_age_secs"],
            "lossless_coverage_generated_at_utc": (
                cov_doc.get("generated_at_utc") if isinstance(cov_doc, dict) else None
            ),
            "lossless_coverage_session": (
                cov_doc.get("session") if isinstance(cov_doc, dict) else None
            ),
            "execution_status_present": exec_doc is not None,
            "execution_status_fresh": exec_fresh,
            "execution_status_age_secs": sup["exec_age_secs"],
            "execution_status_generated_at_utc": (
                exec_doc.get("generated_at_utc") if isinstance(exec_doc, dict) else None
            ),
            "execution_status": (exec_doc.get("status") if isinstance(exec_doc, dict) else None),
            "reconciled_with_synthetic_coverage": bool(
                cov_fresh and total_synthetically_supervised_shares > Decimal("0")
            ),
        },
        "entry_hold": sup["entry_hold"],
        "rate_budget_utilization": rate_budget_utilization,
        "micro_live_1share": micro_live_1share,
        "market_scanner_summary": market_scanner_summary,
        "compounding_loop_summary": compounding_loop_summary,
        "open_positions": sanitized_positions,
        "open_orders": sanitized_orders,
        "sanitization": {
            "raw_account_numbers_included": False,
            "broker_uuids_included": False,
            "api_keys_or_secrets_included": False,
        },
    }


def build_tier1_telemetry_manifest(manifest_dir: Path) -> dict[str, Any]:
    """Read live account, positions, and open orders read-only and build sanitized telemetry."""
    runner.verify_live_environment()
    live_dir = runner.live_manifest_dir_for(manifest_dir)
    farm = paper_farm.build_live_venue_coordinator(live_dir, autonomous_opt_in=False)
    farm.assert_single_environment()
    (lane,) = farm.lanes.values()
    lane.assert_integrity()
    client = lane.trading_client

    ratelimit_headers: dict[str, str] = {}
    sess_obj = getattr(client, "_session", None)
    hooks = getattr(sess_obj, "hooks", None)
    if isinstance(hooks, dict):

        def _capture_ratelimit(resp: Any, *_args: Any, **_kwargs: Any) -> None:
            hdrs = getattr(resp, "headers", None)
            if hdrs:
                for key in ("X-Ratelimit-Limit", "X-Ratelimit-Remaining", "X-Ratelimit-Reset"):
                    val = hdrs.get(key) or hdrs.get(key.lower())
                    if val is not None:
                        ratelimit_headers[key] = str(val)

        hooks.setdefault("response", []).append(_capture_ratelimit)

    account = client.get_account()
    raw_positions = list(client.get_all_positions() or ())
    raw_orders = list(client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)))

    return build_tier1_telemetry_manifest_from_snapshot(
        account=account,
        raw_positions=raw_positions,
        raw_orders=raw_orders,
        manifest_dir=manifest_dir,
        broker_ratelimit_headers=ratelimit_headers or None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=runner.default_manifest_dir(),
    )
    args = parser.parse_args()
    manifest_dir: Path = args.manifest_dir
    out_path = manifest_dir / "live_account_tier1_telemetry_manifest.json"

    manifest = build_tier1_telemetry_manifest(manifest_dir)
    payload_text = json.dumps(manifest, indent=2) + "\n"
    _assert_sanitized(payload_text)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    print(
        json.dumps(
            {
                "ok": True,
                "generated_at_utc": manifest["generated_at_utc"],
                "active_session": manifest["active_session"],
                "equity": manifest["account"]["equity"],
                "live_open_positions_count": manifest["live_open_positions_count"],
                "live_total_open_shares": manifest["live_total_open_shares"],
                "live_protected_shares_count": manifest["live_protected_shares_count"],
                "live_unprotected_shares_count": manifest["live_unprotected_shares_count"],
                "all_live_shares_protected": manifest["all_live_shares_protected"],
                "read_only": True,
                "orders_placed": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
