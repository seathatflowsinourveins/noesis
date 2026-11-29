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
  ${TIER0_DATA_ROOT:-/mnt/z/sota-data}/manifests/live_account_tier1_telemetry_manifest.json

NEVER submits, replaces, or cancels any order. NEVER writes keys or account IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from decimal import Decimal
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
    '"order_uuid"',
    '"api_key"',
    '"secret_key"',
    '"client_order_id"',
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


def build_tier1_telemetry_manifest(manifest_dir: Path) -> dict[str, Any]:
    """Read live account, positions, and open orders read-only and build sanitized telemetry."""
    runner.verify_live_environment()
    live_dir = runner.live_manifest_dir_for(manifest_dir)
    farm = paper_farm.build_live_venue_coordinator(live_dir, autonomous_opt_in=False)
    farm.assert_single_environment()
    (lane,) = farm.lanes.values()
    lane.assert_integrity()
    client = lane.trading_client

    account = client.get_account()
    raw_positions = list(client.get_all_positions() or ())
    raw_orders = list(client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)))

    now_utc = datetime.now(UTC)
    now_et = now_utc.astimezone(ET_TZ)
    active_session = engine.classify_us_equity_session_et(time.time_ns())
    risk_sha = hashlib.sha256(RISK_KERNEL_PATH.read_bytes()).hexdigest()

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
    total_protective_orders = 0

    for pos in sorted(raw_positions, key=lambda x: str(getattr(x, "symbol", ""))):
        sym = str(getattr(pos, "symbol", ""))
        broker_side = _enum_str(getattr(pos, "side", ""))
        side: Literal["LONG", "SHORT"] = "SHORT" if broker_side == "short" else "LONG"
        qty_signed_d = Decimal(str(getattr(pos, "qty", "0")))
        qty_abs_d = abs(qty_signed_d)
        avg_entry_d = Decimal(str(getattr(pos, "avg_entry_price", "0")))
        current_px_d = Decimal(str(getattr(pos, "current_price", "0")))

        exit_side = "sell" if side == "LONG" else "buy"
        sym_exit_orders = [
            o for o in sanitized_orders if o["symbol"] == sym and o["side"] == exit_side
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
        protected_d = min(qty_abs_d, prot_qty_sum)
        unprotected_d = max(Decimal("0"), qty_abs_d - protected_d)
        ext_protected_d = min(qty_abs_d, ext_prot_qty_sum)

        total_open_shares += qty_abs_d
        total_protected_shares += protected_d
        total_protective_orders += len(protective_orders)

        r612_compliant = bool(protective_orders) and unprotected_d == Decimal("0")
        if r612_compliant and avg_entry_d > Decimal("0"):
            for o in protective_orders:
                sp = o.get("stop_price")
                if sp is None:
                    r612_compliant = False
                    break
                sp_d = Decimal(str(sp))
                loss_pct = (
                    (avg_entry_d - sp_d) / avg_entry_d
                    if side == "LONG"
                    else (sp_d - avg_entry_d) / avg_entry_d
                )
                if loss_pct > MAX_STOP_LOSS_PCT:
                    r612_compliant = False
                    break

        rec_stops: dict[str, Any] = {}
        if avg_entry_d > Decimal("0"):
            rec_stops["from_avg_entry"] = _compute_rule_612_stops(avg_entry_d, side)
        if current_px_d > Decimal("0"):
            rec_stops["from_current_price"] = _compute_rule_612_stops(current_px_d, side)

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
                "resting_protective_stop_orders_count": len(protective_orders),
                "extended_hours_protective_stop_shares": _to_qty(ext_protected_d),
                "other_open_exit_orders_count": len(other_exit_orders),
                "existing_stops_rule_612_compliant": r612_compliant,
                "rule_612_recommended_stops": rec_stops,
            }
        )

    total_unprotected_shares = max(Decimal("0"), total_open_shares - total_protected_shares)
    all_protected = total_unprotected_shares == Decimal("0")
    acct_dict = vars(account) if hasattr(account, "__dict__") else {}

    return {
        "schema_version": "tier0.live-account-tier1-telemetry.v1",
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_et": now_et.isoformat(),
        "active_session": active_session,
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
        "risk_kernel_sha256": risk_sha,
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
            "open_orders_count": len(sanitized_orders),
            "open_protective_stop_orders_count": total_protective_orders,
        },
        "live_open_positions_count": len(sanitized_positions),
        "live_total_open_shares": _to_qty(total_open_shares),
        "live_protected_shares_count": _to_qty(total_protected_shares),
        "live_unprotected_shares_count": _to_qty(total_unprotected_shares),
        "all_live_shares_protected": all_protected,
        "open_positions": sanitized_positions,
        "open_orders": sanitized_orders,
        "sanitization": {
            "raw_account_numbers_included": False,
            "broker_uuids_included": False,
            "api_keys_or_secrets_included": False,
        },
    }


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
