"""Track 2 small-cap shadow eligibility and timestamp guards for TV tickets."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, model_validator

from tier0_sota.provenance import PREWALL_FIT_MAX_DATE, PREWALL_MAX_DATE

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_NY_TZ = ZoneInfo("America/New_York")


def _parse_utc_timestamp(raw: str | datetime, *, field_name: str) -> datetime:
    if isinstance(raw, datetime):
        parsed = raw
    else:
        text = str(raw or "").strip()
        if not text:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 UTC timestamp")
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC: {raw!r}")
    return parsed.astimezone(UTC)


def _finite_decimal(raw: Any) -> Decimal | None:
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float, Decimal)):
        return None
    try:
        value = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    return value if value.is_finite() else None


def _ns_to_exact_utc_datetime(ts_ns: int) -> datetime:
    """Convert integer UTC nanoseconds to exact UTC datetime via floor division."""
    sec, rem_ns = divmod(ts_ns, 1_000_000_000)
    return _EPOCH_UTC + timedelta(seconds=sec, microseconds=rem_ns // 1_000)


def _is_sealed_holdout_dt(ts_utc: datetime) -> bool:
    """Return True if UTC or America/New_York date falls inside 2026-10-02..2026-10-15."""
    utc_dt = ts_utc.astimezone(UTC)
    utc_day = utc_dt.date()
    ny_day = utc_dt.astimezone(_NY_TZ).date()
    return (PREWALL_FIT_MAX_DATE < utc_day <= PREWALL_MAX_DATE) or (
        PREWALL_FIT_MAX_DATE < ny_day <= PREWALL_MAX_DATE
    )


def _reject_sealed_holdout_dt(ts_utc: datetime, *, field_name: str) -> None:
    if ts_utc.tzinfo is None or ts_utc.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware UTC: {ts_utc!r}")
    if _is_sealed_holdout_dt(ts_utc):
        raise ValueError(
            f"Sealed holdout violation on {field_name}: {ts_utc.isoformat()} "
            f"falls inside 2026-10-02..2026-10-15 (UTC or America/New_York)"
        )


def _reject_sealed_holdout_ns(ts_ns: int, *, field_name: str) -> None:
    if isinstance(ts_ns, bool):
        raise ValueError(f"{field_name} must be an integer nanosecond timestamp, not bool")
    ts_dt = _ns_to_exact_utc_datetime(ts_ns)
    if _is_sealed_holdout_dt(ts_dt):
        raise ValueError(
            f"Sealed holdout violation on {field_name}: {ts_ns} ({ts_dt.isoformat()}) "
            f"falls inside 2026-10-02..2026-10-15 (UTC or America/New_York)"
        )


class Track2EarlyIgnitionPolicy(BaseModel):
    """Fail-closed policy for Track-2 (< $10) early-ignition capture & shadow telemetry."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    min_price_usd: Decimal = Decimal("1.00")
    max_price_usd_exclusive: Decimal = Decimal("10.00")
    min_dollar_vol_usd: Decimal = Decimal("2000000")
    min_rvol: Decimal = Decimal("2.0")
    min_abs_move_pct: Decimal = Decimal("3.0")
    max_abs_move_pct_exclusive: Decimal = Decimal("25.0")
    max_spread_bps: Decimal = Decimal("350.0")

    @model_validator(mode="after")
    def _validate_bounds(self) -> Track2EarlyIgnitionPolicy:
        if self.min_price_usd <= Decimal("0") or self.min_price_usd >= self.max_price_usd_exclusive:
            raise ValueError(
                "min_price_usd must satisfy 0 < min_price_usd < max_price_usd_exclusive"
            )
        if self.min_abs_move_pct >= self.max_abs_move_pct_exclusive:
            raise ValueError("min_abs_move_pct must be strictly below max_abs_move_pct_exclusive")
        return self


def _is_track2_early_candidate(row: Mapping[str, Any], policy: Track2EarlyIgnitionPolicy) -> bool:
    """Return True strictly for non-parabolic Track-2 (< $10) early-ignition movers."""
    tier = str(row.get("price_tier") or "").strip().upper()
    px = _finite_decimal(row.get("last_price"))
    if px is None:
        return False
    if not (policy.min_price_usd <= px < policy.max_price_usd_exclusive):
        return False
    if tier and tier != "SMALLCAP_EARLY_1_TO_10":
        return False

    move = _finite_decimal(row.get("daily_change_pct"))
    raw_rvol = row.get("tod_rvol")
    rvol = _finite_decimal(row.get("rvol") if raw_rvol is None else raw_rvol)
    dvol = _finite_decimal(row.get("dollar_vol"))
    spread = _finite_decimal(row.get("spread_bps"))
    return (
        move is not None
        and policy.min_abs_move_pct <= move.copy_abs() < policy.max_abs_move_pct_exclusive
        and rvol is not None
        and rvol >= policy.min_rvol
        and dvol is not None
        and dvol >= policy.min_dollar_vol_usd
        and spread is not None
        and 0 <= spread <= policy.max_spread_bps
    )
