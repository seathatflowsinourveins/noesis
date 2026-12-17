"""Wave 41D Disjoint Live Capture Adapter — Dec 16 Track-2, Causal Quote & Alert-Ledger Fixes.

Closes the three empirical production-capture gaps identified in Wave 40B's read-only
live Dec 16 WSL paper-session audit without colliding with open PRs (#429, #432, #442, #443):

1. **Gap 1 — Track-2 (< $10 Small-Cap) Early-Ignition Capture & Shadow Preset Routing:**
   - Root cause A (`scanner.py`): `top_early_pool[:15]` injected `flagship_early`,
     `sell_early`, and `lc_early` with zero reserved `SMALLCAP_EARLY_1_TO_10` quota.
   - Root cause B (`tickets.py`, contended by open PR#432):
     `SESSION_EARLY_IGNITION_MIN_PRICE = Decimal("10.00")` unconditionally rejected
     every `< $10.00` Track-2 candidate even when `scanner.py` admitted it.
   - Fix: `reserve_track2_early_ignition_slots()` (wired directly into `scanner.py`)
     plus `build_track2_early_ignition_shadow_presets()` (disjoint drop-in adapter for
     `tickets.py` post-PR#432 merge) enforcing `paper_only=True`, `order_eligible=False`,
     `semi_auto_confirmed=False`, and `TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED`.

2. **Gap 2 — Causal Quote Provenance Normalization & Non-Breaking 10-Field W39D Sidecar:**
   - Root cause A (`paper_farm.py`, contended by PR#432/#443): `causal_quote_status` is
     an exception-only column (`MISSING_CAUSAL_QUOTE_AFTER_GRACE` strictly when
     `arrival_price IS NULL`). Dec 16 fills had `100.0%` (`3,425/3,425`) `arrival_price`
     populated, leaving `causal_quote_status` 100% `NULL` with no explicit provenance enum
     and no full NBBO tuple (`nbbo_ts_ns`, `nbbo_bid`, `nbbo_ask`, `nbbo_spread_bps`).
   - Root cause B (`bridge.py`): 30-column `tv_staged_presets.parquet` omits all 10 W39D
     NBBO + midpoint-passive shadow columns.
   - Fix: `normalize_tca_causal_quote_provenance()`, `audit_paper_tca_quote_coverage_duckdb()`,
     and `StagedPresetShadowSidecarStore` (locked-down DuckDB + atomic Polars Parquet sidecar
     + backward-compatible `LEFT JOIN` projection over existing 30-column presets).

3. **Gap 3 — Fail-Closed WSL 24x5 Alert-Ledger Durability & Regression Guard:**
   - Root cause (`scripts/run_wsl_24x5_daemon.py` on WSL): WSL `~/noesis` was reset on
     `2026-12-15T21:45Z` to `e9ae2fb1` (`#390`), predating `PR #398` (`AppendOnlyAlertLedger`).
     The 60s systemd timer kept publishing `wsl_24x5_daemon_manifest.json` without
     `alert_ledger_summary`, silently freezing `wsl_24x5_alert_ledger.sqlite3` with 0 Dec 16 rows.
   - Fix: `audit_wsl_24x5_alert_ledger_durability()` read-only fail-closed detector catching
     pre-#398 daemon regressions, silent ledger freezes/lag, orphan table drift, and sealed
     Oct 2-15 holdout contamination.

Safety Invariants:
- Pure upstream stack only (`pydantic`, `polars`, `duckdb`, stdlib `sqlite3`/`decimal`/`hashlib`).
- Strictly `paper_only=True`, `live_execution_enabled=False`, `order_eligible=False`,
  `semi_auto_confirmed=False`, `mac_broker_ports=0`.
- Sealed holdout (`2026-10-02T00:00:00Z..2026-10-15T23:59:59.999999Z`) unconditionally blocked.
- Immutable `src/tier0_sota/risk.py` SHA-256 verified fail-closed without modifying it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "tier0.w41-dec16-live-capture-adapter.v1"
EXPECTED_RISK_KERNEL_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_NY_TZ = ZoneInfo("America/New_York")
SEALED_HOLDOUT_START_DATE = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE = date(2026, 10, 15)
SEALED_HOLDOUT_START_UTC = datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC)
SEALED_HOLDOUT_END_UTC = datetime(2026, 10, 15, 23, 59, 59, 999999, tzinfo=UTC)
MAX_CLOCK_SKEW_FUTURE_LAG_SEC = -60.0

TRACK1_PASSIVE_BLOCKED_STATUS = "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
TRACK2_SHADOW_ELIGIBLE_STATUS = "TRACK2_EARLY_IGNITION_SHADOW_ADMITTED"
MISSING_CAUSAL_QUOTE_AFTER_GRACE = "MISSING_CAUSAL_QUOTE_AFTER_GRACE"

W39D_REQUIRED_SHADOW_COLUMNS: tuple[str, ...] = (
    "nbbo_ts_ns",
    "nbbo_bid",
    "nbbo_ask",
    "nbbo_spread_bps",
    "track",
    "limit_price",
    "strict_through_filled",
    "at_or_through_filled",
    "queue_priority_fill_delta",
    "effective_rt_cost_bps",
)

_DUCKDB_SESSION_LOCKDOWN_STMTS: tuple[str, ...] = (
    "SET enable_external_access = false",
    "SET enable_object_cache = false",
    "SET lock_configuration = true",
)

_SIDECAR_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS tv_staged_presets_shadow_telemetry (
    alert_id VARCHAR PRIMARY KEY,
    symbol VARCHAR NOT NULL,
    staged_at_utc VARCHAR NOT NULL,
    nbbo_ts_ns BIGINT NOT NULL,
    nbbo_bid DOUBLE NOT NULL,
    nbbo_ask DOUBLE NOT NULL,
    nbbo_spread_bps DOUBLE NOT NULL,
    track VARCHAR NOT NULL,
    limit_price DOUBLE,
    strict_through_filled BOOLEAN NOT NULL,
    at_or_through_filled BOOLEAN NOT NULL,
    queue_priority_fill_delta DOUBLE NOT NULL,
    effective_rt_cost_bps DOUBLE,
    shadow_policy_status VARCHAR NOT NULL,
    paper_only BOOLEAN NOT NULL,
    live_execution_enabled BOOLEAN NOT NULL,
    order_eligible BOOLEAN NOT NULL,
    semi_auto_confirmed BOOLEAN NOT NULL,
    mac_broker_ports INTEGER NOT NULL,
    risk_kernel_sha256 VARCHAR NOT NULL
)
"""

_SIDECAR_UPSERT_SQL = """
INSERT OR REPLACE INTO tv_staged_presets_shadow_telemetry (
    alert_id,
    symbol,
    staged_at_utc,
    nbbo_ts_ns,
    nbbo_bid,
    nbbo_ask,
    nbbo_spread_bps,
    track,
    limit_price,
    strict_through_filled,
    at_or_through_filled,
    queue_priority_fill_delta,
    effective_rt_cost_bps,
    shadow_policy_status,
    paper_only,
    live_execution_enabled,
    order_eligible,
    semi_auto_confirmed,
    mac_broker_ports,
    risk_kernel_sha256
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify immutable src/tier0_sota/risk.py SHA-256 fail-closed."""
    resolved = (
        risk_path if risk_path is not None else Path(__file__).resolve().parents[1] / "risk.py"
    )
    if not resolved.is_file():
        raise FileNotFoundError(f"Immutable risk kernel not found at {resolved}")
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_KERNEL_SHA256:
        raise RuntimeError(
            f"Immutable risk.py SHA-256 drift detected: {digest} != {EXPECTED_RISK_KERNEL_SHA256}"
        )
    return digest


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


def _parse_exact_positive_decimal(raw: Any) -> Decimal | None:
    """Parse a finite positive numeric value into exact Decimal without rounding across tiers."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        if isinstance(raw, Decimal):
            val = raw
        elif isinstance(raw, int):
            val = Decimal(raw)
        elif isinstance(raw, str):
            text = raw.strip()
            if not text:
                return None
            val = Decimal(text)
        elif isinstance(raw, float):
            if not math.isfinite(raw):
                return None
            val = Decimal(str(raw))
        else:
            return None
    except (InvalidOperation, ValueError):
        return None
    if not val.is_finite() or val <= Decimal("0"):
        return None
    return val


def _parse_finite_float(val: Any) -> float | None:
    """Safely parse a finite numeric value while strictly rejecting booleans."""
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _datetime_to_exact_utc_ns(ts_utc: datetime) -> int:
    """Convert aware datetime to exact integer UTC nanoseconds (zero IEEE-754 float53 drift)."""
    delta = ts_utc.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _ns_to_exact_utc_datetime(ts_ns: int) -> datetime:
    """Convert integer UTC nanoseconds to exact UTC datetime via floor division."""
    sec, rem_ns = divmod(ts_ns, 1_000_000_000)
    return _EPOCH_UTC + timedelta(seconds=sec, microseconds=rem_ns // 1_000)


def _is_sealed_holdout_dt(ts_utc: datetime) -> bool:
    """Return True if UTC or America/New_York date falls inside 2026-10-02..2026-10-15."""
    utc_dt = ts_utc.astimezone(UTC)
    utc_day = utc_dt.date()
    ny_day = utc_dt.astimezone(_NY_TZ).date()
    return (SEALED_HOLDOUT_START_DATE <= utc_day <= SEALED_HOLDOUT_END_DATE) or (
        SEALED_HOLDOUT_START_DATE <= ny_day <= SEALED_HOLDOUT_END_DATE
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


# ---------------------------------------------------------------------------
# Component 1: Track-2 (< $10 Small-Cap) Early-Ignition Quota & Shadow Presets
# ---------------------------------------------------------------------------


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
    reserved_top_early_slots: int = Field(default=3, ge=1, le=6)
    max_pool_size: int = Field(default=15, ge=5, le=50)
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    mac_broker_ports: Literal[0] = 0

    @model_validator(mode="after")
    def _validate_bounds(self) -> Track2EarlyIgnitionPolicy:
        if self.min_price_usd <= Decimal("0") or self.min_price_usd >= self.max_price_usd_exclusive:
            raise ValueError(
                "min_price_usd must satisfy 0 < min_price_usd < max_price_usd_exclusive"
            )
        if self.min_abs_move_pct >= self.max_abs_move_pct_exclusive:
            raise ValueError("min_abs_move_pct must be strictly below max_abs_move_pct_exclusive")
        return self


class Track2EarlyIgnitionShadowPreset(BaseModel):
    """Non-executable shadow preset for Track-2 (< $10) early-ignition movers."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    alert_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    session: str
    price_tier: Literal["SMALLCAP_EARLY_1_TO_10"] = "SMALLCAP_EARLY_1_TO_10"
    track: Literal["TRACK2_SMALLCAP_EARLY_EXTREME"] = "TRACK2_SMALLCAP_EARLY_EXTREME"
    source: Literal["scanner_early_ignition_track2_shadow"] = "scanner_early_ignition_track2_shadow"
    trigger_price: Decimal
    daily_change_pct: Decimal
    rvol: Decimal
    dollar_vol: Decimal
    spread_bps: Decimal
    staged_at_utc: str
    shadow_policy_status: Literal["TRACK2_EARLY_IGNITION_SHADOW_ADMITTED"] = (
        TRACK2_SHADOW_ELIGIBLE_STATUS
    )
    passive_shadow_strategy: Literal["E2_MID_15S_B0"] = "E2_MID_15S_B0"
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    mac_broker_ports: Literal[0] = 0


def _is_track2_early_candidate(row: Mapping[str, Any], policy: Track2EarlyIgnitionPolicy) -> bool:
    """Return True strictly for non-parabolic Track-2 (< $10) early-ignition movers."""
    tier = str(row.get("price_tier") or "").strip().upper()
    px = _parse_exact_positive_decimal(row.get("last_price"))
    if px is None:
        return False
    if not (policy.min_price_usd <= px < policy.max_price_usd_exclusive):
        return False
    if tier and tier != "SMALLCAP_EARLY_1_TO_10":
        return False

    mv_f = _parse_finite_float(row.get("daily_change_pct"))
    raw_rvol = row.get("tod_rvol") if row.get("tod_rvol") is not None else row.get("rvol")
    rvol_f = _parse_finite_float(raw_rvol)
    dvol_f = _parse_finite_float(row.get("dollar_vol"))
    spread_f = _parse_finite_float(row.get("spread_bps"))
    if mv_f is None or rvol_f is None or dvol_f is None or spread_f is None:
        return False

    abs_mv = Decimal(str(round(abs(mv_f), 6)))
    rvol = Decimal(str(round(rvol_f, 6)))
    dvol = Decimal(str(round(dvol_f, 2)))
    spread = Decimal(str(round(spread_f, 4)))
    if not (policy.min_abs_move_pct <= abs_mv < policy.max_abs_move_pct_exclusive):
        return False
    if rvol < policy.min_rvol or dvol < policy.min_dollar_vol_usd:
        return False
    return Decimal("0") <= spread <= policy.max_spread_bps


def _early_sort_key(row: Mapping[str, Any]) -> tuple[float, float, str]:
    score = _parse_finite_float(row.get("early_stage_score")) or 0.0
    raw_rvol = row.get("tod_rvol") if row.get("tod_rvol") is not None else row.get("rvol")
    rvol = _parse_finite_float(raw_rvol) or 0.0
    return (-score, -rvol, str(row.get("symbol") or ""))


def reserve_track2_early_ignition_slots(
    early_candidates: Sequence[Mapping[str, Any]],
    current_top_pool: Sequence[Mapping[str, Any]],
    *,
    policy: Track2EarlyIgnitionPolicy | None = None,
) -> list[dict[str, Any]]:
    """Reserve Track-2 (< $10) early-ignition slots without displacing high-score leaders.

    Designed for direct invocation inside `scanner.py` right after `top_early_pool` selection:
    - Never introduces parabolic (`>= 25%`) or wide-spread (`> max_spread_bps`) chases.
    - Preserves `len(result) <= policy.max_pool_size` and exact deterministic sort order.
    - Only injects Track-2 symbols when fewer than `policy.reserved_top_early_slots` are
      already present in `current_top_pool` and qualifying Track-2 candidates exist in
      `early_candidates`.
    """
    eff_policy = policy if policy is not None else Track2EarlyIgnitionPolicy()
    pool = [dict(r) for r in current_top_pool[: eff_policy.max_pool_size]]
    if len(early_candidates) <= eff_policy.max_pool_size:
        return pool

    already_track2 = sum(1 for r in pool if _is_track2_early_candidate(r, eff_policy))
    needed = max(0, eff_policy.reserved_top_early_slots - already_track2)
    if needed == 0:
        return pool

    seen_syms = {str(r.get("symbol") or "").strip().upper() for r in pool}
    extra_track2 = [
        dict(r)
        for r in early_candidates
        if str(r.get("symbol") or "").strip().upper() not in seen_syms
        and _is_track2_early_candidate(r, eff_policy)
    ]
    extra_track2.sort(key=_early_sort_key)
    inject = extra_track2[:needed]
    if not inject:
        return pool

    # Replace lowest-ranked non-Track-2 tail entries so existing Track-2 & top leaders stay intact.
    non_t2_indices = [
        idx for idx, r in enumerate(pool) if not _is_track2_early_candidate(r, eff_policy)
    ]
    replace_slots = non_t2_indices[-len(inject) :] if non_t2_indices else []
    if len(replace_slots) < len(inject):
        inject = inject[: len(replace_slots)]
    for slot_idx, cand in zip(replace_slots, inject, strict=True):
        pool[slot_idx] = cand

    pool.sort(key=_early_sort_key)
    return pool[: eff_policy.max_pool_size]


def build_track2_early_ignition_shadow_presets(
    early_stage_movers: Sequence[Mapping[str, Any]],
    *,
    staged_at_utc: str | datetime,
    policy: Track2EarlyIgnitionPolicy | None = None,
) -> tuple[list[Track2EarlyIgnitionShadowPreset], dict[str, int]]:
    """Build non-executable Track-2 (< $10) shadow presets from `early_stage_ignition_movers`.

    Provides a clean disjoint companion to `tickets.py` (`SESSION_EARLY_IGNITION_MIN_PRICE=10.00`)
    so Track-2 small caps flow into shadow telemetry while Track-1 symbols remain strictly
    blocked from passive midpoint shadow mode (`TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED`).
    """
    eff_policy = policy if policy is not None else Track2EarlyIgnitionPolicy()
    ts_utc = _parse_utc_timestamp(staged_at_utc, field_name="staged_at_utc")
    _reject_sealed_holdout_dt(ts_utc, field_name="staged_at_utc")
    ts_iso = ts_utc.isoformat()

    presets: list[Track2EarlyIgnitionShadowPreset] = []
    stats = {
        "input_rows": len(early_stage_movers),
        "admitted_track2_shadow": 0,
        "skipped_track1_ge10_aggressive_only": 0,
        "rejected_policy_filter": 0,
    }
    seen: set[str] = set()
    for row in early_stage_movers:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym or sym in seen:
            continue
        px_f = _parse_finite_float(row.get("last_price"))
        if px_f is not None and px_f >= float(eff_policy.max_price_usd_exclusive):
            stats["skipped_track1_ge10_aggressive_only"] += 1
            continue
        if not _is_track2_early_candidate(row, eff_policy):
            stats["rejected_policy_filter"] += 1
            continue
        seen.add(sym)
        side_raw = str(row.get("side") or "BUY").strip().upper()
        side: Literal["BUY", "SELL"] = "SELL" if side_raw == "SELL" else "BUY"
        sess = str(row.get("session") or "RTH").strip().upper()
        px_val = _parse_finite_float(row.get("last_price"))
        mv_val = _parse_finite_float(row.get("daily_change_pct"))
        raw_rvol = row.get("tod_rvol") if row.get("tod_rvol") is not None else row.get("rvol")
        rvol_val = _parse_finite_float(raw_rvol)
        dvol_val = _parse_finite_float(row.get("dollar_vol"))
        spread_val = _parse_finite_float(row.get("spread_bps"))
        if (
            px_val is None
            or mv_val is None
            or rvol_val is None
            or dvol_val is None
            or spread_val is None
        ):
            continue
        px = Decimal(str(round(px_val, 4)))
        mv = Decimal(str(round(mv_val, 4)))
        rvol = Decimal(str(round(rvol_val, 4)))
        dvol = Decimal(str(round(dvol_val, 2)))
        spread = Decimal(str(round(spread_val, 4)))
        aid = hashlib.sha256(f"w41d_t2_shadow|{sym}|{side}|{sess}|{ts_iso}".encode()).hexdigest()[
            :16
        ]
        presets.append(
            Track2EarlyIgnitionShadowPreset(
                alert_id=aid,
                symbol=sym,
                side=side,
                session=sess,
                trigger_price=px,
                daily_change_pct=mv,
                rvol=rvol,
                dollar_vol=dvol,
                spread_bps=spread,
                staged_at_utc=ts_iso,
            )
        )
        stats["admitted_track2_shadow"] += 1
    return presets, stats


# ---------------------------------------------------------------------------
# Component 2: Causal Quote Provenance Normalizer & W39D 10-Field Sidecar Store
# ---------------------------------------------------------------------------

CausalQuoteProvenance = Literal[
    "CAUSAL_ARRIVAL_QUOTE_PRESENT",
    "MISSING_CAUSAL_QUOTE_AFTER_GRACE",
    "CONTRACT_VIOLATION_FAIL_CLOSED",
]


class TcaQuoteCoverageSummary(BaseModel):
    """Normalized read-only audit of `paper_tca_fills` causal quote provenance."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    total_fills: int = Field(ge=0)
    causal_arrival_quote_present: int = Field(ge=0)
    missing_causal_quote_after_grace: int = Field(ge=0)
    contract_violations: int = Field(ge=0)
    horizon_price_present: int = Field(ge=0)
    markout_60s_present: int = Field(ge=0)
    arrival_coverage_pct: float = Field(ge=0.0, le=100.0)
    paper_only: Literal[True] = True
    order_eligible: Literal[False] = False


def normalize_tca_causal_quote_provenance(
    *,
    arrival_price: Decimal | float | None,
    causal_quote_status: str | None,
) -> CausalQuoteProvenance:
    """Normalize `paper_farm.py:L1079` mutual-exclusion contract into an explicit provenance enum.

    Contract in `src/tier0_sota/live/paper_farm.py`:
    - `arrival_price IS NOT NULL` AND `causal_quote_status IS NULL` -> healthy causal arrival quote.
    - `arrival_price IS NULL` AND `causal_quote_status == MISSING_CAUSAL_QUOTE_AFTER_GRACE` ->
      explicitly classified missing-quote fallback.
    - Both non-null or both null -> fail-closed `CONTRACT_VIOLATION_FAIL_CLOSED`.
    """
    status_norm = (causal_quote_status or "").strip() or None
    if isinstance(arrival_price, bool):
        return "CONTRACT_VIOLATION_FAIL_CLOSED"
    parsed_arrival = _parse_finite_float(arrival_price)
    if arrival_price is not None and (parsed_arrival is None or parsed_arrival <= 0.0):
        return "CONTRACT_VIOLATION_FAIL_CLOSED"
    has_arrival = parsed_arrival is not None and parsed_arrival > 0.0
    if has_arrival and status_norm is None:
        return "CAUSAL_ARRIVAL_QUOTE_PRESENT"
    if not has_arrival and status_norm == MISSING_CAUSAL_QUOTE_AFTER_GRACE:
        return "MISSING_CAUSAL_QUOTE_AFTER_GRACE"
    return "CONTRACT_VIOLATION_FAIL_CLOSED"


def audit_paper_tca_quote_coverage_duckdb(
    duckdb_path: Path,
    *,
    date_prefix_utc: str | None = None,
) -> TcaQuoteCoverageSummary:
    """Read-only DuckDB audit of `paper_tca_fills` arrival quote provenance."""
    if not duckdb_path.is_file():
        raise FileNotFoundError(f"Paper lane DuckDB not found: {duckdb_path}")
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        for stmt in _DUCKDB_SESSION_LOCKDOWN_STMTS:
            con.execute(stmt)
        if date_prefix_utc:
            rows = con.execute(
                "SELECT arrival_price, causal_quote_status, horizon_price, markout_60s_bps "
                "FROM paper_tca_fills WHERE CAST(ts_utc AS VARCHAR) LIKE ?",
                [f"{date_prefix_utc}%"],
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT arrival_price, causal_quote_status, horizon_price, markout_60s_bps "
                "FROM paper_tca_fills"
            ).fetchall()
    finally:
        con.close()

    present = 0
    missing_grace = 0
    violations = 0
    horizon_cnt = 0
    markout_cnt = 0
    for arr_px, cqs, hor_px, m60 in rows:
        prov = normalize_tca_causal_quote_provenance(arrival_price=arr_px, causal_quote_status=cqs)
        if prov == "CAUSAL_ARRIVAL_QUOTE_PRESENT":
            present += 1
        elif prov == "MISSING_CAUSAL_QUOTE_AFTER_GRACE":
            missing_grace += 1
        else:
            violations += 1
        if hor_px is not None:
            horizon_cnt += 1
        if m60 is not None:
            markout_cnt += 1
    total = len(rows)
    cov_pct = round((present / total) * 100.0, 2) if total > 0 else 0.0
    return TcaQuoteCoverageSummary(
        total_fills=total,
        causal_arrival_quote_present=present,
        missing_causal_quote_after_grace=missing_grace,
        contract_violations=violations,
        horizon_price_present=horizon_cnt,
        markout_60s_present=markout_cnt,
        arrival_coverage_pct=cov_pct,
    )


class StagedPresetShadowTelemetryRecord(BaseModel):
    """Non-breaking 10-field W39D causal NBBO + midpoint-passive shadow sidecar record."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    alert_id: str = Field(min_length=4, max_length=128)
    symbol: str = Field(min_length=1, max_length=16)
    staged_at_utc: str
    nbbo_ts_ns: int = Field(gt=0)
    nbbo_bid: float = Field(gt=0.0)
    nbbo_ask: float = Field(gt=0.0)
    nbbo_spread_bps: float = Field(ge=0.0)
    track: Literal["TRACK1_TECH_MID_LARGE", "TRACK2_SMALLCAP_EARLY_EXTREME"]
    limit_price: float | None = None
    strict_through_filled: bool = False
    at_or_through_filled: bool = False
    queue_priority_fill_delta: float = 0.0
    effective_rt_cost_bps: float | None = None
    shadow_policy_status: Literal[
        "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED",
        "TRACK2_SHADOW_EVALUATED",
    ]
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    mac_broker_ports: Literal[0] = 0
    risk_kernel_sha256: str = EXPECTED_RISK_KERNEL_SHA256

    @field_validator("symbol")
    @classmethod
    def _upper_symbol(cls, v: str) -> str:
        s = v.strip().upper()
        if not s:
            raise ValueError("symbol must be non-empty")
        return s

    @field_validator("risk_kernel_sha256")
    @classmethod
    def _check_risk_sha(cls, v: str) -> str:
        if v != EXPECTED_RISK_KERNEL_SHA256:
            raise ValueError("risk_kernel_sha256 mismatch against immutable risk.py")
        return v

    @model_validator(mode="after")
    def _validate_causality_and_track_policy(self) -> StagedPresetShadowTelemetryRecord:
        staged_dt = _parse_utc_timestamp(self.staged_at_utc, field_name="staged_at_utc")
        _reject_sealed_holdout_dt(staged_dt, field_name="staged_at_utc")
        _reject_sealed_holdout_ns(self.nbbo_ts_ns, field_name="nbbo_ts_ns")
        staged_ns = _datetime_to_exact_utc_ns(staged_dt)
        if self.nbbo_ts_ns >= staged_ns:
            raise ValueError(
                f"Lookahead NBBO rejected: nbbo_ts_ns ({self.nbbo_ts_ns}) "
                f">= staged_ns ({staged_ns})"
            )
        if not (
            math.isfinite(self.nbbo_bid)
            and math.isfinite(self.nbbo_ask)
            and math.isfinite(self.nbbo_spread_bps)
            and math.isfinite(self.queue_priority_fill_delta)
        ):
            raise ValueError(
                "NBBO prices, spread_bps, and queue_priority_fill_delta must be finite"
            )
        if self.effective_rt_cost_bps is not None and not math.isfinite(self.effective_rt_cost_bps):
            raise ValueError("effective_rt_cost_bps must be finite when provided")
        if self.strict_through_filled and not self.at_or_through_filled:
            raise ValueError(
                "Impossible fill state: strict_through_filled=True requires "
                "at_or_through_filled=True"
            )
        if self.nbbo_bid >= self.nbbo_ask:
            raise ValueError(
                f"Invalid NBBO book: nbbo_bid ({self.nbbo_bid}) >= nbbo_ask ({self.nbbo_ask})"
            )
        mid = 0.5 * (self.nbbo_bid + self.nbbo_ask)
        expected_spread_bps = ((self.nbbo_ask - self.nbbo_bid) / mid) * 10_000.0
        if abs(self.nbbo_spread_bps - expected_spread_bps) > 0.25:
            raise ValueError(
                f"nbbo_spread_bps ({self.nbbo_spread_bps:.4f}) inconsistent with NBBO "
                f"({expected_spread_bps:.4f} bps)"
            )
        if self.track == "TRACK1_TECH_MID_LARGE":
            if self.shadow_policy_status != TRACK1_PASSIVE_BLOCKED_STATUS:
                raise ValueError(
                    "Track 1 must fail-closed with TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
                )
            if (
                self.strict_through_filled
                or self.at_or_through_filled
                or self.limit_price is not None
                or self.effective_rt_cost_bps is not None
                or self.queue_priority_fill_delta != 0.0
            ):
                raise ValueError("Track 1 passive limit/fill/cost telemetry is strictly forbidden")
        else:
            if self.shadow_policy_status != "TRACK2_SHADOW_EVALUATED":
                raise ValueError("Track 2 shadow record must have TRACK2_SHADOW_EVALUATED status")
            if (
                self.limit_price is None
                or not math.isfinite(self.limit_price)
                or self.limit_price <= 0.0
            ):
                raise ValueError("Track 2 shadow record requires a finite positive limit_price")
        return self


class StagedPresetShadowSidecarStore:
    """Locked-down DuckDB + atomic Polars Parquet sidecar for 10 W39D telemetry columns.

    Preserves 100% backward compatibility with existing 30-column `tv_staged_presets.parquet`
    consumers while exposing a clean `LEFT JOIN` projection carrying all 10 W39D fields.
    """

    def __init__(self, duckdb_path: Path) -> None:
        self._duckdb_path = Path(duckdb_path)
        self._parquet_path = self._duckdb_path.with_name(
            "tv_staged_presets_shadow_telemetry.parquet"
        )

    @property
    def duckdb_path(self) -> Path:
        return self._duckdb_path

    @property
    def parquet_path(self) -> Path:
        return self._parquet_path

    def append_records(self, records: Sequence[StagedPresetShadowTelemetryRecord]) -> int:
        """Persist validated sidecar records in locked-down DuckDB and emit atomic Parquet."""
        if not records:
            return 0
        verify_risk_kernel_sha256()
        self._duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            (
                r.alert_id,
                r.symbol,
                r.staged_at_utc,
                r.nbbo_ts_ns,
                r.nbbo_bid,
                r.nbbo_ask,
                r.nbbo_spread_bps,
                r.track,
                r.limit_price,
                r.strict_through_filled,
                r.at_or_through_filled,
                r.queue_priority_fill_delta,
                r.effective_rt_cost_bps,
                r.shadow_policy_status,
                r.paper_only,
                r.live_execution_enabled,
                r.order_eligible,
                r.semi_auto_confirmed,
                r.mac_broker_ports,
                r.risk_kernel_sha256,
            )
            for r in records
        ]
        con = duckdb.connect(str(self._duckdb_path))
        try:
            for stmt in _DUCKDB_SESSION_LOCKDOWN_STMTS:
                con.execute(stmt)
            con.execute(_SIDECAR_TABLE_SQL)
            con.execute("BEGIN TRANSACTION")
            try:
                con.executemany(_SIDECAR_UPSERT_SQL, rows)
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            cur = con.execute(
                "SELECT * FROM tv_staged_presets_shadow_telemetry ORDER BY staged_at_utc, alert_id"
            )
            col_names = [str(col[0]) for col in (cur.description or ())]
            df = pl.DataFrame(cur.fetchall(), schema=col_names, orient="row")
        finally:
            con.close()

        with TemporaryDirectory(dir=self._duckdb_path.parent, prefix="tv_staged_shadow.tmp.") as td:
            tmp_pq = Path(td) / self._parquet_path.name
            df.write_parquet(tmp_pq)
            os.replace(tmp_pq, self._parquet_path)
        return len(rows)

    def read_as_polars(self) -> pl.DataFrame:
        """Read sidecar telemetry from locked-down read-only DuckDB."""
        if not self._duckdb_path.is_file():
            raise FileNotFoundError(f"Shadow sidecar DuckDB not found: {self._duckdb_path}")
        con = duckdb.connect(str(self._duckdb_path), read_only=True)
        try:
            for stmt in _DUCKDB_SESSION_LOCKDOWN_STMTS:
                con.execute(stmt)
            cur = con.execute(
                "SELECT * FROM tv_staged_presets_shadow_telemetry ORDER BY staged_at_utc, alert_id"
            )
            col_names = [str(col[0]) for col in (cur.description or ())]
            return pl.DataFrame(cur.fetchall(), schema=col_names, orient="row")
        finally:
            con.close()

    def join_with_staged_presets_parquet(self, staged_presets_parquet: Path) -> pl.DataFrame:
        """Backward-compatible LEFT JOIN attaching all 10 W39D fields onto 30-col staged presets."""
        base_df = pl.read_parquet(staged_presets_parquet)
        if "alert_id" not in base_df.columns:
            raise ValueError("staged_presets_parquet missing required join key 'alert_id'")
        sidecar_df = self.read_as_polars().select(
            ["alert_id", *W39D_REQUIRED_SHADOW_COLUMNS, "shadow_policy_status"]
        )
        return base_df.join(sidecar_df, on="alert_id", how="left")


# ---------------------------------------------------------------------------
# Component 3: Fail-Closed WSL 24x5 Alert-Ledger Durability & Regression Guard
# ---------------------------------------------------------------------------

LedgerDurabilityStatus = Literal[
    "LEDGER_DURABLE_OK",
    "LEDGER_FROZEN_CODE_REGRESSION_PRE_398",
    "LEDGER_STALE_LAG_EXCEEDED",
    "LEDGER_INTEGRITY_ERROR",
]


class AlertLedgerDurabilityReport(BaseModel):
    """Fail-closed durability & regression report for `wsl_24x5_alert_ledger.sqlite3`."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    status: LedgerDurabilityStatus
    manifest_generated_at_utc: str
    manifest_has_alert_ledger_summary: bool
    manifest_uses_legacy_case_id: bool
    ledger_alerts_count: int = Field(ge=0)
    ledger_queue_count: int = Field(ge=0)
    ledger_outcomes_count: int = Field(ge=0)
    ledger_max_alert_ts_utc: str | None
    ledger_lag_seconds: float | None
    max_allowed_lag_seconds: float = Field(gt=0.0)
    holdout_contamination_count: int = Field(ge=0)
    reasons: tuple[str, ...]
    remediation: str
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False


def _is_legacy_pre398_case_id(case_id: str) -> bool:
    """Detect pre-#398 sequential case_id format (`wsl717_prospective_paper_AMD_0`)."""
    parts = str(case_id or "").strip().split("_")
    # PR #398 embeds feed + UTC stamp + SHA digest (`..._alpaca_sip_SYM_20261215T214600Z_<hex>`).
    if len(parts) < 5:
        return True
    tail = parts[-1]
    return tail.isdigit() and len(tail) <= 4


def audit_wsl_24x5_alert_ledger_durability(
    *,
    manifest_path: Path,
    ledger_sqlite_path: Path,
    max_allowed_lag_seconds: float = 900.0,
) -> AlertLedgerDurabilityReport:
    """Strictly read-only fail-closed durability audit of `wsl_24x5_alert_ledger.sqlite3`.

    Detects the exact Dec 16 WSL silent-freeze failure mode where `tier0-wsl-24x5-daemon.service`
    continued publishing `wsl_24x5_daemon_manifest.json` from pre-#398 commit `e9ae2fb1` while
    `wsl_24x5_alert_ledger.sqlite3` froze at `2026-12-15T21:47:00+00:00`.
    """
    if (
        isinstance(max_allowed_lag_seconds, bool)
        or max_allowed_lag_seconds <= 0.0
        or not math.isfinite(max_allowed_lag_seconds)
    ):
        raise ValueError("max_allowed_lag_seconds must be a finite positive non-bool number")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Daemon manifest not found: {manifest_path}")
    if not ledger_sqlite_path.is_file():
        raise FileNotFoundError(f"Alert ledger SQLite DB not found: {ledger_sqlite_path}")

    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    gen_dt = _parse_utc_timestamp(
        manifest_doc.get("generated_at_utc"), field_name="manifest.generated_at_utc"
    )
    has_summary = isinstance(manifest_doc.get("alert_ledger_summary"), Mapping)
    sample_alerts = manifest_doc.get("sample_alerts") or []
    legacy_cid = any(
        _is_legacy_pre398_case_id(str(a.get("case_id") or ""))
        for a in sample_alerts
        if isinstance(a, Mapping)
    )

    con = sqlite3.connect(f"file:{ledger_sqlite_path.resolve()}?mode=ro", uri=True)
    try:
        tables = {
            str(r[0])
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        required_tables = {"alerts", "alert_grading_queue", "alert_horizon_outcomes"}
        if not required_tables.issubset(tables):
            missing = sorted(required_tables - tables)
            return AlertLedgerDurabilityReport(
                status="LEDGER_INTEGRITY_ERROR",
                manifest_generated_at_utc=gen_dt.isoformat(),
                manifest_has_alert_ledger_summary=has_summary,
                manifest_uses_legacy_case_id=legacy_cid,
                ledger_alerts_count=0,
                ledger_queue_count=0,
                ledger_outcomes_count=0,
                ledger_max_alert_ts_utc=None,
                ledger_lag_seconds=None,
                max_allowed_lag_seconds=max_allowed_lag_seconds,
                holdout_contamination_count=0,
                reasons=(f"MISSING_REQUIRED_SQLITE_TABLES:{','.join(missing)}",),
                remediation=(
                    "Re-initialize isolated alert ledger via PR #398+ AppendOnlyAlertLedger."
                ),
            )

        alerts_cnt = int(con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
        queue_cnt = int(con.execute("SELECT COUNT(*) FROM alert_grading_queue").fetchone()[0])
        outcomes_cnt = int(con.execute("SELECT COUNT(*) FROM alert_horizon_outcomes").fetchone()[0])
        all_queue_ts_rows = con.execute("SELECT alert_ts_utc FROM alert_grading_queue").fetchall()
        alerts_cols = {str(r[1]) for r in con.execute("PRAGMA table_info(alerts)").fetchall()}
        all_emitted_ts_rows = (
            con.execute("SELECT emitted_at_utc FROM alerts").fetchall()
            if "emitted_at_utc" in alerts_cols
            else []
        )
    finally:
        con.close()

    holdout_hits = 0
    corrupt_ts_hits = 0
    parsed_queue_ts: list[datetime] = []
    for (raw_ts,) in all_queue_ts_rows:
        if raw_ts is None:
            continue
        try:
            parsed_ts = _parse_utc_timestamp(
                str(raw_ts), field_name="alert_grading_queue.alert_ts_utc"
            )
        except (TypeError, ValueError):
            corrupt_ts_hits += 1
            continue
        parsed_queue_ts.append(parsed_ts)
        if _is_sealed_holdout_dt(parsed_ts):
            holdout_hits += 1

    for (raw_emitted,) in all_emitted_ts_rows:
        if raw_emitted is None:
            continue
        try:
            parsed_emitted = _parse_utc_timestamp(
                str(raw_emitted), field_name="alerts.emitted_at_utc"
            )
        except (TypeError, ValueError):
            corrupt_ts_hits += 1
            continue
        if _is_sealed_holdout_dt(parsed_emitted):
            holdout_hits += 1

    max_ts_dt: datetime | None = max(parsed_queue_ts) if parsed_queue_ts else None
    lag_sec: float | None = (
        round((gen_dt - max_ts_dt).total_seconds(), 3) if max_ts_dt is not None else None
    )

    reasons: list[str] = []
    if holdout_hits > 0:
        reasons.append(f"SEALED_HOLDOUT_CONTAMINATION:{holdout_hits}")
    if corrupt_ts_hits > 0:
        reasons.append(f"CORRUPT_LEDGER_TIMESTAMP:{corrupt_ts_hits}")
    if alerts_cnt != queue_cnt:
        reasons.append(f"ALERTS_QUEUE_COUNT_MISMATCH:{alerts_cnt}!={queue_cnt}")
    if lag_sec is not None and lag_sec < MAX_CLOCK_SKEW_FUTURE_LAG_SEC:
        reasons.append(
            f"LEDGER_FUTURE_TIMESTAMP_NEGATIVE_LAG:{lag_sec:.1f}s<{MAX_CLOCK_SKEW_FUTURE_LAG_SEC:.1f}s"
        )

    if reasons:
        return AlertLedgerDurabilityReport(
            status="LEDGER_INTEGRITY_ERROR",
            manifest_generated_at_utc=gen_dt.isoformat(),
            manifest_has_alert_ledger_summary=has_summary,
            manifest_uses_legacy_case_id=legacy_cid,
            ledger_alerts_count=alerts_cnt,
            ledger_queue_count=queue_cnt,
            ledger_outcomes_count=outcomes_cnt,
            ledger_max_alert_ts_utc=max_ts_dt.isoformat() if max_ts_dt else None,
            ledger_lag_seconds=lag_sec,
            max_allowed_lag_seconds=max_allowed_lag_seconds,
            holdout_contamination_count=holdout_hits,
            reasons=tuple(reasons),
            remediation=(
                "Quarantine corrupt ledger and verify AppendOnlyAlertLedger integrity checks."
            ),
        )

    if not has_summary or legacy_cid:
        if not has_summary:
            reasons.append("MANIFEST_MISSING_ALERT_LEDGER_SUMMARY")
        if legacy_cid:
            reasons.append("MANIFEST_LEGACY_PRE_398_CASE_ID_FORMAT")
        if lag_sec is not None and lag_sec > max_allowed_lag_seconds:
            reasons.append(f"LEDGER_LAG_EXCEEDED:{lag_sec:.1f}s>{max_allowed_lag_seconds:.1f}s")
        return AlertLedgerDurabilityReport(
            status="LEDGER_FROZEN_CODE_REGRESSION_PRE_398",
            manifest_generated_at_utc=gen_dt.isoformat(),
            manifest_has_alert_ledger_summary=has_summary,
            manifest_uses_legacy_case_id=legacy_cid,
            ledger_alerts_count=alerts_cnt,
            ledger_queue_count=queue_cnt,
            ledger_outcomes_count=outcomes_cnt,
            ledger_max_alert_ts_utc=max_ts_dt.isoformat() if max_ts_dt else None,
            ledger_lag_seconds=lag_sec,
            max_allowed_lag_seconds=max_allowed_lag_seconds,
            holdout_contamination_count=0,
            reasons=tuple(reasons),
            remediation=(
                "Fast-forward WSL ~/noesis checkout from pre-#398 commit (e9ae2fb1) to "
                ">= 972e9b1d / origin/main so tier0-wsl-24x5-daemon.service executes "
                "AppendOnlyAlertLedger with LIVE_EXECUTION_ENABLED=false."
            ),
        )

    if lag_sec is None or lag_sec > max_allowed_lag_seconds:
        reasons.append(
            "LEDGER_EMPTY_OR_NO_TIMESTAMPS"
            if lag_sec is None
            else f"LEDGER_LAG_EXCEEDED:{lag_sec:.1f}s>{max_allowed_lag_seconds:.1f}s"
        )
        return AlertLedgerDurabilityReport(
            status="LEDGER_STALE_LAG_EXCEEDED",
            manifest_generated_at_utc=gen_dt.isoformat(),
            manifest_has_alert_ledger_summary=has_summary,
            manifest_uses_legacy_case_id=legacy_cid,
            ledger_alerts_count=alerts_cnt,
            ledger_queue_count=queue_cnt,
            ledger_outcomes_count=outcomes_cnt,
            ledger_max_alert_ts_utc=max_ts_dt.isoformat() if max_ts_dt else None,
            ledger_lag_seconds=lag_sec,
            max_allowed_lag_seconds=max_allowed_lag_seconds,
            holdout_contamination_count=0,
            reasons=tuple(reasons),
            remediation="Inspect tier0-wsl-24x5-daemon.service logs and SQLite WAL permissions.",
        )

    return AlertLedgerDurabilityReport(
        status="LEDGER_DURABLE_OK",
        manifest_generated_at_utc=gen_dt.isoformat(),
        manifest_has_alert_ledger_summary=has_summary,
        manifest_uses_legacy_case_id=legacy_cid,
        ledger_alerts_count=alerts_cnt,
        ledger_queue_count=queue_cnt,
        ledger_outcomes_count=outcomes_cnt,
        ledger_max_alert_ts_utc=max_ts_dt.isoformat() if max_ts_dt else None,
        ledger_lag_seconds=lag_sec,
        max_allowed_lag_seconds=max_allowed_lag_seconds,
        holdout_contamination_count=0,
        reasons=(),
        remediation="NONE",
    )


__all__ = [
    "AlertLedgerDurabilityReport",
    "CausalQuoteProvenance",
    "EXPECTED_RISK_KERNEL_SHA256",
    "LedgerDurabilityStatus",
    "MISSING_CAUSAL_QUOTE_AFTER_GRACE",
    "SCHEMA_VERSION",
    "SEALED_HOLDOUT_END_UTC",
    "SEALED_HOLDOUT_START_UTC",
    "StagedPresetShadowSidecarStore",
    "StagedPresetShadowTelemetryRecord",
    "TRACK1_PASSIVE_BLOCKED_STATUS",
    "TRACK2_SHADOW_ELIGIBLE_STATUS",
    "TcaQuoteCoverageSummary",
    "Track2EarlyIgnitionPolicy",
    "Track2EarlyIgnitionShadowPreset",
    "W39D_REQUIRED_SHADOW_COLUMNS",
    "audit_paper_tca_quote_coverage_duckdb",
    "audit_wsl_24x5_alert_ledger_durability",
    "build_track2_early_ignition_shadow_presets",
    "normalize_tca_causal_quote_provenance",
    "reserve_track2_early_ignition_slots",
    "verify_risk_kernel_sha256",
]
