"""Read-only T2 <=5s lossless coverage gap-history sampler and C1-C8 20:00 ET verifier.

Implements Gap G4 and Section 8 acceptance checks (C1-C8 & R13) from the 24/5 outside-hours
lossless trailing specification with strictly zero broker calls, zero supervisor mutations,
and non-blocking read-only DuckDB snapshot attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb

from tier0_sota.engine import classify_us_equity_session_et
from tier0_sota.live.merit import LEG_ENTRY_ORIGINS
from tier0_sota.live.stage_manifest import Evidence, is_valid_sha256_hex

__all__ = [
    "DEFAULT_COVERAGE_PATH",
    "DEFAULT_EXPECTED_ENVIRONMENT",
    "DEFAULT_INTERVAL_SEC",
    "DEFAULT_MAX_GAP_SECS",
    "DEFAULT_MAX_GUARD_PRICE_AGE_SECS",
    "DEFAULT_MAX_STALE_SECS",
    "DUCKDB_COPY_ONLY_SAFETY",
    "FORBIDDEN_EXIT_FAULT_CODES",
    "GAP_TRANSITION_SCHEMA",
    "OBSERVATION_RECEIPT_SCHEMA",
    "REFUTATION_CAVEATS",
    "SAMPLE_RECORD_SCHEMA",
    "SUFFICIENCY_CAVEAT",
    "SUFFICIENCY_STATUS",
    "SamplerConfig",
    "build_stage_manifest_evidence",
    "canonical_receipt_sha256",
    "classify_origin_attribution",
    "evaluate_jsonl_trace",
    "evaluate_samples",
    "load_origin_attribution_from_duckdb",
    "main",
    "run_observation_window",
    "verify_protection_observation_receipt",
    "write_receipt_atomic",
]

SAMPLE_RECORD_SCHEMA: Final[str] = "tier0.protection-gap-sample.v1"
GAP_TRANSITION_SCHEMA: Final[str] = "tier0.protection-gap-transition.v1"
OBSERVATION_RECEIPT_SCHEMA: Final[str] = "tier0.protection-gap-observation.v1"
COVERAGE_MANIFEST_SCHEMA: Final[str] = "tier0.lossless-coverage.v1"
GENERATOR_NAME: Final[str] = "tier0_sota.live.protection_gap_sampler"

SUFFICIENCY_STATUS: Final[str] = "necessary_not_sufficient_pending_fable_delta"
SUFFICIENCY_CAVEAT: Final[str] = (
    "A green C1-C8 snapshot observation receipt is strictly NECESSARY, NOT SUFFICIENT to "
    "certify the 20:00 ET handover, exhaustive broker order-book completeness, or live "
    "venue exit execution viability until FABLE's replacement C1-C8 text lands and "
    "supplemental pre-handover, un-truncated order-book, and execution evidence is verified."
)
REFUTATION_CAVEATS: Final[dict[str, str]] = {
    "C1-a": (
        "A reason-free overnight whole-share row proves tradable=True, overnight_tradable "
        "present, and overnight_halted absent only at that overnight audit read; it does NOT "
        "attest to a 19:45-20:00 ET pre-handover read. Fractional-only rows can have "
        "unprotected_reason=None without any asset read."
    ),
    "C2-b": (
        "complete=True and accounts_not_read=[] attest snapshot arrival per required account "
        "only; Alpaca 500-order page truncation loses its truncation flag before the coverage "
        "audit and cannot certify an exhaustive order book."
    ),
    "C3-a": (
        "Any positive unprotected_shares_count > 0 is a continuous-invariant breach even when "
        "brief or explained by handover; the retrospective <=60s scanner gate is strictly "
        "additional. Coverage audits run on a 2s timer or on the loop's next pass after a fill "
        "event; <=5s snapshot polling cannot reconstruct transitions strictly between audits or "
        "polls, and unsampled or incomplete intervals are marked unknown."
    ),
    "audit_cadence": (
        "Coverage audits run on a 2s timer or on the loop's next pass after a fill event; "
        "snapshot polling observes discrete audit outputs rather than continuous broker state."
    ),
    "C3-lineage": (
        "After a restart where a scanner parent returns HTTP 404, adoption can reclassify a "
        "held scanner position as OWNER_LINEAGE; adopted_external rows are flagged so scanner "
        "cohort attribution is not silently masked."
    ),
    "C4-a": (
        "SYNTHETIC_TICK_SUPERVISED whole-share rows, fractional remainders, and an empty book "
        "(NOT_EXERCISED_EMPTY_BOOK) are reported separately; an empty book never certifies "
        "active overnight synthetic supervision."
    ),
    "C4-guard": (
        "The coverage auditor credits synthetic cover from guard freshness/eligibility without "
        "checking parent filled_qty against broker position_qty; guard_qty mismatches or "
        "unreconciled status snapshots are surfaced explicitly."
    ),
    "C6-a": (
        "entry_hold(PROTECTION_GAP) is process-local, updates only on complete audits, skips "
        "adoption-ineligible/fractional-only keys, and is not consumed by direct "
        "submit_confirmed_tv_preset_live; 30s data_stale_symbols does not prove 5s freshness."
    ),
    "C7-a": (
        "Clean protection_faults does not prove an exit succeeded or used original trigger "
        "price; handled 403 cancels return before setting EXIT_REFUSED_HTTP_403, later "
        "success can clear faults, and paper_wire_orders.ts_utc is ladder invocation time."
    ),
    "C7-c": (
        "A clean synthetic supervision row contains no proof of exit rate-budget slot "
        "availability, broker venue acceptance, or executable overnight liquidity."
    ),
    "C8-a": (
        "active_positions[].last_exit_repeg_reason == 'CROSS_SESSION_AFTER_HOURS_TO_OVERNIGHT' "
        "records only that a cancel request was issued on a stale non-final rung; it proves "
        "neither final cancellation nor successor acceptance, and expired DAY orders emit none."
    ),
    "S1-zero": (
        "unprotected_shares_count == 0 outside RTH is strictly conditional on complete=True, "
        "fractional_unprotected_qty=='0', all_shares_protected=True, and per-row cover "
        "components; it does not imply a resting working broker stop outside RTH."
    ),
}

DEFAULT_COVERAGE_PATH: Final[Path] = (
    Path(os.environ.get("TIER0_DATA_ROOT") or str(Path.home() / "sota-data"))
    / "live"
    / "manifests"
    / "lossless_coverage_manifest.json"
)
DEFAULT_EXPECTED_ENVIRONMENT: Final[Literal["LIVE", "PAPER"]] = "LIVE"
DUCKDB_COPY_ONLY_SAFETY: Final[bool] = True
STAGE_MANIFEST_PROTECTION_GATE_NOTE: Final[str] = (
    "LIVE_E2E_STAGE_MANIFEST.json exit_checklist[id='protection'].passed MUST remain false; "
    "this read-only observation receipt does not satisfy restart-drain, long-hold remediation, "
    "or continuous unprotected_shares_count == 0 certification."
)
DEFAULT_INTERVAL_SEC: Final[float] = 2.5
MAX_ALLOWED_INTERVAL_SEC: Final[float] = 5.0
DEFAULT_MAX_STALE_SECS: Final[float] = 10.0
DEFAULT_MAX_GAP_SECS: Final[float] = 60.0
DEFAULT_MAX_GUARD_PRICE_AGE_SECS: Final[float] = 5.0
DEFAULT_FUTURE_SKEW_TOLERANCE_SECS: Final[float] = 5.0
DEFAULT_SESSION_BOUNDARY_SKEW_SECS: Final[float] = 2.0
DEFAULT_WINDOW_DURATION_SEC: Final[float] = 900.0
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")

FORBIDDEN_EXIT_FAULT_CODES: Final[frozenset[str]] = frozenset(
    {
        "EXIT_REFUSED_HTTP_403",
        "EXIT_BLOCKED_NO_QTY_AVAILABLE",
        "EXIT_LADDER_EXHAUSTED",
    }
)
CROSS_SESSION_AH_TO_ON_REASON: Final[str] = "CROSS_SESSION_AFTER_HOURS_TO_OVERNIGHT"

_STOP_MUTATION_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "STOP_ATTACHED",
        "STOP_ATTACHED_PARTIAL",
        "STOP_RESIZED",
        "STOP_REPRICED",
        "STOP_RELEASED",
        "STOP_DUPLICATE_RELEASED",
        "STOP_ORPHAN_RELEASED",
        "STOP_REJECTED",
    }
)
_STOP_FAULT_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "VERIFY_FAULT",
        "READ_FAULT",
        "UNCOVERED_NO_QTY_AVAILABLE",
    }
)
_MASKING_REASONS: Final[frozenset[str]] = frozenset(
    {
        "DATA_STALE",
        "PRICE_OUTSIDE_SESSION",
        "NO_CONFIRMED_PRICE",
        "NO_GUARD",
        "ORDERS_UNREADABLE",
    }
)
_ORIGIN_SUFFIXES: Final[tuple[str, ...]] = ("_AUTO_REVERSE", "_REENTRY")
_SCANNER_ORIGINS: Final[frozenset[str]] = frozenset(
    set(LEG_ENTRY_ORIGINS["LONG"]) | set(LEG_ENTRY_ORIGINS["SHORT"])
)
_NON_SCANNER_AUTHORITIES: Final[frozenset[str]] = frozenset(
    {"OWNER_LINEAGE", "OWNER_ADOPTED", "OPERATOR_CONFIRMED"}
)
_NON_SCANNER_ORIGIN_PREFIXES: Final[tuple[str, ...]] = (
    "OWNER_",
    "OPERATOR_",
    "TV_",
    "MANUAL_",
)
_AMBIGUOUS_ADOPTED_ORIGIN_PREFIXES: Final[tuple[str, ...]] = ("ADOPTED_",)
_W1_EXPECTED_REASONS: Final[frozenset[str]] = frozenset(
    {
        "PRICE_OUTSIDE_SESSION",
        "DATA_STALE",
        "NO_CONFIRMED_PRICE",
    }
)
_SCANNER_ORIGIN_PREFIXES: Final[tuple[str, ...]] = (
    "SCANNER",
    "INVERSE_HEDGE",
    "TREND_ALIGNED",
    "DIRECT_",
    "CONVICTION_",
)

OriginClass = Literal["SCANNER", "OWNER_LINEAGE", "OPERATOR_CONFIRMED", "UNKNOWN_ORIGIN"]
CheckStatus = Literal["PASS", "FAIL", "UNVERIFIED", "NOT_EXERCISED", "NOT_APPLICABLE"]
CollectionStatus = Literal["COLLECTED", "COLLECTED_WITH_ERRORS", "COLLECTION_FAILED"]
CertificationVerdict = Literal["PASS", "FAIL", "UNVERIFIED", "NOT_EXERCISED"]
HandoverVerdict = Literal["PASS", "FAIL", "UNVERIFIED", "NOT_EXERCISED", "INCOMPLETE_NO_OVERNIGHT"]
ExitLifecycleState = Literal[
    "waiting_rate_slot",
    "requested",
    "broker_accepted",
    "venue_executable",
    "filled",
    "rejected",
    "unknown",
]


def _normalize_collision_path(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _paths_collide(a: Path, b: Path) -> bool:
    if _normalize_collision_path(a) == _normalize_collision_path(b):
        return True
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def _resolve_db_and_wal_paths(db_path: Path) -> tuple[Path, Path, str | None]:
    """Resolve physical DuckDB target and its sibling .wal, rejecting ambiguous sidecars (F05)."""
    expanded = db_path.expanduser()
    physical_db = expanded.resolve(strict=False)
    physical_wal = Path(f"{physical_db}.wal")
    alias_wal = Path(f"{expanded}.wal")
    if _normalize_collision_path(alias_wal) != _normalize_collision_path(physical_wal):
        alias_exists = alias_wal.is_file()
        physical_exists = physical_wal.is_file()
        if alias_exists and physical_exists and not _paths_collide(alias_wal, physical_wal):
            return (
                physical_db,
                physical_wal,
                f"AMBIGUOUS_DUCKDB_WAL_SIDECAR: distinct WAL files at both {alias_wal} and "
                f"{physical_wal}",
            )
        if alias_exists and not physical_exists:
            return (
                physical_db,
                physical_wal,
                f"AMBIGUOUS_DUCKDB_WAL_SIDECAR: detached WAL {alias_wal} beside symlink "
                f"{db_path} -> {physical_db}",
            )
    return physical_db, physical_wal, None


def _supplied_pathname_key(path: Path) -> str:
    """Return exact supplied pathname text after at most tilde expansion (R7 P1-1).

    Never uses normpath, abspath, resolve, or realpath so symlink/../ aliases stay distinct.
    """
    return str(path.expanduser())


def _group_duckdb_paths_by_inode(
    db_paths: Sequence[Path],
) -> list[tuple[Path, Path, Path | None, str | None, tuple[Path, ...], tuple[Path, ...]]]:
    """Group supplied DuckDB paths by underlying inode and reconcile sibling WALs (R3-03/R5 P1-3).

    Returns one ``(selected_db_path, physical_db, reconciled_wal_path, sidecar_error,
    candidate_wal_paths, alias_db_paths)`` tuple per distinct database inode, preserving EVERY
    supplied DB alias and candidate WAL path across acquisition so mid-copy WAL creation, detached
    symlink WAL appearance, or atomic replacement of any alias is always detected.
    """
    groups: list[list[tuple[Path, Path, Path, str | None]]] = []
    for raw_p in db_paths:
        phys_db, phys_wal, err = _resolve_db_and_wal_paths(raw_p)
        matched_group: list[tuple[Path, Path, Path, str | None]] | None = None
        for grp in groups:
            if _paths_collide(phys_db, grp[0][1]):
                matched_group = grp
                break
        if matched_group is not None:
            matched_group.append((raw_p, phys_db, phys_wal, err))
        else:
            groups.append([(raw_p, phys_db, phys_wal, err)])

    reconciled: list[
        tuple[Path, Path, Path | None, str | None, tuple[Path, ...], tuple[Path, ...]]
    ] = []
    for grp in groups:
        rep_raw, rep_phys, rep_wal, _ = grp[0]
        alias_dbs_tuple = tuple(item[0] for item in grp)
        # Collect ALL candidate WAL paths (existing or not) across every alias in this inode group,
        # dropping only byte-identical supplied texts (R7 P1-1).
        cand_wals: list[Path] = []
        seen_cand_raw: set[str] = set()
        for raw_p, _phys_db, phys_wal, _ in grp:
            for cw in (phys_wal, Path(f"{raw_p.expanduser()}.wal")):
                raw_cw = _supplied_pathname_key(cw)
                if raw_cw not in seen_cand_raw:
                    seen_cand_raw.add(raw_cw)
                    cand_wals.append(cw)
        cand_wals_tuple = tuple(cand_wals)

        # 1. Surface any per-alias symlink detached/dual WAL ambiguity first.
        alias_errors = [item[3] for item in grp if item[3] is not None]
        if alias_errors:
            reconciled.append(
                (rep_raw, rep_phys, rep_wal, alias_errors[0], cand_wals_tuple, alias_dbs_tuple)
            )
            continue
        # 2. Collect all distinct existing sibling WAL files across every alias in this inode group.
        distinct_wals: list[tuple[Path, Path, Path]] = []  # (wal_path, owner_raw, owner_phys)
        for raw_p, phys_db, phys_wal, _ in grp:
            for cand_wal in (phys_wal, Path(f"{raw_p.expanduser()}.wal")):
                if not cand_wal.is_file():
                    continue
                if not any(_paths_collide(cand_wal, prev_w[0]) for prev_w in distinct_wals):
                    distinct_wals.append((cand_wal, raw_p, phys_db))
        if len(distinct_wals) > 1:
            wal_list = ", ".join(str(item[0]) for item in distinct_wals)
            reconciled.append(
                (
                    rep_raw,
                    rep_phys,
                    distinct_wals[0][0],
                    f"AMBIGUOUS_DUCKDB_WAL_SIDECAR: distinct WAL files across aliased DB paths: "
                    f"{wal_list}",
                    cand_wals_tuple,
                    alias_dbs_tuple,
                )
            )
        elif len(distinct_wals) == 1:
            chosen_wal, owner_raw, owner_phys = distinct_wals[0]
            reconciled.append(
                (owner_raw, owner_phys, chosen_wal, None, cand_wals_tuple, alias_dbs_tuple)
            )
        else:
            reconciled.append((rep_raw, rep_phys, None, None, cand_wals_tuple, alias_dbs_tuple))
    return reconciled


def _assert_no_input_output_path_collision(
    *,
    input_paths: Sequence[tuple[str, Path | None]],
    output_paths: Sequence[tuple[str, Path | None]],
    decisions_db_paths: Sequence[Path] = (),
) -> None:
    """Reject any output path colliding with monitored input paths, ledgers, or physical WALs."""
    protected: list[tuple[str, Path]] = []
    for label, p in input_paths:
        if p is not None:
            protected.append((label, p))
    for db_p in decisions_db_paths:
        physical_db, physical_wal, _ = _resolve_db_and_wal_paths(db_p)
        protected.append(("decisions_db", db_p))
        protected.append(("decisions_db_wal", Path(f"{db_p}.wal")))
        protected.append(("decisions_db_physical", physical_db))
        protected.append(("decisions_db_physical_wal", physical_wal))

    outputs: list[tuple[str, Path]] = [(label, p) for label, p in output_paths if p is not None]
    for out_label, out_p in outputs:
        for in_label, in_p in protected:
            if _paths_collide(out_p, in_p):
                raise ValueError(
                    f"Output path {out_label}={out_p} collides with monitored input "
                    f"{in_label}={in_p}; refusing to overwrite input artifact"
                )
    for idx_a, (label_a, path_a) in enumerate(outputs):
        for label_b, path_b in outputs[idx_a + 1 :]:
            if _paths_collide(path_a, path_b):
                raise ValueError(
                    f"Output path {label_a}={path_a} collides with output "
                    f"{label_b}={path_b}; refusing to overwrite output artifact"
                )


def _validate_positive_finite_float(name: str, raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {raw!r}")
    return val


def _validate_nonneg_finite_float(name: str, raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {raw!r}")
    return val


@dataclass(frozen=True)
class SamplerConfig:
    """Configuration for a read-only protection-gap observation window."""

    coverage_path: Path = DEFAULT_COVERAGE_PATH
    expected_environment: Literal["LIVE", "PAPER"] = DEFAULT_EXPECTED_ENVIRONMENT
    status_path: Path | None = None
    decisions_db_paths: tuple[Path, ...] = ()
    enable_offline_duckdb_copy: bool = False
    origin_map: Mapping[str, Mapping[str, Any]] | None = None
    pre_handover_eligibility: Mapping[str, Mapping[str, Any]] | None = None
    out_jsonl: Path | None = None
    receipt_path: Path | None = None
    interval_sec: float = DEFAULT_INTERVAL_SEC
    duration_sec: float | None = None
    max_samples: int | None = None
    max_stale_secs: float | None = None
    max_gap_secs: float = DEFAULT_MAX_GAP_SECS
    max_guard_price_age_secs: float = DEFAULT_MAX_GUARD_PRICE_AGE_SECS
    future_skew_tolerance_secs: float = DEFAULT_FUTURE_SKEW_TOLERANCE_SECS
    require_overnight_window: bool = False
    durable_event_sequence_verified: bool = False

    def resolved_max_stale_secs(self) -> float:
        if self.max_stale_secs is not None:
            return float(self.max_stale_secs)
        return max(DEFAULT_MAX_STALE_SECS, 2.0 * float(self.interval_sec))

    def validate(self) -> None:
        if not isinstance(self.require_overnight_window, bool):
            raise TypeError(
                "require_overnight_window must be a strict bool, "
                f"got {type(self.require_overnight_window).__name__}"
            )
        if not isinstance(self.durable_event_sequence_verified, bool):
            raise TypeError(
                "durable_event_sequence_verified must be a strict bool, "
                f"got {type(self.durable_event_sequence_verified).__name__}"
            )
        if not isinstance(self.enable_offline_duckdb_copy, bool):
            raise TypeError(
                "enable_offline_duckdb_copy must be a strict bool, "
                f"got {type(self.enable_offline_duckdb_copy).__name__}"
            )
        if (
            isinstance(self.interval_sec, bool)
            or not math.isfinite(float(self.interval_sec))
            or not (0.0 < float(self.interval_sec) <= MAX_ALLOWED_INTERVAL_SEC)
        ):
            raise ValueError(
                f"interval_sec must be finite in (0, {MAX_ALLOWED_INTERVAL_SEC}], "
                f"got {self.interval_sec}"
            )
        if self.duration_sec is not None and (
            isinstance(self.duration_sec, bool)
            or not math.isfinite(float(self.duration_sec))
            or float(self.duration_sec) < 0.0
        ):
            raise ValueError(f"duration_sec must be finite and >= 0, got {self.duration_sec}")
        if self.max_samples is not None and (
            isinstance(self.max_samples, bool) or int(self.max_samples) < 1
        ):
            raise ValueError(f"max_samples must be >= 1, got {self.max_samples}")
        max_stale = self.resolved_max_stale_secs()
        _validate_positive_finite_float("max_stale_secs", max_stale)
        _validate_positive_finite_float("max_gap_secs", self.max_gap_secs)
        _validate_positive_finite_float("max_guard_price_age_secs", self.max_guard_price_age_secs)
        _validate_nonneg_finite_float("future_skew_tolerance_secs", self.future_skew_tolerance_secs)
        _assert_no_input_output_path_collision(
            input_paths=[
                ("coverage_path", self.coverage_path),
                ("status_path", self.status_path),
            ],
            output_paths=[
                ("out_jsonl", self.out_jsonl),
                ("receipt_path", self.receipt_path),
            ],
            decisions_db_paths=self.decisions_db_paths,
        )


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def _parse_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    if raw < 0:
        return None
    return raw


def _parse_nonneg_decimal(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    if not val.is_finite() or val < Decimal("0"):
        return None
    return val


def _parse_signed_decimal(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    if not val.is_finite():
        return None
    return val


def _parse_nonneg_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _expected_ny_sessions_at(
    dt_utc: datetime,
    *,
    boundary_skew_secs: float = DEFAULT_SESSION_BOUNDARY_SKEW_SECS,
) -> tuple[str, set[str]]:
    """Return (exact_ny_session, allowed_ny_sessions_with_boundary_skew) via engine calendar."""
    exact = str(classify_us_equity_session_et(int(dt_utc.timestamp() * 1_000_000_000)))
    allowed: set[str] = {exact}
    if boundary_skew_secs > 0.0:
        for delta in (-boundary_skew_secs, boundary_skew_secs):
            shifted = dt_utc + timedelta(seconds=delta)
            allowed.add(
                str(classify_us_equity_session_et(int(shifted.timestamp() * 1_000_000_000)))
            )
    return exact, allowed


def _classify_wire_exit_lifecycle_state(raw_status: Any) -> ExitLifecycleState:
    """Classify broker wire-order status into explicit C7 exit lifecycle states."""
    text = str(raw_status or "").strip().lower()
    if not text:
        return "unknown"
    if text in {"waiting_rate_slot", "rate_limited", "deferred_rate_budget"}:
        return "waiting_rate_slot"
    if text in {"rejected", "refused", "canceled", "cancelled", "expired", "failed", "stopped"}:
        return "rejected"
    if text in {"filled", "partially_filled"}:
        return "filled"
    if text in {"venue_executable", "working", "live", "active"}:
        return "venue_executable"
    if text in {"accepted", "new", "pending_replace", "replaced"}:
        return "broker_accepted"
    if text in {"pending_new", "requested", "submitted", "held"}:
        return "requested"
    return "unknown"


def _normalize_reason(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _strip_origin_suffix(origin: str) -> str:
    val = origin.strip()
    for suffix in _ORIGIN_SUFFIXES:
        if val.endswith(suffix):
            return val[: -len(suffix)]
    return val


def classify_origin_attribution(
    *,
    origin: Any = None,
    entry_authority: Any = None,
    adopted_external: Any = None,
    source: str = "unknown",
    client_order_id: str | None = None,
) -> dict[str, Any]:
    """Classify a position's origin fail-closed per SPEC.md Section 8 C3 (CX C3-lineage).

    Adopted lifecycles (``adopted-`` client_order_id, ``adopted_external=True``,
    ``OWNER_ADOPTED``, or ``ADOPTED_*`` origin) are treated as ``UNKNOWN_ORIGIN`` because
    a restarted scanner position whose parent returned HTTP 404 is adopted under those tags.
    """
    raw_origin = str(origin).strip() if origin not in (None, "") else None
    raw_auth = str(entry_authority).strip().upper() if entry_authority not in (None, "") else None
    cid_text = str(client_order_id).strip() if client_order_id not in (None, "") else None
    adopted = (
        adopted_external is True
        or (cid_text is not None and cid_text.lower().startswith("adopted-"))
        or raw_auth == "OWNER_ADOPTED"
        or (
            raw_origin is not None
            and raw_origin.upper().startswith(_AMBIGUOUS_ADOPTED_ORIGIN_PREFIXES)
        )
    )

    origin_class: OriginClass = "UNKNOWN_ORIGIN"
    is_scanner: bool | None = None
    adopted_ambiguous = False

    if adopted:
        # CX C3-lineage: never excuse adopted positions as non-scanner owner lineage.
        origin_class = "UNKNOWN_ORIGIN"
        is_scanner = None
        adopted_ambiguous = True
    elif raw_auth == "OPERATOR_CONFIRMED":
        origin_class = "OPERATOR_CONFIRMED"
        is_scanner = False
    elif raw_auth == "OWNER_LINEAGE":
        origin_class = "OWNER_LINEAGE"
        is_scanner = False
    elif raw_origin is not None and raw_origin.upper().startswith(_NON_SCANNER_ORIGIN_PREFIXES):
        if raw_origin.upper().startswith(("OPERATOR_", "TV_", "MANUAL_")):
            origin_class = "OPERATOR_CONFIRMED"
        else:
            origin_class = "OWNER_LINEAGE"
        is_scanner = False
    elif raw_auth == "AUTONOMOUS":
        origin_class = "SCANNER"
        is_scanner = True
    elif raw_origin is not None:
        base = _strip_origin_suffix(raw_origin)
        if (
            base in _SCANNER_ORIGINS
            or base.lower() in _SCANNER_ORIGINS
            or base.upper().startswith(_SCANNER_ORIGIN_PREFIXES)
        ):
            origin_class = "SCANNER"
            is_scanner = True

    return {
        "origin": raw_origin or "UNKNOWN_ORIGIN",
        "entry_authority": raw_auth or "UNKNOWN",
        "adopted_external": adopted,
        "adopted_origin_ambiguous": adopted_ambiguous,
        "origin_class": origin_class,
        "is_scanner_originated": is_scanner,
        "source": source,
        "client_order_id": cid_text,
    }


def _read_file_bytes_and_stat(path: Path) -> tuple[bytes, int, int, str]:
    """Read raw file bytes and stat from the same open descriptor."""
    with path.open("rb") as handle:
        st = os.fstat(handle.fileno())
        raw = handle.read()
    digest = hashlib.sha256(raw).hexdigest()
    return raw, int(st.st_mtime_ns), int(st.st_size), digest


class _DuplicateJsonKeyError(ValueError):
    """Raised when a JSON object contains a repeated member name at any depth (R7 P1-3)."""

    def __init__(self, key: str, doc: str) -> None:
        self.duplicate_key = key
        self.msg = f"Duplicate JSON object member {key!r}"
        self.doc = doc
        self.pos: int | None = None
        self.lineno: int | None = None
        self.colno: int | None = None
        super().__init__(f"{self.msg}: position unavailable")


def _loads_json_no_duplicate_keys(text: str) -> Any:
    """Decode JSON strictly rejecting any repeated member name inside any single object."""

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise _DuplicateJsonKeyError(key, text)
            obj[key] = value
        return obj

    return json.loads(text, object_pairs_hook=_pairs_hook)


def _read_json_snapshot(
    path: Path,
    *,
    attempts: int = 3,
    retry_delay_sec: float = 0.05,
    wait_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Read a JSON manifest fail-closed with bounded retry for atomic-replace races."""
    last_error = "unreadable"
    mtime_ns: int | None = None
    size_bytes: int | None = None
    sha256_hex: str | None = None
    for idx in range(max(1, attempts)):
        try:
            raw, mtime_ns, size_bytes, sha256_hex = _read_file_bytes_and_stat(path)
            payload = _loads_json_no_duplicate_keys(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, _DuplicateJsonKeyError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if not isinstance(payload, dict):
                last_error = f"Expected JSON object root, got {type(payload).__name__}"
            else:
                return {
                    "ok": True,
                    "error": None,
                    "mtime_ns": mtime_ns,
                    "size_bytes": size_bytes,
                    "sha256": sha256_hex,
                    "doc": payload,
                }
        if idx + 1 < attempts and retry_delay_sec > 0.0 and wait_fn is not None:
            wait_fn(retry_delay_sec)
    return {
        "ok": False,
        "error": last_error,
        "mtime_ns": mtime_ns,
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "doc": None,
    }


def _duckdb_snapshot_tables_with_meta(
    db_path: Path,
    *,
    attempts: int = 3,
    wal_path_override: Path | None = None,
    wal_error_override: str | None = None,
    candidate_wal_paths: Sequence[Path] = (),
    alias_db_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Read DuckDB tables via isolated temp copy (.duckdb + sibling .wal) outside lane folder.

    Carries main .duckdb SHA-256, sibling .wal SHA-256, combined generation fingerprint, and
    before/after acquisition stat consistency across ALL aliased DB paths and candidate WALs
    (R5 P1-1 & P1-3). Revalidates physical/alias WAL sidecar relationships and alias inode
    identity inside every retry attempt and before accepting any snapshot.
    """
    physical_db, resolved_wal, sidecar_err = _resolve_db_and_wal_paths(db_path)
    if wal_error_override is not None:
        sidecar_err = wal_error_override
    wal_path = wal_path_override if wal_path_override is not None else resolved_wal
    if sidecar_err is not None:
        return {
            "tables": None,
            "db_sha256": None,
            "wal_sha256": None,
            "combined_fingerprint": None,
            "wal_copied": False,
            "source_mutated_during_copy": False,
            "alias_inode_diverged": False,
            "error": sidecar_err,
        }
    if not physical_db.is_file():
        return {
            "tables": None,
            "db_sha256": None,
            "wal_sha256": None,
            "combined_fingerprint": None,
            "wal_copied": False,
            "source_mutated_during_copy": False,
            "alias_inode_diverged": False,
            "error": f"DuckDB file not found: {db_path}",
        }
    # R5 P1-1 & P1-3 / R6 P1-1 / R7 P1-1: Watch EVERY supplied pathname (dropping only
    # byte-identical supplied texts after tilde expansion; never normpath/abspath/resolve) and
    # EVERY candidate WAL across all aliases.
    watched_aliases: list[Path] = []
    seen_a_raw: set[str] = set()
    for ap in (*alias_db_paths, db_path):
        raw_ap = _supplied_pathname_key(ap)
        if raw_ap not in seen_a_raw:
            seen_a_raw.add(raw_ap)
            watched_aliases.append(ap)

    watched_wals: list[Path] = []
    seen_w_raw: set[str] = set()
    for wp in (*candidate_wal_paths, wal_path, resolved_wal, Path(f"{db_path.expanduser()}.wal")):
        raw_wp = _supplied_pathname_key(wp)
        if raw_wp not in seen_w_raw:
            seen_w_raw.add(raw_wp)
            watched_wals.append(wp)

    last_err: str | None = None
    last_db_sha: str | None = None
    last_wal_sha: str | None = None
    last_combined: str | None = None
    last_wal_copied = False
    last_mutated = False

    def _stat_identity(p: Path) -> tuple[int, int, int, int] | None:
        try:
            st = p.expanduser().stat()
        except OSError:
            return None
        return int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)

    def _watched_alias_snapshot() -> tuple[tuple[int, int, int, int] | None, ...]:
        return tuple(_stat_identity(ap) for ap in watched_aliases)

    def _watched_wal_snapshot() -> tuple[tuple[int, int, int, int] | None, ...]:
        return tuple(_stat_identity(wp) for wp in watched_wals)

    def _distinct_existing_wals() -> list[Path]:
        found: list[Path] = []
        for wp in watched_wals:
            if not wp.expanduser().is_file():
                continue
            if not any(_paths_collide(wp, prev) for prev in found):
                found.append(wp)
        return found

    def _validate_alias_sidecars_and_inodes(
        ref_db_stat: tuple[int, int, int, int] | None,
    ) -> tuple[str | None, bool]:
        """Revalidate symlink/physical WAL sidecars and shared inode across all watched aliases."""
        for ap in watched_aliases:
            _, _, ap_err = _resolve_db_and_wal_paths(ap)
            if ap_err is not None:
                return ap_err, False
            ap_stat = _stat_identity(ap)
            if ref_db_stat is None or ap_stat is None or ap_stat[:2] != ref_db_stat[:2]:
                return (
                    f"DUCKDB_ALIAS_INODE_DIVERGED: alias {ap} no longer shares inode with "
                    f"{physical_db}",
                    True,
                )
        existing_wals = _distinct_existing_wals()
        if len(existing_wals) > 1:
            wal_list = ", ".join(str(p) for p in existing_wals)
            return f"AMBIGUOUS_DUCKDB_WAL_SIDECAR: distinct WAL files at {wal_list}", False
        return None, False

    total_attempts = max(1, attempts)
    for attempt_idx in range(total_attempts):
        try:
            db_stat_before = _stat_identity(physical_db)
            pre_err, pre_div = _validate_alias_sidecars_and_inodes(db_stat_before)
            if pre_err is not None:
                return {
                    "tables": None,
                    "db_sha256": last_db_sha,
                    "wal_sha256": last_wal_sha,
                    "combined_fingerprint": last_combined,
                    "wal_copied": False,
                    "source_mutated_during_copy": True,
                    "alias_inode_diverged": pre_div,
                    "error": pre_err,
                }
            aliases_before = _watched_alias_snapshot()
            wals_before = _watched_wal_snapshot()
            active_wals_before = _distinct_existing_wals()

            raw_bytes = physical_db.read_bytes()
            last_db_sha = hashlib.sha256(raw_bytes).hexdigest()

            mid_err, mid_div = _validate_alias_sidecars_and_inodes(db_stat_before)
            if mid_err is not None:
                return {
                    "tables": None,
                    "db_sha256": last_db_sha,
                    "wal_sha256": last_wal_sha,
                    "combined_fingerprint": last_combined,
                    "wal_copied": False,
                    "source_mutated_during_copy": True,
                    "alias_inode_diverged": mid_div,
                    "error": mid_err,
                }
            active_wals_mid = _distinct_existing_wals()
            chosen_wal = (
                active_wals_mid[0]
                if active_wals_mid
                else (active_wals_before[0] if active_wals_before else wal_path)
            )
            wal_bytes = chosen_wal.read_bytes() if chosen_wal.is_file() else None
            last_wal_copied = wal_bytes is not None
            last_wal_sha = hashlib.sha256(wal_bytes).hexdigest() if wal_bytes is not None else None

            db_stat_after = _stat_identity(physical_db)
            aliases_after = _watched_alias_snapshot()
            wals_after = _watched_wal_snapshot()
            post_err, post_div = _validate_alias_sidecars_and_inodes(db_stat_after)
            if post_err is not None:
                return {
                    "tables": None,
                    "db_sha256": last_db_sha,
                    "wal_sha256": last_wal_sha,
                    "combined_fingerprint": last_combined,
                    "wal_copied": last_wal_copied,
                    "source_mutated_during_copy": True,
                    "alias_inode_diverged": post_div,
                    "error": post_err,
                }
            if (
                db_stat_before is None
                or db_stat_after is None
                or (db_stat_before[:2] != db_stat_after[:2])
            ):
                return {
                    "tables": None,
                    "db_sha256": last_db_sha,
                    "wal_sha256": last_wal_sha,
                    "combined_fingerprint": last_combined,
                    "wal_copied": last_wal_copied,
                    "source_mutated_during_copy": True,
                    "alias_inode_diverged": True,
                    "error": f"DUCKDB_ALIAS_INODE_DIVERGED: {physical_db} changed inode mid-copy",
                }
            last_mutated = (
                (db_stat_before != db_stat_after)
                or (aliases_before != aliases_after)
                or (wals_before != wals_after)
            )
            last_combined = hashlib.sha256(
                f"db:{last_db_sha}|wal:{last_wal_sha or 'NONE'}".encode()
            ).hexdigest()
            if last_mutated and (attempt_idx + 1) < total_attempts:
                continue
        except OSError as exc:
            last_err = f"OSError reading {physical_db}: {exc}"
            continue
        try:
            with tempfile.TemporaryDirectory(prefix="tier0-gap-sampler-") as tmp_dir:
                snap = Path(tmp_dir) / "snapshot.duckdb"
                if (
                    snap.resolve() == physical_db.resolve()
                    or snap.parent.resolve() == physical_db.parent.resolve()
                ):
                    raise RuntimeError(
                        "Copy-only DuckDB safety guard: refusing to open source DuckDB in place"
                    )
                snap.write_bytes(raw_bytes)
                wal_copy = Path(tmp_dir) / "snapshot.duckdb.wal"
                if wal_bytes is not None:
                    wal_copy.write_bytes(wal_bytes)
                conn: duckdb.DuckDBPyConnection | None = None
                cfg: dict[str, str | bool | int | float | list[str]] = {
                    "threads": 1,
                    "memory_limit": "512MB",
                }
                try:
                    if wal_bytes:
                        # Replay non-empty WAL strictly inside the private disposable temp copy
                        # with a high autocheckpoint threshold so we can empirically verify that
                        # DuckDB replayed every byte without silently dropping a torn/corrupt tail.
                        wal_cfg = {**cfg, "wal_autocheckpoint": "1GB"}
                        conn = duckdb.connect(str(snap), read_only=False, config=wal_cfg)
                    else:
                        try:
                            conn = duckdb.connect(str(snap), read_only=True, config=cfg)
                        except TypeError:
                            conn = duckdb.connect(str(snap), read_only=True)
                    present = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
                    tables: dict[str, list[dict[str, Any]]] = {}
                    for table_name in (
                        "paper_entry_decisions",
                        "paper_supervised_stops",
                        "paper_wire_orders",
                    ):
                        if table_name not in present:
                            continue
                        cur = conn.execute(f"SELECT * FROM {table_name}")  # noqa: S608
                        cols = [str(desc[0]) for desc in cur.description or ()]
                        tables[table_name] = [
                            dict(zip(cols, row, strict=True)) for row in cur.fetchall()
                        ]
                    if wal_bytes:
                        # P1 #4: Fail closed if DuckDB silently ignored or truncated a torn/garbage
                        # WAL tail on crash recovery. Two-part invariant on the disposable copy:
                        # (1) pragma_database_size().wal_size must be non-zero for a non-empty WAL;
                        # (2) appending a scratch probe tx must preserve the exact copied WAL bytes
                        #     as a strict prefix (DuckDB rewrites/truncates from valid_offset on
                        #     any torn trailing record or trailing garbage byte).
                        wal_sz_row = conn.execute(
                            "SELECT wal_size FROM pragma_database_size()"
                        ).fetchone()
                        wal_sz_str = str(wal_sz_row[0]).strip().lower() if wal_sz_row else ""
                        if not wal_sz_str or wal_sz_str == "0 bytes":
                            raise RuntimeError(
                                "WAL_REPLAY_INCOMPLETE_OR_CORRUPT: non-empty WAL "
                                f"({len(wal_bytes)} bytes) replayed 0 bytes on temp copy"
                            )
                        conn.execute("CREATE TABLE __tier0_wal_integrity_probe (probe_id INTEGER)")
                        if not wal_copy.is_file():
                            raise RuntimeError(
                                "WAL_REPLAY_INCOMPLETE_OR_CORRUPT: temp WAL file disappeared "
                                "during integrity probe"
                            )
                        wal_after_probe = wal_copy.read_bytes()
                        if not wal_after_probe.startswith(wal_bytes) or len(wal_after_probe) <= len(
                            wal_bytes
                        ):
                            raise RuntimeError(
                                "WAL_TAIL_TRUNCATED_OR_CORRUPT: DuckDB truncated or rejected "
                                f"trailing bytes of {len(wal_bytes)}-byte WAL during replay"
                            )
                    return {
                        "tables": tables,
                        "db_sha256": last_db_sha,
                        "wal_sha256": last_wal_sha,
                        "combined_fingerprint": last_combined,
                        "wal_copied": last_wal_copied,
                        "source_mutated_during_copy": last_mutated,
                        "error": None,
                    }
                finally:
                    if conn is not None:
                        conn.close()
        except (duckdb.Error, OSError, RuntimeError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    return {
        "tables": None,
        "db_sha256": last_db_sha,
        "wal_sha256": last_wal_sha,
        "combined_fingerprint": last_combined,
        "wal_copied": last_wal_copied,
        "source_mutated_during_copy": last_mutated,
        "error": last_err or f"Failed to read DuckDB snapshot: {db_path}",
    }


def _duckdb_snapshot_tables(
    db_path: Path,
    *,
    attempts: int = 3,
) -> tuple[dict[str, list[dict[str, Any]]] | None, str | None, str | None]:
    """Read DuckDB tables via isolated temp copy (.duckdb + .wal); returns (tables, sha, err)."""
    meta = _duckdb_snapshot_tables_with_meta(db_path, attempts=attempts)
    return meta["tables"], meta["combined_fingerprint"], meta["error"]


_EPOCH_KEY_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"\|(?=(?:process_epoch|started_at_utc|boot_id|pid|process_id)=)"
)
_EPOCH_FORGED_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\|)(?:process_epoch|started_at_utc|boot_id|pid|process_id)="
)


def _parse_pre_handover_identity_claims(
    raw_key: Any, raw_rec: Mapping[str, Any]
) -> tuple[str, str, bool, frozenset[str], frozenset[str], str, str]:
    """Parse C1 pre-handover record identity once, returning resolved identity and all claimed
    accounts and symbols from key and body (R6/R7 P1-2).

    Returns ``(account, symbol, key_body_consistent, claimed_accounts, claimed_symbols,
    key_acct, key_sym)``.
    """
    rec_key_s = str(raw_key).strip()
    body_acct = str(raw_rec.get("account") or "").strip().upper()
    body_sym = str(raw_rec.get("symbol") or "").strip().upper()
    key_acct = ""
    key_sym = ""
    if ":" in rec_key_s:
        k_acct, _, k_sym = rec_key_s.partition(":")
        key_acct = k_acct.strip().upper()
        key_sym = k_sym.strip().upper()
    elif rec_key_s:
        key_sym = rec_key_s.upper()

    claimed_accounts = frozenset(a for a in (key_acct, body_acct) if a)
    claimed_symbols = frozenset(s for s in (key_sym, body_sym) if s)
    consistent = len(claimed_accounts) <= 1 and len(claimed_symbols) <= 1
    acct = body_acct or key_acct
    sym = body_sym or key_sym
    return acct, sym, consistent, claimed_accounts, claimed_symbols, key_acct, key_sym


def _parse_pre_handover_identity(raw_key: Any, raw_rec: Mapping[str, Any]) -> tuple[str, str, bool]:
    """Parse C1 pre-handover record identity once, inferring missing account/symbol independently
    from a qualified ``ACCOUNT:SYMBOL`` key and flagging key-vs-body disagreement (R6/R7 P1-2).

    Returns ``(account, symbol, key_body_consistent)``.
    """
    acct, sym, consistent, _, _, _, _ = _parse_pre_handover_identity_claims(raw_key, raw_rec)
    return acct, sym, consistent


def _evaluate_position_pre_handover_records(
    pre_records: Mapping[str, Any],
    *,
    pos_key: str,
    target_acct: str,
    target_sym: str,
    expected_ny_date: str | None,
) -> bool:
    """Bind ALL applicable C1 pre-handover eligibility records to (account, symbol), resolve by
    timestamp, and fail closed on key-vs-body mismatches, ties, or later halts (R5/R6/R7 P1-2).
    """
    target_acct = target_acct.strip().upper()
    target_sym = target_sym.strip().upper()
    bound_entries: list[tuple[datetime, bool, bool]] = []
    for raw_key, pre_entry in pre_records.items():
        if not isinstance(pre_entry, Mapping):
            continue
        rec_key_s = str(raw_key).strip()
        (
            pre_acct,
            pre_sym,
            key_body_consistent,
            claimed_accounts,
            claimed_symbols,
            key_acct,
            key_sym,
        ) = _parse_pre_handover_identity_claims(rec_key_s, pre_entry)

        body_matches_target = pre_sym == target_sym and (
            not target_acct or (pre_acct == target_acct if pre_acct else rec_key_s == pos_key)
        )
        key_matches_target = key_sym == target_sym and (
            not target_acct or (key_acct == target_acct if key_acct else rec_key_s == pos_key)
        )
        claims_touch_target = target_sym in claimed_symbols and (
            not target_acct or not claimed_accounts or target_acct in claimed_accounts
        )
        if not (claims_touch_target or body_matches_target or key_matches_target):
            continue

        read_ts = _parse_iso_utc(pre_entry.get("read_at_utc"))
        if read_ts is None:
            return False
        read_ny_dt = read_ts.astimezone(_NY_TZ)
        read_ny_date = read_ny_dt.date().isoformat()
        hm_secs = read_ny_dt.hour * 3600 + read_ny_dt.minute * 60 + read_ny_dt.second
        in_window = (19 * 3600 + 45 * 60) <= hm_secs < (20 * 3600)
        on_handover_date = expected_ny_date is None or read_ny_date == expected_ny_date
        is_valid_eligible = bool(
            key_body_consistent
            and len(claimed_symbols) == 1
            and len(claimed_accounts) <= 1
            and body_matches_target
            and pre_entry.get("verified") is True
            and pre_entry.get("tradable") is True
            and pre_entry.get("overnight_tradable") is True
            and pre_entry.get("overnight_halted") is False
            and pre_entry.get("in_1945_2000_et") is True
            and pre_entry.get("date_matches_handover") is True
            and in_window
            and pre_entry.get("read_at_ny_date") == read_ny_date
            and on_handover_date
        )
        bound_entries.append((read_ts, is_valid_eligible, on_handover_date))

    eligible_ts = [ts for ts, ok, _ in bound_entries if ok]
    if not eligible_ts:
        return False
    latest_eligible_ts = max(eligible_ts)
    for ts, ok, on_handover_date in bound_entries:
        if not ok and on_handover_date and ts >= latest_eligible_ts:
            return False
    return True


def _strict_nonempty_str(value: Any) -> str | None:
    """Return stripped non-empty string strictly rejecting bool/int/non-string values."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _wire_order_logical_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Stable logical identity key for a broker exit wire order (prevents duplicate consumption)."""
    acct = str(row.get("account") or "").strip().upper()
    sym = str(row.get("symbol") or "").strip().upper()
    broker_oid = _strict_nonempty_str(row.get("broker_order_id"))
    exit_oid = _strict_nonempty_str(row.get("exit_order_id"))
    if broker_oid:
        return ("broker", acct, sym, broker_oid)
    if exit_oid:
        return ("exit", acct, sym, exit_oid)
    return (
        "wire",
        acct,
        sym,
        str(row.get("ts_utc") or "").strip(),
        str(row.get("client_order_id") or "").strip(),
        str(row.get("lifecycle_id") or "").strip(),
        str(row.get("status") or "").strip().upper(),
    )


def _same_physical_path(path_a: Path, path_b: Path) -> bool:
    if path_a == path_b:
        return True
    try:
        if path_a.exists() and path_b.exists():
            return os.path.samefile(path_a, path_b)
    except OSError:
        return False
    return False


def _load_duckdb_snapshot_bundle(
    db_paths: Sequence[Path],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[Path, dict[str, list[dict[str, Any]]]]],
    list[str],
]:
    """Read each distinct opted-in DuckDB once via isolated temp copy (.duckdb+.wal) fail-closed."""
    by_cid: dict[str, dict[str, Any]] = {}
    by_symbol_candidates: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
    sources: list[dict[str, Any]] = []
    cached_tables: list[tuple[Path, dict[str, list[dict[str, Any]]]]] = []
    caveats: list[str] = []

    # F15 / R3-03 / R5 P1-1 & P1-3: Group supplied DB paths by inode, preserve all alias DB &
    # candidate WAL paths, and regroup cleanly if any supplied path changes inode mid-copy.
    max_regroup_attempts = 3
    for regroup_idx in range(max_regroup_attempts):
        by_cid = {}
        by_symbol_candidates = {}
        sources = []
        cached_tables = []
        caveats = []
        needs_regroup = False
        for (
            db_path,
            _phys_db,
            reconciled_wal,
            sidecar_err,
            candidate_wals,
            alias_dbs,
        ) in _group_duckdb_paths_by_inode(db_paths):
            meta = _duckdb_snapshot_tables_with_meta(
                db_path,
                wal_path_override=reconciled_wal,
                wal_error_override=sidecar_err,
                candidate_wal_paths=candidate_wals,
                alias_db_paths=alias_dbs,
            )
            if (
                meta.get("alias_inode_diverged") is True
                and (regroup_idx + 1) < max_regroup_attempts
            ):
                needs_regroup = True
                break
            tables = meta["tables"]
            wal_copied = bool(meta["wal_copied"])
            err = meta["error"]
            source_entry: dict[str, Any] = {
                "path": str(db_path),
                "ok": tables is not None,
                "status": "OK" if tables is not None else "UNVERIFIED",
                "opened_via_temp_copy": True,
                "wal_copied": wal_copied,
                "sha256": meta["db_sha256"],
                "db_sha256": meta["db_sha256"],
                "wal_sha256": meta["wal_sha256"],
                "combined_fingerprint": meta["combined_fingerprint"],
                "source_mutated_during_copy": bool(meta["source_mutated_during_copy"]),
                "error": err,
                "copy_caveat": None,
                "decisions_rows": 0,
                "supervised_stops_rows": 0,
                "wire_orders_rows": 0,
            }
            if tables is None:
                caveat_msg = (
                    f"Isolated temp-copy snapshot of {db_path.name} (wal_copied={wal_copied}) "
                    f"failed to open fail-closed (UNVERIFIED; possible mid-write copy race): {err}"
                )
                source_entry["copy_caveat"] = caveat_msg
                caveats.append(caveat_msg)
                sources.append(source_entry)
                continue
            if meta["source_mutated_during_copy"]:
                caveat_msg = (
                    f"Source {db_path.name} or sibling .wal changed during snapshot copy; "
                    f"combined_fingerprint={meta['combined_fingerprint']} marked UNVERIFIED."
                )
                source_entry["status"] = "UNVERIFIED"
                source_entry["copy_caveat"] = caveat_msg
                caveats.append(caveat_msg)
            cached_tables.append((db_path, tables))
            decisions = tables.get("paper_entry_decisions") or []
            source_entry["decisions_rows"] = len(decisions)
            source_entry["supervised_stops_rows"] = len(tables.get("paper_supervised_stops") or [])
            source_entry["wire_orders_rows"] = len(tables.get("paper_wire_orders") or [])
            sources.append(source_entry)

            for row in decisions:
                cid = str(row.get("client_order_id") or "").strip()
                sym = str(row.get("symbol") or "").strip().upper()
                attr = classify_origin_attribution(
                    origin=row.get("origin"),
                    entry_authority=row.get("entry_authority"),
                    adopted_external=row.get("adopted_external"),
                    source=f"duckdb:{db_path.name}",
                    client_order_id=cid or None,
                )
                if cid:
                    by_cid[cid] = attr
                if sym:
                    is_open = 1 if row.get("closed_at") is None else 0
                    decided_key = str(row.get("decided_at") or "")
                    by_symbol_candidates.setdefault(sym, []).append((is_open, decided_key, attr))
        if not needs_regroup:
            break

    by_symbol: dict[str, dict[str, Any]] = {}
    for sym, candidates in by_symbol_candidates.items():
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        by_symbol[sym] = candidates[0][2]
    return by_cid, by_symbol, sources, cached_tables, caveats


def load_origin_attribution_from_duckdb(
    db_paths: Sequence[Path],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load non-blocking read-only origin attribution and exit telemetry from DuckDB ledgers.

    Returns ``(by_client_order_id, by_symbol, source_reports)`` where ``by_symbol`` prioritizes
    open rows (``closed_at IS NULL``) and newest ``decided_at`` timestamps.
    """
    by_cid, by_symbol, sources, _, _ = _load_duckdb_snapshot_bundle(db_paths)
    return by_cid, by_symbol, sources


class _DuckdbSnapshotReadError(RuntimeError):
    """Raised when copy-only DuckDB snapshot reading fails closed on a Path source."""

    def __init__(self, failures: Sequence[tuple[Path, str]]) -> None:
        self.failures: tuple[tuple[Path, str], ...] = tuple(failures)
        self.db_path: Path | None = self.failures[0][0] if self.failures else None
        self.reader_error: str = self.failures[0][1] if self.failures else ""
        details = "; ".join(f"{path}: {err}" for path, err in self.failures)
        super().__init__(f"DuckDB snapshot read failed closed: {details}")


def _resolve_duckdb_table_pairs(
    sources: Sequence[Path | tuple[Path, dict[str, list[dict[str, Any]]]]],
) -> list[tuple[Path, dict[str, list[dict[str, Any]]]]]:
    """Normalize either Path sequence or pre-copied (Path, tables) pairs via copy-only reader,
    grouping by inode and reconciling sibling WALs so argument order never hides a WAL."""
    resolved: list[tuple[Path, dict[str, list[dict[str, Any]]]]] = []
    raw_paths = [item for item in sources if isinstance(item, Path)]
    pre_pairs = [item for item in sources if not isinstance(item, Path)]
    seen_physical_dbs: list[Path] = []
    for item_path, tables in pre_pairs:
        phys_db, _, _ = _resolve_db_and_wal_paths(item_path)
        if any(_same_physical_path(phys_db, prev_db) for prev_db in seen_physical_dbs):
            continue
        seen_physical_dbs.append(phys_db)
        resolved.append((item_path, tables))
    for regroup_idx in range(3):
        raw_resolved: list[tuple[Path, dict[str, list[dict[str, Any]]]]] = []
        raw_failures: list[tuple[Path, str]] = []
        raw_seen = list(seen_physical_dbs)
        needs_regroup = False
        for (
            db_path,
            phys_db,
            reconciled_wal,
            sidecar_err,
            candidate_wals,
            alias_dbs,
        ) in _group_duckdb_paths_by_inode(raw_paths):
            if any(_same_physical_path(phys_db, prev_db) for prev_db in raw_seen):
                continue
            raw_seen.append(phys_db)
            meta = _duckdb_snapshot_tables_with_meta(
                db_path,
                wal_path_override=reconciled_wal,
                wal_error_override=sidecar_err,
                candidate_wal_paths=candidate_wals,
                alias_db_paths=alias_dbs,
            )
            if meta.get("alias_inode_diverged") is True and regroup_idx < 2:
                needs_regroup = True
                break
            tables = meta["tables"]
            if tables is None:
                err_text = str(meta.get("error") or f"Failed to read DuckDB snapshot: {db_path}")
                raw_failures.append((db_path, err_text))
            else:
                raw_resolved.append((db_path, tables))
        if not needs_regroup:
            if raw_failures:
                raise _DuckdbSnapshotReadError(raw_failures)
            resolved.extend(raw_resolved)
            break
    return resolved


def _extract_lifecycle_ids(row: Mapping[str, Any]) -> set[str]:
    """Extract normalized lifecycle/client/broker order IDs present on a stop or wire row."""
    ids: set[str] = set()
    for field in (
        "client_order_id",
        "guard_client_order_id",
        "parent_client_order_id",
        "exit_order_id",
        "broker_order_id",
        "lifecycle_id",
    ):
        val = _strict_nonempty_str(row.get(field))
        if val:
            ids.add(val)
    return ids


def _match_wire_order_for_trigger(
    *,
    account: str,
    symbol: str,
    trigger_ids: set[str],
    trigger_dt: datetime | None,
    last_pre_trigger_dt: datetime | None,
    exact_trigger: bool,
    interval_sec: float,
    window_start_utc: datetime | None,
    window_end_utc: datetime | None,
    wire_orders: Sequence[Mapping[str, Any]],
    consumed_wire_indices: set[int],
    trigger_exit_order_id: str | None = None,
    consumed_order_keys: set[tuple[str, ...]] | None = None,
) -> tuple[
    int | None,
    Mapping[str, Any] | None,
    ExitLifecycleState,
    float | None,
    str,
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Common C7 wire matcher requiring positive identity link, role-preserving explicit exit ID
    agreement, accepted state, strict causal order on BOTH invocation and accepted_at_utc,
    observation-window bounds, and 1-to-1 consumption by logical broker order identity.

    Returns ``(matched_idx, matched_row, lifecycle_state, latency_secs, match_reason,
    rejected_candidates, discarded_wire_diagnostics)``.
    """
    t_acct = account.strip().upper()
    t_sym = symbol.strip().upper()
    t_exit_oid = _strict_nonempty_str(trigger_exit_order_id)
    rejected_candidates: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    if not t_acct or not t_sym:
        return None, None, "unknown", None, "trigger_missing_account_or_symbol", [], []

    for w_idx, w in enumerate(wire_orders):
        if w_idx in consumed_wire_indices:
            continue
        logical_key = _wire_order_logical_key(w)
        if consumed_order_keys is not None and logical_key in consumed_order_keys:
            continue
        w_acct = str(w.get("account") or "").strip().upper()
        w_sym = str(w.get("symbol") or "").strip().upper()
        if w_acct != t_acct or w_sym != t_sym:
            continue
        w_ts = _parse_iso_utc(w.get("ts_utc"))
        if w_ts is None:
            continue
        # Both observation-window bounds are strictly enforced (never accept post-window wires).
        if window_start_utc is not None and w_ts < window_start_utc:
            discarded.append(
                {
                    "account": t_acct,
                    "symbol": t_sym,
                    "broker_order_id": w.get("broker_order_id"),
                    "wire_ts_utc": w.get("ts_utc"),
                    "reason": "WIRE_ORDER_BEFORE_OBSERVATION_WINDOW",
                }
            )
            continue
        if window_end_utc is not None and w_ts > window_end_utc:
            discarded.append(
                {
                    "account": t_acct,
                    "symbol": t_sym,
                    "broker_order_id": w.get("broker_order_id"),
                    "wire_ts_utc": w.get("ts_utc"),
                    "reason": "WIRE_ORDER_AFTER_OBSERVATION_WINDOW",
                }
            )
            continue

        # Causal timestamp ordering check on wire invocation ts_utc
        if exact_trigger:
            if trigger_dt is None:
                continue
            delta = (w_ts - trigger_dt).total_seconds()
            if delta < 0.0:
                discarded.append(
                    {
                        "account": t_acct,
                        "symbol": t_sym,
                        "broker_order_id": w.get("broker_order_id"),
                        "wire_ts_utc": w.get("ts_utc"),
                        "triggered_at_utc": trigger_dt.isoformat(),
                        "reason": "WIRE_ORDER_PREDATES_TRIGGER",
                    }
                )
                continue
            if delta > 120.0:
                discarded.append(
                    {
                        "account": t_acct,
                        "symbol": t_sym,
                        "broker_order_id": w.get("broker_order_id"),
                        "wire_ts_utc": w.get("ts_utc"),
                        "triggered_at_utc": trigger_dt.isoformat(),
                        "reason": "WIRE_ORDER_OUTSIDE_TRIGGER_WINDOW",
                    }
                )
                continue
        else:
            predates_pre = isinstance(last_pre_trigger_dt, datetime) and w_ts <= last_pre_trigger_dt
            if isinstance(trigger_dt, datetime):
                if isinstance(last_pre_trigger_dt, datetime):
                    predates_win = w_ts < (trigger_dt - timedelta(seconds=float(interval_sec)))
                else:
                    predates_win = w_ts < trigger_dt
                after_horizon = (w_ts - trigger_dt).total_seconds() > 120.0
            else:
                predates_win = False
                after_horizon = False
            if predates_pre or predates_win or after_horizon:
                discarded.append(
                    {
                        "account": t_acct,
                        "symbol": t_sym,
                        "broker_order_id": w.get("broker_order_id"),
                        "wire_ts_utc": w.get("ts_utc"),
                        "first_triggered_utc": (
                            trigger_dt.isoformat() if isinstance(trigger_dt, datetime) else None
                        ),
                        "last_pre_trigger_utc": (
                            last_pre_trigger_dt.isoformat()
                            if isinstance(last_pre_trigger_dt, datetime)
                            else None
                        ),
                        "reason": (
                            "WIRE_ORDER_PREDATES_TRIGGER"
                            if (predates_pre or predates_win)
                            else "WIRE_ORDER_OUTSIDE_TRIGGER_WINDOW"
                        ),
                    }
                )
                continue

        # F14: Preserve explicit exit order ID role; a matching parent client_order_id MUST NEVER
        # override a conflicting explicit exit_order_id / broker_order_id on the wire row.
        wire_exit_oids: set[str] = set()
        for ef in ("exit_order_id", "broker_order_id"):
            ev = _strict_nonempty_str(w.get(ef))
            if ev:
                wire_exit_oids.add(ev)
        explicit_exit_id_conflict = bool(
            t_exit_oid is not None and wire_exit_oids and wire_exit_oids != {t_exit_oid}
        )

        w_ids = _extract_lifecycle_ids(w)
        state = _classify_wire_exit_lifecycle_state(w.get("status"))
        if state == "rejected":
            # Fail-closed: surface same-account rejected wire in causal window unless explicitly
            # tied to a different known lifecycle or exit order ID.
            if not explicit_exit_id_conflict and not (
                trigger_ids and w_ids and not (trigger_ids & w_ids)
            ):
                rejected_candidates.append(
                    {
                        "broker_order_id": str(w.get("broker_order_id") or ""),
                        "status": str(w.get("status") or ""),
                        "ts_utc": w_ts.isoformat(),
                        "limit_price": w.get("limit_price"),
                    }
                )
            continue

        if explicit_exit_id_conflict:
            discarded.append(
                {
                    "account": t_acct,
                    "symbol": t_sym,
                    "broker_order_id": w.get("broker_order_id"),
                    "wire_ts_utc": w.get("ts_utc"),
                    "trigger_exit_order_id": t_exit_oid,
                    "wire_exit_order_ids": sorted(wire_exit_oids),
                    "reason": "WIRE_ORDER_EXIT_ID_MISMATCH",
                }
            )
            continue

        # P1 #14: Positive shared lifecycle/exit ID link is MANDATORY to credit an exit wire!
        if not trigger_ids or not w_ids or not (trigger_ids & w_ids):
            discarded.append(
                {
                    "account": t_acct,
                    "symbol": t_sym,
                    "broker_order_id": w.get("broker_order_id"),
                    "wire_ts_utc": w.get("ts_utc"),
                    "trigger_ids": sorted(trigger_ids),
                    "wire_ids": sorted(w_ids),
                    "reason": (
                        "WIRE_ORDER_LIFECYCLE_ID_MISMATCH"
                        if (trigger_ids and w_ids)
                        else "WIRE_ORDER_NO_POSITIVE_IDENTITY_LINK"
                    ),
                }
            )
            continue

        if state in {"broker_accepted", "venue_executable", "filled"}:
            # F13: Strictly validate explicit accepted_at_utc against ISO format, invocation time,
            # observation-window bounds, AND trigger bounds for BOTH exact and polled triggers!
            raw_acc = w.get("accepted_at_utc")
            if raw_acc not in (None, ""):
                if not isinstance(raw_acc, str):
                    discarded.append(
                        {
                            "account": t_acct,
                            "symbol": t_sym,
                            "broker_order_id": w.get("broker_order_id"),
                            "accepted_at_utc": raw_acc,
                            "reason": "WIRE_ORDER_ACCEPTED_AT_INVALID",
                        }
                    )
                    continue
                accepted_ts = _parse_iso_utc(raw_acc)
                if accepted_ts is None:
                    discarded.append(
                        {
                            "account": t_acct,
                            "symbol": t_sym,
                            "broker_order_id": w.get("broker_order_id"),
                            "accepted_at_utc": raw_acc,
                            "reason": "WIRE_ORDER_ACCEPTED_AT_INVALID",
                        }
                    )
                    continue
            else:
                accepted_ts = w_ts

            if accepted_ts < w_ts:
                discarded.append(
                    {
                        "account": t_acct,
                        "symbol": t_sym,
                        "broker_order_id": w.get("broker_order_id"),
                        "wire_ts_utc": w_ts.isoformat(),
                        "accepted_at_utc": accepted_ts.isoformat(),
                        "reason": "WIRE_ORDER_ACCEPTED_BEFORE_SUBMISSION",
                    }
                )
                continue
            if window_start_utc is not None and accepted_ts < window_start_utc:
                discarded.append(
                    {
                        "account": t_acct,
                        "symbol": t_sym,
                        "broker_order_id": w.get("broker_order_id"),
                        "accepted_at_utc": accepted_ts.isoformat(),
                        "reason": "WIRE_ORDER_ACCEPTED_BEFORE_OBSERVATION_WINDOW",
                    }
                )
                continue
            if window_end_utc is not None and accepted_ts > window_end_utc:
                discarded.append(
                    {
                        "account": t_acct,
                        "symbol": t_sym,
                        "broker_order_id": w.get("broker_order_id"),
                        "accepted_at_utc": accepted_ts.isoformat(),
                        "reason": "WIRE_ORDER_ACCEPTED_AFTER_OBSERVATION_WINDOW",
                    }
                )
                continue

            if exact_trigger and trigger_dt is not None:
                acc_delta = (accepted_ts - trigger_dt).total_seconds()
                if acc_delta < 0.0:
                    discarded.append(
                        {
                            "account": t_acct,
                            "symbol": t_sym,
                            "broker_order_id": w.get("broker_order_id"),
                            "accepted_at_utc": accepted_ts.isoformat(),
                            "reason": "WIRE_ORDER_ACCEPTED_PREDATES_TRIGGER",
                        }
                    )
                    continue
                if acc_delta > 120.0:
                    discarded.append(
                        {
                            "account": t_acct,
                            "symbol": t_sym,
                            "broker_order_id": w.get("broker_order_id"),
                            "accepted_at_utc": accepted_ts.isoformat(),
                            "reason": "WIRE_ORDER_ACCEPTED_OUTSIDE_TRIGGER_WINDOW",
                        }
                    )
                    continue
                latency_secs: float | None = round(acc_delta, 3)
            else:
                acc_predates_pre = (
                    isinstance(last_pre_trigger_dt, datetime) and accepted_ts <= last_pre_trigger_dt
                )
                if isinstance(trigger_dt, datetime):
                    if isinstance(last_pre_trigger_dt, datetime):
                        acc_predates_win = accepted_ts < (
                            trigger_dt - timedelta(seconds=float(interval_sec))
                        )
                    else:
                        acc_predates_win = accepted_ts < trigger_dt
                    acc_after_horizon = (accepted_ts - trigger_dt).total_seconds() > 120.0
                else:
                    acc_predates_win = False
                    acc_after_horizon = False
                if acc_predates_pre or acc_predates_win or acc_after_horizon:
                    discarded.append(
                        {
                            "account": t_acct,
                            "symbol": t_sym,
                            "broker_order_id": w.get("broker_order_id"),
                            "accepted_at_utc": accepted_ts.isoformat(),
                            "reason": (
                                "WIRE_ORDER_ACCEPTED_PREDATES_TRIGGER"
                                if (acc_predates_pre or acc_predates_win)
                                else "WIRE_ORDER_ACCEPTED_OUTSIDE_TRIGGER_WINDOW"
                            ),
                        }
                    )
                    continue
                latency_secs = None

            consumed_wire_indices.add(w_idx)
            if consumed_order_keys is not None:
                consumed_order_keys.add(logical_key)
            return (
                w_idx,
                w,
                state,
                latency_secs,
                "matched_same_account_bound_accepted_exit",
                rejected_candidates,
                discarded,
            )

        # Positively bound non-accepted wire (requested / waiting_rate_slot / unknown)
        return (
            w_idx,
            w,
            state,
            None,
            f"matched_same_account_non_accepted_{state}",
            rejected_candidates,
            discarded,
        )

    if rejected_candidates:
        return (
            None,
            None,
            "rejected",
            None,
            "only_rejected_same_account_wire_orders",
            rejected_candidates,
            discarded,
        )
    if discarded:
        return (
            None,
            None,
            "unknown",
            None,
            str(discarded[-1].get("reason") or "no_matching_bound_wire_order"),
            rejected_candidates,
            discarded,
        )
    return None, None, "unknown", None, "no_matching_same_account_wire_order", [], []


def _extract_duckdb_trigger_latency_events(
    sources: Sequence[Path | tuple[Path, dict[str, list[dict[str, Any]]]]],
    *,
    window_start_utc: datetime | None,
    window_end_utc: datetime | None,
    consumed_order_keys: set[tuple[str, ...]] | None = None,
    reconcile_meta_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Surface trigger-to-exit evidence with strict account + positive lifecycle/order-ID binding.

    Uses the unified C7 wire matcher requiring a positive identity link, role-preserving explicit
    exit order ID agreement, accepted state, causal timestamp order (>= trigger), both
    observation-window bounds, and 1-to-1 consumption by logical broker order identity.
    """
    events: list[dict[str, Any]] = []
    shared_consumed_keys: set[tuple[str, ...]] = (
        consumed_order_keys if consumed_order_keys is not None else set()
    )
    for db_path, tables in _resolve_duckdb_table_pairs(sources):
        stops = tables.get("paper_supervised_stops") or []
        wire = tables.get("paper_wire_orders") or []
        wire_exits: list[dict[str, Any]] = []
        seen_wire_keys: set[tuple[str, ...]] = set()
        for row in wire:
            order_type = str(row.get("order_type") or "")
            if not order_type.startswith(("STOP_LIMIT_SUPERVISED_EXIT", "STOP_MARKET_FAST_EXIT")):
                continue
            ts = _parse_iso_utc(row.get("ts_utc"))
            acct = str(row.get("account") or "").strip().upper()
            sym = str(row.get("symbol") or "").strip().upper()
            if ts is None or not sym or not acct:
                continue
            row_copy = dict(row)
            lkey = _wire_order_logical_key(row_copy)
            if lkey in seen_wire_keys:
                continue
            seen_wire_keys.add(lkey)
            wire_exits.append(row_copy)
        wire_exits.sort(
            key=lambda r: (str(r.get("ts_utc") or ""), str(r.get("broker_order_id") or ""))
        )
        consumed_wire: set[int] = set()

        for stop in stops:
            if str(stop.get("status") or "").strip().upper() != "TRIGGERED":
                continue
            trig_ts = _parse_iso_utc(stop.get("ts_utc"))
            stop_acct_raw = str(stop.get("account") or "").strip()
            sym = str(stop.get("symbol") or "").strip().upper()
            if trig_ts is None or not sym:
                continue
            if window_start_utc is not None and trig_ts < window_start_utc:
                continue
            if window_end_utc is not None and trig_ts > window_end_utc:
                continue

            stop_ids = _extract_lifecycle_ids(stop)
            stop_exit_oid = _strict_nonempty_str(stop.get("exit_order_id"))
            stop_cid = _strict_nonempty_str(stop.get("client_order_id"))
            (
                _m_idx,
                matched_exit,
                matched_state,
                latency_secs,
                match_reason,
                rejected_candidates,
                _discarded,
            ) = _match_wire_order_for_trigger(
                account=stop_acct_raw,
                symbol=sym,
                trigger_ids=stop_ids,
                trigger_dt=trig_ts,
                last_pre_trigger_dt=None,
                exact_trigger=True,
                interval_sec=DEFAULT_INTERVAL_SEC,
                window_start_utc=window_start_utc,
                window_end_utc=window_end_utc,
                wire_orders=wire_exits,
                consumed_wire_indices=consumed_wire,
                trigger_exit_order_id=stop_exit_oid,
                consumed_order_keys=shared_consumed_keys,
            )

            if reconcile_meta_out is not None:
                matched_wire_exit_oids: set[str] = set()
                if matched_exit is not None:
                    for ef in ("exit_order_id", "broker_order_id"):
                        ev_oid = _strict_nonempty_str(matched_exit.get(ef))
                        if ev_oid:
                            matched_wire_exit_oids.add(ev_oid)
                reconcile_meta_out.append(
                    {
                        "account": stop_acct_raw.upper(),
                        "symbol": sym,
                        "triggered_dt": trig_ts,
                        "stop_ids": set(stop_ids),
                        "stop_exit_oid": stop_exit_oid,
                        "stop_client_order_id": stop_cid,
                        "matched_wire_exit_oids": matched_wire_exit_oids,
                        "exit_lifecycle_state": matched_state,
                    }
                )

            events.append(
                {
                    "source": f"duckdb:{db_path.name}",
                    "account": stop_acct_raw,
                    "symbol": sym,
                    "session": str(stop.get("session") or ""),
                    "triggered_at_utc": trig_ts.isoformat(),
                    "exit_lifecycle_state": matched_state,
                    "match_reason": match_reason,
                    "exit_order_id": (
                        str(matched_exit.get("broker_order_id") or "")
                        if matched_exit is not None
                        else None
                    ),
                    "exit_order_status": (
                        str(matched_exit.get("status") or "") if matched_exit is not None else None
                    ),
                    "exit_order_type": (
                        str(matched_exit.get("order_type") or "")
                        if matched_exit is not None
                        else None
                    ),
                    "rung_limit_price": (
                        matched_exit.get("limit_price") if matched_exit is not None else None
                    ),
                    "rejected_same_account_orders": rejected_candidates,
                    "trigger_to_accepted_secs": latency_secs,
                    "latency_measurement_basis": (
                        "duckdb_trigger_to_wire_invocation" if latency_secs is not None else None
                    ),
                    "timestamp_semantics": "ladder_invocation_time_not_venue_acceptance",
                }
            )
    return events


def _extract_duckdb_wire_exit_orders(
    sources: Sequence[Path | tuple[Path, dict[str, list[dict[str, Any]]]]],
    *,
    window_start_utc: datetime | None,
    window_end_utc: datetime | None,
) -> list[dict[str, Any]]:
    """Read copied paper_wire_orders exit rows in the observation window (copy-only, C7),
    deduplicated by logical broker order identity across sources."""
    rows_out: list[dict[str, Any]] = []
    seen_logical_keys: set[tuple[str, ...]] = set()
    for db_path, tables in _resolve_duckdb_table_pairs(sources):
        for row in tables.get("paper_wire_orders") or ():
            order_type = str(row.get("order_type") or "")
            if not order_type.startswith(("STOP_LIMIT_SUPERVISED_EXIT", "STOP_MARKET_FAST_EXIT")):
                continue
            ts = _parse_iso_utc(row.get("ts_utc"))
            if ts is None:
                continue
            if window_start_utc is not None and ts < window_start_utc:
                continue
            if window_end_utc is not None and ts > window_end_utc:
                continue
            out_item = {
                "source": f"duckdb:{db_path.name}",
                "opened_via_temp_copy": True,
                "ts_utc": ts.isoformat(),
                "account": str(row.get("account") or ""),
                "broker_order_id": str(row.get("broker_order_id") or ""),
                "client_order_id": str(row.get("client_order_id") or ""),
                "parent_client_order_id": str(row.get("parent_client_order_id") or ""),
                "exit_order_id": str(row.get("exit_order_id") or ""),
                "lifecycle_id": str(row.get("lifecycle_id") or ""),
                "accepted_at_utc": row.get("accepted_at_utc"),
                "symbol": str(row.get("symbol") or "").strip().upper(),
                "side": str(row.get("side") or ""),
                "qty": row.get("qty"),
                "order_type": order_type,
                "limit_price": row.get("limit_price"),
                "session": str(row.get("session") or ""),
                "status": str(row.get("status") or ""),
                "exit_lifecycle_state": _classify_wire_exit_lifecycle_state(row.get("status")),
                "timestamp_semantics": "ladder_invocation_time_not_venue_acceptance",
                "wire_columns_note": (
                    "paper_wire_orders omits time_in_force, extended_hours, cancels, "
                    "refused submits, and later order-status updates (SPEC.md C7)."
                ),
            }
            lkey = _wire_order_logical_key(out_item)
            if lkey in seen_logical_keys:
                continue
            seen_logical_keys.add(lkey)
            rows_out.append(out_item)
    rows_out.sort(key=lambda item: (item["ts_utc"], item["symbol"], item["broker_order_id"]))
    return rows_out


def _compact_coverage_doc(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical coverage fields into a compact JSONL-safe dictionary.

    Preserves missing or non-list ``share_protection_table`` fail-closed without normalizing
    it to ``[]``.
    """
    has_table = "share_protection_table" in doc
    raw_rows = doc.get("share_protection_table")
    compact: dict[str, Any] = {
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "environment": doc.get("environment"),
        "paper_only": doc.get("paper_only"),
        "live_execution_enabled": doc.get("live_execution_enabled"),
        "session": doc.get("session"),
        "inputs_hash": doc.get("inputs_hash"),
        "complete": doc.get("complete"),
        "accounts_not_read": doc.get("accounts_not_read"),
        "orders_unreadable_accounts": doc.get("orders_unreadable_accounts"),
        "orders_truncated": doc.get("orders_truncated"),
        "order_book_truncated": doc.get("order_book_truncated"),
        "exhaustive_order_book": doc.get("exhaustive_order_book"),
        "exhaustive_order_book_certified": doc.get("exhaustive_order_book_certified"),
        "completeness_flags": doc.get("completeness_flags"),
        "warnings": doc.get("warnings"),
        "tags": doc.get("tags"),
        "all_shares_protected": doc.get("all_shares_protected"),
        "position_shares_total": doc.get("position_shares_total"),
        "natively_protected_shares": doc.get("natively_protected_shares"),
        "synthetically_supervised_shares": doc.get("synthetically_supervised_shares"),
        "unprotected_shares_count": doc.get("unprotected_shares_count"),
        "fractional_unprotected_qty": doc.get("fractional_unprotected_qty"),
        "fractional_protection_policy": doc.get("fractional_protection_policy"),
        "entry_hold": doc.get("entry_hold"),
        "entry_hold_positions": doc.get("entry_hold_positions"),
        "ledger_broker_delta": doc.get("ledger_broker_delta"),
        "last_feed_trade_utc": doc.get("last_feed_trade_utc"),
    }
    if has_table:
        if isinstance(raw_rows, list):
            compact["share_protection_table"] = [
                dict(row) if isinstance(row, Mapping) else row for row in raw_rows
            ]
        else:
            compact["share_protection_table"] = raw_rows
    return compact


def _compact_status_doc(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract file-identity, C5-C8, and origin fields from paper_farm_execution_status.json."""
    active_positions_summary: list[dict[str, Any]] = []
    raw_positions = doc.get("active_positions")
    if isinstance(raw_positions, list):
        for pos in raw_positions:
            if not isinstance(pos, Mapping):
                continue
            active_positions_summary.append(
                {
                    "account": pos.get("account"),
                    "symbol": pos.get("symbol"),
                    "side": pos.get("side"),
                    "qty": pos.get("qty"),
                    "client_order_id": pos.get("client_order_id"),
                    "lifecycle_id": pos.get("lifecycle_id"),
                    "broker_order_id": pos.get("broker_order_id"),
                    "broker_exit_order": pos.get("broker_exit_order"),
                    "broker_stop_order_id": pos.get("broker_stop_order_id"),
                    "entry_origin": pos.get("entry_origin"),
                    "entry_authority": pos.get("entry_authority"),
                    "adopted_external": pos.get("adopted_external"),
                    "exit_triggered": pos.get("exit_triggered"),
                    "exit_repeg_count": pos.get("exit_repeg_count"),
                    "last_exit_repeg_reason": pos.get("last_exit_repeg_reason"),
                    "exit_order_id": pos.get("exit_order_id"),
                    "exit_cancel_requested": pos.get("exit_cancel_requested"),
                    "exit_predecessor_terminal": pos.get("exit_predecessor_terminal"),
                    "exit_successor_accepted": pos.get("exit_successor_accepted"),
                    "exit_order_tif": pos.get("exit_order_tif"),
                    "exit_rung_final": pos.get("exit_rung_final"),
                    "exit_residual_qty": pos.get("exit_residual_qty"),
                    "protection_fault_code": pos.get("protection_fault_code"),
                    "protection_fault_count": pos.get("protection_fault_count"),
                    "active_session": pos.get("active_session"),
                    "order_mode": pos.get("order_mode"),
                    "last_price_source": pos.get("last_price_source"),
                    "last_trade_utc": pos.get("last_trade_utc"),
                    "price_age_secs": pos.get("price_age_secs"),
                }
            )
    raw_dp_obj = doc.get("data_plane")
    raw_dp: Mapping[str, Any] = raw_dp_obj if isinstance(raw_dp_obj, Mapping) else {}
    raw_sc_obj = doc.get("stop_coverage")
    raw_sc: Mapping[str, Any] = raw_sc_obj if isinstance(raw_sc_obj, Mapping) else {}
    raw_sf_obj = doc.get("supervision_faults")
    raw_sf: Mapping[str, Any] = raw_sf_obj if isinstance(raw_sf_obj, Mapping) else {}
    raw_lt_obj = doc.get("last_trade_utc")
    raw_lt: Mapping[str, Any] = raw_lt_obj if isinstance(raw_lt_obj, Mapping) else {}
    raw_rpm_obj = doc.get("rate_budget_live_rpm")
    raw_rpm: Mapping[str, Any] = raw_rpm_obj if isinstance(raw_rpm_obj, Mapping) else {}
    raw_per_acct = raw_rpm.get("per_account")
    account_counters: dict[str, dict[str, int]] = {}
    if isinstance(raw_per_acct, Mapping):
        for acct_k, acct_v in sorted(raw_per_acct.items()):
            if not isinstance(acct_v, Mapping):
                continue
            ctrs = acct_v.get("counters")
            if isinstance(ctrs, Mapping):
                account_counters[str(acct_k)] = {
                    str(ck): int(cv)
                    for ck, cv in ctrs.items()
                    if isinstance(cv, int) and not isinstance(cv, bool)
                }
    raw_vh_obj = doc.get("venue_order_handles")
    venue_overnight_flags: dict[str, Any] = {}
    if isinstance(raw_vh_obj, Mapping):
        vh_venues = raw_vh_obj.get("venues")
        if isinstance(vh_venues, Mapping):
            for vname, vinfo in sorted(vh_venues.items()):
                if isinstance(vinfo, Mapping) and "supports_extended_overnight_24x5" in vinfo:
                    venue_overnight_flags[str(vname)] = vinfo["supports_extended_overnight_24x5"]
    return {
        "generated_at_utc": doc.get("generated_at_utc"),
        "status": doc.get("status"),
        "event_type": doc.get("event_type"),
        "pid": doc.get("pid"),
        "process_id": doc.get("process_id"),
        "process_epoch": doc.get("process_epoch"),
        "started_at_utc": doc.get("started_at_utc"),
        "boot_id": doc.get("boot_id"),
        "active_session": doc.get("active_session"),
        "paper_only": doc.get("paper_only"),
        "live_execution_enabled": doc.get("live_execution_enabled"),
        "micro_live_1share_enabled": doc.get("micro_live_1share_enabled"),
        "dynamic_confidence_sizing_enabled": doc.get("dynamic_confidence_sizing_enabled"),
        "auto_leverage_high_confidence_enabled": doc.get("auto_leverage_high_confidence_enabled"),
        "last_trade_utc": dict(raw_lt),
        "supervision_faults": dict(raw_sf),
        "venue_supports_extended_overnight_24x5": venue_overnight_flags,
        "account_counters": account_counters,
        "entry_fault": doc.get("entry_fault"),
        "entry_hold": doc.get("entry_hold"),
        "entry_holds": doc.get("entry_holds"),
        "active_positions_count": doc.get("active_positions_count"),
        "protection_faults": doc.get("protection_faults"),
        "data_plane": {
            "data_stale_after_secs": raw_dp.get("data_stale_after_secs"),
            "data_stale_symbols": list(raw_dp.get("data_stale_symbols") or []),
            "rest_fallback_after_secs": raw_dp.get("rest_fallback_after_secs"),
            "rest_polls": raw_dp.get("rest_polls"),
            "stream_faults": dict(raw_dp.get("stream_faults") or {})
            if isinstance(raw_dp.get("stream_faults"), Mapping)
            else {},
            "streams_ended": list(raw_dp.get("streams_ended") or []),
            "trade_update_fill_events": raw_dp.get("trade_update_fill_events"),
            "trade_update_streams": raw_dp.get("trade_update_streams"),
        },
        "stop_coverage": {
            "reconcile_secs": raw_sc.get("reconcile_secs"),
            "last_actions": list(raw_sc.get("last_actions") or []),
            "reconcile_faults": raw_sc.get("reconcile_faults"),
            "adoption_skipped": dict(raw_sc.get("adoption_skipped") or {})
            if isinstance(raw_sc.get("adoption_skipped"), Mapping)
            else {},
        },
        "active_positions": active_positions_summary,
    }


def _resolve_row_origin(
    *,
    account: str,
    symbol: str,
    guard_client_order_id: str | None,
    origin_map: Mapping[str, Mapping[str, Any]] | None,
    duckdb_by_cid: Mapping[str, dict[str, Any]],
    duckdb_by_sym: Mapping[str, dict[str, Any]],
    status_doc: Mapping[str, Any] | None,
    sample_origin_map: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Resolve position origin via explicit map -> DuckDB -> status active_positions -> UNKNOWN."""
    pos_key = f"{account}:{symbol}" if account else symbol
    for mapping, source_label in (
        (origin_map, "explicit_origin_map"),
        (sample_origin_map, "sample_origin_attribution"),
    ):
        if not mapping:
            continue
        for candidate_key in (guard_client_order_id, pos_key, symbol):
            if candidate_key and candidate_key in mapping:
                entry = mapping[candidate_key]
                if isinstance(entry, Mapping):
                    classified = classify_origin_attribution(
                        origin=entry.get("origin") or entry.get("entry_origin"),
                        entry_authority=entry.get("entry_authority"),
                        adopted_external=entry.get("adopted_external"),
                        source=str(entry.get("source") or source_label),
                        client_order_id=guard_client_order_id
                        or (
                            str(entry.get("client_order_id"))
                            if entry.get("client_order_id")
                            else None
                        ),
                    )
                    if (
                        source_label == "sample_origin_attribution"
                        and classified["origin_class"] == "UNKNOWN_ORIGIN"
                        and not classified["adopted_origin_ambiguous"]
                    ):
                        continue
                    return classified
    if guard_client_order_id and guard_client_order_id in duckdb_by_cid:
        return dict(duckdb_by_cid[guard_client_order_id])
    if symbol in duckdb_by_sym:
        return dict(duckdb_by_sym[symbol])
    if isinstance(status_doc, Mapping):
        active_positions = status_doc.get("active_positions")
        if isinstance(active_positions, list):
            for pos in active_positions:
                if not isinstance(pos, Mapping):
                    continue
                p_cid = str(pos.get("client_order_id") or "").strip()
                p_sym = str(pos.get("symbol") or "").strip().upper()
                p_acct = str(pos.get("account") or "").strip()
                if (guard_client_order_id and p_cid == guard_client_order_id) or (
                    p_sym == symbol and (not p_acct or not account or p_acct == account)
                ):
                    return classify_origin_attribution(
                        origin=pos.get("entry_origin") or pos.get("origin"),
                        entry_authority=pos.get("entry_authority"),
                        adopted_external=pos.get("adopted_external"),
                        source="status_active_positions",
                        client_order_id=p_cid or guard_client_order_id,
                    )
    return classify_origin_attribution(
        origin=None,
        entry_authority=None,
        adopted_external=False,
        source="unresolved",
        client_order_id=guard_client_order_id,
    )


def _sample_time_axis(
    sample: Mapping[str, Any], idx: int
) -> tuple[float, datetime | None, bool, bool]:
    """Return (time_secs, sampler_wall_utc_dt, mono_present, mono_valid).

    R3-02: Never substitute producer ``coverage.generated_at_utc`` for the independent sampler
    wall clock ``sampled_at_utc``; missing or invalid ``sampled_at_utc`` returns ``None``.
    Rejects bool, NaN, and Inf monotonic values instead of silently passing them through.
    """
    sampled_dt = _parse_iso_utc(sample.get("sampled_at_utc"))
    cov = sample.get("coverage")
    gen_dt = _parse_iso_utc(cov.get("generated_at_utc")) if isinstance(cov, Mapping) else None
    fallback_dt = sampled_dt or gen_dt
    has_mono = "sampled_at_mono_secs" in sample and sample.get("sampled_at_mono_secs") is not None
    raw_mono = sample.get("sampled_at_mono_secs")
    if has_mono:
        if (
            isinstance(raw_mono, (int, float))
            and not isinstance(raw_mono, bool)
            and math.isfinite(float(raw_mono))
        ):
            return float(raw_mono), sampled_dt, True, True
        fallback_t = fallback_dt.timestamp() if fallback_dt is not None else float(idx)
        return fallback_t, sampled_dt, True, False
    if fallback_dt is not None:
        return fallback_dt.timestamp(), sampled_dt, False, True
    return float(idx), None, False, False


def _row_orders_readable_valid(row: Mapping[str, Any]) -> bool:
    """Shared strict-boolean orders_readable predicate for both streaming and replay (R3-07).

    Allows absent/None (frozen optional schema) or literal ``True``; rejects ``False`` and any
    non-boolean value (e.g. ``"unreadable"`` or integers).
    """
    val = row.get("orders_readable")
    return val is None or val is True


def _is_coverage_complete_for_clearance(cov: Mapping[str, Any]) -> bool:
    """Shared completeness and per-row integrity check for gap-clearance (stream + replay)."""
    if cov.get("complete") is not True:
        return False
    if cov.get("schema_version") != COVERAGE_MANIFEST_SCHEMA:
        return False
    if _parse_iso_utc(cov.get("generated_at_utc")) is None:
        return False
    acct_not_read = cov.get("accounts_not_read")
    if not isinstance(acct_not_read, list) or len(acct_not_read) > 0:
        return False
    orders_unreadable = cov.get("orders_unreadable_accounts")
    if orders_unreadable is not None and (
        not isinstance(orders_unreadable, list) or len(orders_unreadable) > 0
    ):
        return False
    pos_total = _parse_nonneg_int(cov.get("position_shares_total"))
    native_total = _parse_nonneg_int(cov.get("natively_protected_shares"))
    synth_total = _parse_nonneg_int(cov.get("synthetically_supervised_shares"))
    unprot_total = _parse_nonneg_int(cov.get("unprotected_shares_count"))
    if pos_total is None or native_total is None or synth_total is None or unprot_total is None:
        return False
    raw_table = cov.get("share_protection_table")
    if not isinstance(raw_table, list):
        return False
    if (
        cov.get("orders_truncated") is True
        or cov.get("order_book_truncated") is True
        or cov.get("exhaustive_order_book") is False
        or cov.get("exhaustive_order_book_certified") is False
    ):
        return False
    for flag_field in ("completeness_flags", "warnings", "tags"):
        raw_flags = cov.get(flag_field)
        if raw_flags is None:
            continue
        if isinstance(raw_flags, list):
            if any("ORDERS_TRUNCATED" in str(flg).upper() for flg in raw_flags):
                return False
        elif isinstance(raw_flags, Mapping):
            if any("TRUNCATED" in str(fk).upper() and fv for fk, fv in raw_flags.items()):
                return False
        else:
            return False
    session = str(cov.get("session") or "").strip().upper()
    row_whole_sum = 0
    row_native_sum = 0
    row_synth_sum = 0
    row_unprot_sum = 0
    for row in raw_table:
        if not isinstance(row, Mapping):
            return False
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            return False
        if not _row_orders_readable_valid(row):
            return False
        w = _parse_nonneg_int(row.get("whole_shares"))
        rn = _parse_nonneg_int(row.get("natively_protected_shares"))
        rs = _parse_nonneg_int(row.get("synthetically_supervised_shares"))
        ru = _parse_nonneg_int(row.get("unprotected_shares_count"))
        rr_raw = row.get("resting_stop_shares")
        rr = _parse_nonneg_int(rr_raw) if rr_raw is not None else 0
        if w is None or rn is None or rs is None or ru is None or rr is None:
            return False
        if _parse_signed_decimal(row.get("position_qty")) is None:
            return False
        if session != "CLOSED" and (rn + rs + ru != w):
            return False
        row_whole_sum += w
        row_native_sum += rn
        row_synth_sum += rs
        row_unprot_sum += ru
    return not (
        row_whole_sum != pos_total
        or row_native_sum != native_total
        or row_synth_sum != synth_total
        or row_unprot_sum != unprot_total
    )


def _row_is_in_gap(row: Mapping[str, Any], session: str) -> tuple[bool, str | None, int]:
    """Determine whether a share_protection_table row is currently in a protection gap."""
    unprot_parsed = _parse_nonneg_int(row.get("unprotected_shares_count"))
    unprot = unprot_parsed if unprot_parsed is not None else 0
    whole_parsed = _parse_nonneg_int(row.get("whole_shares"))
    native_parsed = _parse_nonneg_int(row.get("natively_protected_shares"))
    synth_parsed = _parse_nonneg_int(row.get("synthetically_supervised_shares"))
    reason = _normalize_reason(row.get("unprotected_reason"))
    mode = str(row.get("mode") or "").strip()
    if session == "CLOSED":
        if reason in (None, "MARKET_CLOSED") and mode in ("", "UNPROTECTED:MARKET_CLOSED"):
            return False, reason, unprot
        # Non-MARKET_CLOSED faults in CLOSED still surface if unprotected_reason is unexpected.
        return False, reason, unprot
    mode_unprot = mode.startswith("UNPROTECTED:") and mode != "UNPROTECTED:MARKET_CLOSED"
    reason_gap = reason is not None and reason != "MARKET_CLOSED"
    unaccounted_held = 0
    if (
        whole_parsed is not None
        and native_parsed is not None
        and synth_parsed is not None
        and whole_parsed > (native_parsed + synth_parsed)
    ):
        unaccounted_held = whole_parsed - (native_parsed + synth_parsed)
    effective_unprot = max(unprot, unaccounted_held)
    in_gap = (
        effective_unprot > 0 or reason_gap or mode_unprot or row.get("orders_readable") is False
    )
    effective_reason = reason
    if effective_reason is None and mode_unprot:
        effective_reason = mode.removeprefix("UNPROTECTED:") or "UNPROTECTED"
    elif effective_reason is None and row.get("orders_readable") is False:
        effective_reason = "ORDERS_UNREADABLE"
    elif effective_reason is None and unaccounted_held > 0:
        effective_reason = "UNACCOUNTED_HELD_SHARES"
    return in_gap, effective_reason, effective_unprot


def _collect_forbidden_exit_faults(
    sample_index: int,
    sampled_at_utc: str | None,
    coverage: Mapping[str, Any] | None,
    status: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect all protection faults and forbidden C7 exit faults for one sample."""
    all_faults: list[dict[str, Any]] = []
    forbidden_exit_faults: list[dict[str, Any]] = []

    def _record(source: str, symbol: str, code: str, detail: Any = None) -> None:
        entry = {
            "sample_index": sample_index,
            "sampled_at_utc": sampled_at_utc,
            "source": source,
            "symbol": symbol,
            "code": code,
            "detail": detail,
        }
        all_faults.append(entry)
        if code in FORBIDDEN_EXIT_FAULT_CODES:
            forbidden_exit_faults.append(entry)

    if isinstance(status, Mapping):
        pf = status.get("protection_faults")
        if isinstance(pf, Mapping):
            for sym, info in sorted(pf.items()):
                if isinstance(info, Mapping):
                    code = str(info.get("code") or "").strip()
                    if code:
                        _record("status.protection_faults", str(sym), code, dict(info))
                elif info not in (None, "", False):
                    _record("status.protection_faults", str(sym), str(info), info)
        active_positions = status.get("active_positions")
        if isinstance(active_positions, list):
            for pos in active_positions:
                if not isinstance(pos, Mapping):
                    continue
                code = _normalize_reason(pos.get("protection_fault_code"))
                if code:
                    _record(
                        "status.active_positions",
                        str(pos.get("symbol") or ""),
                        code,
                        {"consecutive": pos.get("protection_fault_count")},
                    )
    if isinstance(coverage, Mapping):
        rows = coverage.get("share_protection_table")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                code = _normalize_reason(row.get("protection_fault_code"))
                if code:
                    _record(
                        "coverage.share_protection_table",
                        str(row.get("symbol") or ""),
                        code,
                        {
                            "account": row.get("account"),
                            "consecutive": row.get("protection_fault_count"),
                        },
                    )
    return all_faults, forbidden_exit_faults


def canonical_receipt_sha256(receipt_without_sha: Mapping[str, Any]) -> str:
    """Compute deterministic 64-hex SHA-256 digest of a receipt payload excluding receipt_sha256."""
    body = {k: v for k, v in receipt_without_sha.items() if k != "receipt_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    interval_sec: float = DEFAULT_INTERVAL_SEC,
    max_stale_secs: float | None = None,
    max_gap_secs: float = DEFAULT_MAX_GAP_SECS,
    max_guard_price_age_secs: float = DEFAULT_MAX_GUARD_PRICE_AGE_SECS,
    future_skew_tolerance_secs: float = DEFAULT_FUTURE_SKEW_TOLERANCE_SECS,
    expected_environment: Literal["LIVE", "PAPER"] = DEFAULT_EXPECTED_ENVIRONMENT,
    require_overnight_window: bool = False,
    durable_event_sequence_verified: bool = False,
    origin_map: Mapping[str, Mapping[str, Any]] | None = None,
    pre_handover_eligibility: Mapping[str, Mapping[str, Any]] | None = None,
    decisions_db_paths: Sequence[Path] = (),
    out_jsonl_path: Path | None = None,
    recorded_gap_transitions: Sequence[Mapping[str, Any]] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pure fail-closed evaluator for C1-C8 & R13 over a sequence of sample records.

    Returns ``(receipt_dict, gap_transition_records)``.
    """
    if not isinstance(require_overnight_window, bool):
        raise TypeError(
            "require_overnight_window must be a strict bool, "
            f"got {type(require_overnight_window).__name__}: {require_overnight_window!r}"
        )
    if not isinstance(durable_event_sequence_verified, bool):
        raise TypeError(
            "durable_event_sequence_verified must be a strict bool, "
            f"got {type(durable_event_sequence_verified).__name__}: "
            f"{durable_event_sequence_verified!r}"
        )
    resolved_interval = _validate_positive_finite_float("interval_sec", interval_sec)
    if resolved_interval > MAX_ALLOWED_INTERVAL_SEC:
        raise ValueError(
            f"interval_sec must be finite in (0, {MAX_ALLOWED_INTERVAL_SEC}], got {interval_sec!r}"
        )
    resolved_max_stale = (
        _validate_positive_finite_float("max_stale_secs", max_stale_secs)
        if max_stale_secs is not None
        else max(DEFAULT_MAX_STALE_SECS, 2.0 * resolved_interval)
    )
    resolved_max_gap = _validate_positive_finite_float("max_gap_secs", max_gap_secs)
    resolved_max_guard_price_age = _validate_positive_finite_float(
        "max_guard_price_age_secs", max_guard_price_age_secs
    )
    resolved_future_skew_tol = _validate_nonneg_finite_float(
        "future_skew_tolerance_secs", future_skew_tolerance_secs
    )
    # P1 #8 / F08: Strictly enforce <= 5.0s polling upper bound before any rounding.
    unknown_poll_gap_threshold = min(
        MAX_ALLOWED_INTERVAL_SEC,
        max(resolved_interval, resolved_interval * 1.25),
    )
    expected_paper_only = expected_environment == "PAPER"

    duckdb_by_cid, duckdb_by_sym, db_sources, cached_duckdb_tables, duckdb_snapshot_caveats = (
        _load_duckdb_snapshot_bundle(decisions_db_paths)
        if decisions_db_paths
        else ({}, {}, [], [], [])
    )
    sampling_mode = "json_only_with_posthoc_duckdb_copy" if decisions_db_paths else "json_only"

    sample_count = len(samples)
    if sample_count == 0:
        empty_checks: dict[str, dict[str, Any]] = {
            cid: {
                "status": "FAIL",
                "reasons": ["NO_SAMPLES"],
                "details": {},
            }
            for cid in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "R13")
        }
        receipt_body: dict[str, Any] = {
            "schema_version": OBSERVATION_RECEIPT_SCHEMA,
            "generator": GENERATOR_NAME,
            "read_only": True,
            "broker_calls": 0,
            "sampling_mode": sampling_mode,
            "live_duckdb_opened_during_sampling": False,
            "duckdb_copy_only_enforced": DUCKDB_COPY_ONLY_SAFETY,
            "duckdb_snapshot_caveats": duckdb_snapshot_caveats,
            "collection_status": "COLLECTION_FAILED",
            "certification_verdict": "FAIL",
            "sufficiency_status": SUFFICIENCY_STATUS,
            "sufficiency_caveat": SUFFICIENCY_CAVEAT,
            "stage_manifest_protection_gate_passed": False,
            "stage_manifest_protection_gate_note": STAGE_MANIFEST_PROTECTION_GATE_NOTE,
            "refutation_caveats": dict(REFUTATION_CAVEATS),
            "observed_schema_keys": {
                "coverage_keys": [],
                "status_keys": [],
                "status_data_plane_keys": [],
                "status_stop_coverage_keys": [],
                "absent_optional_fields": ["reconcile_health"],
                "release_stage_manifest_note": (
                    "Live release directories (e.g. 20261201T034403Z) may omit "
                    "LIVE_E2E_STAGE_MANIFEST.json and status.reconcile_health; "
                    "the verifier inspects present fields gracefully without requiring them."
                ),
            },
            "file_identity": {
                "expected_environment": expected_environment,
                "expected_paper_only": expected_paper_only,
                "ok": False,
                "violations": [{"code": "NO_SAMPLES", "detail": "No samples to verify identity"}],
            },
            "window_start_utc": None,
            "window_end_utc": None,
            "window_duration_secs": 0.0,
            "sample_count": 0,
            "interval_sec": float(interval_sec),
            "max_stale_secs": resolved_max_stale,
            "max_gap_bound_secs": resolved_max_gap,
            "sessions_observed": [],
            "overnight_handover_observed": False,
            "empty_book": True,
            "overnight_supervision_state": "NO_OVERNIGHT_SAMPLES",
            "observed_zero_unprotected_at_all_polls": False,
            "continuous_zero_unprotected_held": False,
            "continuous_invariant_breach_observed": False,
            "retrospective_scanner_gap_le_60s": False,
            "peak_unprotected_shares": 0,
            "positive_unprotected_samples_count": 0,
            "positive_unprotected_samples": [],
            "unknown_interval_count": 0,
            "total_unknown_interval_secs": 0.0,
            "unknown_intervals": [],
            "max_gap_secs_overall": 0.0,
            "max_scanner_gap_secs": 0.0,
            "max_unknown_origin_gap_secs": 0.0,
            "gap_episodes_count": 0,
            "gap_episodes": [],
            "overall_gaps_exceeding_bound": [],
            "scanner_gaps_exceeding_bound": [],
            "unknown_origin_gaps_exceeding_bound": [],
            "freshness": {
                "distinct_generated_at_count": 0,
                "distinct_mtime_ns_count": 0,
                "max_generated_age_secs": None,
                "max_unadvanced_generated_secs": 0.0,
                "max_unadvanced_mtime_secs": 0.0,
                "max_inter_sample_gap_secs": 0.0,
                "observed_elapsed_intervals_secs": [],
                "frozen_detected": True,
            },
            "origin_sources": {
                "duckdb_copy_only_enforced": DUCKDB_COPY_ONLY_SAFETY,
                "duckdb": db_sources,
                "duckdb_snapshot_caveats": duckdb_snapshot_caveats,
                "explicit_map_entries": len(origin_map or {}),
            },
            "checks": empty_checks,
            "verdict": "FAIL",
            "handover_2000_verdict": "FAIL",
            "failed_checks": sorted(empty_checks.keys()),
            "unverified_checks": [],
            "not_exercised_checks": [],
            "out_jsonl_path": str(out_jsonl_path) if out_jsonl_path is not None else None,
            "out_jsonl_sha256": None,
        }
        receipt_body["receipt_sha256"] = canonical_receipt_sha256(receipt_body)
        return receipt_body, []

    # Time axis & window bounds
    time_points: list[tuple[float, datetime | None, bool, bool]] = [
        _sample_time_axis(sample, idx) for idx, sample in enumerate(samples)
    ]
    first_t = time_points[0][0]
    last_t = time_points[-1][0]
    dts = [dt for _, dt, _, _ in time_points if dt is not None]
    window_start_dt = dts[0] if dts else None
    window_end_dt = dts[-1] if dts else None
    mono_span_secs = (
        max(0.0, last_t - first_t) if math.isfinite(first_t) and math.isfinite(last_t) else 0.0
    )
    wall_span_secs = (
        max(0.0, (window_end_dt - window_start_dt).total_seconds())
        if window_start_dt is not None and window_end_dt is not None
        else 0.0
    )
    window_duration_secs = round(max(mono_span_secs, wall_span_secs), 3)

    # Tracking accumulators
    sessions_ordered: list[str] = []
    seen_sessions: set[str] = set()
    after_hours_to_overnight_seen = False
    handover_ny_date_iso: str | None = None
    pre_boundary_ah_dates: set[str] = set()
    prev_session: str | None = None
    valid_coverage_samples = 0
    coverage_read_errors_count = 0

    # File identity & observed live schema accumulators (verified first per SPEC.md Section 8)
    file_identity_violations: list[dict[str, Any]] = []
    observed_environments: set[str] = set()
    coverage_paper_only_values: set[bool] = set()
    status_paper_only_values: set[bool] = set()
    live_execution_enabled_values: set[bool] = set()
    stage_flag_readings: dict[str, Any] = {}
    venue_overnight_flag_readings: dict[str, Any] = {}
    boats_last_trade_utc_observed: list[str] = []
    active_position_price_sources: dict[str, list[str]] = {}
    observed_coverage_keys: set[str] = set()
    observed_status_keys: set[str] = set()
    observed_status_dp_keys: set[str] = set()
    observed_status_sc_keys: set[str] = set()
    ledger_broker_delta_observed: Any = None
    entry_holds_observed: Any = None
    active_positions_count_observed: int | None = None
    data_plane_telemetry: dict[str, Any] = {}

    # C2 accumulators
    c2_reasons: list[str] = []
    c2_failures: list[dict[str, Any]] = []
    distinct_generated_at: set[str] = set()
    duplicate_generated_at_polls = 0
    session_by_generated_at: dict[str, str] = {}
    coverage_audit_faults_max = 0
    distinct_mtime_ns: set[int] = set()
    mtime_present_count = 0
    prev_gen_dt: datetime | None = None
    prev_mtime_ns: int | None = None
    last_gen_advance_t: float | None = None
    last_mtime_advance_t: float | None = None
    max_generated_age_secs: float | None = None
    max_unadvanced_gen_secs = 0.0
    max_unadvanced_mtime_secs = 0.0
    observed_elapsed_intervals_secs: list[float] = []
    max_inter_sample_gap_secs = 0.0
    frozen_detected = False
    producer_order_book_certified_samples = 0
    orders_truncated_detected = False

    # C1 accumulators (per (account, symbol) in OVERNIGHT)
    overnight_sample_count = 0
    overnight_ny_dates_observed: set[str] = set()
    c1_symbols: dict[str, dict[str, Any]] = {}
    c1_fractional_only_rows: list[dict[str, Any]] = []

    # C3 & C3-a continuous-invariant / unknown-interval tracking
    active_gaps: dict[str, dict[str, Any]] = {}
    closed_gaps: list[dict[str, Any]] = []
    transition_records: list[dict[str, Any]] = []
    positive_unprotected_samples: list[dict[str, Any]] = []
    peak_unprotected_shares = 0
    max_position_shares_total = 0
    last_clean_complete_t: dict[str, float] = {}
    unknown_intervals: list[dict[str, Any]] = []
    prev_sample_t: float | None = None
    prev_sample_dt: datetime | None = None
    first_valid_mono_t: float | None = None
    first_valid_wall_dt: datetime | None = None
    prev_sample_mono_valid = True
    prev_declared_sample_index: int | None = None
    prev_sample_utc: str | None = None
    prev_sample_complete_ok = False
    prev_sample_gen_iso: str | None = None

    # C4 & R13 accumulators
    r13_violations: list[dict[str, Any]] = []
    c4_violations: list[dict[str, Any]] = []
    c4_overnight_held_keys: set[str] = set()
    c4_overnight_synthetic_keys: set[str] = set()
    c4_whole_share_synthetic_rows_count = 0
    c4_fractional_remainder_rows_count = 0
    c4_guard_qty_mismatches: list[dict[str, Any]] = []
    c4_guard_identity_unverified: list[dict[str, Any]] = []
    c4_guard_freshness_unverified: list[dict[str, Any]] = []
    c4_guard_reconciled_rows_count = 0
    c4_guard_unreconciled_rows_count = 0

    # C5 accumulators
    c5_violations: list[dict[str, Any]] = []
    c5_actions_observed: list[dict[str, Any]] = []
    c5_first_stop_counters: dict[str, dict[str, int]] = {}
    c5_last_stop_counters: dict[str, dict[str, int]] = {}
    c5_prev_stop_counters: dict[str, dict[str, int]] = {}
    c5_unexplained_counter_increases: list[dict[str, Any]] = []
    prev_row_state: dict[str, dict[str, Any]] = {}
    ever_had_refused_or_missing_stop: set[str] = set()
    status_samples_count = 0
    status_read_errors: list[dict[str, Any]] = []

    # C6 accumulators
    c6_violations: list[dict[str, Any]] = []
    c6_unverified_reasons: list[str] = []
    c6_entry_hold_events: list[dict[str, Any]] = []
    c6_cov_entry_hold_events: list[dict[str, Any]] = []
    c6_status_entry_hold_events: list[dict[str, Any]] = []
    c6_hold_conflicts: list[dict[str, Any]] = []
    c6_all_protection_faults: list[dict[str, Any]] = []
    stale_symbol_open_since: dict[str, float] = {}
    stale_symbol_max_secs: dict[str, float] = {}
    final_data_stale_symbols: list[str] = []
    final_entry_hold_held = False
    final_entry_hold_source: str | None = None
    final_entry_hold_detail: dict[str, Any] | None = None
    prev_status_gen_dt: datetime | None = None
    status_distinct_generated_at: set[str] = set()
    max_status_age_secs: float | None = None
    status_timestamp_missing_count = 0
    observed_process_epochs: list[str] = []
    strong_process_epochs_observed: list[str] = []
    status_process_epoch_missing_count = 0
    status_pid_only_count = 0
    status_boot_id_only_count = 0
    status_invalid_process_identity_count = 0
    max_guard_price_age_observed: float | None = None
    guard_price_age_violations: list[dict[str, Any]] = []

    # C7 & C8 accumulators
    c7_forbidden_faults: list[dict[str, Any]] = []
    c7_refused_consecutive_by_sym: dict[str, list[tuple[int, str, int]]] = {}
    c7_rising_refusal_violations: list[dict[str, Any]] = []
    c7_exhausted_position_checks: list[dict[str, Any]] = []
    c7_triggered_since: dict[str, tuple[float, str | None]] = {}
    c7_last_pre_trigger_dt: dict[str, datetime] = {}
    c7_last_pre_trigger_dt_by_gen: dict[tuple[str, str], datetime] = {}
    c7_pos_prev_triggered_state: dict[str, tuple[str, bool, str | None]] = {}
    c7_trigger_event_counter: dict[tuple[str, str], int] = {}
    c7_triggered_positions_observed: dict[str, dict[str, Any]] = {}
    c7_trigger_to_accepted: list[dict[str, Any]] = []
    c7_last_account_counters: dict[str, dict[str, int]] = {}
    c8_repeg_events: list[dict[str, Any]] = []
    c8_stale_unchanged_repeg_markers: list[dict[str, Any]] = []
    c8_guard_repeg_state: dict[str, tuple[str, int]] = {}
    c8_ah_exit_open_keys: set[str] = set()
    c8_position_followups: dict[str, dict[str, Any]] = {}
    c8_violations: list[dict[str, Any]] = []

    def _add_unique(target: list[str], code: str) -> None:
        if code not in target:
            target.append(code)

    for idx, sample in enumerate(samples):
        t_now, dt_now, mono_present, mono_valid = time_points[idx]
        sampled_at_str = dt_now.isoformat() if dt_now is not None else None
        curr_clock_integrity_ok = True
        curr_index_continuity_ok = True

        # P1 #8 / F08: Require declared consecutive sample_index & finite monotonic clock per poll
        raw_decl_idx = sample.get("sample_index")
        decl_idx = _parse_nonneg_int(raw_decl_idx)
        if "sample_index" not in sample or decl_idx is None:
            curr_index_continuity_ok = False
            _add_unique(c2_reasons, "SAMPLE_INDEX_GAP_OR_INVALID")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "SAMPLE_INDEX_GAP_OR_INVALID",
                    "detail": f"Missing or invalid sample_index={raw_decl_idx!r}",
                }
            )
        else:
            if prev_declared_sample_index is not None and decl_idx != (
                prev_declared_sample_index + 1
            ):
                curr_index_continuity_ok = False
                _add_unique(c2_reasons, "SAMPLE_INDEX_GAP_OR_INVALID")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "SAMPLE_INDEX_GAP_OR_INVALID",
                        "detail": (
                            f"Non-consecutive sample_index {prev_declared_sample_index} -> "
                            f"{decl_idx}"
                        ),
                    }
                )
            prev_declared_sample_index = decl_idx
        if not mono_present or not mono_valid:
            curr_clock_integrity_ok = False
            _add_unique(c2_reasons, "CLOCK_INTEGRITY_BROKEN")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "CLOCK_INTEGRITY_BROKEN",
                    "detail": (
                        f"Missing or non-finite sampled_at_mono_secs="
                        f"{sample.get('sampled_at_mono_secs')!r}"
                    ),
                }
            )
        if dt_now is None:
            # R3-02: Require actual sampler wall clock sampled_at_utc on every poll.
            curr_clock_integrity_ok = False
            _add_unique(c2_reasons, "SAMPLER_WALL_CLOCK_MISSING_OR_INVALID")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "SAMPLER_WALL_CLOCK_MISSING_OR_INVALID",
                    "detail": (
                        f"Missing or invalid sampler wall clock sampled_at_utc="
                        f"{sample.get('sampled_at_utc')!r}"
                    ),
                }
            )
        elif mono_present and mono_valid and first_valid_mono_t is None:
            first_valid_mono_t = t_now
            first_valid_wall_dt = dt_now

        cov_ok = sample.get("coverage_read_ok") is True
        cov = sample.get("coverage") if isinstance(sample.get("coverage"), Mapping) else None
        status_ok = sample.get("status_read_ok")
        status_doc = sample.get("status") if isinstance(sample.get("status"), Mapping) else None
        sample_origin_map = (
            sample.get("origin_attribution")
            if isinstance(sample.get("origin_attribution"), Mapping)
            else None
        )

        curr_st_gen_dt: datetime | None = None
        curr_st_session: str | None = None
        curr_status_stale = False
        curr_status_future_skew = False
        curr_sample_stop_counters: dict[str, dict[str, int]] = {}
        if status_ok is True and status_doc is not None:
            status_samples_count += 1
            curr_st_session = (
                str(status_doc.get("active_session") or status_doc.get("session") or "")
                .strip()
                .upper()
                or None
            )
            raw_st_keys = sample.get("status_observed_keys")
            if isinstance(raw_st_keys, list) and raw_st_keys:
                observed_status_keys.update(str(k) for k in raw_st_keys)
            else:
                observed_status_keys.update(str(k) for k in status_doc)
            raw_dp_keys = sample.get("status_data_plane_observed_keys")
            if isinstance(raw_dp_keys, list) and raw_dp_keys:
                observed_status_dp_keys.update(str(k) for k in raw_dp_keys)
            elif isinstance(status_doc.get("data_plane"), Mapping):
                observed_status_dp_keys.update(str(k) for k in status_doc["data_plane"])
            raw_sc_keys = sample.get("status_stop_coverage_observed_keys")
            if isinstance(raw_sc_keys, list) and raw_sc_keys:
                observed_status_sc_keys.update(str(k) for k in raw_sc_keys)
            elif isinstance(status_doc.get("stop_coverage"), Mapping):
                observed_status_sc_keys.update(str(k) for k in status_doc["stop_coverage"])
            if status_doc.get("entry_holds") is not None:
                entry_holds_observed = status_doc.get("entry_holds")
            apc = _parse_nonneg_int(status_doc.get("active_positions_count"))
            if apc is not None:
                active_positions_count_observed = apc
            st_dp = status_doc.get("data_plane")
            if isinstance(st_dp, Mapping):
                for dp_k in (
                    "data_stale_after_secs",
                    "rest_fallback_after_secs",
                    "rest_polls",
                    "trade_update_fill_events",
                    "trade_update_streams",
                ):
                    if st_dp.get(dp_k) is not None:
                        data_plane_telemetry[dp_k] = st_dp.get(dp_k)
            # C6-a / F15: independent status.generated_at_utc freshness & process epoch checks
            st_gen_dt = _parse_iso_utc(status_doc.get("generated_at_utc"))
            curr_st_gen_dt = st_gen_dt
            if st_gen_dt is None:
                status_timestamp_missing_count += 1
            else:
                status_distinct_generated_at.add(st_gen_dt.isoformat())
                if dt_now is not None:
                    st_age_secs = (dt_now - st_gen_dt).total_seconds()
                    if max_status_age_secs is None or st_age_secs > max_status_age_secs:
                        max_status_age_secs = round(st_age_secs, 3)
                    if st_age_secs > resolved_max_stale:
                        curr_status_stale = True
                        c6_violations.append(
                            {
                                "sample_index": idx,
                                "code": "STATUS_TIMESTAMP_STALE",
                                "detail": (
                                    f"status.generated_at_utc age {st_age_secs:.2f}s > "
                                    f"max_stale_secs {resolved_max_stale:.2f}s"
                                ),
                            }
                        )
                    if st_age_secs < -float(future_skew_tolerance_secs):
                        curr_status_future_skew = True
                        c6_violations.append(
                            {
                                "sample_index": idx,
                                "code": "STATUS_TIMESTAMP_FUTURE_SKEW",
                                "detail": (
                                    f"status.generated_at_utc is {-st_age_secs:.2f}s in future"
                                ),
                            }
                        )
                if prev_status_gen_dt is not None and st_gen_dt < prev_status_gen_dt:
                    c6_violations.append(
                        {
                            "sample_index": idx,
                            "code": "STATUS_TIMESTAMP_REGRESSED",
                            "detail": (
                                f"status.generated_at_utc moved backwards from "
                                f"{prev_status_gen_dt.isoformat()} to {st_gen_dt.isoformat()}"
                            ),
                        }
                    )
                prev_status_gen_dt = st_gen_dt
            # P1 #13 / F12: Require validated restart-discriminating process generation
            # (strict string process_epoch or valid ISO UTC started_at_utc). Reject bool/non-string
            # values and NEVER accept host boot_id or PID alone as supervisor process continuity.
            strong_epoch_parts: list[str] = []
            host_boot_parts: list[str] = []
            weak_pid_parts: list[str] = []
            poll_identity_invalid = False

            raw_pe = status_doc.get("process_epoch")
            if raw_pe not in (None, ""):
                pe_str = _strict_nonempty_str(raw_pe)
                if (
                    pe_str is not None
                    and pe_str not in {"True", "False", "None"}
                    and _EPOCH_FORGED_KEY_RE.search(pe_str) is None
                ):
                    strong_epoch_parts.append(f"process_epoch={pe_str}")
                else:
                    poll_identity_invalid = True

            raw_sa = status_doc.get("started_at_utc")
            if raw_sa not in (None, ""):
                sa_str = _strict_nonempty_str(raw_sa)
                sa_dt = _parse_iso_utc(sa_str) if sa_str is not None else None
                # R3-05: Bound process start against status generation & sampler observation clocks
                # so future start timestamps (e.g. 2030 in a 2026 window) cannot certify continuity.
                sa_future_vs_status = (
                    sa_dt is not None
                    and st_gen_dt is not None
                    and (sa_dt - st_gen_dt).total_seconds() > float(future_skew_tolerance_secs)
                )
                sa_future_vs_sampler = (
                    sa_dt is not None
                    and dt_now is not None
                    and (sa_dt - dt_now).total_seconds() > float(future_skew_tolerance_secs)
                )
                sa_unbounded = sa_dt is not None and st_gen_dt is None and dt_now is None
                if (
                    sa_dt is not None
                    and not sa_future_vs_status
                    and not sa_future_vs_sampler
                    and not sa_unbounded
                ):
                    strong_epoch_parts.append(f"started_at_utc={sa_dt.isoformat()}")
                else:
                    poll_identity_invalid = True

            raw_bid = status_doc.get("boot_id")
            if raw_bid not in (None, ""):
                bid_str = _strict_nonempty_str(raw_bid)
                if bid_str is not None and _EPOCH_FORGED_KEY_RE.search(bid_str) is None:
                    host_boot_parts.append(f"boot_id={bid_str}")
                else:
                    poll_identity_invalid = True

            for ek in ("pid", "process_id"):
                raw_pid = status_doc.get(ek)
                if raw_pid not in (None, ""):
                    if isinstance(raw_pid, bool):
                        poll_identity_invalid = True
                    elif isinstance(raw_pid, int) and raw_pid > 0:
                        weak_pid_parts.append(f"{ek}={raw_pid}")
                    elif isinstance(raw_pid, str) and raw_pid.strip():
                        weak_pid_parts.append(f"{ek}={raw_pid.strip()}")
                    else:
                        poll_identity_invalid = True

            if poll_identity_invalid:
                status_invalid_process_identity_count += 1
                _add_unique(c6_unverified_reasons, "PROCESS_IDENTITY_INVALID")

            if strong_epoch_parts and not poll_identity_invalid:
                strong_token = "|".join(strong_epoch_parts)
                if (
                    not strong_process_epochs_observed
                    or strong_process_epochs_observed[-1] != strong_token
                ):
                    strong_process_epochs_observed.append(strong_token)
            else:
                status_process_epoch_missing_count += 1
                if host_boot_parts and not strong_epoch_parts:
                    status_boot_id_only_count += 1
                elif weak_pid_parts and not strong_epoch_parts:
                    status_pid_only_count += 1

            epoch_parts = [*strong_epoch_parts, *host_boot_parts, *weak_pid_parts]
            if epoch_parts:
                epoch_token = "|".join(epoch_parts)
                if not observed_process_epochs:
                    observed_process_epochs.append(epoch_token)
                elif observed_process_epochs[-1] != epoch_token:
                    observed_process_epochs.append(epoch_token)
                    c6_violations.append(
                        {
                            "sample_index": idx,
                            "code": "STATUS_PROCESS_EPOCH_CHANGED",
                            "detail": (f"status process epoch changed to {epoch_token} mid-window"),
                        }
                    )
        elif status_ok is False:
            status_process_epoch_missing_count += 1
            status_read_errors.append(
                {
                    "sample_index": idx,
                    "sampled_at_utc": sampled_at_str,
                    "error": sample.get("status_error"),
                }
            )
        else:
            # R3-08: Missing/omitted intermediate status (status_read_ok=None or status=None)
            # breaks per-poll continuity coverage and must count toward missing epoch polls.
            status_process_epoch_missing_count += 1

        # --- C2: Readability, schema, completeness, freshness ---
        if not cov_ok or cov is None:
            coverage_read_errors_count += 1
            _add_unique(c2_reasons, "COVERAGE_READ_ERROR")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "COVERAGE_READ_ERROR",
                    "detail": sample.get("coverage_error") or "Missing coverage payload",
                }
            )
            if prev_sample_t is not None:
                err_delta = round(max(0.0, t_now - prev_sample_t), 3)
                observed_elapsed_intervals_secs.append(err_delta)
                if err_delta > max_inter_sample_gap_secs:
                    max_inter_sample_gap_secs = err_delta
                unknown_intervals.append(
                    {
                        "status": "unknown",
                        "reason": "INCOMPLETE_OR_UNREADABLE_SAMPLE",
                        "from_sample_index": idx - 1,
                        "to_sample_index": idx,
                        "from_utc": prev_sample_utc,
                        "to_utc": sampled_at_str,
                        "duration_secs": err_delta,
                    }
                )
                for ep in active_gaps.values():
                    ep["spanned_unknown_interval"] = True
            prev_sample_t = t_now
            prev_sample_dt = dt_now
            prev_sample_mono_valid = mono_valid and curr_clock_integrity_ok
            prev_sample_utc = sampled_at_str
            prev_sample_complete_ok = False
            prev_sample_gen_iso = None
            # Still collect any status faults without closing active gaps!
            all_pf, forb_pf = _collect_forbidden_exit_faults(idx, sampled_at_str, None, status_doc)
            c6_all_protection_faults.extend(all_pf)
            c7_forbidden_faults.extend(forb_pf)
            continue

        valid_coverage_samples += 1

        # --- File Identity Verification First (SPEC.md Section 8) ---
        raw_cov_keys = sample.get("coverage_observed_keys")
        if isinstance(raw_cov_keys, list) and raw_cov_keys:
            observed_coverage_keys.update(str(k) for k in raw_cov_keys)
        else:
            observed_coverage_keys.update(str(k) for k in cov)
        if cov.get("ledger_broker_delta") is not None:
            ledger_broker_delta_observed = cov.get("ledger_broker_delta")
        cov_env = str(cov.get("environment") or "").strip().upper()
        if cov_env:
            observed_environments.add(cov_env)
        if cov_env != expected_environment:
            file_identity_violations.append(
                {
                    "sample_index": idx,
                    "code": "FILE_IDENTITY_ENVIRONMENT_MISMATCH",
                    "detail": (
                        f"coverage environment={cov.get('environment')!r}, "
                        f"expected {expected_environment!r}"
                    ),
                }
            )
            _add_unique(c2_reasons, "FILE_IDENTITY_MISMATCH")
            c4_violations.append(
                {
                    "sample_index": idx,
                    "code": "FILE_IDENTITY_ENVIRONMENT_MISMATCH",
                    "detail": (
                        f"coverage environment={cov.get('environment')!r}, "
                        f"expected {expected_environment!r}"
                    ),
                }
            )
        cov_paper_only = cov.get("paper_only")
        if isinstance(cov_paper_only, bool):
            coverage_paper_only_values.add(cov_paper_only)
        if cov_paper_only is not expected_paper_only:
            file_identity_violations.append(
                {
                    "sample_index": idx,
                    "code": "FILE_IDENTITY_PAPER_ONLY_MISMATCH",
                    "detail": (
                        f"coverage paper_only={cov_paper_only!r}, expected {expected_paper_only!r}"
                    ),
                }
            )
            _add_unique(c2_reasons, "FILE_IDENTITY_MISMATCH")
        cov_live_en = cov.get("live_execution_enabled")
        if isinstance(cov_live_en, bool):
            live_execution_enabled_values.add(cov_live_en)
        if isinstance(status_doc, Mapping):
            st_paper_only = status_doc.get("paper_only")
            if isinstance(st_paper_only, bool):
                status_paper_only_values.add(st_paper_only)
            if st_paper_only is not expected_paper_only:
                file_identity_violations.append(
                    {
                        "sample_index": idx,
                        "code": "STATUS_FILE_IDENTITY_PAPER_ONLY_MISMATCH",
                        "detail": (
                            f"status paper_only={st_paper_only!r}, expected {expected_paper_only!r}"
                        ),
                    }
                )
                _add_unique(c2_reasons, "FILE_IDENTITY_MISMATCH")
            for flag_key in (
                "live_execution_enabled",
                "micro_live_1share_enabled",
                "dynamic_confidence_sizing_enabled",
                "auto_leverage_high_confidence_enabled",
            ):
                if status_doc.get(flag_key) is not None:
                    stage_flag_readings[flag_key] = status_doc.get(flag_key)
            vh_flags = status_doc.get("venue_supports_extended_overnight_24x5")
            if isinstance(vh_flags, Mapping) and vh_flags:
                venue_overnight_flag_readings.update(vh_flags)
            st_lt = status_doc.get("last_trade_utc")
            if isinstance(st_lt, Mapping) and st_lt.get("boats"):
                b_ts = str(st_lt["boats"])
                if not boats_last_trade_utc_observed or boats_last_trade_utc_observed[-1] != b_ts:
                    boats_last_trade_utc_observed.append(b_ts)
            st_sf = status_doc.get("supervision_faults")
            if isinstance(st_sf, Mapping):
                cov_audit_n = _parse_nonneg_int(st_sf.get("coverage_audit"))
                if cov_audit_n is not None and cov_audit_n > coverage_audit_faults_max:
                    coverage_audit_faults_max = cov_audit_n
            curr_sample_stop_counters: dict[str, dict[str, int]] = {}
            st_ctrs = status_doc.get("account_counters")
            if isinstance(st_ctrs, Mapping):
                for acct_k, ctr_map in st_ctrs.items():
                    if not isinstance(ctr_map, Mapping):
                        continue
                    stop_snap = {
                        k: int(ctr_map[k])
                        for k in (
                            "stop_attaches",
                            "stop_resizes",
                            "stop_replaces",
                            "stop_reprices",
                            "stop_releases",
                            "stop_attach_faults",
                        )
                        if isinstance(ctr_map.get(k), int) and not isinstance(ctr_map.get(k), bool)
                    }
                    if stop_snap:
                        acct_str = str(acct_k)
                        curr_sample_stop_counters[acct_str] = dict(stop_snap)
                        first_acct = c5_first_stop_counters.setdefault(acct_str, {})
                        last_acct = c5_last_stop_counters.setdefault(acct_str, {})
                        for ck, cv in stop_snap.items():
                            first_acct.setdefault(ck, cv)
                            last_acct[ck] = cv
                    c7_snap = {
                        k: int(ctr_map[k])
                        for k in (
                            "protection_faults",
                            "exit_repegs",
                            "exit_preempted_opposite_side_cancels",
                        )
                        if isinstance(ctr_map.get(k), int) and not isinstance(ctr_map.get(k), bool)
                    }
                    if c7_snap:
                        c7_last_account_counters[str(acct_k)] = c7_snap

        # P1 #6: Require canonical producer schema_version (missing or null fails closed C2).
        schema_ver = cov.get("schema_version")
        schema_valid = schema_ver == COVERAGE_MANIFEST_SCHEMA
        if not schema_valid:
            _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "COVERAGE_SCHEMA_INVALID",
                    "detail": f"Expected {COVERAGE_MANIFEST_SCHEMA!r}, got {schema_ver!r}",
                }
            )

        gen_dt = _parse_iso_utc(cov.get("generated_at_utc"))
        if gen_dt is None:
            _add_unique(c2_reasons, "COVERAGE_TIMESTAMP_INVALID")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "COVERAGE_TIMESTAMP_INVALID",
                    "detail": f"Invalid generated_at_utc: {cov.get('generated_at_utc')!r}",
                }
            )
        else:
            gen_iso = gen_dt.isoformat()
            if gen_iso in distinct_generated_at:
                duplicate_generated_at_polls += 1
            else:
                distinct_generated_at.add(gen_iso)
            raw_sess_label = str(cov.get("session") or "").strip().upper()
            if raw_sess_label:
                session_by_generated_at[gen_iso] = raw_sess_label
            if dt_now is not None:
                age_secs = (dt_now - gen_dt).total_seconds()
                if max_generated_age_secs is None or age_secs > max_generated_age_secs:
                    max_generated_age_secs = round(age_secs, 3)
                if age_secs > resolved_max_stale:
                    frozen_detected = True
                    _add_unique(c2_reasons, "COVERAGE_FILE_FROZEN")
                    c2_failures.append(
                        {
                            "sample_index": idx,
                            "code": "COVERAGE_FILE_FROZEN",
                            "detail": (
                                f"generated_at_utc age {age_secs:.2f}s > "
                                f"max_stale_secs {resolved_max_stale:.2f}s"
                            ),
                        }
                    )
                if age_secs < -float(future_skew_tolerance_secs):
                    _add_unique(c2_reasons, "COVERAGE_TIMESTAMP_FUTURE_SKEW")
                    c2_failures.append(
                        {
                            "sample_index": idx,
                            "code": "COVERAGE_TIMESTAMP_FUTURE_SKEW",
                            "detail": f"generated_at_utc is {-age_secs:.2f}s in the future",
                        }
                    )
            if prev_gen_dt is None:
                prev_gen_dt = gen_dt
                last_gen_advance_t = t_now
            else:
                if gen_dt < prev_gen_dt:
                    _add_unique(c2_reasons, "COVERAGE_TIMESTAMP_REGRESSED")
                    c2_failures.append(
                        {
                            "sample_index": idx,
                            "code": "COVERAGE_TIMESTAMP_REGRESSED",
                            "detail": (
                                f"generated_at_utc moved backwards from "
                                f"{prev_gen_dt.isoformat()} to {gen_dt.isoformat()}"
                            ),
                        }
                    )
                elif gen_dt > prev_gen_dt:
                    prev_gen_dt = gen_dt
                    last_gen_advance_t = t_now
                elif last_gen_advance_t is not None:
                    stuck = max(0.0, t_now - last_gen_advance_t)
                    if stuck > max_unadvanced_gen_secs:
                        max_unadvanced_gen_secs = round(stuck, 3)
                    if stuck > resolved_max_stale:
                        frozen_detected = True
                        _add_unique(c2_reasons, "COVERAGE_FILE_FROZEN")
                        c2_failures.append(
                            {
                                "sample_index": idx,
                                "code": "COVERAGE_FILE_FROZEN",
                                "detail": (
                                    f"generated_at_utc stuck at {gen_dt.isoformat()} "
                                    f"for {stuck:.2f}s > {resolved_max_stale:.2f}s"
                                ),
                            }
                        )

        raw_mtime = sample.get("coverage_mtime_ns")
        if isinstance(raw_mtime, int) and not isinstance(raw_mtime, bool):
            mtime_present_count += 1
            distinct_mtime_ns.add(raw_mtime)
            if prev_mtime_ns is None or raw_mtime != prev_mtime_ns:
                prev_mtime_ns = raw_mtime
                last_mtime_advance_t = t_now
            elif last_mtime_advance_t is not None:
                stuck_m = max(0.0, t_now - last_mtime_advance_t)
                if stuck_m > max_unadvanced_mtime_secs:
                    max_unadvanced_mtime_secs = round(stuck_m, 3)
                if stuck_m > resolved_max_stale:
                    frozen_detected = True
                    _add_unique(c2_reasons, "COVERAGE_FILE_FROZEN")
                    c2_failures.append(
                        {
                            "sample_index": idx,
                            "code": "COVERAGE_FILE_FROZEN",
                            "detail": (
                                f"coverage_mtime_ns stuck at {raw_mtime} "
                                f"for {stuck_m:.2f}s > {resolved_max_stale:.2f}s"
                            ),
                        }
                    )

        if cov.get("complete") is not True:
            _add_unique(c2_reasons, "COVERAGE_INCOMPLETE")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "COVERAGE_INCOMPLETE",
                    "detail": f"complete={cov.get('complete')!r}",
                }
            )
        acct_not_read = cov.get("accounts_not_read")
        if not isinstance(acct_not_read, list) or len(acct_not_read) > 0:
            _add_unique(c2_reasons, "ACCOUNTS_NOT_READ")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "ACCOUNTS_NOT_READ",
                    "detail": f"accounts_not_read={acct_not_read!r}",
                }
            )
        orders_unreadable = cov.get("orders_unreadable_accounts")
        if orders_unreadable is not None and (
            not isinstance(orders_unreadable, list) or len(orders_unreadable) > 0
        ):
            _add_unique(c2_reasons, "ORDERS_UNREADABLE")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "ORDERS_UNREADABLE",
                    "detail": f"orders_unreadable_accounts={orders_unreadable!r}",
                }
            )

        # C2-b / F13 / P1 #6: preserve producer truncation & exhaustive order-book flags fail-closed
        truncation_signals: list[str] = []
        flag_containers_valid = True
        for bool_flag_key in (
            "orders_truncated",
            "order_book_truncated",
            "exhaustive_order_book",
            "exhaustive_order_book_certified",
        ):
            raw_bf = cov.get(bool_flag_key)
            if raw_bf is not None and not isinstance(raw_bf, bool):
                flag_containers_valid = False
                _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "COVERAGE_SCHEMA_INVALID",
                        "detail": (
                            f"{bool_flag_key} must be a bool when present, got "
                            f"{type(raw_bf).__name__}"
                        ),
                    }
                )
        if cov.get("orders_truncated") is True:
            truncation_signals.append("orders_truncated=True")
        if cov.get("order_book_truncated") is True:
            truncation_signals.append("order_book_truncated=True")
        if cov.get("exhaustive_order_book") is False:
            truncation_signals.append("exhaustive_order_book=False")
        if cov.get("exhaustive_order_book_certified") is False:
            truncation_signals.append("exhaustive_order_book_certified=False")
        for flag_field in ("completeness_flags", "warnings", "tags"):
            raw_flags = cov.get(flag_field)
            if raw_flags is None:
                continue
            if isinstance(raw_flags, list):
                for flg in raw_flags:
                    if "ORDERS_TRUNCATED" in str(flg).upper():
                        truncation_signals.append(f"{flag_field}:{flg}")
            elif isinstance(raw_flags, Mapping):
                for fk, fv in raw_flags.items():
                    if "TRUNCATED" in str(fk).upper() and fv:
                        truncation_signals.append(f"{flag_field}.{fk}={fv!r}")
            else:
                flag_containers_valid = False
                if "TRUNCATED" in str(raw_flags).upper():
                    truncation_signals.append(f"{flag_field}:{raw_flags}")
                _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "COVERAGE_SCHEMA_INVALID",
                        "detail": (
                            f"{flag_field} must be a list or mapping, got "
                            f"{type(raw_flags).__name__}: {raw_flags!r}"
                        ),
                    }
                )
        if truncation_signals:
            orders_truncated_detected = True
            _add_unique(c2_reasons, "ORDERS_TRUNCATED")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "ORDERS_TRUNCATED",
                    "detail": f"Producer order-book truncation signaled: {truncation_signals}",
                }
            )
        elif flag_containers_valid and (
            cov.get("exhaustive_order_book_certified") is True
            or (cov.get("orders_truncated") is False and cov.get("exhaustive_order_book") is True)
        ):
            producer_order_book_certified_samples += 1

        session = str(cov.get("session") or "").strip().upper()
        session_calendar_ok = False
        exact_ny_sess: str | None = None
        curr_ny_date_iso: str | None = None
        if not session:
            _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "COVERAGE_SCHEMA_INVALID",
                    "detail": "Missing session",
                }
            )
        else:
            if gen_dt is not None:
                ny_dt = gen_dt.astimezone(_NY_TZ)
                curr_ny_date_iso = ny_dt.date().isoformat()
                exact_ny_sess, allowed_ny_sessions = _expected_ny_sessions_at(gen_dt)
                if session in allowed_ny_sessions:
                    session_calendar_ok = True
                else:
                    _add_unique(c2_reasons, "SESSION_CALENDAR_MISMATCH")
                    c2_failures.append(
                        {
                            "sample_index": idx,
                            "code": "SESSION_CALENDAR_MISMATCH",
                            "detail": (
                                f"session={session!r} disagrees with NY calendar "
                                f"expected={exact_ny_sess!r} at {gen_dt.isoformat()} "
                                f"({ny_dt.isoformat()})"
                            ),
                        }
                    )
            if session not in seen_sessions:
                seen_sessions.add(session)
                sessions_ordered.append(session)
            if session == "OVERNIGHT" and curr_ny_date_iso is not None:
                overnight_ny_dates_observed.add(curr_ny_date_iso)
            # P1 #5 / F06 / H2000: Require BOTH sampler wall time AND producer evidence to straddle
            # the actual 20:00 ET calendar boundary (never certify 19:59:54..19:59:59 sampler
            # polls even when producer generated_at_utc leads to 20:00:00!).
            sampler_exact_ny_sess: str | None = None
            sampler_ny_date_iso: str | None = None
            if dt_now is not None:
                sampler_ny_dt = dt_now.astimezone(_NY_TZ)
                sampler_ny_date_iso = sampler_ny_dt.date().isoformat()
                sampler_exact_ny_sess, _ = _expected_ny_sessions_at(dt_now)
            if (
                session == "AFTER_HOURS"
                and exact_ny_sess == "AFTER_HOURS"
                and sampler_exact_ny_sess == "AFTER_HOURS"
                and session_calendar_ok
                and curr_ny_date_iso is not None
                and sampler_ny_date_iso == curr_ny_date_iso
            ):
                pre_boundary_ah_dates.add(curr_ny_date_iso)
            if (
                session == "OVERNIGHT"
                and exact_ny_sess == "OVERNIGHT"
                and sampler_exact_ny_sess == "OVERNIGHT"
                and session_calendar_ok
                and curr_ny_date_iso is not None
                and sampler_ny_date_iso == curr_ny_date_iso
                and curr_ny_date_iso in pre_boundary_ah_dates
            ):
                after_hours_to_overnight_seen = True
                handover_ny_date_iso = curr_ny_date_iso
            prev_session = session

        pos_total = _parse_nonneg_int(cov.get("position_shares_total"))
        native_total = _parse_nonneg_int(cov.get("natively_protected_shares"))
        synth_total = _parse_nonneg_int(cov.get("synthetically_supervised_shares"))
        unprot_total = _parse_nonneg_int(cov.get("unprotected_shares_count"))
        has_table_key = "share_protection_table" in cov
        raw_table = cov.get("share_protection_table")
        table_valid = has_table_key and isinstance(raw_table, list)
        if not has_table_key:
            _add_unique(c2_reasons, "MISSING_SHARE_PROTECTION_TABLE")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "MISSING_SHARE_PROTECTION_TABLE",
                    "detail": "share_protection_table missing in coverage manifest",
                }
            )
        elif not isinstance(raw_table, list):
            _add_unique(c2_reasons, "INVALID_SHARE_PROTECTION_TABLE_TYPE")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "INVALID_SHARE_PROTECTION_TABLE_TYPE",
                    "detail": (
                        f"share_protection_table must be a list, got {type(raw_table).__name__}"
                    ),
                }
            )
        curr_complete_ok = (
            cov.get("complete") is True
            and schema_valid
            and flag_containers_valid
            and isinstance(acct_not_read, list)
            and len(acct_not_read) == 0
            and (
                orders_unreadable is None
                or (isinstance(orders_unreadable, list) and len(orders_unreadable) == 0)
            )
            and table_valid
            and not truncation_signals
            and gen_dt is not None
        )
        curr_gen_iso = gen_dt.isoformat() if gen_dt is not None else None
        if prev_sample_t is not None:
            raw_mono_delta = t_now - prev_sample_t
            wall_delta = (
                (dt_now - prev_sample_dt).total_seconds()
                if (dt_now is not None and prev_sample_dt is not None)
                else None
            )
            clock_regressed = (
                not curr_clock_integrity_ok
                or not prev_sample_mono_valid
                or not math.isfinite(raw_mono_delta)
                or raw_mono_delta <= 0.0
            )
            per_step_drift_tol = min(2.0, resolved_future_skew_tol)
            cum_drift_exceeded = False
            if (
                not clock_regressed
                and first_valid_mono_t is not None
                and first_valid_wall_dt is not None
                and dt_now is not None
            ):
                cum_mono_span = t_now - first_valid_mono_t
                cum_wall_span = (dt_now - first_valid_wall_dt).total_seconds()
                if abs(cum_wall_span - cum_mono_span) > 2.0:
                    cum_drift_exceeded = True
            wall_clock_inconsistent = cum_drift_exceeded or (
                wall_delta is not None
                and (
                    not math.isfinite(wall_delta)
                    or wall_delta <= 0.0
                    or (
                        not clock_regressed
                        and abs(wall_delta - raw_mono_delta) > per_step_drift_tol
                    )
                )
            )
            effective_interval_secs = (
                max(raw_mono_delta, wall_delta)
                if (
                    not clock_regressed
                    and wall_delta is not None
                    and math.isfinite(wall_delta)
                    and wall_delta > 0.0
                )
                else (raw_mono_delta if not clock_regressed else max(0.0, wall_delta or 0.0))
            )
            interval_exceeds_cap = effective_interval_secs > unknown_poll_gap_threshold
            interval_delta = (
                round(max(0.0, effective_interval_secs), 6)
                if interval_exceeds_cap
                else round(max(0.0, effective_interval_secs), 3)
            )
            observed_elapsed_intervals_secs.append(interval_delta)
            if interval_delta > max_inter_sample_gap_secs:
                max_inter_sample_gap_secs = interval_delta
            unknown_reason: str | None = None
            if not curr_index_continuity_ok:
                unknown_reason = "SAMPLE_INDEX_GAP_OR_INVALID"
            elif clock_regressed:
                unknown_reason = (
                    "MONOTONIC_CLOCK_REGRESSED"
                    if (curr_clock_integrity_ok and prev_sample_mono_valid)
                    else "CLOCK_INTEGRITY_BROKEN"
                )
                _add_unique(c2_reasons, "CLOCK_INTEGRITY_BROKEN")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "CLOCK_INTEGRITY_BROKEN",
                        "detail": (
                            f"Monotonic clock invalid or non-increasing "
                            f"({prev_sample_t} -> {t_now})"
                        ),
                    }
                )
            elif wall_clock_inconsistent:
                unknown_reason = "WALL_MONO_CLOCK_INCONSISTENT"
                _add_unique(c2_reasons, "CLOCK_INTEGRITY_BROKEN")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "CLOCK_INTEGRITY_BROKEN",
                        "detail": (
                            f"Wall-clock delta {wall_delta!r}s disagrees with monotonic delta "
                            f"{raw_mono_delta:.3f}s (cum_drift_exceeded={cum_drift_exceeded})"
                        ),
                    }
                )
            elif not prev_sample_complete_ok or not curr_complete_ok:
                unknown_reason = "INCOMPLETE_OR_UNREADABLE_SAMPLE"
            elif interval_exceeds_cap:
                unknown_reason = "UNSAMPLED_POLL_GAP"
                _add_unique(c2_reasons, "IRREGULAR_POLL_GAP")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "IRREGULAR_POLL_GAP",
                        "detail": (
                            f"Inter-sample gap {effective_interval_secs:.6f}s > "
                            f"allowed threshold {unknown_poll_gap_threshold:.3f}s"
                        ),
                    }
                )
            elif (
                curr_gen_iso is not None
                and prev_sample_gen_iso is not None
                and curr_gen_iso == prev_sample_gen_iso
                and interval_delta > resolved_max_stale
            ):
                unknown_reason = "DUPLICATE_SNAPSHOT_OVER_MAX_STALE"
            if unknown_reason is not None:
                unknown_intervals.append(
                    {
                        "status": "unknown",
                        "reason": unknown_reason,
                        "from_sample_index": idx - 1,
                        "to_sample_index": idx,
                        "from_utc": prev_sample_utc,
                        "to_utc": sampled_at_str,
                        "duration_secs": interval_delta,
                    }
                )
                for ep in active_gaps.values():
                    ep["spanned_unknown_interval"] = True
        elif not curr_clock_integrity_ok or not curr_index_continuity_ok:
            unknown_intervals.append(
                {
                    "status": "unknown",
                    "reason": (
                        "SAMPLE_INDEX_GAP_OR_INVALID"
                        if not curr_index_continuity_ok
                        else "CLOCK_INTEGRITY_BROKEN"
                    ),
                    "from_sample_index": idx,
                    "to_sample_index": idx,
                    "from_utc": sampled_at_str,
                    "to_utc": sampled_at_str,
                    "duration_secs": 0.0,
                }
            )
        prev_sample_t = t_now
        prev_sample_dt = dt_now
        prev_sample_mono_valid = mono_valid and curr_clock_integrity_ok
        prev_sample_utc = sampled_at_str
        prev_sample_complete_ok = curr_complete_ok
        prev_sample_gen_iso = curr_gen_iso

        if (
            pos_total is None
            or native_total is None
            or synth_total is None
            or unprot_total is None
            or not isinstance(raw_table, list)
        ):
            _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "COVERAGE_SCHEMA_INVALID",
                    "detail": "Missing or invalid share count fields or share_protection_table",
                }
            )
            continue

        if pos_total > max_position_shares_total:
            max_position_shares_total = pos_total
        # P1 #7: Defer positive_unprotected_samples recording until after row-level validation
        # so row-level unprotected shares (even when top-level aggregate claims 0) always breach
        # continuity and update peak_unprotected_shares.

        # --- R13: Zero fractional remainders ---
        top_frac = _parse_nonneg_decimal(cov.get("fractional_unprotected_qty"))
        if top_frac is None:
            raw_frac = cov.get("fractional_unprotected_qty")
            r13_violations.append(
                {
                    "sample_index": idx,
                    "code": "FRACTIONAL_QTY_INVALID",
                    "detail": f"Invalid fractional_unprotected_qty={raw_frac!r}",
                }
            )
        elif top_frac != Decimal("0"):
            r13_violations.append(
                {
                    "sample_index": idx,
                    "code": "NONZERO_FRACTIONAL_UNPROTECTED_QTY",
                    "detail": f"top-level fractional_unprotected_qty={top_frac}",
                }
            )
        frac_policy = cov.get("fractional_protection_policy")
        if (
            isinstance(frac_policy, Mapping)
            and frac_policy.get("has_unprotected_fractional") is True
        ):
            r13_violations.append(
                {
                    "sample_index": idx,
                    "code": "NONZERO_FRACTIONAL_UNPROTECTED_QTY",
                    "detail": "fractional_protection_policy.has_unprotected_fractional=True",
                }
            )

        # --- C4 top-level OVERNIGHT checks ---
        if session == "OVERNIGHT":
            overnight_sample_count += 1
            if native_total != 0:
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "code": "OVERNIGHT_NATIVE_SHARES_NONZERO",
                        "detail": f"natively_protected_shares={native_total}",
                    }
                )
            if synth_total + unprot_total != pos_total:
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "code": "OVERNIGHT_SHARE_ACCOUNTING_MISMATCH",
                        "detail": (
                            f"synthetically_supervised_shares({synth_total}) + "
                            f"unprotected_shares_count({unprot_total}) != "
                            f"position_shares_total({pos_total})"
                        ),
                    }
                )
            if unprot_total == 0 and synth_total != pos_total:
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "code": "OVERNIGHT_SYNTHETIC_SHARES_MISMATCH",
                        "detail": (
                            f"synthetically_supervised_shares({synth_total}) != "
                            f"position_shares_total({pos_total})"
                        ),
                    }
                )
            if (
                unprot_total == 0
                and curr_complete_ok
                and top_frac == Decimal("0")
                and cov.get("all_shares_protected") is not True
            ):
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "code": "OVERNIGHT_ALL_SHARES_PROTECTED_FALSE",
                        "detail": (
                            "all_shares_protected is not True despite complete=True, "
                            "unprotected_shares_count=0, and fractional_unprotected_qty='0'"
                        ),
                    }
                )

        # --- Per-row inspection (C1, C3, C4, R13, C5 stop-id stability, C7/C8 exits) ---
        rows_in_gap_now: set[str] = set()
        current_row_state: dict[str, dict[str, Any]] = {}
        row_whole_sum = 0
        row_native_sum = 0
        row_synth_sum = 0
        row_unprot_sum = 0
        sample_row_integrity_ok = True
        any_exit_in_flight = False

        status_positions_list: list[Mapping[str, Any]] = []
        status_pos_by_exact_key: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
        status_pos_by_sym_all: dict[str, list[Mapping[str, Any]]] = {}
        if isinstance(status_doc, Mapping) and isinstance(status_doc.get("active_positions"), list):
            for spos in status_doc["active_positions"]:
                if not isinstance(spos, Mapping):
                    continue
                status_positions_list.append(spos)
                s_acct = str(spos.get("account") or "").strip().upper()
                s_sym = str(spos.get("symbol") or "").strip().upper()
                s_side = str(spos.get("side") or "").strip().upper()
                s_cid = str(spos.get("client_order_id") or "").strip()
                if s_sym:
                    status_pos_by_sym_all.setdefault(s_sym, []).append(spos)
                    status_pos_by_exact_key.setdefault((s_acct, s_sym, s_side, s_cid), []).append(
                        spos
                    )

        def _join_status_position_strict(
            row_acct: str,
            row_sym: str,
            row_side: str,
            row_guard_cid: str | None,
            *,
            _status_doc: Mapping[str, Any] | None = status_doc,
            _curr_status_stale: bool = curr_status_stale,
            _curr_st_gen_dt: datetime | None = curr_st_gen_dt,
            _gen_dt: datetime | None = gen_dt,
            _exact_map: Mapping[tuple[str, str, str, str], list[Mapping[str, Any]]] = (
                status_pos_by_exact_key
            ),
            _sym_map: Mapping[str, list[Mapping[str, Any]]] = status_pos_by_sym_all,
        ) -> tuple[Mapping[str, Any] | None, str, dict[str, Any]]:
            """Strict 4-tuple join on (account, symbol, side, guard_client_order_id)."""
            if _status_doc is None:
                return None, "missing_status_snapshot", {}
            if _curr_st_gen_dt is None or _gen_dt is None:
                return None, "missing_status_timestamp", {}
            if (
                _curr_status_stale
                or abs((_gen_dt - _curr_st_gen_dt).total_seconds()) > resolved_max_stale
            ):
                return None, "stale_status_identity", {}
            n_acct = row_acct.strip().upper()
            n_sym = row_sym.strip().upper()
            n_side = row_side.strip().upper()
            n_cid = (row_guard_cid or "").strip()
            if not (n_acct and n_sym and n_side and n_cid):
                return (
                    None,
                    "missing_coverage_identity",
                    {
                        "account": row_acct,
                        "symbol": row_sym,
                        "side": row_side,
                        "guard_client_order_id": row_guard_cid,
                    },
                )
            exact_matches = _exact_map.get((n_acct, n_sym, n_side, n_cid), [])
            if len(exact_matches) == 1:
                return exact_matches[0], "matched", {}
            if len(exact_matches) > 1:
                return (
                    None,
                    "duplicate_guard_identity",
                    {"duplicate_count": len(exact_matches)},
                )
            sym_candidates = _sym_map.get(n_sym, [])
            if sym_candidates:
                candidate_summaries = [
                    {
                        "account": c.get("account"),
                        "symbol": c.get("symbol"),
                        "side": c.get("side"),
                        "client_order_id": c.get("client_order_id"),
                    }
                    for c in sym_candidates
                ]
                return (
                    None,
                    "identity_mismatch",
                    {
                        "expected": {
                            "account": n_acct,
                            "symbol": n_sym,
                            "side": n_side,
                            "guard_client_order_id": n_cid,
                        },
                        "status_candidates": candidate_summaries,
                    },
                )
            return None, "missing_status_guard", {}

        for raw_row in raw_table:
            if not isinstance(raw_row, Mapping):
                sample_row_integrity_ok = False
                _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "COVERAGE_SCHEMA_INVALID",
                        "detail": (
                            "share_protection_table row must be mapping, "
                            f"got {type(raw_row).__name__}"
                        ),
                    }
                )
                continue
            acct = str(raw_row.get("account") or "").strip()
            sym = str(raw_row.get("symbol") or "").strip().upper()
            row_side = str(raw_row.get("side") or "").strip().upper()
            if not sym:
                sample_row_integrity_ok = False
                _add_unique(c2_reasons, "COVERAGE_SCHEMA_INVALID")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "COVERAGE_SCHEMA_INVALID",
                        "detail": "share_protection_table row missing symbol",
                    }
                )
                continue
            pos_key = f"{acct}:{sym}" if acct else sym
            whole_parsed = _parse_nonneg_int(raw_row.get("whole_shares"))
            row_native_parsed = _parse_nonneg_int(raw_row.get("natively_protected_shares"))
            row_synth_parsed = _parse_nonneg_int(raw_row.get("synthetically_supervised_shares"))
            row_unprot_parsed = _parse_nonneg_int(raw_row.get("unprotected_shares_count"))
            row_resting_raw = raw_row.get("resting_stop_shares")
            row_resting_parsed = (
                _parse_nonneg_int(row_resting_raw) if row_resting_raw is not None else 0
            )
            if (
                whole_parsed is None
                or row_native_parsed is None
                or row_synth_parsed is None
                or row_unprot_parsed is None
                or row_resting_parsed is None
            ):
                sample_row_integrity_ok = False
                _add_unique(c2_reasons, "ROW_SHARE_COUNT_INVALID")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "ROW_SHARE_COUNT_INVALID",
                        "detail": (
                            f"{pos_key} invalid/null share counts: "
                            f"whole={raw_row.get('whole_shares')!r}, "
                            f"native={raw_row.get('natively_protected_shares')!r}, "
                            f"synth={raw_row.get('synthetically_supervised_shares')!r}, "
                            f"unprot={raw_row.get('unprotected_shares_count')!r}, "
                            f"resting={row_resting_raw!r}"
                        ),
                    }
                )
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "account": acct,
                        "symbol": sym,
                        "code": "ROW_SHARE_COUNT_INVALID",
                        "detail": f"{pos_key} has null or invalid row share count field",
                    }
                )
            whole = whole_parsed if whole_parsed is not None else 0
            row_native = row_native_parsed if row_native_parsed is not None else 0
            row_synth = row_synth_parsed if row_synth_parsed is not None else 0
            row_unprot = row_unprot_parsed if row_unprot_parsed is not None else 0
            row_resting = row_resting_parsed if row_resting_parsed is not None else 0
            row_whole_sum += whole
            row_native_sum += row_native
            row_synth_sum += row_synth
            row_orders_readable = raw_row.get("orders_readable")
            if not _row_orders_readable_valid(raw_row):
                sample_row_integrity_ok = False
                _add_unique(c2_reasons, "ORDERS_UNREADABLE")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "ORDERS_UNREADABLE",
                        "detail": f"{pos_key} row orders_readable={row_orders_readable!r}",
                    }
                )
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "account": acct,
                        "symbol": sym,
                        "code": "ORDERS_UNREADABLE",
                        "detail": f"{pos_key} row orders_readable={row_orders_readable!r}",
                    }
                )
            if (
                session != "CLOSED"
                and whole_parsed is not None
                and row_native_parsed is not None
                and row_synth_parsed is not None
                and row_unprot_parsed is not None
                and (row_native + row_synth + row_unprot != whole)
            ):
                sample_row_integrity_ok = False
                acct_mismatch_detail = (
                    f"{pos_key} row share buckets native({row_native}) + "
                    f"synth({row_synth}) + unprot({row_unprot}) != whole_shares({whole})"
                )
                _add_unique(c2_reasons, "ROW_SHARE_ACCOUNTING_MISMATCH")
                c2_failures.append(
                    {
                        "sample_index": idx,
                        "code": "ROW_SHARE_ACCOUNTING_MISMATCH",
                        "detail": acct_mismatch_detail,
                    }
                )
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "account": acct,
                        "symbol": sym,
                        "code": "ROW_SHARE_ACCOUNTING_MISMATCH",
                        "detail": acct_mismatch_detail,
                    }
                )
                if whole > (row_native + row_synth):
                    unaccounted_shares = whole - (row_native + row_synth)
                    if unaccounted_shares > row_unprot:
                        row_unprot_sum += unaccounted_shares - row_unprot
                        if unaccounted_shares > peak_unprotected_shares:
                            peak_unprotected_shares = unaccounted_shares
            row_mode = str(raw_row.get("mode") or "").strip()
            row_reason = _normalize_reason(raw_row.get("unprotected_reason"))
            row_exit_in_flight = raw_row.get("exit_in_flight") is True
            row_cid = (
                str(raw_row.get("guard_client_order_id")).strip()
                if raw_row.get("guard_client_order_id") not in (None, "")
                else None
            )
            raw_stop_ids = raw_row.get("native_stop_order_ids")
            stop_ids = (
                sorted(str(oid) for oid in raw_stop_ids if oid)
                if isinstance(raw_stop_ids, list)
                else []
            )
            row_unprot_sum += row_unprot
            if row_exit_in_flight:
                any_exit_in_flight = True
            if row_resting == 0 and whole >= 1:
                ever_had_refused_or_missing_stop.add(pos_key)

            # Row-level R13 / F14 exact Decimal reconciliation (signed position_qty vs whole + frac)
            row_frac = _parse_nonneg_decimal(raw_row.get("fractional_unprotected_qty"))
            if row_frac is None and raw_row.get("fractional_unprotected_qty") is not None:
                r13_violations.append(
                    {
                        "sample_index": idx,
                        "symbol": sym,
                        "account": acct,
                        "code": "FRACTIONAL_QTY_INVALID",
                        "detail": (
                            f"{pos_key} invalid fractional_unprotected_qty="
                            f"{raw_row.get('fractional_unprotected_qty')!r}"
                        ),
                    }
                )
            signed_pos_qty = _parse_signed_decimal(raw_row.get("position_qty"))
            if signed_pos_qty is not None:
                abs_pos_qty = abs(signed_pos_qty)
                computed_whole = int(abs_pos_qty)
                computed_frac = abs_pos_qty - Decimal(computed_whole)
                if computed_whole != whole:
                    r13_violations.append(
                        {
                            "sample_index": idx,
                            "symbol": sym,
                            "account": acct,
                            "code": "POSITION_QTY_WHOLE_SHARES_MISMATCH",
                            "detail": (
                                f"{pos_key} position_qty={signed_pos_qty} implies "
                                f"whole_shares={computed_whole}, reported whole_shares={whole}"
                            ),
                        }
                    )
                reported_frac = row_frac if row_frac is not None else Decimal("0")
                if computed_frac != reported_frac:
                    r13_violations.append(
                        {
                            "sample_index": idx,
                            "symbol": sym,
                            "account": acct,
                            "code": "POSITION_QTY_FRACTIONAL_MISMATCH",
                            "detail": (
                                f"{pos_key} position_qty={signed_pos_qty} has exact remainder "
                                f"{computed_frac} != reported fractional_unprotected_qty="
                                f"{reported_frac}"
                            ),
                        }
                    )
                if computed_frac != Decimal("0") and (row_frac is None or row_frac == Decimal("0")):
                    c4_fractional_remainder_rows_count += 1
                    r13_violations.append(
                        {
                            "sample_index": idx,
                            "symbol": sym,
                            "account": acct,
                            "code": "NONZERO_FRACTIONAL_UNPROTECTED_QTY",
                            "detail": (
                                f"{pos_key} undeclared fractional remainder {computed_frac} "
                                f"from position_qty={signed_pos_qty}"
                            ),
                        }
                    )
            else:
                sample_row_integrity_ok = False
                r13_violations.append(
                    {
                        "sample_index": idx,
                        "symbol": sym,
                        "account": acct,
                        "code": "POSITION_QTY_INVALID",
                        "detail": (
                            f"{pos_key} missing or invalid position_qty="
                            f"{raw_row.get('position_qty')!r}"
                        ),
                    }
                )
            if session != "CLOSED" and (row_native + row_synth > whole):
                c4_violations.append(
                    {
                        "sample_index": idx,
                        "account": acct,
                        "symbol": sym,
                        "code": "SHARE_PROTECTION_DOUBLE_CREDIT",
                        "detail": (
                            f"{pos_key} natively_protected_shares({row_native}) + "
                            f"synthetically_supervised_shares({row_synth}) > whole_shares({whole})"
                        ),
                    }
                )
            if row_frac is not None and row_frac != Decimal("0"):
                c4_fractional_remainder_rows_count += 1
                r13_violations.append(
                    {
                        "sample_index": idx,
                        "symbol": sym,
                        "account": acct,
                        "code": "NONZERO_FRACTIONAL_UNPROTECTED_QTY",
                        "detail": f"{pos_key} fractional_unprotected_qty={row_frac}",
                    }
                )
                if session == "OVERNIGHT" and whole == 0:
                    c1_fractional_only_rows.append(
                        {
                            "sample_index": idx,
                            "account": acct,
                            "symbol": sym,
                            "fractional_unprotected_qty": str(row_frac),
                            "unprotected_reason": row_reason,
                            "status": "UNVERIFIED_FRACTIONAL_ONLY_NO_ASSET_READ",
                        }
                    )

            # C6-a / F16 / P1 #11 & C4: independent guard price age check (non-finite/missing
            # ages never silently skip freshness verification!).
            raw_row_price_age = raw_row.get("guard_price_age_secs")
            row_price_age = _parse_nonneg_float(raw_row_price_age)
            if session != "CLOSED":
                if raw_row_price_age is not None and row_price_age is None:
                    unv_age = {
                        "sample_index": idx,
                        "account": acct,
                        "symbol": sym,
                        "session": session,
                        "raw_guard_price_age_secs": repr(raw_row_price_age),
                        "code": "GUARD_PRICE_AGE_UNVERIFIED",
                        "detail": (
                            f"{pos_key} non-finite or invalid guard_price_age_secs="
                            f"{raw_row_price_age!r}"
                        ),
                    }
                    c4_guard_freshness_unverified.append(unv_age)
                    _add_unique(c6_unverified_reasons, "GUARD_PRICE_AGE_UNVERIFIED")
                elif row_price_age is not None:
                    if (
                        max_guard_price_age_observed is None
                        or row_price_age > max_guard_price_age_observed
                    ):
                        max_guard_price_age_observed = round(row_price_age, 3)
                    if row_price_age > resolved_max_guard_price_age:
                        age_viol = {
                            "sample_index": idx,
                            "account": acct,
                            "symbol": sym,
                            "session": session,
                            "guard_price_age_secs": row_price_age,
                            "max_guard_price_age_secs": resolved_max_guard_price_age,
                            "code": "GUARD_PRICE_AGE_EXCEEDED",
                            "detail": (
                                f"{pos_key} guard_price_age_secs={row_price_age:.2f}s > "
                                f"max_guard_price_age_secs={resolved_max_guard_price_age:.2f}s"
                            ),
                        }
                        guard_price_age_violations.append(age_viol)
                        c6_violations.append(age_viol)
                        if session == "OVERNIGHT" and whole >= 1:
                            c4_violations.append(
                                {
                                    "sample_index": idx,
                                    "account": acct,
                                    "symbol": sym,
                                    "code": "GUARD_PRICE_STALE_FOR_SYNTHETIC_COVER",
                                    "detail": age_viol["detail"],
                                }
                            )

            # C8: track after-hours exits open prior to handover
            if session == "AFTER_HOURS" and row_exit_in_flight:
                c8_ah_exit_open_keys.add(pos_key)

            # C7 & P1 #15: observe trigger -> exit_in_flight polling bounds via strict 4-tuple join
            # and track every distinct (account, symbol, generation, event) trigger!
            spos, spos_join_status, spos_join_detail = _join_status_position_strict(
                acct, sym, row_side, row_cid
            )
            exit_triggered = bool(spos and spos.get("exit_triggered") is True)
            row_gen_id = (
                row_cid
                or str((spos or {}).get("client_order_id") or "").strip()
                or str((spos or {}).get("lifecycle_id") or "").strip()
                or str((spos or {}).get("broker_order_id") or "").strip()
                or "<anonymous>"
            )
            if spos is not None and not exit_triggered:
                if dt_now is not None:
                    c7_last_pre_trigger_dt[pos_key] = dt_now
                    c7_last_pre_trigger_dt_by_gen[(pos_key, row_gen_id)] = dt_now
                c7_pos_prev_triggered_state[pos_key] = (row_gen_id, False, None)
            elif exit_triggered:
                spos_lifecycle_id = str((spos or {}).get("lifecycle_id") or "").strip() or None
                spos_broker_oid = str((spos or {}).get("broker_order_id") or "").strip() or None
                spos_broker_exit = (spos or {}).get("broker_exit_order")
                spos_exit_oid = (
                    str((spos or {}).get("exit_order_id") or "").strip()
                    or (
                        str(
                            spos_broker_exit.get("id") or spos_broker_exit.get("order_id") or ""
                        ).strip()
                        if isinstance(spos_broker_exit, Mapping)
                        else str(spos_broker_exit or "").strip()
                    )
                    or None
                )
                prev_gen_id, prev_was_trig, active_trig_key = c7_pos_prev_triggered_state.get(
                    pos_key, ("", False, None)
                )
                if not prev_was_trig or prev_gen_id != row_gen_id or active_trig_key is None:
                    ev_seq = c7_trigger_event_counter.get((pos_key, row_gen_id), 0) + 1
                    c7_trigger_event_counter[(pos_key, row_gen_id)] = ev_seq
                    trig_event_key = f"{pos_key}::{row_gen_id}#{ev_seq}"
                    c7_triggered_positions_observed[trig_event_key] = {
                        "position_key": pos_key,
                        "generation_id": row_gen_id,
                        "event_sequence": ev_seq,
                        "account": acct or str((spos or {}).get("account") or ""),
                        "symbol": sym,
                        "side": row_side,
                        "client_order_id": row_cid
                        or str((spos or {}).get("client_order_id") or "")
                        or None,
                        "lifecycle_id": spos_lifecycle_id,
                        "broker_order_id": spos_broker_oid,
                        "exit_order_id": spos_exit_oid,
                        "observed_exit_order_ids": (
                            [(spos_exit_oid, sampled_at_str, dt_now)] if spos_exit_oid else []
                        ),
                        "first_triggered_sample_index": idx,
                        "first_triggered_utc": sampled_at_str,
                        "first_triggered_dt": dt_now,
                        "last_pre_trigger_dt": (
                            c7_last_pre_trigger_dt_by_gen.get((pos_key, row_gen_id))
                            or c7_last_pre_trigger_dt.get(pos_key)
                        ),
                        "session": session,
                        "exit_in_flight_observed": row_exit_in_flight,
                    }
                    c7_triggered_since[trig_event_key] = (t_now, sampled_at_str)
                    c7_pos_prev_triggered_state[pos_key] = (row_gen_id, True, trig_event_key)
                else:
                    trig_event_key = active_trig_key
                    if row_exit_in_flight:
                        c7_triggered_positions_observed[trig_event_key][
                            "exit_in_flight_observed"
                        ] = True
                    if spos_exit_oid:
                        trig_rec = c7_triggered_positions_observed[trig_event_key]
                        if not trig_rec.get("exit_order_id"):
                            trig_rec["exit_order_id"] = spos_exit_oid
                        obs_oids = trig_rec.setdefault("observed_exit_order_ids", [])
                        if not any(item[0] == spos_exit_oid for item in obs_oids):
                            obs_oids.append((spos_exit_oid, sampled_at_str, dt_now))
                if row_exit_in_flight and trig_event_key in c7_triggered_since:
                    trig_t, trig_utc = c7_triggered_since.pop(trig_event_key)
                    c7_trigger_to_accepted.append(
                        {
                            "source": "sampler_status_coverage_observation",
                            "account": acct,
                            "symbol": sym,
                            "generation_id": row_gen_id,
                            "session": session,
                            "triggered_at_utc": trig_utc,
                            "accepted_at_utc": None,
                            "co_observed_exit_in_flight_at_utc": sampled_at_str,
                            "exit_lifecycle_state": "requested",
                            "trigger_to_accepted_secs": None,
                            "observed_polling_bound_secs": round(max(0.0, t_now - trig_t), 3),
                            "latency_measurement_basis": "polling_observation",
                            "timestamp_semantics": (
                                "polling_observation_bound_not_venue_acceptance_latency"
                            ),
                        }
                    )

            # C1 & C4 per-row OVERNIGHT checks
            if session == "OVERNIGHT" and whole >= 1:
                c4_overnight_held_keys.add(pos_key)
                if row_native != 0:
                    c4_violations.append(
                        {
                            "sample_index": idx,
                            "account": acct,
                            "symbol": sym,
                            "code": "OVERNIGHT_ROW_NATIVE_SHARES_NONZERO",
                            "detail": f"{pos_key} natively_protected_shares={row_native}",
                        }
                    )
                is_row_clear = (
                    row_reason is None
                    and row_unprot == 0
                    and not row_mode.startswith("UNPROTECTED:")
                )
                if is_row_clear:
                    if row_synth != whole:
                        c4_violations.append(
                            {
                                "sample_index": idx,
                                "account": acct,
                                "symbol": sym,
                                "code": "OVERNIGHT_ROW_SYNTHETIC_SHARES_MISMATCH",
                                "detail": (
                                    f"{pos_key} synthetically_supervised_shares={row_synth} "
                                    f"!= whole_shares={whole}"
                                ),
                            }
                        )
                    if row_mode != "SYNTHETIC_TICK_SUPERVISED":
                        c4_violations.append(
                            {
                                "sample_index": idx,
                                "account": acct,
                                "symbol": sym,
                                "code": "OVERNIGHT_ROW_MODE_NOT_SYNTHETIC",
                                "detail": (
                                    f"{pos_key} mode={row_mode!r}, expected "
                                    "'SYNTHETIC_TICK_SUPERVISED'"
                                ),
                            }
                        )
                    else:
                        c4_overnight_synthetic_keys.add(pos_key)
                        c4_whole_share_synthetic_rows_count += 1
                        # P1 #11: Require measurable finite guard price age on overnight synthetic
                        # cover used as proof (missing or NaN/Inf marks C4 & C6 UNVERIFIED).
                        joined_sp_price_age = (
                            _parse_nonneg_float(spos.get("price_age_secs"))
                            if spos is not None
                            else None
                        )
                        if row_price_age is None and joined_sp_price_age is None:
                            c4_guard_freshness_unverified.append(
                                {
                                    "sample_index": idx,
                                    "account": acct,
                                    "symbol": sym,
                                    "session": session,
                                    "code": "GUARD_PRICE_AGE_UNVERIFIED",
                                    "detail": (
                                        f"{pos_key} missing or non-finite guard_price_age_secs "
                                        f"on OVERNIGHT SYNTHETIC_TICK_SUPERVISED row"
                                    ),
                                }
                            )
                            _add_unique(c6_unverified_reasons, "GUARD_PRICE_AGE_UNVERIFIED")
                        # C4-guard: strict 4-tuple join before comparing signed quantity
                        if spos_join_status != "matched" or spos is None:
                            c4_guard_unreconciled_rows_count += 1
                            c4_guard_identity_unverified.append(
                                {
                                    "sample_index": idx,
                                    "account": acct,
                                    "symbol": sym,
                                    "side": row_side,
                                    "guard_client_order_id": row_cid,
                                    "reason": spos_join_status,
                                    "detail": spos_join_detail,
                                }
                            )
                        elif spos.get("qty") is None:
                            c4_guard_unreconciled_rows_count += 1
                            c4_guard_identity_unverified.append(
                                {
                                    "sample_index": idx,
                                    "account": acct,
                                    "symbol": sym,
                                    "side": row_side,
                                    "guard_client_order_id": row_cid,
                                    "reason": "missing_guard_qty",
                                    "detail": {},
                                }
                            )
                        else:
                            guard_qty = _parse_signed_decimal(spos.get("qty"))
                            broker_pos_qty = _parse_signed_decimal(raw_row.get("position_qty"))
                            if broker_pos_qty is None:
                                c4_guard_unreconciled_rows_count += 1
                                c4_guard_identity_unverified.append(
                                    {
                                        "sample_index": idx,
                                        "account": acct,
                                        "symbol": sym,
                                        "side": row_side,
                                        "guard_client_order_id": row_cid,
                                        "reason": "missing_or_invalid_broker_position_qty",
                                        "detail": {"position_qty": raw_row.get("position_qty")},
                                    }
                                )
                            else:
                                expected_qty = abs(broker_pos_qty)
                                if (
                                    guard_qty is None
                                    or abs(guard_qty) <= Decimal("0")
                                    or abs(guard_qty) != expected_qty
                                ):
                                    mismatch = {
                                        "sample_index": idx,
                                        "account": acct,
                                        "symbol": sym,
                                        "side": row_side,
                                        "broker_position_qty": str(expected_qty),
                                        "broker_whole_shares": whole,
                                        "guard_qty": spos.get("qty"),
                                        "guard_client_order_id": row_cid,
                                        "code": "C4_GUARD_QTY_MISMATCH_OR_UNFILLED_PARENT",
                                        "detail": (
                                            f"{pos_key} synthetically credited "
                                            f"position_qty={expected_qty} "
                                            f"but guard qty={spos.get('qty')!r}"
                                        ),
                                    }
                                    c4_guard_qty_mismatches.append(mismatch)
                                    c4_violations.append(mismatch)
                                else:
                                    c4_guard_reconciled_rows_count += 1

                rec: dict[str, Any] | None = c1_symbols.get(pos_key)
                if rec is None:
                    reasons_list: list[str] = []
                    rec = {
                        "account": acct,
                        "symbol": sym,
                        "first_overnight_t": t_now,
                        "first_overnight_utc": sampled_at_str,
                        "last_overnight_t": t_now,
                        "first_clear_t": t_now if is_row_clear else None,
                        "first_clear_utc": sampled_at_str if is_row_clear else None,
                        "reasons_seen": reasons_list,
                        "final_cleared": is_row_clear,
                        "final_reason": row_reason,
                        "final_mode": row_mode,
                    }
                    c1_symbols[pos_key] = rec
                else:
                    rec["last_overnight_t"] = t_now
                    if rec["first_clear_t"] is None and is_row_clear:
                        rec["first_clear_t"] = t_now
                        rec["first_clear_utc"] = sampled_at_str
                    rec["final_cleared"] = is_row_clear
                    rec["final_reason"] = row_reason
                    rec["final_mode"] = row_mode
                seen_reasons: list[str] = rec["reasons_seen"]
                if row_reason is not None and row_reason not in seen_reasons:
                    seen_reasons.append(row_reason)

            # C5: detect unexpected resting stop order ID changes across handover
            prev_st = prev_row_state.get(pos_key)
            if (
                prev_st is not None
                and session == "OVERNIGHT"
                and prev_st["whole_shares"] == whole
                and whole >= 1
                and not row_exit_in_flight
                and not exit_triggered
                and prev_st["stop_ids"]
                and stop_ids != prev_st["stop_ids"]
                and pos_key not in ever_had_refused_or_missing_stop
            ):
                c5_violations.append(
                    {
                        "sample_index": idx,
                        "account": acct,
                        "symbol": sym,
                        "code": "RESTING_STOP_ORDER_ID_CHANGED_AT_HANDOVER",
                        "detail": (
                            f"{pos_key} stop ids changed from {prev_st['stop_ids']} "
                            f"to {stop_ids} without size change or trigger"
                        ),
                    }
                )

            current_row_state[pos_key] = {
                "whole_shares": whole,
                "resting_stop_shares": row_resting,
                "exit_in_flight": row_exit_in_flight,
                "exit_triggered": exit_triggered,
                "stop_ids": stop_ids,
            }

            # C3: gap state tracking for this row
            in_gap, gap_reason, gap_unprot = _row_is_in_gap(raw_row, session)
            if not in_gap and curr_complete_ok:
                last_clean_complete_t[pos_key] = t_now
            if in_gap:
                rows_in_gap_now.add(pos_key)
                origin_info = _resolve_row_origin(
                    account=acct,
                    symbol=sym,
                    guard_client_order_id=row_cid,
                    origin_map=origin_map,
                    duckdb_by_cid=duckdb_by_cid,
                    duckdb_by_sym=duckdb_by_sym,
                    status_doc=status_doc,
                    sample_origin_map=sample_origin_map,
                )
                if pos_key not in active_gaps:
                    gap_gens: set[str] = set()
                    if curr_complete_ok and curr_gen_iso is not None:
                        gap_gens.add(curr_gen_iso)
                    active_gaps[pos_key] = {
                        "key": pos_key,
                        "account": acct,
                        "symbol": sym,
                        "guard_client_order_id": row_cid,
                        "origin_info": origin_info,
                        "opened_t": t_now,
                        "last_positive_t": t_now,
                        "last_clean_complete_t": last_clean_complete_t.get(pos_key),
                        "opened_at_utc": sampled_at_str,
                        "opened_generated_at_utc": curr_gen_iso,
                        "opened_session": session,
                        "opened_sample_index": idx,
                        "reasons_observed": [gap_reason] if gap_reason else [],
                        "max_unprotected_shares": gap_unprot,
                        "distinct_complete_gens": gap_gens,
                        "spanned_unknown_interval": not curr_complete_ok,
                    }
                    transition_records.append(
                        {
                            "record_type": "gap_transition",
                            "schema_version": GAP_TRANSITION_SCHEMA,
                            "transition": "OPEN",
                            "sample_index": idx,
                            "at_utc": sampled_at_str,
                            "session": session,
                            "account": acct,
                            "symbol": sym,
                            "guard_client_order_id": row_cid,
                            "reason": gap_reason,
                            "unprotected_shares_count": gap_unprot,
                            "origin": origin_info["origin"],
                            "entry_authority": origin_info["entry_authority"],
                            "origin_class": origin_info["origin_class"],
                        }
                    )
                else:
                    ep = active_gaps[pos_key]
                    ep["last_positive_t"] = t_now
                    if curr_complete_ok and curr_gen_iso is not None:
                        ep["distinct_complete_gens"].add(curr_gen_iso)
                    if not curr_complete_ok:
                        ep["spanned_unknown_interval"] = True
                    if gap_unprot > ep["max_unprotected_shares"]:
                        ep["max_unprotected_shares"] = gap_unprot
                    if ep["origin_info"]["origin_class"] == "UNKNOWN_ORIGIN" and (
                        origin_info["origin_class"] != "UNKNOWN_ORIGIN"
                    ):
                        ep["origin_info"] = origin_info
                    if gap_reason and gap_reason not in ep["reasons_observed"]:
                        ep["reasons_observed"].append(gap_reason)
                        transition_records.append(
                            {
                                "record_type": "gap_transition",
                                "schema_version": GAP_TRANSITION_SCHEMA,
                                "transition": "REASON_CHANGE",
                                "sample_index": idx,
                                "at_utc": sampled_at_str,
                                "session": session,
                                "account": acct,
                                "symbol": sym,
                                "guard_client_order_id": row_cid,
                                "reason": gap_reason,
                                "unprotected_shares_count": gap_unprot,
                                "duration_so_far_secs": round(max(0.0, t_now - ep["opened_t"]), 3),
                            }
                        )

        # P1 #7: Reconcile row share sums with top-level totals & propagate any positive/unknown
        # row into continuity and guard reconciliation (catches empty table claiming held shares
        # and row unprotected=1 while aggregate unprotected=0).
        if (
            row_whole_sum != pos_total
            or row_native_sum != native_total
            or row_synth_sum != synth_total
            or row_unprot_sum != unprot_total
        ):
            sample_row_integrity_ok = False
            mismatch_detail = (
                f"row sums (whole={row_whole_sum}, native={row_native_sum}, "
                f"synth={row_synth_sum}, unprot={row_unprot_sum}) != top-level totals "
                f"(whole={pos_total}, native={native_total}, synth={synth_total}, "
                f"unprot={unprot_total})"
            )
            _add_unique(c2_reasons, "ROW_AGGREGATE_SHARE_MISMATCH")
            c2_failures.append(
                {
                    "sample_index": idx,
                    "code": "ROW_AGGREGATE_SHARE_MISMATCH",
                    "detail": mismatch_detail,
                }
            )
            c4_violations.append(
                {
                    "sample_index": idx,
                    "code": "ROW_AGGREGATE_SHARE_MISMATCH",
                    "detail": mismatch_detail,
                }
            )
        if not sample_row_integrity_ok:
            curr_complete_ok = False
            prev_sample_complete_ok = False
            unknown_intervals.append(
                {
                    "status": "unknown",
                    "reason": "ROW_INTEGRITY_OR_AGGREGATE_MISMATCH",
                    "from_sample_index": idx,
                    "to_sample_index": idx,
                    "from_utc": sampled_at_str,
                    "to_utc": sampled_at_str,
                    "duration_secs": 0.0,
                }
            )
            for ep in active_gaps.values():
                ep["spanned_unknown_interval"] = True

        effective_unprot_sample = max(unprot_total, row_unprot_sum)
        if session != "CLOSED" and (effective_unprot_sample > 0 or bool(rows_in_gap_now)):
            if effective_unprot_sample > peak_unprotected_shares:
                peak_unprotected_shares = effective_unprot_sample
            affected_rows = [
                {
                    "account": str(r.get("account") or "").strip(),
                    "symbol": str(r.get("symbol") or "").strip().upper(),
                    "guard_client_order_id": r.get("guard_client_order_id"),
                    "unprotected_shares_count": _parse_nonneg_int(r.get("unprotected_shares_count"))
                    or 0,
                    "unprotected_reason": _normalize_reason(r.get("unprotected_reason")),
                    "mode": str(r.get("mode") or "").strip(),
                }
                for r in raw_table
                if isinstance(r, Mapping)
                and (
                    ((_parse_nonneg_int(r.get("unprotected_shares_count")) or 0) > 0)
                    or _row_is_in_gap(r, session)[0]
                )
            ]
            positive_unprotected_samples.append(
                {
                    "sample_index": idx,
                    "sampled_at_utc": sampled_at_str,
                    "generated_at_utc": curr_gen_iso,
                    "session": session,
                    "complete": curr_complete_ok,
                    "unprotected_shares_count": effective_unprot_sample,
                    "top_level_unprotected_shares_count": unprot_total,
                    "row_sum_unprotected_shares_count": row_unprot_sum,
                    "affected_positions": affected_rows,
                }
            )

        # Synthetic aggregate gap if top-level unprotected_shares_count > sum(rows) outside CLOSED
        if session != "CLOSED" and unprot_total > row_unprot_sum:
            agg_key = "__AGGREGATE__"
            rows_in_gap_now.add(agg_key)
            delta_unprot = unprot_total - row_unprot_sum
            if agg_key not in active_gaps:
                agg_origin = classify_origin_attribution(
                    origin=None, entry_authority=None, source="aggregate_unattributed"
                )
                agg_gens: set[str] = set()
                if curr_complete_ok and curr_gen_iso is not None:
                    agg_gens.add(curr_gen_iso)
                active_gaps[agg_key] = {
                    "key": agg_key,
                    "account": "",
                    "symbol": "__AGGREGATE__",
                    "guard_client_order_id": None,
                    "origin_info": agg_origin,
                    "opened_t": t_now,
                    "last_positive_t": t_now,
                    "last_clean_complete_t": last_clean_complete_t.get(agg_key),
                    "opened_at_utc": sampled_at_str,
                    "opened_generated_at_utc": curr_gen_iso,
                    "opened_session": session,
                    "opened_sample_index": idx,
                    "reasons_observed": ["UNATTRIBUTED_AGGREGATE_UNPROTECTED"],
                    "max_unprotected_shares": delta_unprot,
                    "distinct_complete_gens": agg_gens,
                    "spanned_unknown_interval": not curr_complete_ok,
                }
                transition_records.append(
                    {
                        "record_type": "gap_transition",
                        "schema_version": GAP_TRANSITION_SCHEMA,
                        "transition": "OPEN",
                        "sample_index": idx,
                        "at_utc": sampled_at_str,
                        "session": session,
                        "account": "",
                        "symbol": "__AGGREGATE__",
                        "reason": "UNATTRIBUTED_AGGREGATE_UNPROTECTED",
                        "unprotected_shares_count": delta_unprot,
                        "origin": "UNKNOWN_ORIGIN",
                        "entry_authority": "UNKNOWN",
                        "origin_class": "UNKNOWN_ORIGIN",
                    }
                )
            else:
                active_gaps[agg_key]["last_positive_t"] = t_now
                if curr_complete_ok and curr_gen_iso is not None:
                    active_gaps[agg_key]["distinct_complete_gens"].add(curr_gen_iso)
                if delta_unprot > active_gaps[agg_key]["max_unprotected_shares"]:
                    active_gaps[agg_key]["max_unprotected_shares"] = delta_unprot

        # P1 #10: Close previously active gaps ONLY when a complete same-position read
        # establishes clearance (never close on incomplete audits or unread accounts!).
        if curr_complete_ok:
            closable_keys = [
                k
                for k in sorted(set(active_gaps) - rows_in_gap_now)
                if k == "__AGGREGATE__" or k in current_row_state
            ]
        else:
            closable_keys = []
            for ep in active_gaps.values():
                ep["spanned_unknown_interval"] = True
        for closing_key in closable_keys:
            ep = active_gaps.pop(closing_key)
            duration = round(max(0.0, t_now - ep["opened_t"]), 3)
            min_duration = round(
                max(0.0, float(ep.get("last_positive_t", ep["opened_t"])) - ep["opened_t"]), 3
            )
            prior_clean = ep.get("last_clean_complete_t")
            upper_bound = (
                round(max(0.0, t_now - prior_clean), 3) if prior_clean is not None else None
            )
            spanned_unknown = bool(ep.get("spanned_unknown_interval") or not curr_complete_ok)
            origin_info = ep["origin_info"]
            ep_cid = ep["guard_client_order_id"] or ""
            lineage_caveat = (
                "ADOPTED_EXTERNAL_MAY_MASK_RESTARTED_SCANNER_PARENT"
                if (origin_info.get("adopted_external") is True or ep_cid.startswith("adopted-"))
                else None
            )
            closed_record = {
                "account": ep["account"],
                "symbol": ep["symbol"],
                "guard_client_order_id": ep["guard_client_order_id"],
                "origin": origin_info["origin"],
                "entry_authority": origin_info["entry_authority"],
                "origin_class": origin_info["origin_class"],
                "is_scanner_originated": origin_info["is_scanner_originated"],
                "origin_source": origin_info["source"],
                "c3_lineage_caveat": lineage_caveat,
                "opened_at_utc": ep["opened_at_utc"],
                "closed_at_utc": sampled_at_str,
                "opened_generated_at_utc": ep.get("opened_generated_at_utc"),
                "closed_generated_at_utc": curr_gen_iso,
                "still_open": False,
                "opened_session": ep["opened_session"],
                "closed_session": session,
                "duration_secs": duration,
                "duration_bounds_secs": {
                    "min_secs": min_duration,
                    "observed_secs": duration,
                    "max_secs": upper_bound,
                },
                "distinct_complete_sample_upper_bound_secs": upper_bound,
                "distinct_complete_samples_in_gap": len(ep.get("distinct_complete_gens") or ()),
                "spanned_unknown_interval": spanned_unknown,
                "interval_status": (
                    "unknown" if spanned_unknown else "bounded_by_complete_samples"
                ),
                "reasons_observed": list(ep["reasons_observed"]),
                "max_unprotected_shares": ep["max_unprotected_shares"],
                "exceeded_bound": duration > resolved_max_gap,
            }
            closed_gaps.append(closed_record)
            transition_records.append(
                {
                    "record_type": "gap_transition",
                    "schema_version": GAP_TRANSITION_SCHEMA,
                    "transition": "CLOSE",
                    "sample_index": idx,
                    "at_utc": sampled_at_str,
                    "session": session,
                    "account": ep["account"],
                    "symbol": ep["symbol"],
                    "guard_client_order_id": ep["guard_client_order_id"],
                    "duration_secs": duration,
                    "distinct_complete_sample_upper_bound_secs": upper_bound,
                    "interval_status": closed_record["interval_status"],
                    "exceeded_bound": duration > resolved_max_gap,
                    "origin_class": origin_info["origin_class"],
                }
            )

        # --- C5: Status stop_coverage inspection ---
        if isinstance(status_doc, Mapping):
            sc = status_doc.get("stop_coverage")
            if isinstance(sc, Mapping):
                rec_faults = _parse_nonneg_int(sc.get("reconcile_faults"))
                if rec_faults is not None and rec_faults > 0:
                    c5_violations.append(
                        {
                            "sample_index": idx,
                            "code": "STOP_COVERAGE_RECONCILE_FAULT",
                            "detail": f"stop_coverage.reconcile_faults={rec_faults}",
                        }
                    )
                raw_actions = sc.get("last_actions")
                if isinstance(raw_actions, list):
                    for raw_act in raw_actions:
                        act_str = str(raw_act or "").strip()
                        if not act_str:
                            continue
                        parts = act_str.split(":", 2)
                        if len(parts) == 3:
                            a_acct, a_sym, a_kind = parts[0], parts[1].upper(), parts[2]
                        else:
                            a_acct, a_sym, a_kind = "", "", act_str
                        a_key = f"{a_acct}:{a_sym}" if a_acct and a_sym else a_sym
                        c5_actions_observed.append(
                            {
                                "sample_index": idx,
                                "session": session,
                                "action": act_str,
                            }
                        )
                        if a_kind == "STOP_AT_OR_THROUGH_BROKER_PRICE" and a_key:
                            ever_had_refused_or_missing_stop.add(a_key)
                        if a_kind in _STOP_FAULT_ACTIONS or a_kind.startswith("FAULT_"):
                            c5_violations.append(
                                {
                                    "sample_index": idx,
                                    "account": a_acct,
                                    "symbol": a_sym,
                                    "code": "STOP_COVERAGE_ACTION_FAULT",
                                    "detail": act_str,
                                }
                            )
                        elif a_kind in _STOP_MUTATION_ACTIONS:
                            cur_st = current_row_state.get(a_key)
                            prev_st = prev_row_state.get(a_key)
                            size_changed = (
                                cur_st is None
                                or prev_st is None
                                or cur_st["whole_shares"] != prev_st["whole_shares"]
                            )
                            triggered = bool(
                                (cur_st and (cur_st["exit_in_flight"] or cur_st["exit_triggered"]))
                                or (
                                    prev_st
                                    and (prev_st["exit_in_flight"] or prev_st["exit_triggered"])
                                )
                            )
                            prior_missing = a_key in ever_had_refused_or_missing_stop
                            # R6: outside RTH the reconciler never reprices stops on its own.
                            offhours_reprice = a_kind == "STOP_REPRICED" and session in {
                                "PRE_MARKET",
                                "AFTER_HOURS",
                                "OVERNIGHT",
                            }
                            # Flag unexpected handover stop mutation if size unchanged/untriggered
                            is_handover_scope = session == "OVERNIGHT" or (
                                prev_st is not None and not size_changed and not triggered
                            )
                            if offhours_reprice or (
                                is_handover_scope
                                and not size_changed
                                and not triggered
                                and not prior_missing
                            ):
                                c5_violations.append(
                                    {
                                        "sample_index": idx,
                                        "account": a_acct,
                                        "symbol": a_sym,
                                        "code": "UNEXPECTED_STOP_MUTATION_AT_HANDOVER",
                                        "detail": (
                                            f"{act_str} in {session} with unchanged whole_shares "
                                            f"and no guard trigger"
                                        ),
                                    }
                                )

        # P1 #12: Diff successive per-account stop counters by session; require an attributed
        # explanation for any counter increase (never let an unattributed OVERNIGHT stop_reprices
        # +1 silently pass C5!).
        for acct_str, stop_snap in sorted(curr_sample_stop_counters.items()):
            prev_acct_ctrs = c5_prev_stop_counters.get(acct_str)
            acct_norm = acct_str.strip().upper()
            acct_cur_keys = {
                k for k in current_row_state if k.split(":", 1)[0].strip().upper() == acct_norm
            }
            acct_prev_keys = {
                k for k in prev_row_state if k.split(":", 1)[0].strip().upper() == acct_norm
            }
            acct_size_or_pos_changed = (acct_cur_keys != acct_prev_keys) or any(
                current_row_state[k]["whole_shares"] != prev_row_state[k]["whole_shares"]
                for k in (acct_cur_keys & acct_prev_keys)
            )
            acct_any_triggered = any(
                current_row_state[k]["exit_in_flight"] or current_row_state[k]["exit_triggered"]
                for k in acct_cur_keys
            ) or any(
                prev_row_state[k]["exit_in_flight"] or prev_row_state[k]["exit_triggered"]
                for k in acct_prev_keys
            )
            acct_prior_missing = any(
                k.split(":", 1)[0].strip().upper() == acct_norm
                for k in ever_had_refused_or_missing_stop
            )
            if prev_acct_ctrs is not None:
                for ck, cv in sorted(stop_snap.items()):
                    prev_cv = prev_acct_ctrs.get(ck)
                    if prev_cv is None:
                        continue
                    delta_c = cv - prev_cv
                    if delta_c <= 0:
                        continue
                    if ck == "stop_attach_faults":
                        c5_violations.append(
                            {
                                "sample_index": idx,
                                "account": acct_str,
                                "session": session,
                                "code": "STOP_ATTACH_FAULT_COUNTER_INCREASED",
                                "detail": (
                                    f"{acct_str} stop_attach_faults rose {prev_cv}->{cv} "
                                    f"in {session}"
                                ),
                            }
                        )
                    elif ck == "stop_reprices" and session in {
                        "PRE_MARKET",
                        "AFTER_HOURS",
                        "OVERNIGHT",
                    }:
                        c5_unexplained_counter_increases.append(
                            {
                                "sample_index": idx,
                                "account": acct_str,
                                "session": session,
                                "counter": ck,
                                "previous": prev_cv,
                                "current": cv,
                                "delta": delta_c,
                                "reason": "UNEXPLAINED_OFFHOURS_STOP_REPRICE_COUNTER",
                            }
                        )
                    elif (
                        ck in {"stop_replaces", "stop_releases", "stop_resizes"}
                        and session == "OVERNIGHT"
                        and not acct_size_or_pos_changed
                        and not acct_any_triggered
                        and not acct_prior_missing
                    ):
                        c5_unexplained_counter_increases.append(
                            {
                                "sample_index": idx,
                                "account": acct_str,
                                "session": session,
                                "counter": ck,
                                "previous": prev_cv,
                                "current": cv,
                                "delta": delta_c,
                                "reason": "UNEXPLAINED_OVERNIGHT_STOP_MUTATION_COUNTER",
                            }
                        )
            c5_prev_stop_counters.setdefault(acct_str, {}).update(stop_snap)

        # --- C6: entry_hold (compare timestamps/identity, prefer newer authoritative hold) ---
        cov_hold = cov.get("entry_hold") if isinstance(cov.get("entry_hold"), Mapping) else None
        st_hold = (
            status_doc.get("entry_hold")
            if isinstance(status_doc, Mapping) and isinstance(status_doc.get("entry_hold"), Mapping)
            else None
        )
        effective_hold: Mapping[str, Any] | None = None
        selected_hold_source: str | None = None
        if cov_hold is not None and st_hold is not None:
            cov_held = cov_hold.get("held") is True
            st_held = st_hold.get("held") is True
            cov_cause = _normalize_reason(cov_hold.get("cause"))
            st_cause = _normalize_reason(st_hold.get("cause"))
            cov_pos_sorted = sorted(str(p) for p in (cov_hold.get("positions") or ()))
            st_pos_sorted = sorted(str(p) for p in (st_hold.get("positions") or ()))
            holds_conflict = (
                cov_held != st_held or cov_cause != st_cause or cov_pos_sorted != st_pos_sorted
            )
            if gen_dt is not None and curr_st_gen_dt is not None:
                if gen_dt > curr_st_gen_dt:
                    effective_hold = cov_hold
                    selected_hold_source = "coverage_newer"
                elif curr_st_gen_dt > gen_dt:
                    effective_hold = st_hold
                    selected_hold_source = "status_newer"
                elif holds_conflict and (cov_held != st_held):
                    # Exact timestamp tie with conflicting hold -> fail closed to asserted hold
                    effective_hold = cov_hold if cov_held else st_hold
                    selected_hold_source = "equal_timestamp_fail_closed_asserted_hold"
                else:
                    effective_hold = st_hold
                    selected_hold_source = "equal_timestamp_status"
            elif holds_conflict and (cov_held != st_held):
                effective_hold = cov_hold if cov_held else st_hold
                selected_hold_source = "missing_timestamp_fail_closed_asserted_hold"
            elif gen_dt is not None and curr_st_gen_dt is None:
                effective_hold = cov_hold
                selected_hold_source = "coverage_timestamped"
            else:
                effective_hold = st_hold
                selected_hold_source = "status_fallback"
            if holds_conflict:
                c6_hold_conflicts.append(
                    {
                        "sample_index": idx,
                        "sampled_at_utc": sampled_at_str,
                        "coverage_generated_at_utc": gen_dt.isoformat() if gen_dt else None,
                        "status_generated_at_utc": (
                            curr_st_gen_dt.isoformat() if curr_st_gen_dt else None
                        ),
                        "coverage_held": cov_held,
                        "status_held": st_held,
                        "coverage_cause": cov_cause,
                        "status_cause": st_cause,
                        "coverage_positions": cov_pos_sorted,
                        "status_positions": st_pos_sorted,
                        "selected_authoritative_source": selected_hold_source,
                    }
                )
        elif cov_hold is not None:
            effective_hold = cov_hold
            selected_hold_source = "coverage_only"
        elif st_hold is not None:
            effective_hold = st_hold
            selected_hold_source = "status_only"

        cov_hold_positions = (
            list(cov.get("entry_hold_positions") or [])
            if isinstance(cov.get("entry_hold_positions"), list)
            else []
        )
        has_any_gap_context = bool(
            unprot_total > 0
            or rows_in_gap_now
            or cov_hold_positions
            or any_exit_in_flight
            or cov.get("all_shares_protected") is False
        )
        if cov_hold is not None and cov_hold.get("held") is True:
            c6_cov_entry_hold_events.append(
                {
                    "sample_index": idx,
                    "sampled_at_utc": sampled_at_str,
                    "session": session,
                    "cause": _normalize_reason(cov_hold.get("cause")),
                    "positions": list(cov_hold.get("positions") or []),
                }
            )
        if st_hold is not None and st_hold.get("held") is True:
            c6_status_entry_hold_events.append(
                {
                    "sample_index": idx,
                    "sampled_at_utc": sampled_at_str,
                    "session": session,
                    "cause": _normalize_reason(st_hold.get("cause")),
                    "positions": list(st_hold.get("positions") or []),
                }
            )
        if effective_hold is not None:
            held_flag = effective_hold.get("held") is True
            hold_cause = _normalize_reason(effective_hold.get("cause"))
            final_entry_hold_held = held_flag
            final_entry_hold_source = selected_hold_source
            final_entry_hold_detail = dict(effective_hold)
            if held_flag:
                c6_entry_hold_events.append(
                    {
                        "sample_index": idx,
                        "sampled_at_utc": sampled_at_str,
                        "session": session,
                        "cause": hold_cause,
                        "positions": list(effective_hold.get("positions") or []),
                        "gap_context_present": has_any_gap_context,
                    }
                )
                if hold_cause != "PROTECTION_GAP":
                    c6_violations.append(
                        {
                            "sample_index": idx,
                            "code": "UNEXPECTED_ENTRY_HOLD_CAUSE",
                            "detail": f"entry_hold held=True with cause={hold_cause!r}",
                        }
                    )
                if not has_any_gap_context:
                    c6_violations.append(
                        {
                            "sample_index": idx,
                            "code": "SPURIOUS_ENTRY_HOLD_WITHOUT_GAP",
                            "detail": (
                                "entry_hold held=True while all_shares_protected=True, "
                                "unprotected_shares_count=0, and no exit_in_flight"
                            ),
                        }
                    )

        all_pf, forb_pf = _collect_forbidden_exit_faults(idx, sampled_at_str, cov, status_doc)
        c6_all_protection_faults.extend(all_pf)
        c7_forbidden_faults.extend(forb_pf)

        # C7: track rising consecutive count under EXIT_REFUSED_HTTP_<code> and check actual
        # broker position whenever EXIT_LADDER_EXHAUSTED appears (SPEC.md C7 / CX W3-unknownfill).
        for pf_entry in all_pf:
            pf_code = str(pf_entry.get("code") or "")
            pf_sym = str(pf_entry.get("symbol") or "").strip().upper()
            pf_detail = pf_entry.get("detail")
            pf_consec = (
                _parse_nonneg_int(pf_detail.get("consecutive"))
                if isinstance(pf_detail, Mapping)
                else None
            )
            if pf_code.startswith("EXIT_REFUSED_HTTP_") and pf_sym and pf_consec is not None:
                hist = c7_refused_consecutive_by_sym.setdefault(pf_sym, [])
                if hist and pf_consec > hist[-1][2]:
                    c7_rising_refusal_violations.append(
                        {
                            "sample_index": idx,
                            "sampled_at_utc": sampled_at_str,
                            "symbol": pf_sym,
                            "code": "EXIT_REFUSED_CONSECUTIVE_RISING",
                            "fault_code": pf_code,
                            "previous_consecutive": hist[-1][2],
                            "consecutive": pf_consec,
                            "detail": (
                                f"{pf_sym} {pf_code} consecutive rose from "
                                f"{hist[-1][2]} to {pf_consec} (refusals spend no client ID)"
                            ),
                        }
                    )
                if not hist or hist[-1][0] != idx:
                    hist.append((idx, pf_code, pf_consec))
            if pf_code == "EXIT_LADDER_EXHAUSTED" and pf_sym:
                matching_rows = [
                    r
                    for r in raw_table
                    if isinstance(r, Mapping)
                    and str(r.get("symbol") or "").strip().upper() == pf_sym
                ]
                rem_whole = sum(
                    _parse_nonneg_int(r.get("whole_shares")) or 0 for r in matching_rows
                )
                c7_exhausted_position_checks.append(
                    {
                        "sample_index": idx,
                        "sampled_at_utc": sampled_at_str,
                        "symbol": pf_sym,
                        "position_flat_when_exhausted": rem_whole == 0,
                        "remaining_whole_shares": rem_whole,
                    }
                )

        if isinstance(status_doc, Mapping):
            dp = (
                status_doc.get("data_plane")
                if isinstance(status_doc.get("data_plane"), Mapping)
                else {}
            )
            raw_stale = dp.get("data_stale_symbols")
            stale_syms = (
                sorted(str(s).strip().upper() for s in raw_stale if str(s).strip())
                if isinstance(raw_stale, list)
                else []
            )
            final_data_stale_symbols = stale_syms if session != "CLOSED" else []
            stale_set = set(final_data_stale_symbols)
            for sym in stale_set:
                if sym not in stale_symbol_open_since:
                    stale_symbol_open_since[sym] = t_now
                else:
                    dur = round(max(0.0, t_now - stale_symbol_open_since[sym]), 3)
                    if dur > stale_symbol_max_secs.get(sym, 0.0):
                        stale_symbol_max_secs[sym] = dur
                    if dur > resolved_max_gap:
                        c6_violations.append(
                            {
                                "sample_index": idx,
                                "symbol": sym,
                                "code": "DATA_STALE_SYMBOL_EXCEEDED_60S",
                                "detail": f"{sym} remained in data_stale_symbols for {dur:.2f}s",
                            }
                        )
            for cleared_sym in list(stale_symbol_open_since):
                if cleared_sym not in stale_set:
                    dur = round(max(0.0, t_now - stale_symbol_open_since.pop(cleared_sym)), 3)
                    if dur > stale_symbol_max_secs.get(cleared_sym, 0.0):
                        stale_symbol_max_secs[cleared_sym] = dur

            # --- C8: Cross-session re-peg telemetry (same guard generation + strict increase) ---
            active_positions = status_doc.get("active_positions")
            if isinstance(active_positions, list):
                for spos in active_positions:
                    if not isinstance(spos, Mapping):
                        continue
                    sp_acct = str(spos.get("account") or "").strip()
                    sp_sym = str(spos.get("symbol") or "").strip().upper()
                    sp_key = f"{sp_acct}:{sp_sym}" if sp_acct else sp_sym
                    sp_src = _normalize_reason(spos.get("last_price_source"))
                    if sp_sym and sp_src:
                        srcs = active_position_price_sources.setdefault(sp_sym, [])
                        if sp_src not in srcs:
                            srcs.append(sp_src)
                    # Also check guard price_age_secs from status.active_positions (F16 / P1 #11)
                    raw_sp_price_age = spos.get("price_age_secs")
                    sp_price_age = _parse_nonneg_float(raw_sp_price_age)
                    if session != "CLOSED":
                        if raw_sp_price_age is not None and sp_price_age is None:
                            c4_guard_freshness_unverified.append(
                                {
                                    "sample_index": idx,
                                    "account": sp_acct,
                                    "symbol": sp_sym,
                                    "session": session,
                                    "raw_price_age_secs": repr(raw_sp_price_age),
                                    "code": "GUARD_PRICE_AGE_UNVERIFIED",
                                    "detail": (
                                        f"status.active_positions {sp_key} non-finite/invalid "
                                        f"price_age_secs={raw_sp_price_age!r}"
                                    ),
                                }
                            )
                            _add_unique(c6_unverified_reasons, "GUARD_PRICE_AGE_UNVERIFIED")
                        elif sp_price_age is not None:
                            if (
                                max_guard_price_age_observed is None
                                or sp_price_age > max_guard_price_age_observed
                            ):
                                max_guard_price_age_observed = round(sp_price_age, 3)
                            if sp_price_age > resolved_max_guard_price_age:
                                sp_age_viol = {
                                    "sample_index": idx,
                                    "account": sp_acct,
                                    "symbol": sp_sym,
                                    "session": session,
                                    "guard_price_age_secs": sp_price_age,
                                    "max_guard_price_age_secs": resolved_max_guard_price_age,
                                    "code": "GUARD_PRICE_AGE_EXCEEDED",
                                    "detail": (
                                        f"status.active_positions {sp_key} price_age_secs="
                                        f"{sp_price_age:.2f}s > {resolved_max_guard_price_age:.2f}s"
                                    ),
                                }
                                guard_price_age_violations.append(sp_age_viol)
                                c6_violations.append(sp_age_viol)
                    # P1 #15 / F14 / F16: Track triggered guards from status across ALL
                    # generations/events with strict string identity validation (never bool!).
                    sp_gen_id = (
                        _strict_nonempty_str(spos.get("client_order_id"))
                        or _strict_nonempty_str(spos.get("lifecycle_id"))
                        or _strict_nonempty_str(spos.get("broker_order_id"))
                        or "<anonymous>"
                    )
                    if spos.get("exit_triggered") is not True and sp_sym:
                        if dt_now is not None:
                            c7_last_pre_trigger_dt[sp_key] = dt_now
                            c7_last_pre_trigger_dt_by_gen[(sp_key, sp_gen_id)] = dt_now
                        prev_st_rec = c7_pos_prev_triggered_state.get(sp_key)
                        if prev_st_rec is None or prev_st_rec[0] == sp_gen_id:
                            c7_pos_prev_triggered_state[sp_key] = (sp_gen_id, False, None)
                    if spos.get("exit_triggered") is True and sp_sym:
                        sp_broker_exit = spos.get("broker_exit_order")
                        sp_exit_oid = (
                            _strict_nonempty_str(spos.get("exit_order_id"))
                            or (
                                _strict_nonempty_str(sp_broker_exit.get("id"))
                                or _strict_nonempty_str(sp_broker_exit.get("order_id"))
                                if isinstance(sp_broker_exit, Mapping)
                                else _strict_nonempty_str(sp_broker_exit)
                            )
                            or None
                        )
                        prev_gen_id, prev_was_trig, active_trig_key = (
                            c7_pos_prev_triggered_state.get(sp_key, ("", False, None))
                        )
                        already_tracked_same_gen = (
                            prev_was_trig
                            and prev_gen_id == sp_gen_id
                            and active_trig_key is not None
                        )
                        if not already_tracked_same_gen:
                            ev_seq = c7_trigger_event_counter.get((sp_key, sp_gen_id), 0) + 1
                            c7_trigger_event_counter[(sp_key, sp_gen_id)] = ev_seq
                            sp_trig_key = f"{sp_key}::{sp_gen_id}#{ev_seq}"
                            c7_triggered_positions_observed[sp_trig_key] = {
                                "position_key": sp_key,
                                "generation_id": sp_gen_id,
                                "event_sequence": ev_seq,
                                "account": sp_acct,
                                "symbol": sp_sym,
                                "side": str(spos.get("side") or "").strip().upper(),
                                "client_order_id": _strict_nonempty_str(
                                    spos.get("client_order_id")
                                ),
                                "lifecycle_id": _strict_nonempty_str(spos.get("lifecycle_id")),
                                "broker_order_id": _strict_nonempty_str(
                                    spos.get("broker_order_id")
                                ),
                                "exit_order_id": sp_exit_oid,
                                "observed_exit_order_ids": (
                                    [(sp_exit_oid, sampled_at_str, dt_now)] if sp_exit_oid else []
                                ),
                                "first_triggered_sample_index": idx,
                                "first_triggered_utc": sampled_at_str,
                                "first_triggered_dt": dt_now,
                                "last_pre_trigger_dt": (
                                    c7_last_pre_trigger_dt_by_gen.get((sp_key, sp_gen_id))
                                    or c7_last_pre_trigger_dt.get(sp_key)
                                ),
                                "session": session,
                                "exit_in_flight_observed": False,
                            }
                            c7_pos_prev_triggered_state[sp_key] = (sp_gen_id, True, sp_trig_key)
                        elif sp_exit_oid and active_trig_key is not None:
                            trig_rec = c7_triggered_positions_observed[active_trig_key]
                            if not trig_rec.get("exit_order_id"):
                                trig_rec["exit_order_id"] = sp_exit_oid
                            obs_oids = trig_rec.setdefault("observed_exit_order_ids", [])
                            if not any(item[0] == sp_exit_oid for item in obs_oids):
                                obs_oids.append((sp_exit_oid, sampled_at_str, dt_now))

                    # P1 #16 / F16: Require two valid integer counters AND an explicit string
                    # guard generation (reject bool/int like client_order_id=True) AND bind
                    # CROSS_SESSION_AFTER_HOURS_TO_OVERNIGHT re-pegs strictly to the observed
                    # OVERNIGHT transition (never credit pre-transition AFTER_HOURS markers!).
                    raw_repeg_count = _parse_nonneg_int(spos.get("exit_repeg_count"))
                    explicit_guard_gen = (
                        _strict_nonempty_str(spos.get("client_order_id"))
                        or _strict_nonempty_str(spos.get("lifecycle_id"))
                        or _strict_nonempty_str(spos.get("broker_order_id"))
                        or _strict_nonempty_str(spos.get("guard_client_order_id"))
                    )
                    prev_gen_entry = c8_guard_repeg_state.get(sp_key)
                    same_guard_generation = bool(
                        explicit_guard_gen is not None
                        and prev_gen_entry is not None
                        and prev_gen_entry[0] == explicit_guard_gen
                    )
                    repeg_rose = bool(
                        same_guard_generation
                        and raw_repeg_count is not None
                        and prev_gen_entry is not None
                        and raw_repeg_count > prev_gen_entry[1]
                    )
                    if sp_key and explicit_guard_gen is not None and raw_repeg_count is not None:
                        if same_guard_generation and prev_gen_entry is not None:
                            c8_guard_repeg_state[sp_key] = (
                                explicit_guard_gen,
                                max(prev_gen_entry[1], raw_repeg_count),
                            )
                        else:
                            c8_guard_repeg_state[sp_key] = (explicit_guard_gen, raw_repeg_count)
                    repeg_reason = _normalize_reason(spos.get("last_exit_repeg_reason"))
                    if repeg_reason and repeg_reason.startswith("CROSS_SESSION_"):
                        cancel_req = spos.get("exit_cancel_requested")
                        pred_term = spos.get("exit_predecessor_terminal")
                        succ_acc = spos.get("exit_successor_accepted")
                        if succ_acc is True and pred_term is True:
                            repeg_outcome = "accepted_successor"
                        elif pred_term is True:
                            repeg_outcome = "terminal_predecessor_only"
                        elif cancel_req is True:
                            repeg_outcome = "pending_cancel"
                        elif spos.get("exit_rung_final") is True:
                            repeg_outcome = "unchanged_final_rung"
                        else:
                            repeg_outcome = "cancel_request_marker_only"
                        # R3-06 / P2: Bind C8 handover re-peg credit strictly to the status
                        # producer's OWN fresh timestamp (>= observed 20:00:00 ET handover
                        # boundary, rejecting prior 02:00 ET overnight session) and OVERNIGHT
                        # session.
                        st_exact_ny_sess: str | None = None
                        handover_boundary_utc: datetime | None = None
                        if handover_ny_date_iso is not None:
                            h_d = date.fromisoformat(handover_ny_date_iso)
                            handover_boundary_utc = datetime(
                                h_d.year,
                                h_d.month,
                                h_d.day,
                                20,
                                0,
                                0,
                                tzinfo=_NY_TZ,
                            ).astimezone(UTC)
                        if curr_st_gen_dt is not None:
                            st_exact_ny_sess, _ = _expected_ny_sessions_at(curr_st_gen_dt)
                        spos_sess = str(spos.get("active_session") or "").strip().upper() or None
                        status_on_overnight_side = bool(
                            curr_st_gen_dt is not None
                            and not curr_status_stale
                            and not curr_status_future_skew
                            and st_exact_ny_sess == "OVERNIGHT"
                            and handover_boundary_utc is not None
                            and curr_st_gen_dt >= handover_boundary_utc
                            and curr_st_session == "OVERNIGHT"
                            and (spos_sess is None or spos_sess == "OVERNIGHT")
                        )
                        at_or_after_ah_to_on = bool(
                            session == "OVERNIGHT"
                            and after_hours_to_overnight_seen
                            and status_on_overnight_side
                        )
                        ah_to_on_bound = bool(
                            repeg_reason == CROSS_SESSION_AH_TO_ON_REASON and at_or_after_ah_to_on
                        )
                        repeg_credited = bool(
                            repeg_rose
                            and (
                                repeg_reason != CROSS_SESSION_AH_TO_ON_REASON
                                or at_or_after_ah_to_on
                            )
                        )
                        ev = {
                            "sample_index": idx,
                            "sampled_at_utc": sampled_at_str,
                            "session": session,
                            "account": sp_acct,
                            "symbol": sp_sym,
                            "guard_generation": explicit_guard_gen,
                            "same_guard_generation": same_guard_generation,
                            "repeg_reason": repeg_reason,
                            "exit_repeg_count": raw_repeg_count,
                            "previous_repeg_count": (
                                prev_gen_entry[1]
                                if same_guard_generation and prev_gen_entry is not None
                                else None
                            ),
                            "repeg_count_rose": repeg_rose,
                            "observed_at_or_after_ah_to_on_transition": at_or_after_ah_to_on,
                            "matches_ah_to_overnight": ah_to_on_bound,
                            "cancel_requested": bool(cancel_req)
                            if cancel_req is not None
                            else True,
                            "predecessor_terminal": bool(pred_term)
                            if pred_term is not None
                            else False,
                            "successor_accepted": bool(succ_acc) if succ_acc is not None else False,
                            "repeg_outcome": repeg_outcome,
                            "proves_final_cancel_or_successor_acceptance": bool(
                                pred_term is True and succ_acc is True
                            ),
                        }
                        if repeg_credited:
                            if not any(
                                prev_ev["symbol"] == ev["symbol"]
                                and prev_ev["guard_generation"] == ev["guard_generation"]
                                and prev_ev["repeg_reason"] == ev["repeg_reason"]
                                and prev_ev["exit_repeg_count"] == ev["exit_repeg_count"]
                                for prev_ev in c8_repeg_events
                            ):
                                c8_repeg_events.append(ev)
                        else:
                            if (
                                repeg_rose
                                and repeg_reason == CROSS_SESSION_AH_TO_ON_REASON
                                and not at_or_after_ah_to_on
                            ):
                                ev["rejected_reason"] = "PRE_TRANSITION_REPEG_MARKER"
                            if not any(
                                m["symbol"] == ev["symbol"]
                                and m["guard_generation"] == ev["guard_generation"]
                                and m["exit_repeg_count"] == ev["exit_repeg_count"]
                                and m.get("rejected_reason") == ev.get("rejected_reason")
                                for m in c8_stale_unchanged_repeg_markers
                            ):
                                c8_stale_unchanged_repeg_markers.append(ev)

        # C8: follow positions that had an open AFTER_HOURS exit into OVERNIGHT (expired order case)
        if session == "OVERNIGHT" and c8_ah_exit_open_keys:
            for ah_key in sorted(c8_ah_exit_open_keys):
                cur_row = current_row_state.get(ah_key)
                ah_acct, _, ah_sym = ah_key.partition(":")
                if not ah_sym:
                    ah_acct, ah_sym = "", ah_key
                ah_candidates = [
                    p
                    for p in status_pos_by_sym_all.get(ah_sym, [])
                    if not ah_acct or str(p.get("account") or "").strip().upper() == ah_acct.upper()
                ]
                ah_spos = ah_candidates[0] if len(ah_candidates) == 1 else None
                still_held = cur_row is not None and cur_row["whole_shares"] > 0
                cur_in_flight = bool(cur_row and cur_row["exit_in_flight"])
                cur_triggered = bool(cur_row and cur_row["exit_triggered"])
                residual_qty = (
                    _parse_nonneg_decimal(ah_spos.get("exit_residual_qty"))
                    if ah_spos is not None
                    else None
                )
                if not still_held:
                    followup_outcome = "flat_position"
                elif residual_qty is not None and residual_qty > Decimal("0"):
                    followup_outcome = "partial_residual"
                elif ah_spos is not None and ah_spos.get("exit_rung_final") is True:
                    followup_outcome = "unchanged_final_rung"
                elif (
                    ah_spos is not None
                    and ah_spos.get("exit_cancel_requested") is True
                    and ah_spos.get("exit_predecessor_terminal") is not True
                ):
                    followup_outcome = "pending_cancel"
                elif not cur_in_flight:
                    followup_outcome = "expired_day_exit"
                elif ah_spos is not None and ah_spos.get("exit_successor_accepted") is True:
                    followup_outcome = "accepted_successor"
                else:
                    followup_outcome = "active_overnight_exit_unverified_lineage"
                c8_position_followups[ah_key] = {
                    "position_key": ah_key,
                    "last_observed_sample_index": idx,
                    "last_observed_utc": sampled_at_str,
                    "still_held_in_overnight": still_held,
                    "whole_shares": cur_row["whole_shares"] if cur_row is not None else 0,
                    "exit_in_flight": cur_in_flight,
                    "exit_triggered": cur_triggered,
                    "followup_outcome": followup_outcome,
                }

        prev_row_state = current_row_state

    # Finalize any still-open gap episodes at end of window
    for open_key in sorted(active_gaps):
        ep = active_gaps[open_key]
        duration = round(max(0.0, last_t - ep["opened_t"]), 3)
        min_duration = round(
            max(0.0, float(ep.get("last_positive_t", ep["opened_t"])) - ep["opened_t"]), 3
        )
        prior_clean = ep.get("last_clean_complete_t")
        upper_bound = round(max(0.0, last_t - prior_clean), 3) if prior_clean is not None else None
        origin_info = ep["origin_info"]
        ep_cid = ep["guard_client_order_id"] or ""
        lineage_caveat = (
            "ADOPTED_EXTERNAL_MAY_MASK_RESTARTED_SCANNER_PARENT"
            if (origin_info.get("adopted_external") is True or ep_cid.startswith("adopted-"))
            else None
        )
        closed_gaps.append(
            {
                "account": ep["account"],
                "symbol": ep["symbol"],
                "guard_client_order_id": ep["guard_client_order_id"],
                "origin": origin_info["origin"],
                "entry_authority": origin_info["entry_authority"],
                "origin_class": origin_info["origin_class"],
                "is_scanner_originated": origin_info["is_scanner_originated"],
                "origin_source": origin_info["source"],
                "c3_lineage_caveat": lineage_caveat,
                "opened_at_utc": ep["opened_at_utc"],
                "closed_at_utc": None,
                "opened_generated_at_utc": ep.get("opened_generated_at_utc"),
                "closed_generated_at_utc": None,
                "still_open": True,
                "opened_session": ep["opened_session"],
                "closed_session": prev_session,
                "duration_secs": duration,
                "duration_bounds_secs": {
                    "min_secs": min_duration,
                    "observed_secs": duration,
                    "max_secs": upper_bound,
                },
                "distinct_complete_sample_upper_bound_secs": upper_bound,
                "distinct_complete_samples_in_gap": len(ep.get("distinct_complete_gens") or ()),
                "spanned_unknown_interval": True,
                "interval_status": "unknown",
                "reasons_observed": list(ep["reasons_observed"]),
                "max_unprotected_shares": ep["max_unprotected_shares"],
                "exceeded_bound": duration > resolved_max_gap,
            }
        )

    # --- Finalize C2 freshness, NY calendar, irregular gaps & order-book completeness ---
    if sample_count >= 2:
        if len(distinct_generated_at) <= 1:
            frozen_detected = True
            _add_unique(c2_reasons, "COVERAGE_FILE_FROZEN")
            c2_failures.append(
                {
                    "sample_index": sample_count - 1,
                    "code": "COVERAGE_FILE_FROZEN",
                    "detail": (
                        f"generated_at_utc did not advance across {sample_count} samples "
                        f"({window_duration_secs:.2f}s window)"
                    ),
                }
            )
        if mtime_present_count >= 2 and len(distinct_mtime_ns) <= 1:
            frozen_detected = True
            _add_unique(c2_reasons, "COVERAGE_FILE_FROZEN")
            c2_failures.append(
                {
                    "sample_index": sample_count - 1,
                    "code": "COVERAGE_FILE_FROZEN",
                    "detail": (
                        f"coverage_mtime_ns did not advance across {mtime_present_count} samples "
                        f"({window_duration_secs:.2f}s window)"
                    ),
                }
            )
    elif sample_count == 1:
        _add_unique(c2_reasons, "INSUFFICIENT_SAMPLES_FOR_FRESHNESS")
        c2_failures.append(
            {
                "sample_index": 0,
                "code": "INSUFFICIENT_SAMPLES_FOR_FRESHNESS",
                "detail": "At least 2 samples are required to verify continuous file advance",
            }
        )

    exhaustive_order_book_certified = bool(
        valid_coverage_samples > 0
        and producer_order_book_certified_samples == valid_coverage_samples
        and not orders_truncated_detected
        and not c2_reasons
    )
    if c2_reasons:
        c2_status: CheckStatus = "FAIL"
    elif not exhaustive_order_book_certified:
        _add_unique(c2_reasons, "ORDER_BOOK_EXHAUSTIVENESS_UNVERIFIED")
        c2_status = "UNVERIFIED"
    else:
        c2_status = "PASS"

    # --- Finalize C1-a pre-handover 19:45-20:00 ET evidence (bound to date/account/symbol) ---
    expected_handover_dates: set[str] = set()
    if handover_ny_date_iso is not None:
        expected_handover_dates.add(handover_ny_date_iso)
    elif overnight_ny_dates_observed:
        expected_handover_dates.update(overnight_ny_dates_observed)

    pre_handover_records: dict[str, dict[str, Any]] = {}
    if pre_handover_eligibility:
        for raw_key, raw_rec in sorted(pre_handover_eligibility.items()):
            if not isinstance(raw_rec, Mapping):
                continue
            read_ts = _parse_iso_utc(raw_rec.get("read_at_utc") or raw_rec.get("checked_at_utc"))
            read_ny_dt = read_ts.astimezone(_NY_TZ) if read_ts is not None else None
            read_ny_date = read_ny_dt.date().isoformat() if read_ny_dt is not None else None
            in_1945_2000_et = False
            if read_ny_dt is not None:
                hm_secs = read_ny_dt.hour * 3600 + read_ny_dt.minute * 60 + read_ny_dt.second
                in_1945_2000_et = (19 * 3600 + 45 * 60) <= hm_secs < (20 * 3600)
            date_matches = not expected_handover_dates or (
                read_ny_date is not None and read_ny_date in expected_handover_dates
            )
            rec_acct, rec_sym, key_body_consistent = _parse_pre_handover_identity(raw_key, raw_rec)
            tradable_ok = raw_rec.get("tradable") is True
            overnight_ok = raw_rec.get("overnight_tradable") is True
            not_halted_ok = raw_rec.get("overnight_halted") is False
            verified_ok = bool(
                key_body_consistent
                and read_ts is not None
                and in_1945_2000_et
                and date_matches
                and tradable_ok
                and overnight_ok
                and not_halted_ok
            )
            pre_handover_records[str(raw_key)] = {
                "account": rec_acct or None,
                "symbol": rec_sym or None,
                "read_at_utc": read_ts.isoformat() if read_ts is not None else None,
                "read_at_ny_date": read_ny_date,
                "in_1945_2000_et": in_1945_2000_et,
                "date_matches_handover": date_matches,
                "tradable": raw_rec.get("tradable"),
                "overnight_tradable": raw_rec.get("overnight_tradable"),
                "overnight_halted": raw_rec.get("overnight_halted"),
                "verified": verified_ok,
            }

    def _pre_handover_matches_position(pos_key: str, rec: Mapping[str, Any]) -> bool:
        target_acct = str(rec.get("account") or "").strip().upper()
        target_sym = str(rec.get("symbol") or "").strip().upper()
        expected_date = handover_ny_date_iso
        if expected_date is None and len(expected_handover_dates) == 1:
            expected_date = next(iter(expected_handover_dates))
        return _evaluate_position_pre_handover_records(
            pre_handover_records,
            pos_key=pos_key,
            target_acct=target_acct,
            target_sym=target_sym,
            expected_ny_date=expected_date,
        )

    all_held_pre_verified = bool(c1_symbols) and all(
        _pre_handover_matches_position(pos_key, rec) for pos_key, rec in c1_symbols.items()
    )
    if not pre_handover_records:
        pre_handover_status = "UNVERIFIED_NOT_INFERRED_FROM_OVERNIGHT_ROWS"
    elif c1_symbols and all_held_pre_verified:
        pre_handover_status = "VERIFIED_SEPARATE_PRE_HANDOVER_READ"
    elif c1_symbols and not all_held_pre_verified:
        pre_handover_status = "INCOMPLETE_OR_FAILED_PRE_HANDOVER_READ"
    elif all(item["verified"] for item in pre_handover_records.values()):
        pre_handover_status = "VERIFIED_SEPARATE_PRE_HANDOVER_READ"
    else:
        pre_handover_status = "FAILED_PRE_HANDOVER_ELIGIBILITY"

    # --- Finalize C1 & H2000 (actual AFTER_HOURS -> OVERNIGHT transition required) ---
    c1_reasons: list[str] = []
    c1_symbol_reports: dict[str, dict[str, Any]] = {}
    empty_book = (
        len(c4_overnight_held_keys) == 0
        if overnight_sample_count > 0
        else max_position_shares_total == 0
    )
    if overnight_sample_count == 0:
        if require_overnight_window:
            c1_status: CheckStatus = "FAIL"
            c1_reasons.append("NO_OVERNIGHT_SAMPLES_OBSERVED")
        else:
            c1_status = "NOT_EXERCISED" if empty_book else "NOT_APPLICABLE"
    else:
        if require_overnight_window and not after_hours_to_overnight_seen:
            _add_unique(c1_reasons, "MISSING_AFTER_HOURS_TO_OVERNIGHT_TRANSITION")
        for pos_key, rec in sorted(c1_symbols.items()):
            cleared = rec["first_clear_t"] is not None
            clear_secs = round(
                max(
                    0.0,
                    (rec["first_clear_t"] if cleared else rec["last_overnight_t"])
                    - rec["first_overnight_t"],
                ),
                3,
            )
            sym_verdict = "PASS"
            sym_reasons: list[str] = []
            if not cleared:
                sym_verdict = "FAIL"
                seen = set(rec["reasons_seen"])
                if "ASSET_NOT_OVERNIGHT_TRADABLE" in seen:
                    sym_reasons.append("ASSET_NOT_OVERNIGHT_TRADABLE")
                    _add_unique(c1_reasons, "ASSET_NOT_OVERNIGHT_TRADABLE")
                elif "OVERNIGHT_ELIGIBILITY_UNVERIFIED" in seen:
                    sym_reasons.append("OVERNIGHT_ELIGIBILITY_UNVERIFIED")
                    _add_unique(c1_reasons, "OVERNIGHT_ELIGIBILITY_UNVERIFIED")
                else:
                    sym_reasons.append("ELIGIBILITY_MASKED_REASON_NEVER_CLEARED")
                    _add_unique(c1_reasons, "ELIGIBILITY_MASKED_REASON_NEVER_CLEARED")
            else:
                if clear_secs > resolved_max_gap:
                    sym_verdict = "FAIL"
                    sym_reasons.append("OVERNIGHT_ELIGIBILITY_CLEAR_EXCEEDED_60S")
                    _add_unique(c1_reasons, "OVERNIGHT_ELIGIBILITY_CLEAR_EXCEEDED_60S")
                if not rec["final_cleared"]:
                    sym_verdict = "FAIL"
                    sym_reasons.append("OVERNIGHT_ELIGIBILITY_NOT_CLEAR_AT_WINDOW_END")
                    _add_unique(c1_reasons, "OVERNIGHT_ELIGIBILITY_NOT_CLEAR_AT_WINDOW_END")
            c1_symbol_reports[pos_key] = {
                "account": rec["account"],
                "symbol": rec["symbol"],
                "verdict": sym_verdict,
                "reasons": sym_reasons,
                "cleared_in_overnight": cleared,
                "final_cleared": rec["final_cleared"],
                "time_to_clear_secs": clear_secs,
                "reasons_seen": rec["reasons_seen"],
                "masking_reasons_seen": sorted(set(rec["reasons_seen"]) & _MASKING_REASONS),
                "first_overnight_utc": rec["first_overnight_utc"],
                "first_clear_utc": rec["first_clear_utc"],
                "final_reason": rec["final_reason"],
                "final_mode": rec["final_mode"],
                "pre_handover_1945_2000_verified": _pre_handover_matches_position(pos_key, rec),
            }
        if c1_reasons:
            c1_status = "FAIL"
        elif empty_book:
            c1_status = "NOT_EXERCISED"
            _add_unique(c1_reasons, "NOT_EXERCISED_EMPTY_BOOK")
        elif not all_held_pre_verified:
            c1_status = "UNVERIFIED"
            _add_unique(c1_reasons, "PRE_HANDOVER_ELIGIBILITY_UNVERIFIED")
        else:
            c1_status = "PASS"

    # --- Finalize C6 (status freshness, process epoch, guard price age, entry paths) ---
    # Computed before C3/C5 so durable_event_proof_effective binds to verified C6 continuity.
    if final_entry_hold_held:
        c6_violations.append(
            {
                "sample_index": sample_count - 1,
                "code": "PERSISTENT_ENTRY_HOLD_NOT_CLEARED",
                "detail": f"entry_hold still held at window end: {final_entry_hold_detail}",
            }
        )
    if c6_all_protection_faults:
        c6_violations.append(
            {
                "sample_index": c6_all_protection_faults[0]["sample_index"],
                "code": "PROTECTION_FAULTS_NON_EMPTY",
                "detail": f"Observed {len(c6_all_protection_faults)} protection fault event(s)",
            }
        )
    if final_data_stale_symbols:
        c6_violations.append(
            {
                "sample_index": sample_count - 1,
                "code": "DATA_STALE_SYMBOLS_NON_EMPTY",
                "detail": f"data_stale_symbols non-empty at window end: {final_data_stale_symbols}",
            }
        )
    if status_read_errors:
        c6_violations.append(
            {
                "sample_index": status_read_errors[0]["sample_index"],
                "code": "STATUS_FILE_READ_ERROR",
                "detail": f"Failed to read status file on {len(status_read_errors)} sample(s)",
            }
        )
    # P1 #11: ANY poll missing status.generated_at_utc marks C6 UNVERIFIED across the window.
    if status_timestamp_missing_count > 0:
        _add_unique(c6_unverified_reasons, "STATUS_TIMESTAMP_MISSING_UNVERIFIED")
    # P1 #13 / F12 / R3-08: Require a validated restart-discriminating generation (strict string
    # process_epoch or bounded ISO UTC started_at_utc) AND a readable status payload on EVERY poll;
    # never certify missing intermediate status, unknown, invalid, partial, boot_id, or PID-only.
    if len(observed_process_epochs) > 1 or len(strong_process_epochs_observed) > 1:
        process_continuity = "changed_mid_window"
    elif (
        status_samples_count == sample_count
        and status_samples_count > 0
        and len(strong_process_epochs_observed) == 1
        and status_process_epoch_missing_count == 0
        and status_invalid_process_identity_count == 0
    ):
        process_continuity = "single_epoch_observed"
    elif status_invalid_process_identity_count > 0:
        process_continuity = "invalid_process_identity"
        _add_unique(c6_unverified_reasons, "PROCESS_IDENTITY_INVALID")
    elif strong_process_epochs_observed and (
        status_process_epoch_missing_count > 0 or status_samples_count < sample_count
    ):
        process_continuity = "partial_epoch_coverage"
        _add_unique(c6_unverified_reasons, "PROCESS_EPOCH_PARTIAL_COVERAGE")
        if status_samples_count < sample_count:
            _add_unique(c6_unverified_reasons, "STATUS_SAMPLES_INCOMPLETE_UNVERIFIED")
    elif status_boot_id_only_count > 0:
        process_continuity = "host_boot_id_only_unverified"
        _add_unique(c6_unverified_reasons, "PROCESS_CONTINUITY_BOOT_ID_ONLY_UNVERIFIED")
    elif status_pid_only_count > 0:
        process_continuity = "pid_only_unverified"
        _add_unique(c6_unverified_reasons, "PROCESS_CONTINUITY_PID_ONLY_UNVERIFIED")
    elif status_samples_count > 0:
        process_continuity = "unknown"
        _add_unique(c6_unverified_reasons, "PROCESS_CONTINUITY_UNVERIFIED")
        if status_samples_count < sample_count:
            _add_unique(c6_unverified_reasons, "STATUS_SAMPLES_INCOMPLETE_UNVERIFIED")
    else:
        process_continuity = "unknown"
        _add_unique(c6_unverified_reasons, "STATUS_SAMPLES_MISSING_UNVERIFIED")

    c6_reasons: list[str] = []
    for viol in c6_violations:
        _add_unique(c6_reasons, viol["code"])
    if c6_reasons:
        c6_status: CheckStatus = "FAIL"
    elif c6_unverified_reasons:
        for ur in c6_unverified_reasons:
            _add_unique(c6_reasons, ur)
        c6_status = "UNVERIFIED"
    else:
        c6_status = "PASS"

    # --- Finalize C3 & C3-a (continuous invariant vs retrospective <=60s + inter-poll unknowns) ---
    # F09: Reconcile any recorded gap_transition records from JSONL traces against recomputed
    # transition_records so a recorded trace exposure can NEVER be silently dropped on replay.
    def _transition_pos_key(rec_map: Mapping[str, Any]) -> str:
        pk = str(rec_map.get("position_key") or "").strip()
        if pk:
            return pk
        r_acct = str(rec_map.get("account") or "").strip()
        r_sym = str(rec_map.get("symbol") or "").strip().upper()
        if r_acct and r_sym:
            return f"{r_acct}:{r_sym}"
        return r_sym

    recorded_transition_discrepancies: list[dict[str, Any]] = []
    recomputed_transition_keys: set[tuple[str, str, int | None]] = {
        (
            str(t.get("transition") or "").strip().upper(),
            _transition_pos_key(t),
            _parse_nonneg_int(t.get("sample_index")),
        )
        for t in transition_records
    }
    for grec in recorded_gap_transitions or ():
        rec_trans = str(grec.get("transition") or "").strip().upper()
        rec_pos_key = _transition_pos_key(grec)
        rec_idx = _parse_nonneg_int(grec.get("sample_index"))
        rec_unprot = _parse_nonneg_int(grec.get("unprotected_shares_count"))
        if (
            rec_trans not in {"OPEN", "REASON_CHANGE", "CLOSE"}
            or (
                rec_trans,
                rec_pos_key,
                rec_idx,
            )
            not in recomputed_transition_keys
        ):
            discrepancy = {
                "code": "RECORDED_GAP_TRANSITION_DISCREPANCY",
                "transition": rec_trans or None,
                "position_key": rec_pos_key or None,
                "sample_index": rec_idx,
                "sampled_at_utc": grec.get("sampled_at_utc") or grec.get("at_utc"),
                "unprotected_shares_count": rec_unprot,
                "detail": (
                    f"Recorded JSONL gap_transition ({rec_trans or 'INVALID'} {rec_pos_key} "
                    f"sample_index={rec_idx}, unprotected_shares_count={rec_unprot}) does not "
                    f"match recomputed sample transitions."
                ),
            }
            recorded_transition_discrepancies.append(discrepancy)
            if rec_unprot is not None and rec_unprot > peak_unprotected_shares:
                peak_unprotected_shares = rec_unprot
            elif rec_trans in {"OPEN", "REASON_CHANGE"} and peak_unprotected_shares == 0:
                peak_unprotected_shares = 1
            c5_violations.append(discrepancy)

    max_gap_secs_overall = max((ep["duration_secs"] for ep in closed_gaps), default=0.0)
    scanner_gaps = [ep for ep in closed_gaps if ep["origin_class"] == "SCANNER"]
    unknown_origin_gaps = [ep for ep in closed_gaps if ep["origin_class"] == "UNKNOWN_ORIGIN"]
    max_scanner_gap_secs = max((ep["duration_secs"] for ep in scanner_gaps), default=0.0)
    max_unknown_origin_gap_secs = max(
        (ep["duration_secs"] for ep in unknown_origin_gaps), default=0.0
    )

    overall_exceeding = [ep for ep in closed_gaps if ep["exceeded_bound"]]
    scanner_exceeding = [ep for ep in scanner_gaps if ep["exceeded_bound"]]
    unknown_exceeding = [ep for ep in unknown_origin_gaps if ep["exceeded_bound"]]
    unclosed_scanner_or_unknown = [
        ep
        for ep in closed_gaps
        if ep["still_open"] and ep["origin_class"] in {"SCANNER", "UNKNOWN_ORIGIN"}
    ]

    total_unknown_interval_secs = round(
        sum(float(item["duration_secs"]) for item in unknown_intervals), 3
    )
    continuous_invariant_breach_observed = bool(
        len(positive_unprotected_samples) > 0 or len(recorded_transition_discrepancies) > 0
    )
    observed_zero_unprotected_at_all_polls = bool(
        not continuous_invariant_breach_observed
        and c2_status != "FAIL"
        and len(unknown_intervals) == 0
    )
    # P1 #9 / F09: Bind positive durable_event_sequence_verified attestation strictly to verified
    # multi-sample window & continuous status/process-epoch telemetry (NEVER snapshot-only input!).
    durable_event_proof_effective = bool(
        durable_event_sequence_verified is True
        and c2_status == "PASS"
        and c6_status == "PASS"
        and process_continuity == "single_epoch_observed"
        and len(unknown_intervals) == 0
        and sample_count >= 2
        and len(distinct_generated_at) >= 2
        and status_samples_count == sample_count
        and len(status_distinct_generated_at) >= 2
        and not recorded_transition_discrepancies
        and not duckdb_snapshot_caveats
    )
    continuous_zero_unprotected_held = bool(
        observed_zero_unprotected_at_all_polls and durable_event_proof_effective
    )
    retrospective_scanner_gap_le_60s = bool(
        not scanner_exceeding and not unknown_exceeding and not unclosed_scanner_or_unknown
    )

    c3_reasons: list[str] = []
    if scanner_exceeding:
        _add_unique(c3_reasons, "SCANNER_GAP_EXCEEDS_60S")
    if unknown_exceeding:
        _add_unique(c3_reasons, "UNKNOWN_ORIGIN_GAP_EXCEEDS_60S")
    if unclosed_scanner_or_unknown:
        _add_unique(c3_reasons, "UNCLOSED_GAP_AT_WINDOW_END")
    if recorded_transition_discrepancies:
        _add_unique(c3_reasons, "RECORDED_GAP_TRANSITION_DISCREPANCY")
    if continuous_invariant_breach_observed:
        _add_unique(c3_reasons, "CONTINUOUS_ZERO_UNPROTECTED_BREACHED")
    if c3_reasons:
        c3_status: CheckStatus = "FAIL"
    elif unknown_intervals or not durable_event_proof_effective:
        _add_unique(c3_reasons, "POLLING_CANNOT_CERTIFY_INTER_POLL_CONTINUITY")
        c3_status = "UNVERIFIED"
    else:
        c3_status = "PASS"
    c3_non_w1_reasons_observed = sorted(
        {
            reason
            for ep in closed_gaps
            for reason in ep.get("reasons_observed") or ()
            if reason and reason not in _W1_EXPECTED_REASONS
        }
    )

    # --- Finalize R13 & C4 / C4-a / C4-guard / Empty-Book Distinction ---
    r13_reasons: list[str] = []
    for viol in r13_violations:
        _add_unique(r13_reasons, viol["code"])
    r13_status: CheckStatus = "FAIL" if r13_reasons else "PASS"

    c4_reasons: list[str] = []
    for viol in c4_violations:
        _add_unique(c4_reasons, viol["code"])
    for rcode in r13_reasons:
        _add_unique(c4_reasons, rcode)
    if overnight_sample_count > 0:
        unachieved = sorted(c4_overnight_held_keys - c4_overnight_synthetic_keys)
        if unachieved:
            _add_unique(c4_reasons, "OVERNIGHT_SYNTHETIC_COVER_NOT_ACHIEVED")
            c4_violations.append(
                {
                    "code": "OVERNIGHT_SYNTHETIC_COVER_NOT_ACHIEVED",
                    "detail": (
                        f"Held symbols never achieved SYNTHETIC_TICK_SUPERVISED: {unachieved}"
                    ),
                }
            )
        if c4_reasons:
            c4_status: CheckStatus = "FAIL"
            overnight_supervision_state = "FAILED_VIOLATION"
        elif empty_book:
            c4_status = "NOT_EXERCISED"
            _add_unique(c4_reasons, "NOT_EXERCISED_EMPTY_BOOK")
            overnight_supervision_state = "NOT_EXERCISED_EMPTY_BOOK"
        elif c4_guard_freshness_unverified:
            c4_status = "UNVERIFIED"
            _add_unique(c4_reasons, "GUARD_PRICE_AGE_UNVERIFIED")
            if c4_guard_unreconciled_rows_count > 0 or c4_guard_reconciled_rows_count == 0:
                _add_unique(c4_reasons, "C4_GUARD_IDENTITY_OR_QTY_UNVERIFIED")
            overnight_supervision_state = "UNVERIFIED_GUARD_FRESHNESS"
        elif c4_guard_unreconciled_rows_count > 0 or c4_guard_reconciled_rows_count == 0:
            c4_status = "UNVERIFIED"
            _add_unique(c4_reasons, "C4_GUARD_IDENTITY_OR_QTY_UNVERIFIED")
            overnight_supervision_state = "UNVERIFIED_GUARD_IDENTITY"
        else:
            c4_status = "PASS"
            overnight_supervision_state = "VERIFIED_SYNTHETIC_WHOLE_SHARES"
    elif r13_status == "FAIL" or c4_reasons:
        c4_status = "FAIL"
        overnight_supervision_state = "FAILED_VIOLATION"
    elif c4_guard_freshness_unverified:
        c4_status = "UNVERIFIED"
        _add_unique(c4_reasons, "GUARD_PRICE_AGE_UNVERIFIED")
        overnight_supervision_state = "UNVERIFIED_GUARD_FRESHNESS"
    elif require_overnight_window:
        c4_reasons.append("NO_OVERNIGHT_SAMPLES_OBSERVED")
        c4_status = "FAIL"
        overnight_supervision_state = "NO_OVERNIGHT_SAMPLES"
    else:
        c4_status = "NOT_EXERCISED" if empty_book else "NOT_APPLICABLE"
        overnight_supervision_state = "NO_OVERNIGHT_SAMPLES"

    # --- Finalize C5 (counter deltas before verdict; unexplained increases -> UNVERIFIED) ---
    c5_stop_counter_deltas: dict[str, dict[str, int]] = {}
    for acct_k, last_map in sorted(c5_last_stop_counters.items()):
        first_map = c5_first_stop_counters.get(acct_k, {})
        c5_stop_counter_deltas[acct_k] = {
            k: int(last_map[k]) - int(first_map.get(k, last_map[k])) for k in sorted(last_map)
        }
    c5_reasons: list[str] = []
    for viol in c5_violations:
        _add_unique(c5_reasons, viol["code"])
    if c5_reasons:
        c5_status: CheckStatus = "FAIL"
    elif c5_unexplained_counter_increases:
        _add_unique(c5_reasons, "UNEXPLAINED_STOP_COUNTER_INCREASE")
        if not durable_event_proof_effective:
            _add_unique(c5_reasons, "POLLING_NON_EXHAUSTIVE")
        c5_status = "UNVERIFIED"
    elif not durable_event_proof_effective:
        _add_unique(c5_reasons, "POLLING_NON_EXHAUSTIVE")
        c5_status = "UNVERIFIED"
    else:
        c5_status = "PASS"

    # --- Finalize C7 (unified positive-ID/causal/window-bound matcher across all generations) ---
    # R3-04: Share ONE logical wire-order consumption set across ledger and status triggers, and
    # only reconcile a status trigger with an already-evaluated ledger trigger when both directly
    # observe the SAME physical event (same account/symbol, causal poll window, shared trigger ID).
    shared_c7_consumed_order_keys: set[tuple[str, ...]] = set()
    ledger_reconcile_meta: list[dict[str, Any]] = []
    duckdb_trigger_events = (
        _extract_duckdb_trigger_latency_events(
            cached_duckdb_tables,
            window_start_utc=window_start_dt,
            window_end_utc=window_end_dt,
            consumed_order_keys=shared_c7_consumed_order_keys,
            reconcile_meta_out=ledger_reconcile_meta,
        )
        if cached_duckdb_tables
        else []
    )
    wire_exit_orders_observed = (
        _extract_duckdb_wire_exit_orders(
            cached_duckdb_tables,
            window_start_utc=window_start_dt,
            window_end_utc=window_end_dt,
        )
        if cached_duckdb_tables
        else []
    )
    all_trigger_events = [*c7_trigger_to_accepted, *duckdb_trigger_events]
    c7_other_exit_faults = [
        pf
        for pf in c6_all_protection_faults
        if str(pf.get("code") or "").startswith("EXIT_")
        and str(pf.get("code") or "") not in FORBIDDEN_EXIT_FAULT_CODES
    ]
    c7_rejected_wire_exits = [
        ev for ev in duckdb_trigger_events if ev.get("exit_lifecycle_state") == "rejected"
    ]
    c7_rejected_earlier_lifecycle_wires: list[dict[str, Any]] = []
    c7_unmatched_triggered_exits: list[dict[str, Any]] = []
    c7_subsequent_exit_order_transitions: list[dict[str, Any]] = []
    consumed_status_wire_indices: set[int] = set()
    reconciled_ledger_indices: set[int] = set()
    for trig_key, trig_info in sorted(c7_triggered_positions_observed.items()):
        t_acct = str(trig_info.get("account") or "").strip().upper()
        t_sym = str(trig_info.get("symbol") or "").strip().upper()
        t_first_dt = trig_info.get("first_triggered_dt")
        t_pre_dt = trig_info.get("last_pre_trigger_dt")
        trig_ids = _extract_lifecycle_ids(trig_info)
        trig_exit_oid = _strict_nonempty_str(trig_info.get("exit_order_id"))
        trig_cid = _strict_nonempty_str(trig_info.get("client_order_id"))
        obs_exit_entries: list[tuple[str, str | None, datetime | None]] = list(
            trig_info.get("observed_exit_order_ids") or []
        )
        matched_initial_exit_oids: set[str] = {trig_exit_oid} if trig_exit_oid else set()

        # Check 1-to-1 reconciliation with an already-evaluated ledger trigger of the SAME event.
        reconciled_same_event = False
        if isinstance(t_first_dt, datetime) and trig_ids:
            for l_idx, lmeta in enumerate(ledger_reconcile_meta):
                if l_idx in reconciled_ledger_indices:
                    continue
                if lmeta["account"] != t_acct or lmeta["symbol"] != t_sym:
                    continue
                l_dt = lmeta["triggered_dt"]
                if isinstance(t_pre_dt, datetime):
                    in_causal_window = t_pre_dt < l_dt <= t_first_dt
                else:
                    in_causal_window = (
                        (t_first_dt - timedelta(seconds=float(interval_sec))) <= l_dt <= t_first_dt
                    )
                if not in_causal_window:
                    continue
                if not (trig_ids & lmeta["stop_ids"]):
                    continue
                if trig_exit_oid is not None:
                    if (
                        lmeta["stop_exit_oid"] is not None
                        and trig_exit_oid != lmeta["stop_exit_oid"]
                    ):
                        continue
                    # P1-1: Enforce explicit exit_order_id agreement against the matched wire's
                    # explicit exit/broker order IDs before reconciling the status trigger!
                    matched_wire_oids: set[str] = lmeta.get("matched_wire_exit_oids") or set()
                    if matched_wire_oids and matched_wire_oids != {trig_exit_oid}:
                        continue
                if (
                    trig_cid is not None
                    and lmeta["stop_client_order_id"] is not None
                    and trig_cid != lmeta["stop_client_order_id"]
                ):
                    continue
                reconciled_ledger_indices.add(l_idx)
                reconciled_same_event = True
                matched_initial_exit_oids.update(lmeta.get("matched_wire_exit_oids") or set())
                break

        if not reconciled_same_event:
            (
                _matched_idx,
                matched_wire,
                matched_state,
                _matched_lat,
                match_reason,
                rejected_cands,
                discarded_wires,
            ) = _match_wire_order_for_trigger(
                account=t_acct,
                symbol=t_sym,
                trigger_ids=trig_ids,
                trigger_dt=t_first_dt if isinstance(t_first_dt, datetime) else None,
                last_pre_trigger_dt=t_pre_dt if isinstance(t_pre_dt, datetime) else None,
                exact_trigger=False,
                interval_sec=float(interval_sec),
                window_start_utc=window_start_dt,
                window_end_utc=window_end_dt,
                wire_orders=wire_exit_orders_observed,
                consumed_wire_indices=consumed_status_wire_indices,
                trigger_exit_order_id=trig_exit_oid,
                consumed_order_keys=shared_c7_consumed_order_keys,
            )
            for d_item in discarded_wires:
                c7_rejected_earlier_lifecycle_wires.append({"position_key": trig_key, **d_item})
            if matched_state == "rejected" and rejected_cands:
                c7_rejected_wire_exits.append(
                    {
                        "source": "status_trigger_vs_wire_order",
                        "position_key": trig_key,
                        "account": trig_info.get("account"),
                        "symbol": t_sym,
                        "generation_id": trig_info.get("generation_id"),
                        "triggered_at_utc": trig_info.get("first_triggered_utc"),
                        "exit_lifecycle_state": "rejected",
                        "rejected_same_account_orders": rejected_cands,
                        "trigger_to_accepted_secs": None,
                    }
                )
            elif matched_wire is None or matched_state not in {
                "broker_accepted",
                "venue_executable",
                "filled",
            }:
                c7_unmatched_triggered_exits.append(
                    {
                        "position_key": trig_key,
                        "account": trig_info.get("account"),
                        "symbol": t_sym,
                        "generation_id": trig_info.get("generation_id"),
                        "event_sequence": trig_info.get("event_sequence"),
                        "client_order_id": trig_info.get("client_order_id"),
                        "lifecycle_id": trig_info.get("lifecycle_id"),
                        "first_triggered_utc": trig_info.get("first_triggered_utc"),
                        "exit_in_flight_observed": trig_info.get("exit_in_flight_observed"),
                        "exit_lifecycle_state": matched_state,
                        "reason": match_reason or "MISSING_EXIT_EVIDENCE",
                    }
                )
            elif matched_wire is not None:
                for ef in ("exit_order_id", "broker_order_id"):
                    ev_oid = _strict_nonempty_str(matched_wire.get(ef))
                    if ev_oid:
                        matched_initial_exit_oids.add(ev_oid)

        # R5 P2-2: Check EVERY distinct later explicit exit_order_id observed on subsequent polls
        # within this continuously triggered guard and require a separate wire or mark unexplained.
        for sub_oid, sub_utc, sub_dt in obs_exit_entries:
            if sub_oid in matched_initial_exit_oids:
                continue
            sub_trig_ids = set(trig_ids) | {sub_oid}
            (
                _sub_idx,
                sub_wire,
                sub_state,
                _sub_lat,
                sub_reason,
                sub_rejected,
                sub_discarded,
            ) = _match_wire_order_for_trigger(
                account=t_acct,
                symbol=t_sym,
                trigger_ids=sub_trig_ids,
                trigger_dt=sub_dt if isinstance(sub_dt, datetime) else None,
                last_pre_trigger_dt=(t_first_dt if isinstance(t_first_dt, datetime) else t_pre_dt),
                exact_trigger=False,
                interval_sec=float(interval_sec),
                window_start_utc=window_start_dt,
                window_end_utc=window_end_dt,
                wire_orders=wire_exit_orders_observed,
                consumed_wire_indices=consumed_status_wire_indices,
                trigger_exit_order_id=sub_oid,
                consumed_order_keys=shared_c7_consumed_order_keys,
            )
            for d_item in sub_discarded:
                c7_rejected_earlier_lifecycle_wires.append({"position_key": trig_key, **d_item})
            explained = bool(
                sub_wire is not None
                and sub_state in {"broker_accepted", "venue_executable", "filled"}
            )
            c7_subsequent_exit_order_transitions.append(
                {
                    "position_key": trig_key,
                    "account": trig_info.get("account"),
                    "symbol": t_sym,
                    "generation_id": trig_info.get("generation_id"),
                    "initial_exit_order_id": trig_exit_oid,
                    "subsequent_exit_order_id": sub_oid,
                    "first_observed_utc": sub_utc,
                    "explained_by_wire": explained,
                    "exit_lifecycle_state": sub_state,
                    "reason": sub_reason
                    if explained
                    else (sub_reason or "SUBSEQUENT_EXIT_ORDER_ID_UNEXPLAINED"),
                }
            )
            if sub_state == "rejected" and sub_rejected:
                c7_rejected_wire_exits.append(
                    {
                        "source": "status_subsequent_exit_id_vs_wire_order",
                        "position_key": trig_key,
                        "account": trig_info.get("account"),
                        "symbol": t_sym,
                        "generation_id": trig_info.get("generation_id"),
                        "triggered_at_utc": sub_utc,
                        "exit_order_id": sub_oid,
                        "exit_lifecycle_state": "rejected",
                        "rejected_same_account_orders": sub_rejected,
                        "trigger_to_accepted_secs": None,
                    }
                )
            elif not explained:
                c7_unmatched_triggered_exits.append(
                    {
                        "position_key": trig_key,
                        "account": trig_info.get("account"),
                        "symbol": t_sym,
                        "generation_id": trig_info.get("generation_id"),
                        "event_sequence": trig_info.get("event_sequence"),
                        "client_order_id": trig_info.get("client_order_id"),
                        "lifecycle_id": trig_info.get("lifecycle_id"),
                        "exit_order_id": sub_oid,
                        "first_triggered_utc": sub_utc or trig_info.get("first_triggered_utc"),
                        "exit_in_flight_observed": trig_info.get("exit_in_flight_observed"),
                        "exit_lifecycle_state": sub_state,
                        "reason": "SUBSEQUENT_EXIT_ORDER_ID_UNEXPLAINED",
                    }
                )
    for ev in duckdb_trigger_events:
        if ev.get("exit_lifecycle_state") in {"unknown", "waiting_rate_slot", "requested"}:
            c7_unmatched_triggered_exits.append(
                {
                    "position_key": f"{ev.get('account')}:{ev.get('symbol')}",
                    "account": ev.get("account"),
                    "symbol": ev.get("symbol"),
                    "triggered_at_utc": ev.get("triggered_at_utc"),
                    "exit_lifecycle_state": ev.get("exit_lifecycle_state"),
                    "reason": ev.get("match_reason") or "MISSING_EXIT_EVIDENCE",
                }
            )

    c7_reasons: list[str] = []
    for ff in c7_forbidden_faults:
        _add_unique(c7_reasons, ff["code"])
    for rv in c7_rising_refusal_violations:
        _add_unique(c7_reasons, rv["code"])
    if c7_rejected_wire_exits:
        _add_unique(c7_reasons, "EXIT_WIRE_ORDER_REJECTED")
    c7_unverified_reasons: list[str] = []
    if c7_unmatched_triggered_exits:
        _add_unique(c7_unverified_reasons, "MISSING_EXIT_EVIDENCE")
    if duckdb_snapshot_caveats:
        _add_unique(c7_unverified_reasons, "DUCKDB_SNAPSHOT_COPY_UNVERIFIED")
    if c7_reasons:
        c7_status: CheckStatus = "FAIL"
        for ur in c7_unverified_reasons:
            _add_unique(c7_reasons, ur)
    elif c7_unverified_reasons:
        c7_status = "UNVERIFIED"
        c7_reasons.extend(c7_unverified_reasons)
    else:
        c7_status = "PASS"

    # --- Finalize C8 ---
    c8_reasons: list[str] = []
    if c8_ah_exit_open_keys and overnight_sample_count > 0:
        for ff in c7_forbidden_faults:
            ff_sym = str(ff.get("symbol") or "").upper()
            if any(k.endswith(f":{ff_sym}") or k == ff_sym for k in c8_ah_exit_open_keys):
                c8_violations.append(
                    {
                        "sample_index": ff["sample_index"],
                        "symbol": ff_sym,
                        "code": "CROSS_SESSION_EXIT_FAULT",
                        "detail": f"After-hours open exit hit {ff['code']} after handover",
                    }
                )
    for viol in c8_violations:
        _add_unique(c8_reasons, viol["code"])
    c8_status: CheckStatus = "FAIL" if c8_reasons else "PASS"

    checks: dict[str, dict[str, Any]] = {
        "C1": {
            "status": c1_status,
            "reasons": c1_reasons,
            "details": {
                "overnight_samples_count": overnight_sample_count,
                "after_hours_to_overnight_transition_observed": after_hours_to_overnight_seen,
                "handover_ny_date": handover_ny_date_iso,
                "held_symbols_count": len(c1_symbol_reports),
                "symbols": c1_symbol_reports,
                "pre_handover_1945_2000_status": pre_handover_status,
                "pre_handover_1945_2000_records": pre_handover_records,
                "fractional_only_rows_unverified": c1_fractional_only_rows,
                "unverified_reason_semantics": (
                    "OVERNIGHT_ELIGIBILITY_UNVERIFIED indicates rate-slot exhaustion or asset "
                    "read failure, not a broker tradability denial."
                ),
                "caveat": REFUTATION_CAVEATS["C1-a"],
            },
        },
        "C2": {
            "status": c2_status,
            "reasons": c2_reasons,
            "details": {
                "sample_count": sample_count,
                "distinct_generated_at_count": len(distinct_generated_at),
                "duplicate_generated_at_polls_skipped": duplicate_generated_at_polls,
                "session_by_generated_at": session_by_generated_at,
                "distinct_mtime_ns_count": len(distinct_mtime_ns),
                "max_generated_age_secs": max_generated_age_secs,
                "max_unadvanced_generated_secs": max_unadvanced_gen_secs,
                "max_unadvanced_mtime_secs": max_unadvanced_mtime_secs,
                "max_inter_sample_gap_secs": max_inter_sample_gap_secs,
                "observed_elapsed_intervals_secs": observed_elapsed_intervals_secs,
                "coverage_audit_faults_max": coverage_audit_faults_max,
                "ledger_broker_delta_observed": ledger_broker_delta_observed,
                "frozen_detected": frozen_detected,
                "orders_truncated_detected": orders_truncated_detected,
                "exhaustive_order_book_certified": exhaustive_order_book_certified,
                "audit_cadence_caveat": REFUTATION_CAVEATS["audit_cadence"],
                "order_book_caveat": REFUTATION_CAVEATS["C2-b"],
                "failures": c2_failures,
            },
        },
        "C3": {
            "status": c3_status,
            "reasons": c3_reasons,
            "details": {
                "max_gap_bound_secs": resolved_max_gap,
                "max_gap_secs_overall": max_gap_secs_overall,
                "max_scanner_gap_secs": max_scanner_gap_secs,
                "max_unknown_origin_gap_secs": max_unknown_origin_gap_secs,
                "observed_zero_unprotected_at_all_polls": observed_zero_unprotected_at_all_polls,
                "continuous_zero_unprotected_held": continuous_zero_unprotected_held,
                "continuous_invariant_breach_observed": continuous_invariant_breach_observed,
                "durable_event_sequence_verified": durable_event_sequence_verified,
                "durable_event_proof_effective": durable_event_proof_effective,
                "recorded_transition_discrepancies": recorded_transition_discrepancies,
                "retrospective_scanner_gap_le_60s": retrospective_scanner_gap_le_60s,
                "peak_unprotected_shares": peak_unprotected_shares,
                "positive_unprotected_samples_count": len(positive_unprotected_samples),
                "unknown_interval_count": len(unknown_intervals),
                "total_unknown_interval_secs": total_unknown_interval_secs,
                "non_w1_gap_reasons_observed": c3_non_w1_reasons_observed,
                "stage_manifest_protection_gate_passed": False,
                "total_gap_episodes": len(closed_gaps),
                "scanner_gaps_exceeding_bound_count": len(scanner_exceeding),
                "unknown_origin_gaps_exceeding_bound_count": len(unknown_exceeding),
                "overall_gaps_exceeding_bound_count": len(overall_exceeding),
                "unclosed_scanner_or_unknown_count": len(unclosed_scanner_or_unknown),
                "audit_cadence_caveat": REFUTATION_CAVEATS["audit_cadence"],
                "caveat": REFUTATION_CAVEATS["C3-a"],
            },
        },
        "C4": {
            "status": c4_status,
            "reasons": c4_reasons,
            "details": {
                "overnight_samples_count": overnight_sample_count,
                "empty_book": empty_book,
                "overnight_supervision_state": overnight_supervision_state,
                "proves_exit_capability": False,
                "overnight_held_symbols": sorted(c4_overnight_held_keys),
                "overnight_synthetic_symbols": sorted(c4_overnight_synthetic_keys),
                "whole_share_synthetic_rows_count": c4_whole_share_synthetic_rows_count,
                "fractional_remainder_rows_count": c4_fractional_remainder_rows_count,
                "guard_parent_fill_reconciled": bool(
                    c4_guard_reconciled_rows_count > 0
                    and c4_guard_unreconciled_rows_count == 0
                    and len(c4_guard_qty_mismatches) == 0
                    and len(c4_guard_freshness_unverified) == 0
                ),
                "guard_reconciled_rows_count": c4_guard_reconciled_rows_count,
                "guard_unreconciled_rows_count": c4_guard_unreconciled_rows_count,
                "guard_identity_unverified": c4_guard_identity_unverified,
                "guard_freshness_unverified": c4_guard_freshness_unverified,
                "guard_qty_mismatches": c4_guard_qty_mismatches,
                "caveat": f"{REFUTATION_CAVEATS['C4-a']} {REFUTATION_CAVEATS['C4-guard']}",
                "violations": c4_violations,
            },
        },
        "C5": {
            "status": c5_status,
            "reasons": c5_reasons,
            "details": {
                "status_samples_count": status_samples_count,
                "durable_event_sequence_verified": durable_event_sequence_verified,
                "durable_event_proof_effective": durable_event_proof_effective,
                "recorded_transition_discrepancies": recorded_transition_discrepancies,
                "actions_observed_count": len(c5_actions_observed),
                "actions_observed": c5_actions_observed,
                "stop_counter_baselines": c5_first_stop_counters,
                "stop_counter_finals": c5_last_stop_counters,
                "stop_counter_deltas": c5_stop_counter_deltas,
                "unexplained_counter_increases": c5_unexplained_counter_increases,
                "order_file_coverage_caveat": (
                    "No order file records stop cancels, replaces, or attaches directly "
                    "(paper_wire_orders is not called by the stop reconciler); "
                    "stop_coverage.last_actions holds only the latest ~2s reconcile pass; "
                    "polling alone cannot certify absence of stop mutations between polls."
                ),
                "violations": c5_violations,
            },
        },
        "C6": {
            "status": c6_status,
            "reasons": c6_reasons,
            "details": {
                "status_samples_count": status_samples_count,
                "status_read_errors": status_read_errors,
                "status_distinct_generated_at_count": len(status_distinct_generated_at),
                "max_status_age_secs": max_status_age_secs,
                "status_timestamp_missing_count": status_timestamp_missing_count,
                "process_continuity": process_continuity,
                "observed_process_epochs": observed_process_epochs,
                "strong_process_epochs_observed": strong_process_epochs_observed,
                "process_epoch_missing_polls": status_process_epoch_missing_count,
                "process_pid_only_polls": status_pid_only_count,
                "process_boot_id_only_polls": status_boot_id_only_count,
                "process_invalid_identity_polls": status_invalid_process_identity_count,
                "max_guard_price_age_secs_allowed": resolved_max_guard_price_age,
                "max_guard_price_age_observed": max_guard_price_age_observed,
                "guard_price_age_violations": guard_price_age_violations,
                "guard_freshness_unverified": c4_guard_freshness_unverified,
                "entry_hold_events_count": len(c6_entry_hold_events),
                "entry_hold_events": c6_entry_hold_events,
                "entry_hold_conflicts": c6_hold_conflicts,
                "entry_path_outcomes": {
                    "coverage_audit_hold_events_count": len(c6_cov_entry_hold_events),
                    "supervisor_entry_hold_events_count": len(c6_status_entry_hold_events),
                    "direct_operator_tier2_path": ("UNVERIFIED_NOT_GATED_BY_SUPERVISOR_ENTRY_HOLD"),
                },
                "entry_holds_observed": entry_holds_observed,
                "active_positions_count_observed": active_positions_count_observed,
                "final_entry_hold_held": final_entry_hold_held,
                "final_entry_hold_source": final_entry_hold_source,
                "protection_faults_count": len(c6_all_protection_faults),
                "protection_faults": c6_all_protection_faults,
                "final_data_stale_symbols": final_data_stale_symbols,
                "data_stale_symbol_max_secs": stale_symbol_max_secs,
                "data_plane_telemetry": data_plane_telemetry,
                "caveat": REFUTATION_CAVEATS["C6-a"],
                "violations": c6_violations,
            },
        },
        "C7": {
            "status": c7_status,
            "reasons": c7_reasons,
            "details": {
                "forbidden_exit_faults_count": len(c7_forbidden_faults),
                "forbidden_exit_faults": c7_forbidden_faults,
                "rising_exit_refusal_violations": c7_rising_refusal_violations,
                "exhausted_position_checks": c7_exhausted_position_checks,
                "other_exit_faults_observed": c7_other_exit_faults,
                "rejected_wire_exits": c7_rejected_wire_exits,
                "rejected_earlier_lifecycle_wires": c7_rejected_earlier_lifecycle_wires,
                "unmatched_triggered_exits": c7_unmatched_triggered_exits,
                "subsequent_exit_order_ids_observed": c7_subsequent_exit_order_transitions,
                "wire_exit_orders_observed": wire_exit_orders_observed,
                "duckdb_snapshot_caveats": duckdb_snapshot_caveats,
                "account_exit_counters": c7_last_account_counters,
                "trigger_to_accepted_events": all_trigger_events,
                "caveat": f"{REFUTATION_CAVEATS['C7-a']} {REFUTATION_CAVEATS['C7-c']}",
            },
        },
        "C8": {
            "status": c8_status,
            "reasons": c8_reasons,
            "details": {
                "after_hours_open_exit_positions": sorted(c8_ah_exit_open_keys),
                "cross_session_repeg_observed": any(
                    ev["matches_ah_to_overnight"] is True
                    and ev.get("observed_at_or_after_ah_to_on_transition") is True
                    and ev.get("same_guard_generation") is True
                    and ev.get("repeg_count_rose") is True
                    for ev in c8_repeg_events
                ),
                "cross_session_repeg_count_rose": any(
                    ev.get("same_guard_generation") is True and ev.get("repeg_count_rose") is True
                    for ev in c8_repeg_events
                ),
                "cross_session_repeg_events": c8_repeg_events,
                "stale_unchanged_repeg_markers": c8_stale_unchanged_repeg_markers,
                "position_followups": list(c8_position_followups.values()),
                "caveat": REFUTATION_CAVEATS["C8-a"],
                "violations": c8_violations,
            },
        },
        "R13": {
            "status": r13_status,
            "reasons": r13_reasons,
            "details": {
                "violations": r13_violations,
            },
        },
    }

    # --- Separate Collection Status vs Fail-Closed Certification & Handover Verdicts ---
    if valid_coverage_samples == 0:
        collection_status: CollectionStatus = "COLLECTION_FAILED"
    elif coverage_read_errors_count > 0 or status_read_errors:
        collection_status = "COLLECTED_WITH_ERRORS"
    else:
        collection_status = "COLLECTED"

    failed_checks = sorted(cid for cid, entry in checks.items() if entry["status"] == "FAIL")
    unverified_checks = sorted(
        cid for cid, entry in checks.items() if entry["status"] == "UNVERIFIED"
    )
    not_exercised_checks = sorted(
        cid for cid, entry in checks.items() if entry["status"] == "NOT_EXERCISED"
    )

    # True handover observed ONLY when an actual, calendar-valid AFTER_HOURS -> OVERNIGHT
    # transition happened in the window (NEVER on an overnight-only window!).
    overnight_handover_observed = bool(after_hours_to_overnight_seen)

    if failed_checks or file_identity_violations or continuous_invariant_breach_observed:
        certification_verdict: CertificationVerdict = "FAIL"
    elif not_exercised_checks or empty_book:
        certification_verdict = "NOT_EXERCISED"
    elif (
        unverified_checks or not continuous_zero_unprotected_held or not overnight_handover_observed
    ):
        certification_verdict = "UNVERIFIED"
    else:
        certification_verdict = "PASS"

    overall_verdict: CertificationVerdict = certification_verdict
    if certification_verdict == "FAIL":
        handover_verdict: HandoverVerdict = "FAIL"
    elif overnight_sample_count == 0 or not overnight_handover_observed:
        handover_verdict = "INCOMPLETE_NO_OVERNIGHT"
    elif certification_verdict == "NOT_EXERCISED":
        handover_verdict = "NOT_EXERCISED"
    elif certification_verdict == "UNVERIFIED":
        handover_verdict = "UNVERIFIED"
    else:
        handover_verdict = "PASS"

    out_jsonl_sha256: str | None = None
    if out_jsonl_path is not None and out_jsonl_path.is_file():
        out_jsonl_sha256 = hashlib.sha256(out_jsonl_path.read_bytes()).hexdigest()

    absent_optional_fields: list[str] = []
    if "reconcile_health" not in observed_status_keys:
        absent_optional_fields.append("reconcile_health")

    receipt: dict[str, Any] = {
        "schema_version": OBSERVATION_RECEIPT_SCHEMA,
        "generator": GENERATOR_NAME,
        "read_only": True,
        "broker_calls": 0,
        "sampling_mode": sampling_mode,
        "live_duckdb_opened_during_sampling": False,
        "duckdb_copy_only_enforced": DUCKDB_COPY_ONLY_SAFETY,
        "duckdb_snapshot_caveats": duckdb_snapshot_caveats,
        "collection_status": collection_status,
        "certification_verdict": certification_verdict,
        "sufficiency_status": SUFFICIENCY_STATUS,
        "sufficiency_caveat": SUFFICIENCY_CAVEAT,
        "stage_manifest_protection_gate_passed": False,
        "stage_manifest_protection_gate_note": STAGE_MANIFEST_PROTECTION_GATE_NOTE,
        "refutation_caveats": dict(REFUTATION_CAVEATS),
        "observed_schema_keys": {
            "coverage_keys": sorted(observed_coverage_keys),
            "status_keys": sorted(observed_status_keys),
            "status_data_plane_keys": sorted(observed_status_dp_keys),
            "status_stop_coverage_keys": sorted(observed_status_sc_keys),
            "absent_optional_fields": absent_optional_fields,
            "release_stage_manifest_note": (
                "Live release directories (e.g. 20261201T034403Z) may omit "
                "LIVE_E2E_STAGE_MANIFEST.json and status.reconcile_health; "
                "the verifier inspects present fields gracefully without requiring them."
            ),
        },
        "file_identity": {
            "expected_environment": expected_environment,
            "expected_paper_only": expected_paper_only,
            "ok": len(file_identity_violations) == 0,
            "observed_environments": sorted(observed_environments),
            "coverage_paper_only_values": sorted(coverage_paper_only_values),
            "status_paper_only_values": sorted(status_paper_only_values),
            "live_execution_enabled_values": sorted(live_execution_enabled_values),
            "live_execution_enabled_note": (
                "live_execution_enabled=false is expected in E2E stage (Tier 3 opt-in); "
                "Tier 1 protective orders and Tier 2 operator-confirmed entries remain allowed."
            ),
            "stage_flag_readings": stage_flag_readings,
            "venue_supports_extended_overnight_24x5": venue_overnight_flag_readings,
            "venue_overnight_flag_note": (
                "venue_order_handles.supports_extended_overnight_24x5=false gates no live order "
                "(SPEC.md Section 7 G7 & Section 8)."
            ),
            "boats_last_trade_utc_observed": boats_last_trade_utc_observed,
            "active_position_price_sources": active_position_price_sources,
            "violations": file_identity_violations,
        },
        "window_start_utc": window_start_dt.isoformat() if window_start_dt else None,
        "window_end_utc": window_end_dt.isoformat() if window_end_dt else None,
        "window_duration_secs": window_duration_secs,
        "sample_count": sample_count,
        "interval_sec": float(interval_sec),
        "max_stale_secs": resolved_max_stale,
        "max_gap_bound_secs": resolved_max_gap,
        "sessions_observed": sessions_ordered,
        "overnight_handover_observed": overnight_handover_observed,
        "empty_book": empty_book,
        "overnight_supervision_state": overnight_supervision_state,
        "observed_zero_unprotected_at_all_polls": observed_zero_unprotected_at_all_polls,
        "continuous_zero_unprotected_held": continuous_zero_unprotected_held,
        "continuous_invariant_breach_observed": continuous_invariant_breach_observed,
        "retrospective_scanner_gap_le_60s": retrospective_scanner_gap_le_60s,
        "peak_unprotected_shares": peak_unprotected_shares,
        "positive_unprotected_samples_count": len(positive_unprotected_samples),
        "positive_unprotected_samples": positive_unprotected_samples,
        "unknown_interval_count": len(unknown_intervals),
        "total_unknown_interval_secs": total_unknown_interval_secs,
        "unknown_intervals": unknown_intervals,
        "max_gap_secs_overall": max_gap_secs_overall,
        "max_scanner_gap_secs": max_scanner_gap_secs,
        "max_unknown_origin_gap_secs": max_unknown_origin_gap_secs,
        "gap_episodes_count": len(closed_gaps),
        "gap_episodes": closed_gaps,
        "overall_gaps_exceeding_bound": overall_exceeding,
        "scanner_gaps_exceeding_bound": scanner_exceeding,
        "unknown_origin_gaps_exceeding_bound": unknown_exceeding,
        "freshness": {
            "distinct_generated_at_count": len(distinct_generated_at),
            "distinct_mtime_ns_count": len(distinct_mtime_ns),
            "max_generated_age_secs": max_generated_age_secs,
            "max_unadvanced_generated_secs": max_unadvanced_gen_secs,
            "max_unadvanced_mtime_secs": max_unadvanced_mtime_secs,
            "max_inter_sample_gap_secs": max_inter_sample_gap_secs,
            "observed_elapsed_intervals_secs": observed_elapsed_intervals_secs,
            "frozen_detected": frozen_detected,
        },
        "origin_sources": {
            "duckdb_copy_only_enforced": DUCKDB_COPY_ONLY_SAFETY,
            "duckdb": db_sources,
            "duckdb_snapshot_caveats": duckdb_snapshot_caveats,
            "explicit_map_entries": len(origin_map or {}),
        },
        "checks": checks,
        "verdict": overall_verdict,
        "handover_2000_verdict": handover_verdict,
        "failed_checks": failed_checks,
        "unverified_checks": unverified_checks,
        "not_exercised_checks": not_exercised_checks,
        "out_jsonl_path": str(out_jsonl_path) if out_jsonl_path is not None else None,
        "out_jsonl_sha256": out_jsonl_sha256,
    }
    receipt["receipt_sha256"] = canonical_receipt_sha256(receipt)
    return receipt, transition_records


def verify_protection_observation_receipt(
    receipt_or_path: Path | Mapping[str, Any],
    *,
    expected_environment: Literal["LIVE", "PAPER"] = DEFAULT_EXPECTED_ENVIRONMENT,
    expected_file_sha256: str | None = None,
    max_interval_sec: float = MAX_ALLOWED_INTERVAL_SEC,
    require_handover_2000: bool = True,
    expected_window_start_utc: datetime | str | None = None,
    expected_window_end_utc: datetime | str | None = None,
    expected_trading_date: str | None = None,
    as_of_utc: datetime | str | None = None,
    max_receipt_age_secs: float | None = 86400.0,
) -> dict[str, Any]:
    """Fail-closed stage-consumer verifier for a protection observation receipt.

    Verifies file identity (optional file SHA-256), canonical ``receipt_sha256`` self-consistency,
    schema, strict finite typed fields, cross-field and per-gate evidence consistency, environment
    scope, sampling interval, generation continuity, observation window bounds/trading date and
    freshness deadline, handover transition, continuous zero-unprotected invariant, non-empty book,
    stage protection gate flag, and that every required gate (C1-C8 & R13) is empirically ``PASS``.
    """
    reasons: list[str] = []
    file_sha256: str | None = None

    def _reject(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    def _coerce_utc(raw: datetime | str | None) -> datetime | None:
        if raw is None:
            return None
        if isinstance(raw, datetime):
            if raw.tzinfo is None:
                return None
            return raw.astimezone(UTC)
        return _parse_iso_utc(raw)

    if isinstance(receipt_or_path, Path):
        try:
            raw_bytes = receipt_or_path.read_bytes()
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            parsed = _loads_json_no_duplicate_keys(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, _DuplicateJsonKeyError) as exc:
            return {
                "accepted": False,
                "reasons": ["RECEIPT_UNREADABLE"],
                "error": f"{type(exc).__name__}: {exc}",
                "file_sha256": file_sha256,
                "receipt_sha256_valid": False,
                "collection_status": None,
                "certification_verdict": None,
                "handover_2000_verdict": None,
            }
        if not isinstance(parsed, Mapping):
            return {
                "accepted": False,
                "reasons": ["RECEIPT_NOT_JSON_OBJECT"],
                "file_sha256": file_sha256,
                "receipt_sha256_valid": False,
                "collection_status": None,
                "certification_verdict": None,
                "handover_2000_verdict": None,
            }
        receipt: Mapping[str, Any] = parsed
    else:
        receipt = receipt_or_path

    if expected_file_sha256 is not None and (
        file_sha256 is None or file_sha256 != expected_file_sha256
    ):
        _reject("FILE_SHA256_MISMATCH")

    declared_sha = receipt.get("receipt_sha256")
    computed_sha = canonical_receipt_sha256(receipt)
    receipt_sha256_valid = bool(
        isinstance(declared_sha, str)
        and is_valid_sha256_hex(declared_sha)
        and declared_sha == computed_sha
    )
    if not receipt_sha256_valid:
        _reject("RECEIPT_SHA256_MISMATCH")

    if receipt.get("schema_version") != OBSERVATION_RECEIPT_SCHEMA:
        _reject("RECEIPT_SCHEMA_INVALID")

    broker_calls_val = _parse_nonneg_int(receipt.get("broker_calls"))
    if receipt.get("read_only") is not True or broker_calls_val != 0:
        _reject("RECEIPT_NON_READ_ONLY_OR_BROKER_CALLS")

    if receipt.get("live_duckdb_opened_during_sampling") is not False:
        _reject("LIVE_DUCKDB_OPENED_DURING_SAMPLING")

    if receipt.get("collection_status") != "COLLECTED":
        _reject("COLLECTION_NOT_CLEAN")

    fi = receipt.get("file_identity")
    if not isinstance(fi, Mapping) or fi.get("ok") is not True:
        _reject("FILE_IDENTITY_NOT_OK")
    else:
        if fi.get("expected_environment") != expected_environment:
            _reject("ENVIRONMENT_SCOPE_MISMATCH")
        obs_envs = fi.get("observed_environments")
        if not isinstance(obs_envs, list) or obs_envs != [expected_environment]:
            _reject("OBSERVED_ENVIRONMENT_MISMATCH")
        fi_viols = fi.get("violations")
        if not isinstance(fi_viols, list) or len(fi_viols) > 0:
            _reject("FILE_IDENTITY_VIOLATIONS_NON_EMPTY")

    if (
        isinstance(max_interval_sec, bool)
        or not math.isfinite(float(max_interval_sec))
        or float(max_interval_sec) <= 0.0
    ):
        _reject("MAX_INTERVAL_INVALID")
        effective_max_interval = MAX_ALLOWED_INTERVAL_SEC
    else:
        effective_max_interval = float(max_interval_sec)

    interval_val = _parse_nonneg_float(receipt.get("interval_sec"))
    if interval_val is None or not (0.0 < interval_val <= effective_max_interval):
        _reject("INTERVAL_OUT_OF_RANGE")

    sample_count = _parse_nonneg_int(receipt.get("sample_count"))
    if sample_count is None or sample_count < 2:
        _reject("INSUFFICIENT_SAMPLES")

    max_gap_val: float | None = None
    distinct_gen: int | None = None
    obs_intervals_sum: float | None = None
    fresh_obs_intervals: list[float] | None = None
    fresh = receipt.get("freshness")
    if not isinstance(fresh, Mapping):
        _reject("FRESHNESS_MISSING")
    else:
        if fresh.get("frozen_detected") is not False:
            _reject("COVERAGE_FROZEN_DETECTED")
        distinct_gen = _parse_nonneg_int(fresh.get("distinct_generated_at_count"))
        if distinct_gen is None or distinct_gen < 2:
            _reject("GENERATION_CONTINUITY_NOT_PROVEN")
        max_gap_val = _parse_nonneg_float(fresh.get("max_inter_sample_gap_secs"))
        if max_gap_val is None or max_gap_val > effective_max_interval:
            _reject("INTER_SAMPLE_GAP_EXCEEDS_MAX_INTERVAL")
        raw_obs_intervals = fresh.get("observed_elapsed_intervals_secs")
        if sample_count is not None and raw_obs_intervals is not None:
            if not isinstance(raw_obs_intervals, list) or len(raw_obs_intervals) != (
                sample_count - 1
            ):
                _reject("OBSERVED_INTERVALS_COUNT_MISMATCH")
            else:
                parsed_obs_iv: list[float] = []
                for iv in raw_obs_intervals:
                    pv = _parse_nonneg_float(iv)
                    if pv is None or pv > effective_max_interval:
                        _reject("OBSERVED_INTERVALS_INVALID")
                        break
                    parsed_obs_iv.append(pv)
                if len(parsed_obs_iv) == sample_count - 1:
                    fresh_obs_intervals = parsed_obs_iv
                    obs_intervals_sum = sum(parsed_obs_iv)

    # P1 #1 / F01: Strict finite typed fields and contradiction checks across flags, counts, lists
    unknown_count = _parse_nonneg_int(receipt.get("unknown_interval_count"))
    if unknown_count is None:
        _reject("UNKNOWN_INTERVAL_COUNT_INVALID")
    elif unknown_count > 0:
        _reject("UNKNOWN_INTERVALS_PRESENT")
    unknown_list = receipt.get("unknown_intervals")
    if not isinstance(unknown_list, list) or len(unknown_list) > 0:
        _reject("UNKNOWN_INTERVALS_PRESENT")

    if require_handover_2000 and receipt.get("overnight_handover_observed") is not True:
        _reject("OVERNIGHT_HANDOVER_NOT_OBSERVED")

    if receipt.get("empty_book") is not False:
        _reject("EMPTY_BOOK_NOT_EXERCISED")

    peak_unprot = _parse_nonneg_int(receipt.get("peak_unprotected_shares"))
    pos_unprot_count = _parse_nonneg_int(receipt.get("positive_unprotected_samples_count"))
    pos_unprot_list = receipt.get("positive_unprotected_samples")
    gap_episodes_count = _parse_nonneg_int(receipt.get("gap_episodes_count"))
    gap_episodes_list = receipt.get("gap_episodes")
    if peak_unprot is None or pos_unprot_count is None or gap_episodes_count is None:
        _reject("UNPROTECTED_METRIC_INVALID")
    if (
        receipt.get("observed_zero_unprotected_at_all_polls") is not True
        or receipt.get("continuous_zero_unprotected_held") is not True
        or receipt.get("continuous_invariant_breach_observed") is not False
        or (peak_unprot is not None and peak_unprot > 0)
        or (pos_unprot_count is not None and pos_unprot_count > 0)
        or not isinstance(pos_unprot_list, list)
        or len(pos_unprot_list) > 0
        or (gap_episodes_count is not None and gap_episodes_count > 0)
        or not isinstance(gap_episodes_list, list)
        or len(gap_episodes_list) > 0
    ):
        _reject("CONTINUOUS_ZERO_UNPROTECTED_NOT_HELD")
    for bound_list_key in (
        "overall_gaps_exceeding_bound",
        "scanner_gaps_exceeding_bound",
        "unknown_origin_gaps_exceeding_bound",
    ):
        bl = receipt.get(bound_list_key)
        if bl is not None and (not isinstance(bl, list) or len(bl) > 0):
            _reject("CONTINUOUS_ZERO_UNPROTECTED_NOT_HELD")

    if receipt.get("stage_manifest_protection_gate_passed") is not True:
        _reject("STAGE_MANIFEST_PROTECTION_GATE_NOT_PASSED")

    for summary_list_key, err_code in (
        ("failed_checks", "FAILED_CHECKS_NON_EMPTY"),
        ("unverified_checks", "UNVERIFIED_CHECKS_NON_EMPTY"),
        ("not_exercised_checks", "NOT_EXERCISED_CHECKS_NON_EMPTY"),
    ):
        slist = receipt.get(summary_list_key)
        if not isinstance(slist, list) or len(slist) > 0:
            _reject(err_code)

    win_start_dt = _parse_iso_utc(receipt.get("window_start_utc"))
    win_end_dt = _parse_iso_utc(receipt.get("window_end_utc"))
    win_dur_val = _parse_nonneg_float(receipt.get("window_duration_secs"))

    def _c6_epoch_tokens_valid(strong_tok: str, obs_tok: str) -> bool:
        strong_parts = _EPOCH_KEY_SPLIT_RE.split(strong_tok)
        if not strong_parts:
            return False
        strong_map: dict[str, str] = {}
        for part in strong_parts:
            if "=" not in part:
                return False
            k, _, v = part.partition("=")
            if k not in {"process_epoch", "started_at_utc"} or not v.strip() or k in strong_map:
                return False
            strong_map[k] = v.strip()
        if not strong_map:
            return False
        pe_val = strong_map.get("process_epoch")
        if pe_val is not None and pe_val in {"True", "False", "None"}:
            return False
        sa_raw = strong_map.get("started_at_utc")
        if sa_raw is not None:
            sa_dt = _parse_iso_utc(sa_raw)
            if sa_dt is None or win_start_dt is None or win_end_dt is None:
                return False
            max_allowed = timedelta(seconds=DEFAULT_FUTURE_SKEW_TOLERANCE_SECS)
            if sa_dt > (win_start_dt + max_allowed) or sa_dt > (win_end_dt + max_allowed):
                return False

        obs_parts = _EPOCH_KEY_SPLIT_RE.split(obs_tok)
        if not obs_parts:
            return False
        obs_map: dict[str, str] = {}
        for part in obs_parts:
            if "=" not in part:
                return False
            k, _, v = part.partition("=")
            if (
                k not in {"process_epoch", "started_at_utc", "boot_id", "pid", "process_id"}
                or not v.strip()
                or k in obs_map
            ):
                return False
            obs_map[k] = v.strip()
        for k, v in strong_map.items():
            if obs_map.get(k) != v:
                return False
        for k in ("process_epoch", "started_at_utc"):
            if k in obs_map and strong_map.get(k) != obs_map[k]:
                return False
        return True

    checks = receipt.get("checks")
    required_gates = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "R13")
    c1_handover_date: str | None = None
    if not isinstance(checks, Mapping):
        _reject("CHECKS_MISSING")
    else:
        for cid in required_gates:
            entry = checks.get(cid)
            if not isinstance(entry, Mapping):
                _reject(f"GATE_{cid}_MISSING")
                continue
            status = entry.get("status")
            if status != "PASS":
                _reject(f"GATE_{cid}_{status or 'MISSING'}")
            gate_reasons = entry.get("reasons")
            if not isinstance(gate_reasons, list) or len(gate_reasons) > 0:
                _reject(f"GATE_{cid}_REASONS_NON_EMPTY")
            details = entry.get("details")
            if not isinstance(details, Mapping) or len(details) == 0:
                _reject(f"GATE_{cid}_DETAILS_MISSING")
                continue
            if cid == "C1":
                raw_hdate = details.get("handover_ny_date")
                c1_handover_date = (
                    raw_hdate.strip() if isinstance(raw_hdate, str) and raw_hdate.strip() else None
                )
                c1_held_cnt = _parse_nonneg_int(details.get("held_symbols_count"))
                c1_syms = details.get("symbols")
                c1_pre_records = details.get("pre_handover_1945_2000_records")
                c1_frac_unv = details.get("fractional_only_rows_unverified")
                c1_syms_valid = (
                    isinstance(c1_syms, Mapping)
                    and c1_held_cnt is not None
                    and c1_held_cnt >= 1
                    and len(c1_syms) == c1_held_cnt
                    and all(
                        isinstance(srec, Mapping)
                        and srec.get("verdict") == "PASS"
                        and isinstance(srec.get("reasons"), list)
                        and len(srec["reasons"]) == 0
                        and srec.get("pre_handover_1945_2000_verified") is True
                        and srec.get("cleared_in_overnight") is True
                        and srec.get("final_cleared") is True
                        for srec in c1_syms.values()
                    )
                )
                # P1-3 / R5 P1-2: Bind ALL applicable pre_handover_1945_2000_records entries to
                # every held account/symbol, resolve by timestamp, and reject contradictions/halts.
                c1_pre_records_bound = False
                if (
                    c1_syms_valid
                    and isinstance(c1_syms, Mapping)
                    and isinstance(c1_pre_records, Mapping)
                ):
                    c1_pre_records_bound = all(
                        _evaluate_position_pre_handover_records(
                            c1_pre_records,
                            pos_key=str(pos_key),
                            target_acct=str(srec.get("account") or "").strip().upper(),
                            target_sym=str(srec.get("symbol") or "").strip().upper(),
                            expected_ny_date=c1_handover_date,
                        )
                        for pos_key, srec in c1_syms.items()
                    )
                c1_pre_ok = (
                    details.get("pre_handover_1945_2000_status")
                    == "VERIFIED_SEPARATE_PRE_HANDOVER_READ"
                    and c1_pre_records_bound
                )
                c1_frac_ok = c1_frac_unv is None or (
                    isinstance(c1_frac_unv, list) and len(c1_frac_unv) == 0
                )
                if (
                    not c1_syms_valid
                    or not c1_pre_ok
                    or not c1_frac_ok
                    or (
                        require_handover_2000
                        and (
                            details.get("after_hours_to_overnight_transition_observed") is not True
                            or (_parse_nonneg_int(details.get("overnight_samples_count")) or 0) < 1
                            or not c1_handover_date
                        )
                    )
                ):
                    _reject("GATE_C1_HANDOVER_DETAILS_CONTRADICTORY")
            elif cid == "C2":
                c2_fails = details.get("failures")
                c2_max_gap = _parse_nonneg_float(details.get("max_inter_sample_gap_secs"))
                c2_sc = _parse_nonneg_int(details.get("sample_count"))
                c2_dist_gen = _parse_nonneg_int(details.get("distinct_generated_at_count"))
                c2_audit_faults = _parse_nonneg_int(details.get("coverage_audit_faults_max"))
                c2_raw_iv = details.get("observed_elapsed_intervals_secs")
                c2_iv_ok = True
                if c2_raw_iv is not None and sample_count is not None:
                    if not isinstance(c2_raw_iv, list) or len(c2_raw_iv) != (sample_count - 1):
                        c2_iv_ok = False
                    else:
                        for iv_idx, iv_item in enumerate(c2_raw_iv):
                            pv = _parse_nonneg_float(iv_item)
                            if pv is None or pv > effective_max_interval:
                                c2_iv_ok = False
                                break
                            if (
                                fresh_obs_intervals is not None
                                and abs(pv - fresh_obs_intervals[iv_idx]) > 1e-6
                            ):
                                c2_iv_ok = False
                                break
                if (
                    details.get("orders_truncated_detected") is not False
                    or details.get("exhaustive_order_book_certified") is not True
                    or details.get("frozen_detected") is not False
                    or not isinstance(c2_fails, list)
                    or len(c2_fails) > 0
                    or c2_max_gap is None
                    or c2_max_gap > effective_max_interval
                    or (max_gap_val is not None and abs(c2_max_gap - max_gap_val) > 1e-6)
                    or c2_sc != sample_count
                    or c2_dist_gen is None
                    or c2_dist_gen < 2
                    or (distinct_gen is not None and c2_dist_gen != distinct_gen)
                    or not c2_iv_ok
                    or c2_audit_faults != 0
                    or details.get("ledger_broker_delta_observed") is True
                ):
                    _reject("GATE_C2_DETAILS_CONTRADICTORY")
            elif cid == "C3":
                c3_unk = _parse_nonneg_int(details.get("unknown_interval_count"))
                c3_peak = _parse_nonneg_int(details.get("peak_unprotected_shares"))
                c3_pos = _parse_nonneg_int(details.get("positive_unprotected_samples_count"))
                c3_eps = _parse_nonneg_int(details.get("total_gap_episodes"))
                c3_disc = details.get("recorded_transition_discrepancies")
                if (
                    details.get("continuous_zero_unprotected_held") is not True
                    or details.get("continuous_invariant_breach_observed") is not False
                    or details.get("observed_zero_unprotected_at_all_polls") is not True
                    or details.get("durable_event_sequence_verified") is not True
                    or details.get("durable_event_proof_effective") is not True
                    or (c3_disc is not None and (not isinstance(c3_disc, list) or len(c3_disc) > 0))
                    or c3_unk != 0
                    or c3_peak != 0
                    or c3_pos != 0
                    or c3_eps != 0
                ):
                    _reject("GATE_C3_DETAILS_CONTRADICTORY")
            elif cid == "C4":
                mismatches = details.get("guard_qty_mismatches")
                id_unv = details.get("guard_identity_unverified")
                fresh_unv = details.get("guard_freshness_unverified")
                c4_viols = details.get("violations")
                if (
                    details.get("empty_book") is not False
                    or details.get("guard_parent_fill_reconciled") is not True
                    or not isinstance(mismatches, list)
                    or len(mismatches) > 0
                    or not isinstance(id_unv, list)
                    or len(id_unv) > 0
                    or (
                        fresh_unv is not None
                        and (not isinstance(fresh_unv, list) or len(fresh_unv) > 0)
                    )
                    or not isinstance(c4_viols, list)
                    or len(c4_viols) > 0
                ):
                    _reject("GATE_C4_DETAILS_CONTRADICTORY")
            elif cid == "C5":
                viols = details.get("violations")
                unexp = details.get("unexplained_counter_increases")
                if (
                    details.get("durable_event_sequence_verified") is not True
                    or details.get("durable_event_proof_effective") is not True
                    or not isinstance(viols, list)
                    or len(viols) > 0
                    or not isinstance(unexp, list)
                    or len(unexp) > 0
                ):
                    _reject("GATE_C5_DETAILS_CONTRADICTORY")
            elif cid == "C6":
                viols = details.get("violations")
                st_errs = details.get("status_read_errors")
                age_viols = details.get("guard_price_age_violations")
                fresh_unv6 = details.get("guard_freshness_unverified")
                st_ts_miss = _parse_nonneg_int(details.get("status_timestamp_missing_count"))
                pf_cnt = _parse_nonneg_int(details.get("protection_faults_count"))
                strong_eps = details.get("strong_process_epochs_observed")
                obs_eps = details.get("observed_process_epochs")
                ep_miss = _parse_nonneg_int(details.get("process_epoch_missing_polls"))
                pid_only = _parse_nonneg_int(details.get("process_pid_only_polls"))
                boot_only = details.get("process_boot_id_only_polls")
                inv_id = details.get("process_invalid_identity_polls")
                st_cnt = _parse_nonneg_int(details.get("status_samples_count"))
                st_dist = _parse_nonneg_int(details.get("status_distinct_generated_at_count"))
                final_stale = details.get("final_data_stale_symbols")
                hold_conf = details.get("entry_hold_conflicts")
                strong_ep_str = (
                    _strict_nonempty_str(strong_eps[0])
                    if isinstance(strong_eps, list) and len(strong_eps) == 1
                    else None
                )
                obs_ep_str = (
                    _strict_nonempty_str(obs_eps[0])
                    if isinstance(obs_eps, list) and len(obs_eps) == 1
                    else None
                )
                if (
                    details.get("final_entry_hold_held") is not False
                    or details.get("process_continuity") != "single_epoch_observed"
                    or strong_ep_str is None
                    or obs_ep_str is None
                    or not _c6_epoch_tokens_valid(strong_ep_str, obs_ep_str)
                    or ep_miss != 0
                    or pid_only != 0
                    or (boot_only is not None and _parse_nonneg_int(boot_only) != 0)
                    or (inv_id is not None and _parse_nonneg_int(inv_id) != 0)
                    or st_cnt is None
                    or st_cnt < 2
                    or (sample_count is not None and st_cnt != sample_count)
                    or st_dist is None
                    or st_dist < 2
                    or not isinstance(final_stale, list)
                    or len(final_stale) > 0
                    or (
                        hold_conf is not None
                        and (not isinstance(hold_conf, list) or len(hold_conf) > 0)
                    )
                    or st_ts_miss != 0
                    or pf_cnt != 0
                    or not isinstance(viols, list)
                    or len(viols) > 0
                    or not isinstance(st_errs, list)
                    or len(st_errs) > 0
                    or not isinstance(age_viols, list)
                    or len(age_viols) > 0
                    or (
                        fresh_unv6 is not None
                        and (not isinstance(fresh_unv6, list) or len(fresh_unv6) > 0)
                    )
                ):
                    _reject("GATE_C6_DETAILS_CONTRADICTORY")
            elif cid == "C7":
                for k7 in (
                    "unmatched_triggered_exits",
                    "rejected_wire_exits",
                    "forbidden_exit_faults",
                    "rising_exit_refusal_violations",
                    "duckdb_snapshot_caveats",
                ):
                    v7 = details.get(k7)
                    if not isinstance(v7, list) or len(v7) > 0:
                        _reject("GATE_C7_DETAILS_CONTRADICTORY")
                        break
                sub_exits = details.get("subsequent_exit_order_ids_observed")
                if sub_exits is not None and (
                    not isinstance(sub_exits, list)
                    or any(
                        not isinstance(item, Mapping) or item.get("explained_by_wire") is not True
                        for item in sub_exits
                    )
                ):
                    _reject("GATE_C7_DETAILS_CONTRADICTORY")
            elif cid in {"C8", "R13"}:
                viols = details.get("violations")
                if not isinstance(viols, list) or len(viols) > 0:
                    _reject(f"GATE_{cid}_DETAILS_CONTRADICTORY")

    if receipt.get("verdict") != "PASS":
        _reject(f"VERDICT_{receipt.get('verdict')}")
    if receipt.get("certification_verdict") != "PASS":
        _reject(f"CERTIFICATION_VERDICT_{receipt.get('certification_verdict')}")
    if require_handover_2000 and receipt.get("handover_2000_verdict") != "PASS":
        _reject(f"HANDOVER_2000_VERDICT_{receipt.get('handover_2000_verdict')}")

    # P1 #2 / F02 / F03 / F17: Observation window endpoints, duration/sample/gap reconciliation,
    # trading-date binding, and unified staleness + future-timestamp deadline on ALL clock paths.
    if win_start_dt is None or win_end_dt is None or win_end_dt < win_start_dt:
        _reject("OBSERVATION_WINDOW_TIMESTAMPS_INVALID")
    else:
        actual_span_secs = (win_end_dt - win_start_dt).total_seconds()
        span_tol = max(2.0, DEFAULT_FUTURE_SKEW_TOLERANCE_SECS)
        if win_dur_val is None or abs(actual_span_secs - win_dur_val) > span_tol:
            _reject("OBSERVATION_WINDOW_DURATION_INCONSISTENT")
        if sample_count is not None and sample_count >= 2:
            gap_cap = (
                min(max_gap_val, effective_max_interval)
                if max_gap_val is not None
                else effective_max_interval
            )
            max_possible_span = (sample_count - 1) * gap_cap + 0.5
            if actual_span_secs > max_possible_span:
                _reject("OBSERVATION_WINDOW_DURATION_INCONSISTENT")
        if obs_intervals_sum is not None and abs(actual_span_secs - obs_intervals_sum) > span_tol:
            _reject("OBSERVATION_WINDOW_DURATION_INCONSISTENT")

        win_start_ny = win_start_dt.astimezone(_NY_TZ)
        if require_handover_2000 and c1_handover_date is not None:
            parsed_hdate: date | None = None
            if len(c1_handover_date) == 10:
                try:
                    parsed_hdate = date.fromisoformat(c1_handover_date)
                except ValueError:
                    parsed_hdate = None
            if parsed_hdate is None:
                _reject("HANDOVER_NY_DATE_INVALID")
            else:
                if win_start_ny.date() != parsed_hdate:
                    _reject("HANDOVER_TRADING_DATE_WINDOW_MISMATCH")
                boundary_2000 = datetime(
                    parsed_hdate.year,
                    parsed_hdate.month,
                    parsed_hdate.day,
                    20,
                    0,
                    0,
                    tzinfo=_NY_TZ,
                ).astimezone(UTC)
                if not (win_start_dt < boundary_2000 <= win_end_dt):
                    _reject("OBSERVATION_WINDOW_DOES_NOT_SPAN_2000_ET")

        if expected_trading_date is not None:
            exp_date = expected_trading_date.strip()
            if (
                win_start_ny.date().isoformat() != exp_date
                or (c1_handover_date is not None and c1_handover_date != exp_date)
                or (require_handover_2000 and c1_handover_date != exp_date)
            ):
                _reject("EXPECTED_TRADING_DATE_MISMATCH")

        if expected_window_start_utc is not None:
            exp_start_dt = _coerce_utc(expected_window_start_utc)
            if exp_start_dt is None:
                _reject("EXPECTED_WINDOW_START_INVALID")
            elif win_start_dt > exp_start_dt or win_end_dt < exp_start_dt:
                _reject("EXPECTED_WINDOW_START_NOT_COVERED")

        if expected_window_end_utc is not None:
            exp_end_dt = _coerce_utc(expected_window_end_utc)
            if exp_end_dt is None:
                _reject("EXPECTED_WINDOW_END_INVALID")
            elif win_end_dt < exp_end_dt or win_start_dt > exp_end_dt:
                _reject("EXPECTED_WINDOW_END_NOT_COVERED")

        # F02 / R3-09: Enforce future-window rejection unconditionally (even when
        # max_receipt_age_secs=None disables the staleness ceiling).
        ref_dt = _coerce_utc(as_of_utc) if as_of_utc is not None else datetime.now(UTC)
        if ref_dt is None:
            _reject("AS_OF_UTC_INVALID")
        elif (win_end_dt - ref_dt).total_seconds() > DEFAULT_FUTURE_SKEW_TOLERANCE_SECS:
            _reject("RECEIPT_FUTURE_OBSERVATION_WINDOW")

        if max_receipt_age_secs is not None:
            age_limit = _parse_nonneg_float(max_receipt_age_secs)
            if age_limit is None or age_limit <= 0.0:
                _reject("MAX_RECEIPT_AGE_INVALID")
            elif ref_dt is not None and (ref_dt - win_end_dt).total_seconds() > age_limit:
                _reject("RECEIPT_STALE_OBSERVATION_WINDOW")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "file_sha256": file_sha256,
        "receipt_sha256_valid": receipt_sha256_valid,
        "collection_status": receipt.get("collection_status"),
        "certification_verdict": receipt.get("certification_verdict"),
        "handover_2000_verdict": receipt.get("handover_2000_verdict"),
    }


def evaluate_jsonl_trace(
    jsonl_path: Path,
    *,
    interval_sec: float = DEFAULT_INTERVAL_SEC,
    max_stale_secs: float | None = None,
    max_gap_secs: float = DEFAULT_MAX_GAP_SECS,
    max_guard_price_age_secs: float = DEFAULT_MAX_GUARD_PRICE_AGE_SECS,
    future_skew_tolerance_secs: float = DEFAULT_FUTURE_SKEW_TOLERANCE_SECS,
    expected_environment: Literal["LIVE", "PAPER"] = DEFAULT_EXPECTED_ENVIRONMENT,
    require_overnight_window: bool = False,
    durable_event_sequence_verified: bool = False,
    origin_map: Mapping[str, Mapping[str, Any]] | None = None,
    pre_handover_eligibility: Mapping[str, Mapping[str, Any]] | None = None,
    decisions_db_paths: Sequence[Path] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministically evaluate a pre-recorded JSONL trace offline without sleeping."""
    if not isinstance(require_overnight_window, bool):
        raise TypeError(
            "require_overnight_window must be a strict bool, "
            f"got {type(require_overnight_window).__name__}"
        )
    if not isinstance(durable_event_sequence_verified, bool):
        raise TypeError(
            "durable_event_sequence_verified must be a strict bool, "
            f"got {type(durable_event_sequence_verified).__name__}"
        )
    _validate_positive_finite_float("interval_sec", interval_sec)
    if max_stale_secs is not None:
        _validate_positive_finite_float("max_stale_secs", max_stale_secs)
    _validate_positive_finite_float("max_gap_secs", max_gap_secs)
    _validate_positive_finite_float("max_guard_price_age_secs", max_guard_price_age_secs)
    _validate_nonneg_finite_float("future_skew_tolerance_secs", future_skew_tolerance_secs)
    samples: list[dict[str, Any]] = []
    recorded_gap_transitions: list[dict[str, Any]] = []
    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = _loads_json_no_duplicate_keys(stripped)
        except _DuplicateJsonKeyError as exc:
            raise ValueError(
                f"{jsonl_path}:{line_no}: duplicate JSON member {exc.duplicate_key!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{jsonl_path}:{line_no}: expected JSON object")
        rec_type = parsed.get("record_type")
        if rec_type in (None, "sample"):
            samples.append(parsed)
        elif rec_type == "gap_transition":
            recorded_gap_transitions.append(parsed)
        else:
            raise ValueError(f"{jsonl_path}:{line_no}: unexpected record_type={rec_type!r}")
    return evaluate_samples(
        samples,
        interval_sec=interval_sec,
        max_stale_secs=max_stale_secs,
        max_gap_secs=max_gap_secs,
        max_guard_price_age_secs=max_guard_price_age_secs,
        future_skew_tolerance_secs=future_skew_tolerance_secs,
        expected_environment=expected_environment,
        require_overnight_window=require_overnight_window,
        durable_event_sequence_verified=durable_event_sequence_verified,
        origin_map=origin_map,
        pre_handover_eligibility=pre_handover_eligibility,
        decisions_db_paths=decisions_db_paths,
        out_jsonl_path=jsonl_path,
        recorded_gap_transitions=recorded_gap_transitions,
    )


def write_receipt_atomic(receipt_path: Path, receipt: Mapping[str, Any]) -> str:
    """Atomically write receipt JSON via temp file + fsync + os.replace; return file SHA-256."""
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{receipt_path.name}.",
        suffix=".tmp",
        dir=str(receipt_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, receipt_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return hashlib.sha256(serialized).hexdigest()


def build_stage_manifest_evidence(
    receipt_path: Path,
    *,
    ref: str | None = None,
) -> Evidence:
    """Build a LIVE_E2E_STAGE_MANIFEST.json Evidence(kind='artifact') pointer for a receipt."""
    file_digest = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    if not is_valid_sha256_hex(file_digest):  # pragma: no cover - defensive
        raise ValueError(f"Invalid SHA-256 digest computed for {receipt_path}")
    return Evidence(kind="artifact", ref=ref or str(receipt_path), sha256=file_digest)


def _append_jsonl_line(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def _capture_single_sample(
    config: SamplerConfig,
    *,
    sample_index: int,
    now_utc: datetime,
    now_mono: float,
    wait_fn: Callable[[float], None] | None,
) -> dict[str, Any]:
    """Capture one strictly JSON-only sample (coverage + status); NEVER opens DuckDB."""
    cov_snap = _read_json_snapshot(config.coverage_path, wait_fn=wait_fn)
    cov_doc = cov_snap["doc"] if cov_snap["ok"] and isinstance(cov_snap["doc"], Mapping) else None
    cov_compact = _compact_coverage_doc(cov_doc) if cov_doc is not None else None
    cov_observed_keys = sorted(str(k) for k in cov_doc) if cov_doc is not None else []

    status_read_ok: bool | None = None
    status_error: str | None = None
    status_mtime_ns: int | None = None
    status_compact: dict[str, Any] | None = None
    status_observed_keys: list[str] = []
    status_dp_observed_keys: list[str] = []
    status_sc_observed_keys: list[str] = []
    if config.status_path is not None:
        st_snap = _read_json_snapshot(config.status_path, wait_fn=wait_fn)
        status_read_ok = bool(st_snap["ok"])
        status_error = st_snap["error"]
        status_mtime_ns = st_snap["mtime_ns"]
        st_doc = st_snap["doc"] if st_snap["ok"] and isinstance(st_snap["doc"], Mapping) else None
        if st_doc is not None:
            status_compact = _compact_status_doc(st_doc)
            status_observed_keys = sorted(str(k) for k in st_doc)
            if isinstance(st_doc.get("data_plane"), Mapping):
                status_dp_observed_keys = sorted(str(k) for k in st_doc["data_plane"])
            if isinstance(st_doc.get("stop_coverage"), Mapping):
                status_sc_observed_keys = sorted(str(k) for k in st_doc["stop_coverage"])

    origin_attribution: dict[str, dict[str, Any]] = {}
    if cov_compact is not None and isinstance(cov_compact.get("share_protection_table"), list):
        for row in cov_compact["share_protection_table"]:
            if not isinstance(row, Mapping):
                continue
            acct = str(row.get("account") or "").strip()
            sym = str(row.get("symbol") or "").strip().upper()
            if not sym:
                continue
            pos_key = f"{acct}:{sym}" if acct else sym
            row_cid = (
                str(row.get("guard_client_order_id")).strip()
                if row.get("guard_client_order_id") not in (None, "")
                else None
            )
            origin_attribution[pos_key] = _resolve_row_origin(
                account=acct,
                symbol=sym,
                guard_client_order_id=row_cid,
                origin_map=config.origin_map,
                duckdb_by_cid={},
                duckdb_by_sym={},
                status_doc=status_compact,
                sample_origin_map=None,
            )

    return {
        "record_type": "sample",
        "schema_version": SAMPLE_RECORD_SCHEMA,
        "sample_index": sample_index,
        "sampled_at_utc": now_utc.isoformat(),
        "sampled_at_mono_secs": round(now_mono, 6),
        "coverage_path": str(config.coverage_path),
        "coverage_read_ok": bool(cov_snap["ok"]),
        "coverage_error": cov_snap["error"],
        "coverage_mtime_ns": cov_snap["mtime_ns"],
        "coverage_size_bytes": cov_snap["size_bytes"],
        "coverage_sha256": cov_snap["sha256"],
        "coverage_observed_keys": cov_observed_keys,
        "coverage": cov_compact,
        "status_path": str(config.status_path) if config.status_path is not None else None,
        "status_read_ok": status_read_ok,
        "status_error": status_error,
        "status_mtime_ns": status_mtime_ns,
        "status_observed_keys": status_observed_keys,
        "status_data_plane_observed_keys": status_dp_observed_keys,
        "status_stop_coverage_observed_keys": status_sc_observed_keys,
        "status": status_compact,
        "origin_attribution": origin_attribution,
    }


def run_observation_window(
    config: SamplerConfig,
    *,
    clock_utc: Callable[[], datetime] = lambda: datetime.now(UTC),
    clock_mono: Callable[[], float] = time.monotonic,
    wait_fn: Callable[[float], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run a bounded read-only sampling window, write JSONL & atomic receipt, and return receipt."""
    config.validate()
    ev = stop_event or threading.Event()

    def _default_wait(secs: float) -> None:
        ev.wait(max(0.0, secs))

    effective_wait: Callable[[float], None] = wait_fn if wait_fn is not None else _default_wait

    duration_sec = config.duration_sec
    max_samples = config.max_samples
    if duration_sec is None and max_samples is None:
        duration_sec = DEFAULT_WINDOW_DURATION_SEC

    # Live polling is strictly JSON-only (lossless_coverage_manifest.json + status JSON);
    # live DuckDB is NEVER opened during sampling. Optional post-hoc copy-only DuckDB reading
    # runs strictly after the sampling loop finishes when explicitly opted in.
    start_mono = clock_mono()
    deadline_mono = (start_mono + float(duration_sec)) if duration_sec is not None else None
    samples: list[dict[str, Any]] = []
    live_active_gaps: dict[str, str | None] = {}

    sample_index = 0
    keep_running = not ev.is_set()
    while keep_running:
        now_mono = clock_mono()
        now_utc = clock_utc()
        sample = _capture_single_sample(
            config,
            sample_index=sample_index,
            now_utc=now_utc,
            now_mono=now_mono,
            wait_fn=effective_wait,
        )

        samples.append(sample)
        if config.out_jsonl is not None:
            _append_jsonl_line(config.out_jsonl, sample)
            # Emit real-time gap_transition records into the append-only JSONL stream.
            cov = sample.get("coverage")
            if (
                sample["coverage_read_ok"]
                and isinstance(cov, Mapping)
                and isinstance(cov.get("share_protection_table"), list)
            ):
                sess = str(cov.get("session") or "").strip().upper()
                stream_complete_ok = _is_coverage_complete_for_clearance(cov)
                now_gaps: dict[str, tuple[str | None, int, str, str, str | None]] = {}
                seen_stream_keys: set[str] = set()
                for row in cov["share_protection_table"]:
                    if not isinstance(row, Mapping):
                        continue
                    acct = str(row.get("account") or "").strip()
                    sym = str(row.get("symbol") or "").strip().upper()
                    if not sym:
                        continue
                    pos_key = f"{acct}:{sym}" if acct else sym
                    seen_stream_keys.add(pos_key)
                    in_gap, reason, unprot = _row_is_in_gap(row, sess)
                    if in_gap:
                        cid = (
                            str(row.get("guard_client_order_id")).strip()
                            if row.get("guard_client_order_id") not in (None, "")
                            else None
                        )
                        now_gaps[pos_key] = (reason, unprot, acct, sym, cid)
                for key, (reason, unprot, acct, sym, cid) in sorted(now_gaps.items()):
                    if key not in live_active_gaps:
                        live_active_gaps[key] = reason
                        _append_jsonl_line(
                            config.out_jsonl,
                            {
                                "record_type": "gap_transition",
                                "schema_version": GAP_TRANSITION_SCHEMA,
                                "transition": "OPEN",
                                "sample_index": sample_index,
                                "at_utc": sample["sampled_at_utc"],
                                "session": sess,
                                "account": acct,
                                "symbol": sym,
                                "guard_client_order_id": cid,
                                "reason": reason,
                                "unprotected_shares_count": unprot,
                            },
                        )
                    elif live_active_gaps[key] != reason:
                        live_active_gaps[key] = reason
                        _append_jsonl_line(
                            config.out_jsonl,
                            {
                                "record_type": "gap_transition",
                                "schema_version": GAP_TRANSITION_SCHEMA,
                                "transition": "REASON_CHANGE",
                                "sample_index": sample_index,
                                "at_utc": sample["sampled_at_utc"],
                                "session": sess,
                                "account": acct,
                                "symbol": sym,
                                "guard_client_order_id": cid,
                                "reason": reason,
                                "unprotected_shares_count": unprot,
                            },
                        )
                # P1 #10: Keep gaps open in the stream until a complete same-position read
                # establishes clearance (identical rule to offline replay evaluator).
                if stream_complete_ok:
                    for closed_key in sorted(
                        k for k in (set(live_active_gaps) - set(now_gaps)) if k in seen_stream_keys
                    ):
                        live_active_gaps.pop(closed_key, None)
                        c_acct, _, c_sym = closed_key.partition(":")
                        _append_jsonl_line(
                            config.out_jsonl,
                            {
                                "record_type": "gap_transition",
                                "schema_version": GAP_TRANSITION_SCHEMA,
                                "transition": "CLOSE",
                                "sample_index": sample_index,
                                "at_utc": sample["sampled_at_utc"],
                                "session": sess,
                                "account": c_acct if c_sym else "",
                                "symbol": c_sym or closed_key,
                            },
                        )

        sample_index += 1
        if max_samples is not None and sample_index >= max_samples:
            break
        next_target_mono = start_mono + sample_index * float(config.interval_sec)
        if deadline_mono is not None and next_target_mono > deadline_mono + 1e-9:
            break
        remaining_wait = next_target_mono - clock_mono()
        if remaining_wait > 0.0:
            effective_wait(remaining_wait)
        keep_running = not ev.is_set()

    posthoc_db_paths = config.decisions_db_paths if config.enable_offline_duckdb_copy else ()
    receipt, _ = evaluate_samples(
        samples,
        interval_sec=config.interval_sec,
        max_stale_secs=config.resolved_max_stale_secs(),
        max_gap_secs=config.max_gap_secs,
        max_guard_price_age_secs=config.max_guard_price_age_secs,
        future_skew_tolerance_secs=config.future_skew_tolerance_secs,
        expected_environment=config.expected_environment,
        require_overnight_window=config.require_overnight_window,
        durable_event_sequence_verified=config.durable_event_sequence_verified,
        origin_map=config.origin_map,
        pre_handover_eligibility=config.pre_handover_eligibility,
        decisions_db_paths=posthoc_db_paths,
        out_jsonl_path=config.out_jsonl,
    )
    if config.receipt_path is not None:
        write_receipt_atomic(config.receipt_path, receipt)
    return receipt


def _load_origin_map_file(path: Path | None) -> Mapping[str, Mapping[str, Any]] | None:
    if path is None:
        return None
    try:
        parsed = _loads_json_no_duplicate_keys(path.read_text(encoding="utf-8"))
    except _DuplicateJsonKeyError as exc:
        raise ValueError(f"{path}: duplicate JSON member {exc.duplicate_key!r}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"origin-map-json must be a JSON object: {path}")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only T2 <=5s lossless_coverage_manifest.json gap-history sampler and "
            "C1-C8 20:00 ET handover verifier (0 broker calls)."
        )
    )
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=DEFAULT_INTERVAL_SEC,
        help=f"Polling interval in seconds (0 < interval <= 5.0; default: {DEFAULT_INTERVAL_SEC}).",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Observation window duration in seconds.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to collect.",
    )
    parser.add_argument(
        "--max-stale-secs",
        type=float,
        default=None,
        help=(
            "Maximum allowed coverage staleness / frozen duration in seconds "
            "(default: max(10, 2*interval))."
        ),
    )
    parser.add_argument(
        "--max-gap-secs",
        type=float,
        default=DEFAULT_MAX_GAP_SECS,
        help=(
            f"Maximum allowed protection gap duration in seconds (default: {DEFAULT_MAX_GAP_SECS})."
        ),
    )
    parser.add_argument(
        "--max-guard-price-age-secs",
        type=float,
        default=DEFAULT_MAX_GUARD_PRICE_AGE_SECS,
        help=(
            "Maximum allowed guard mark price age in seconds "
            "(checked independently of 30s data_stale_symbols; "
            f"default: {DEFAULT_MAX_GUARD_PRICE_AGE_SECS})."
        ),
    )
    parser.add_argument(
        "--coverage-path",
        type=Path,
        default=DEFAULT_COVERAGE_PATH,
        help=f"Path to lossless_coverage_manifest.json (default: {DEFAULT_COVERAGE_PATH}).",
    )
    parser.add_argument(
        "--expected-environment",
        choices=("LIVE", "PAPER"),
        default=DEFAULT_EXPECTED_ENVIRONMENT,
        help=(
            "Expected lane identity for file-identity verification "
            "(LIVE requires environment=LIVE & paper_only=false; PAPER requires PAPER & true)."
        ),
    )
    parser.add_argument(
        "--status-path",
        type=Path,
        default=None,
        help="Optional path to paper_farm_execution_status.json for C5-C8 telemetry.",
    )
    parser.add_argument(
        "--journal-db-path",
        "--decisions-db-path",
        dest="decisions_db_paths",
        action="append",
        type=Path,
        default=[],
        help=(
            "Optional offline/post-hoc DuckDB path(s) containing paper_entry_decisions "
            "(copies .duckdb + sibling .wal into an isolated temp directory; live sampling "
            "is strictly JSON-only by default and requires --enable-offline-duckdb-copy)."
        ),
    )
    parser.add_argument(
        "--enable-offline-duckdb-copy",
        action="store_true",
        default=False,
        help=(
            "Explicit opt-in to enable post-hoc isolated temp-copy (.duckdb + .wal) DuckDB "
            "reading after live JSON-only sampling finishes. Never opens live DuckDB in place "
            "or during the live polling loop."
        ),
    )
    parser.add_argument(
        "--origin-map-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping symbol / account:symbol / client_order_id to origin info.",
    )
    parser.add_argument(
        "--pre-handover-eligibility-json",
        type=Path,
        default=None,
        help=(
            "Optional separately timestamped 19:45-20:00 ET pre-handover asset-eligibility JSON "
            "(never inferred from overnight rows alone)."
        ),
    )
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=None,
        help="Append-only JSONL output path for sample and gap-transition records.",
    )
    parser.add_argument(
        "--receipt-path",
        type=Path,
        default=None,
        help="Atomic output path for SHA-256 observation-window receipt JSON.",
    )
    parser.add_argument(
        "--replay-jsonl",
        type=Path,
        default=None,
        help="Pure offline replay mode: evaluate an existing JSONL trace without polling.",
    )
    parser.add_argument(
        "--require-overnight-window",
        action="store_true",
        help="Fail closed C1/C4 if no OVERNIGHT handover transition is observed in the window.",
    )
    parser.add_argument(
        "--allow-unverified-exit-zero",
        action="store_true",
        default=False,
        help=(
            "Collection-only mode: allow exit code 0 when collection_status=COLLECTED and "
            "certification_verdict is UNVERIFIED/NOT_EXERCISED (never exits 0 on FAIL). "
            "Default False: certification mode returns exit 0 ONLY when certification_verdict=PASS."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    db_paths = tuple(args.decisions_db_paths or ())

    # P1 #3 / F04 / F05 / F11: Reject invalid numeric thresholds and colliding input/output paths
    # (including aliases, symlinks, declared coverage & status in BOTH live and replay modes,
    # ledgers, and physical WALs) strictly BEFORE the first file read or write.
    protected_inputs: list[tuple[str, Path | None]] = [
        ("coverage_path", args.coverage_path),
        ("status_path", args.status_path),
        ("replay_jsonl", args.replay_jsonl),
        ("origin_map_json", args.origin_map_json),
        ("pre_handover_eligibility_json", args.pre_handover_eligibility_json),
    ]
    try:
        iv = _validate_positive_finite_float("interval_sec", args.interval_sec)
        if iv > MAX_ALLOWED_INTERVAL_SEC:
            raise ValueError(
                f"interval_sec must be <= {MAX_ALLOWED_INTERVAL_SEC}s; got {args.interval_sec!r}"
            )
        if args.duration_sec is not None:
            _validate_positive_finite_float("duration_sec", args.duration_sec)
        if args.max_stale_secs is not None:
            _validate_positive_finite_float("max_stale_secs", args.max_stale_secs)
        _validate_positive_finite_float("max_gap_secs", args.max_gap_secs)
        _validate_positive_finite_float("max_guard_price_age_secs", args.max_guard_price_age_secs)
        _assert_no_input_output_path_collision(
            input_paths=protected_inputs,
            output_paths=[
                ("out_jsonl", args.out_jsonl),
                ("receipt_path", args.receipt_path),
            ],
            decisions_db_paths=db_paths,
        )
    except ValueError as exc:
        parser.error(str(exc))

    origin_map = _load_origin_map_file(args.origin_map_json)
    pre_handover_eligibility = _load_origin_map_file(args.pre_handover_eligibility_json)

    if args.replay_jsonl is not None:
        receipt, _ = evaluate_jsonl_trace(
            args.replay_jsonl,
            interval_sec=args.interval_sec,
            max_stale_secs=args.max_stale_secs,
            max_gap_secs=args.max_gap_secs,
            max_guard_price_age_secs=args.max_guard_price_age_secs,
            expected_environment=args.expected_environment,
            require_overnight_window=args.require_overnight_window,
            origin_map=origin_map,
            pre_handover_eligibility=pre_handover_eligibility,
            decisions_db_paths=db_paths,
        )
        if args.receipt_path is not None:
            write_receipt_atomic(args.receipt_path, receipt)
    else:
        if db_paths and not args.enable_offline_duckdb_copy:
            parser.error(
                "T2 live sampling is strictly JSON-only by default and never opens live "
                "DuckDB during sampling; pass --enable-offline-duckdb-copy to opt into "
                "post-hoc isolated temp-copy (.duckdb + .wal) reading after sampling ends, "
                "or use --replay-jsonl for offline analysis."
            )
        stop_event = threading.Event()

        def _handle_sig(_signum: int, _frame: Any) -> None:
            stop_event.set()

        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
        try:
            config = SamplerConfig(
                coverage_path=args.coverage_path,
                expected_environment=args.expected_environment,
                status_path=args.status_path,
                decisions_db_paths=db_paths,
                enable_offline_duckdb_copy=bool(args.enable_offline_duckdb_copy),
                origin_map=origin_map,
                pre_handover_eligibility=pre_handover_eligibility,
                out_jsonl=args.out_jsonl,
                receipt_path=args.receipt_path,
                interval_sec=args.interval_sec,
                duration_sec=args.duration_sec,
                max_samples=args.max_samples,
                max_stale_secs=args.max_stale_secs,
                max_gap_secs=args.max_gap_secs,
                max_guard_price_age_secs=args.max_guard_price_age_secs,
                require_overnight_window=args.require_overnight_window,
            )
            receipt = run_observation_window(config, stop_event=stop_event)
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    summary = {
        "schema_version": receipt["schema_version"],
        "sampling_mode": receipt["sampling_mode"],
        "live_duckdb_opened_during_sampling": receipt["live_duckdb_opened_during_sampling"],
        "duckdb_copy_only_enforced": receipt["duckdb_copy_only_enforced"],
        "duckdb_snapshot_caveats": receipt["duckdb_snapshot_caveats"],
        "collection_status": receipt["collection_status"],
        "certification_verdict": receipt["certification_verdict"],
        "sufficiency_status": receipt["sufficiency_status"],
        "stage_manifest_protection_gate_passed": receipt["stage_manifest_protection_gate_passed"],
        "file_identity_ok": receipt["file_identity"]["ok"],
        "verdict": receipt["verdict"],
        "handover_2000_verdict": receipt["handover_2000_verdict"],
        "empty_book": receipt["empty_book"],
        "overnight_supervision_state": receipt["overnight_supervision_state"],
        "observed_zero_unprotected_at_all_polls": receipt["observed_zero_unprotected_at_all_polls"],
        "continuous_zero_unprotected_held": receipt["continuous_zero_unprotected_held"],
        "retrospective_scanner_gap_le_60s": receipt["retrospective_scanner_gap_le_60s"],
        "peak_unprotected_shares": receipt["peak_unprotected_shares"],
        "unknown_interval_count": receipt["unknown_interval_count"],
        "sample_count": receipt["sample_count"],
        "sessions_observed": receipt["sessions_observed"],
        "max_gap_secs_overall": receipt["max_gap_secs_overall"],
        "max_scanner_gap_secs": receipt["max_scanner_gap_secs"],
        "failed_checks": receipt["failed_checks"],
        "unverified_checks": receipt["unverified_checks"],
        "not_exercised_checks": receipt["not_exercised_checks"],
        "receipt_sha256": receipt["receipt_sha256"],
        "receipt_path": str(args.receipt_path) if args.receipt_path is not None else None,
        "out_jsonl_path": receipt.get("out_jsonl_path"),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if receipt["certification_verdict"] == "PASS" and (
        not args.require_overnight_window or receipt["handover_2000_verdict"] == "PASS"
    ):
        return 0
    if (
        args.allow_unverified_exit_zero
        and receipt["collection_status"] == "COLLECTED"
        and receipt["certification_verdict"] in {"UNVERIFIED", "NOT_EXERCISED"}
    ):
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
