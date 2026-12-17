"""Unified After-Alert Performance & Live Symbol Ranking Manifest (Wave 2).

Consolidation note: forward multi-horizon (T+5s..T+60m) DuckDB ASOF JOIN grading and Track 1 /
Track 2 attribution are consolidated in ``tier0_sota.tv.post_alert_grader``; this module retains
the live rank + DuckLake manifest bridge contract.

Emits one atomic manifest `after_alert_performance_live_rank_manifest.json` (+ Parquet)
under schema `tier0.after-alert-performance-live-rank.v1`, backed by graduated L1
DuckLake 1.1 (`DuckLakeSnapshotLedger` `AT (VERSION => n)` ACID snapshots) and bridging
PR #374's `watched.sqlite3` alert identity (`[scan_id, feed, pool, symbol, stage]`).

Joins per symbol:
1. Live symbol rank (`grand_rank_score`, `xs_pct_rank_1m`, `xs_rank_jump_3m`,
   `h128_advisory_band`, `5/5 MTF`, `calibration_pin`, `det_pregate_verdict`, `vpin`)
   enforced strictly through `ranking_contract.evaluate_shared_ranking_gate(...)`.
2. Live open-alert MTM return (exact `Decimal` bps vs latest price using original alert side).
3. Rolling mature after-alert scorecard (`mfe_bps`, `mae_bps`, `net_expectancy_bps`,
   `profit_factor`, `rule612_survival`, `tca_shortfall_bps`, `alpha_half_life_sec`,
   `compounding_verdict`) strictly filtered by temporal mode walls, causality (`<= now_utc`),
   and finalized exit maturity (`RULE_612_STOP`, `R_LOCK_TRAIL_STOP`, `EOD_CLOSE`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal, localcontext
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tier0_sota.live.alert_pregate import PreGateMode
from tier0_sota.live.ranking_contract import (
    GRAND_RANKING_ROW_COLLECTION_KEYS,
    MALFORMED_SYMBOL_IDENTITY,
    RANKING_STATUS_CURRENT,
    RISK_KERNEL_SHA256,
    SCAN_ROW_COLLECTION_KEYS,
    build_scan_id,
    capture_observer_clock_evidence,
    evaluate_shared_ranking_gate,
    is_valid_sha256_hex,
    resolve_canonical_symbol_identity,
)
from tier0_sota.live.ranking_contract import (
    _parse_utc_instant as _rc_parse_utc_instant,
)
from tier0_sota.live.sip_outcome_grader import (
    HORIZON_BAR_SPACING_TOLERANCE,
    NY_TZ,
    PREWALL_RIGHT_CENSOR_DATE,
    AlertSide,
    SipForwardOutcome,
    assert_sip_timestamp_allowed,
    compute_decimal_profit_factor,
    compute_et_rth_close_utc,
    compute_exact_decimal_return_bps,
)
from tier0_sota.provenance import DuckLakeSnapshotLedger

AFTER_ALERT_LIVE_RANK_SCHEMA: Final[str] = "tier0.after-alert-performance-live-rank.v1"
AFTER_ALERT_MANIFEST_FILENAME: Final[str] = "after_alert_performance_live_rank_manifest.json"
AFTER_ALERT_PARQUET_FILENAME: Final[str] = "after_alert_performance_live_rank.parquet"
VALKEY_AFTER_ALERT_RANK_CHANNEL: Final[str] = "tier0:live:after_alert_rank"

CompoundingVerdict = Literal["PROMOTE", "MONITOR", "QUARANTINE", "INSUFFICIENT_DATA"]
ZERO_DECIMAL: Final[Decimal] = Decimal("0")
PROMOTE_MIN_MATURE_ALERTS: Final[int] = 5
PROMOTE_MIN_PF: Final[Decimal] = Decimal("1.50")
PROMOTE_MIN_RULE612_SURVIVAL: Final[Decimal] = Decimal("0.70")
QUARANTINE_MAX_RULE612_SURVIVAL: Final[Decimal] = Decimal("0.50")
MATURE_EXIT_REASONS: Final[frozenset[str]] = frozenset(
    {"RULE_612_STOP", "R_LOCK_TRAIL_STOP", "EOD_CLOSE"}
)


def parse_shared_ranking_gate_result(gate: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `evaluate_shared_ranking_gate` return payload into indexed fields.

    Matches `ranking_contract.evaluate_shared_ranking_gate` exact keys:
    `source_unavailable_reason`, `ranking_status`, `rows` (list), `disarmed_symbols`,
    and `scan_pair_result`.
    """
    source_reason = gate.get("source_unavailable_reason")
    ranking_status = str(gate.get("ranking_status") or "")
    source_available = (ranking_status == RANKING_STATUS_CURRENT) and (source_reason is None)

    rows_by_sym: dict[str, Mapping[str, Any]] = {}
    raw_rows = gate.get("rows")
    if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
        for item in raw_rows:
            if isinstance(item, Mapping):
                sym = str(item.get("symbol") or "").strip().upper()
                if sym:
                    rows_by_sym[sym] = item
    elif isinstance(raw_rows, Mapping):
        for k, v in raw_rows.items():
            if isinstance(v, Mapping):
                rows_by_sym[str(k).strip().upper()] = v

    disarmed_symbols: set[str] = {
        str(s).strip().upper() for s in (gate.get("disarmed_symbols") or ()) if str(s).strip()
    }

    raw_pair = gate.get("scan_pair_result")
    pair: Mapping[str, Any] = raw_pair if isinstance(raw_pair, Mapping) else {}
    gen_raw = pair.get("generated_at_utc")
    dig_raw = pair.get("scan_code_digest")
    scan_id = (
        build_scan_id(gen_raw, dig_raw)
        if isinstance(gen_raw, str) and isinstance(dig_raw, str) and gen_raw and dig_raw
        else None
    )

    return {
        "source_available": source_available,
        "source_reason": str(source_reason) if source_reason is not None else None,
        "ranking_status": ranking_status,
        "rows_by_sym": rows_by_sym,
        "disarmed_symbols": disarmed_symbols,
        "scan_id": scan_id,
        "structural_invalid": bool(gate.get("structural_invalid", False)),
    }


def _normalize_disarm_reasons(raw: Any) -> list[str]:
    """Mirror `ranking_contract._reason_list`: accepts list, tuple, ', '-joined str, or scalar."""
    if isinstance(raw, (list, tuple)):
        parts: Sequence[Any] = raw
    elif isinstance(raw, str):
        parts = raw.split(", ")
    else:
        parts = [raw] if raw else []
    return [str(part).strip() for part in parts if str(part).strip()]


def _normalize_tuples_recursive(val: Any, depth: int = 0) -> Any:
    """Recursively convert Python tuples to JSON lists while preserving Mapping/scalar types."""
    if depth > 24:
        return val
    if isinstance(val, tuple):
        return [_normalize_tuples_recursive(x, depth + 1) for x in val]
    if isinstance(val, list):
        return [_normalize_tuples_recursive(x, depth + 1) for x in val]
    if isinstance(val, Mapping):
        return {k: _normalize_tuples_recursive(v, depth + 1) for k, v in val.items()}
    return val


def _strict_json_equal_normalized(left: Any, right: Any) -> bool:
    """Type-sensitive equality where bool != int and Python tuples equal JSON lists."""
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _strict_json_equal_normalized(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _strict_json_equal_normalized(left[k], right[k]) for k in left
        )
    if type(left) is not type(right):
        return False
    return bool(left == right)


UNIFIED_GATE_COLLECTION_KEYS: Final[tuple[str, ...]] = tuple(
    dict.fromkeys(
        (
            *GRAND_RANKING_ROW_COLLECTION_KEYS,
            *SCAN_ROW_COLLECTION_KEYS,
            "rows",
            "grand_ranking",
            "ranked_candidates",
            "candidates",
            "leaders",
            "entries",
            "early_stage_ignition_movers",
            "first_hint_unusual_volume_movers",
            "early_momentum_movers",
            "fast_snapshot_top_movers",
            "mtf_50",
            "mtf_50_candidates",
            "full_market_top_movers",
            "unusual_volume_anomalies",
            "disarmed_candidates",
        )
    )
)


def evaluate_shared_ranking_gate_unified(
    *,
    ranking_doc: Mapping[str, Any],
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    extra_restrictive_rows: Sequence[Mapping[str, Any]] | None = None,
    expected_code_digest: str | None = None,
    observed_clock: Mapping[str, Any] | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Centralized shared-gate evaluator used by manifest, OpenBB, radar, and paper_farm.

    1. Marks any supplied non-null, non-Mapping document UNAVAILABLE_INVALID (never dropping it).
    2. Recursively normalizes accepted Python tuples to lists before calling the shared gate.
    3. Validates EVERY non-null collection in `UNIFIED_GATE_COLLECTION_KEYS`, EVERY `tracks`
       container/element, and `disarmed_symbols` across ALL documents INCLUDING outer `movers_doc`.
    4. Enforces consistency when `movers_doc['grand_market_ranking']` conflicts with `ranking_doc`.
    5. Mirrors `ranking_contract.py:2325-2352` occurrence predicates verbatim (truthy `disarmed`,
       `MALFORMED_SYMBOL_IDENTITY` on `canonical_symbol is None`, `disarmed_candidates` implicit
       quarantine, string-only UTC `stamped_other_scan`) and recomputes `counts` from final rows.
    """
    extra_malformed = False
    if not isinstance(ranking_doc, Mapping):
        extra_malformed = True
    if movers_doc is not None and not isinstance(movers_doc, Mapping):
        extra_malformed = True
    if standalone_ranking_doc is not None and not isinstance(standalone_ranking_doc, Mapping):
        extra_malformed = True

    norm_ranking: dict[str, Any] = (
        _normalize_tuples_recursive(ranking_doc) if isinstance(ranking_doc, Mapping) else {}
    )
    norm_movers: dict[str, Any] | None = (
        _normalize_tuples_recursive(movers_doc) if isinstance(movers_doc, Mapping) else None
    )
    norm_standalone: dict[str, Any] | None = (
        _normalize_tuples_recursive(standalone_ranking_doc)
        if isinstance(standalone_ranking_doc, Mapping)
        else None
    )

    emb_in_movers: dict[str, Any] | None = None
    if norm_movers is not None and "grand_market_ranking" in norm_movers:
        raw_emb = norm_movers.get("grand_market_ranking")
        if raw_emb is not None:
            if not isinstance(raw_emb, Mapping):
                extra_malformed = True
            else:
                emb_in_movers = dict(raw_emb)
                if norm_ranking and not _strict_json_equal_normalized(emb_in_movers, norm_ranking):
                    extra_malformed = True

    gate = evaluate_shared_ranking_gate(
        ranking_doc=norm_ranking,
        movers_doc=norm_movers,
        standalone_ranking_doc=norm_standalone,
        expected_code_digest=expected_code_digest,
        observed_clock=observed_clock,
        calibration_pin=calibration_pin,
        calibration_raw_bytes=calibration_raw_bytes,
        calibration_expected_sha256=calibration_expected_sha256,
    )

    scan_digest_raw = norm_ranking.get("scan_code_digest")
    scan_digest: str | None = (
        scan_digest_raw if isinstance(scan_digest_raw, str) and scan_digest_raw else None
    )
    raw_scan_gen = norm_ranking.get("generated_at_utc")
    scan_instant = _rc_parse_utc_instant(raw_scan_gen)

    native_rank = frozenset((*GRAND_RANKING_ROW_COLLECTION_KEYS, "disarmed_candidates"))
    native_scan = frozenset(SCAN_ROW_COLLECTION_KEYS)
    extra_disarmed: set[str] = set()
    extra_reasons: dict[str, list[str]] = {}
    extra_forced: set[str] = set()

    def _add_extra_reasons(sym: str, new_reasons: Sequence[str]) -> None:
        bucket = extra_reasons.setdefault(sym, [])
        for r in new_reasons:
            if r not in bucket:
                bucket.append(r)

    def _inspect_restrictive_item(
        item: Mapping[str, Any], *, in_disarmed_candidates: bool = False
    ) -> None:
        # Mirror ranking_contract.py:2325-2352 verbatim!
        ident = resolve_canonical_symbol_identity(item)
        if ident.canonical_symbol is None:
            for named in ident.named_symbols:
                if named:
                    extra_disarmed.add(named)
                    _add_extra_reasons(named, [MALFORMED_SYMBOL_IDENTITY])
            return
        sym = ident.canonical_symbol
        reasons = _normalize_disarm_reasons(item.get("disarm_reasons"))
        if in_disarmed_candidates or bool(item.get("disarmed")) or bool(reasons):
            extra_disarmed.add(sym)
        if reasons:
            _add_extra_reasons(sym, reasons)
        # Reuse native ranking_contract._parse_utc_instant for exact native/extra parity.
        row_gen_raw = item.get("generated_at_utc")
        row_gen_instant = _rc_parse_utc_instant(row_gen_raw)
        stamped_other_scan = (
            "scan_code_digest" in item
            and (scan_digest is None or item["scan_code_digest"] != scan_digest)
        ) or (
            "generated_at_utc" in item and (scan_instant is None or row_gen_instant != scan_instant)
        )
        if stamped_other_scan or item.get("extreme_mover_eligible") is False:
            extra_forced.add(sym)

    # Tuple: (doc, native_collection_skip_keys, native_handles_tracks_and_disarmed_symbols)
    scan_targets: list[tuple[Mapping[str, Any], frozenset[str], bool]] = [
        (norm_ranking, native_rank, True)
    ]
    if norm_standalone is not None:
        scan_targets.append((norm_standalone, native_rank, True))
    if emb_in_movers is not None:
        scan_targets.append((emb_in_movers, frozenset(), False))
    if norm_movers is not None:
        # R18 #1: Outer movers_doc tracks and disarmed_symbols are NOT consumed by
        # ranking_contract natively, so inspect them restrictively AND validate structurally!
        scan_targets.append((norm_movers, native_scan, False))

    for src_doc, native_skip_keys, native_handles_tracks_ds in scan_targets:
        for coll_key in UNIFIED_GATE_COLLECTION_KEYS:
            coll = src_doc.get(coll_key)
            if coll is None:
                continue
            if not isinstance(coll, list):
                extra_malformed = True
                continue
            is_dis_cands = coll_key == "disarmed_candidates"
            for item in coll:
                if not isinstance(item, Mapping):
                    extra_malformed = True
                    continue
                if coll_key not in native_skip_keys:
                    _inspect_restrictive_item(item, in_disarmed_candidates=is_dis_cands)

        raw_tracks = src_doc.get("tracks")
        if raw_tracks is not None:
            if not isinstance(raw_tracks, Mapping):
                extra_malformed = True
            else:
                for tr_val in raw_tracks.values():
                    if tr_val is None:
                        continue
                    if not isinstance(tr_val, list):
                        extra_malformed = True
                        continue
                    for tr_item in tr_val:
                        if not isinstance(tr_item, Mapping):
                            extra_malformed = True
                        elif not native_handles_tracks_ds:
                            _inspect_restrictive_item(tr_item)

        raw_ds = src_doc.get("disarmed_symbols")
        if raw_ds is not None:
            if not isinstance(raw_ds, list) or any(
                not isinstance(s, str) or not s.strip() for s in raw_ds
            ):
                extra_malformed = True
            elif not native_handles_tracks_ds:
                for s in raw_ds:
                    extra_disarmed.add(s.strip().upper())

    if extra_restrictive_rows is not None:
        for extra_row in extra_restrictive_rows:
            if not isinstance(extra_row, Mapping):
                extra_malformed = True
                continue
            _inspect_restrictive_item(extra_row)

    if not extra_malformed and not extra_disarmed and not extra_forced:
        return gate

    patched = dict(gate)
    if extra_malformed:
        patched["source_unavailable_reason"] = "UNAVAILABLE_INVALID"
        patched["ranking_status"] = "UNAVAILABLE_INVALID"
        patched["structural_invalid"] = True

    existing_dis = {
        str(s).strip().upper() for s in (patched.get("disarmed_symbols") or ()) if str(s).strip()
    }
    merged_dis = existing_dis | extra_disarmed
    patched["disarmed_symbols"] = sorted(merged_dis)
    patched["disarmed_symbols_union"] = frozenset(merged_dis)

    raw_rows = patched.get("rows")
    if isinstance(raw_rows, list):
        new_rows: list[dict[str, Any]] = []
        seen_syms: set[str] = set()
        for r in raw_rows:
            if not isinstance(r, Mapping):
                continue
            rc = dict(r)
            sym = str(rc.get("symbol") or "").strip().upper()
            seen_syms.add(sym)
            if extra_malformed:
                rc["eligible"] = False
                rc["unavailable_reason"] = "UNAVAILABLE_INVALID"
                rc["entry_authorized_by_side"] = {"LONG": False, "SHORT": False}
            if sym in extra_disarmed:
                rc["disarmed"] = True
                rc["eligible"] = False
                rc["entry_authorized_by_side"] = {"LONG": False, "SHORT": False}
                cur_r: list[str] = [str(x) for x in (rc.get("disarm_reasons") or ())]
                for reason in extra_reasons.get(sym, ()):
                    if reason not in cur_r:
                        cur_r.append(reason)
                rc["disarm_reasons"] = cur_r
            if sym in extra_forced:
                rc["forced_ineligible"] = True
                rc["extreme_mover_eligible"] = False
                rc["eligible"] = False
                rc["entry_authorized_by_side"] = {"LONG": False, "SHORT": False}
            new_rows.append(rc)
        for sym in sorted((extra_disarmed | extra_forced) - seen_syms):
            new_rows.append(
                {
                    "symbol": sym,
                    "eligible": False,
                    "extreme_mover_eligible": False,
                    "disarmed": sym in extra_disarmed,
                    "disarm_reasons": list(extra_reasons.get(sym, ())),
                    "unavailable_reason": "UNAVAILABLE_INVALID" if extra_malformed else None,
                    "forced_ineligible": sym in extra_forced,
                    "entry_authorized_by_side": {"LONG": False, "SHORT": False},
                }
            )
        patched["rows"] = new_rows
        # R18 #6: Recompute counts from final new_rows so counts never contradict eligibility!
        patched["counts"] = {
            "total": len(new_rows),
            "eligible": sum(1 for row_i in new_rows if row_i.get("eligible") is True),
            "disarmed": sum(1 for row_i in new_rows if row_i.get("disarmed") is True),
        }
    return patched


def _normalize_side_optional(raw: Any) -> AlertSide | None:
    tok = str(raw or "").strip().upper()
    if tok in {"SHORT", "SELL", "BEAR", "BEARISH", "PUT"}:
        return "SHORT"
    if tok in {"LONG", "BUY", "BULL", "BULLISH", "CALL"}:
        return "LONG"
    return None


def _normalize_side(raw: Any, default: AlertSide = "LONG") -> AlertSide:
    tok = str(raw or "").strip().upper()
    if tok in ("SHORT", "SELL"):
        return "SHORT"
    if tok in ("LONG", "BUY"):
        return "LONG"
    return default


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _opt_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except Exception:
        return None
    return dec if dec.is_finite() else None


def _mean_decimal(values: Sequence[Decimal | None]) -> Decimal | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean, ZERO_DECIMAL) / Decimal(len(clean))


def _median_decimal(values: Sequence[Decimal | None]) -> Decimal | None:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2 == 1:
        return clean[mid]
    return (clean[mid - 1] + clean[mid]) / Decimal("2")


_STRICT_ISO_INSTANT_RE: Final[re.Pattern[str]] = re.compile(
    r"^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(Z|[+-][0-9]{2}:[0-9]{2})$"
)


def _parse_utc_iso(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.astimezone(UTC) if raw.tzinfo is not None else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    m = _STRICT_ISO_INSTANT_RE.fullmatch(text)
    if m is None:
        return None
    year, month, day, hour, minute, second = (int(g) for g in m.groups()[:6])
    frac = m.group(7) or ""
    offset = m.group(8)
    if hour > 23 or minute > 59 or second > 59:
        return None
    shift = timedelta(0)
    if offset != "Z":
        off_h, off_m = int(offset[1:3]), int(offset[4:6])
        if off_h > 23 or off_m > 59:
            return None
        shift = timedelta(hours=off_h, minutes=off_m)
        if offset[0] == "-":
            shift = -shift
    try:
        local = datetime(year, month, day, hour, minute, second, int(frac.ljust(6, "0")))
        return (local - shift).replace(tzinfo=UTC)
    except (ValueError, OverflowError):
        return None


def _parse_strict_utc_iso(raw: Any) -> datetime | None:
    """Strict zero-offset UTC instant: rejects whitespace, non-zero offsets (str/dt) & +00:60."""
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() != timedelta(0):
            return None
        return raw.astimezone(UTC)
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        return None
    m = _STRICT_ISO_INSTANT_RE.fullmatch(raw)
    if m is None:
        return None
    year, month, day, hour, minute, second = (int(g) for g in m.groups()[:6])
    frac = m.group(7) or ""
    offset = m.group(8)
    if hour > 23 or minute > 59 or second > 59:
        return None
    if offset != "Z":
        off_h, off_m = int(offset[1:3]), int(offset[4:6])
        if off_h != 0 or off_m != 0:
            return None
    try:
        return datetime(year, month, day, hour, minute, second, int(frac.ljust(6, "0")), tzinfo=UTC)
    except (ValueError, OverflowError):
        return None


def parse_canonical_scan_id(
    raw_sid: Any,
    *,
    mode: PreGateMode | None = None,
    as_of_utc: datetime | None = None,
    context: str = "canonical_scan_id",
) -> tuple[str, datetime] | None:
    """Strictly parse canonical `<64-hex>@<strict-zero-offset-utc>` scan IDs."""
    if (
        not isinstance(raw_sid, str)
        or not raw_sid
        or raw_sid != raw_sid.strip()
        or "@" not in raw_sid
    ):
        return None
    sid_digest, sid_ts = raw_sid.split("@", 1)
    if not is_valid_sha256_hex(sid_digest):
        return None
    sid_dt = _parse_strict_utc_iso(sid_ts)
    if sid_dt is None:
        return None
    if as_of_utc is not None and sid_dt > as_of_utc:
        return None
    if mode is not None:
        try:
            assert_sip_timestamp_allowed(sid_dt, mode=mode, context=context)
        except ValueError:
            return None
    return sid_digest, sid_dt


def _inspect_watched_identity(
    *,
    identity: str,
    symbol: str,
    feed: str,
    pool: str,
    stage: str | None,
    scan_id: str | None,
    payload: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Validate PR #374 5-component JSON-array identity & return (consistent, effective_scan_id)."""
    norm_sym = symbol.strip().upper()
    norm_feed = feed.strip()
    norm_pool = pool.strip()
    norm_stage = stage.strip() if isinstance(stage, str) and stage.strip() else None

    seen_scan_ids: list[str] = []
    # R15 #5: Preserve raw scan_id strings BEFORE whitespace stripping so leading/trailing
    # whitespace is rejected by parse_canonical_scan_id rather than silently stripped.
    if scan_id is not None:
        if not isinstance(scan_id, str) or not scan_id:
            return False, None
        seen_scan_ids.append(scan_id)

    ident_trimmed = identity.strip()
    array_shaped = ident_trimmed.startswith("[")
    try:
        parts = json.loads(identity)
    except (ValueError, RecursionError):
        if array_shaped:
            # Truncated/deeply-nested JSON-array identity MUST fail closed without aborting load.
            return False, None
        parts = None

    is_pr374_array = isinstance(parts, list)
    if array_shaped and not is_pr374_array:
        return False, None

    if is_pr374_array:
        # R14 #7 + R15 #5: PR #374 array identities MUST have exactly 5 components:
        # [scan_id, feed, pool, symbol, stage], with a non-null canonical scan_id string!
        if len(parts) != 5:
            return False, None
        raw_id_scan = parts[0]
        if raw_id_scan is not None:
            if not isinstance(raw_id_scan, str) or not raw_id_scan:
                return False, None
            seen_scan_ids.append(raw_id_scan)
        id_feed = str(parts[1]).strip() if parts[1] is not None and str(parts[1]).strip() else None
        id_pool = str(parts[2]).strip() if parts[2] is not None and str(parts[2]).strip() else None
        id_sym = (
            str(parts[3]).strip().upper()
            if parts[3] is not None and str(parts[3]).strip()
            else None
        )
        id_stage = str(parts[4]).strip() if parts[4] is not None and str(parts[4]).strip() else None

        if id_feed is None or (norm_feed and id_feed != norm_feed):
            return False, None
        if id_pool is None or (norm_pool and id_pool != norm_pool):
            return False, None
        if id_sym is None or (norm_sym and id_sym != norm_sym):
            return False, None
        if id_stage is not None and norm_stage is not None and id_stage != norm_stage:
            return False, None

    if isinstance(payload, Mapping):
        p_sym = payload.get("symbol")
        if p_sym is not None and str(p_sym).strip() and str(p_sym).strip().upper() != norm_sym:
            return False, None
        p_feed = payload.get("feed")
        if p_feed is not None and str(p_feed).strip() and str(p_feed).strip() != norm_feed:
            return False, None
        p_pool = payload.get("pool")
        if p_pool is not None and str(p_pool).strip() and str(p_pool).strip() != norm_pool:
            return False, None
        p_stage = payload.get("stage")
        if (
            p_stage is not None
            and str(p_stage).strip()
            and norm_stage
            and str(p_stage).strip() != norm_stage
        ):
            return False, None
        if "scan_id" in payload and payload.get("scan_id") is not None:
            p_scan = payload.get("scan_id")
            if not isinstance(p_scan, str) or not p_scan:
                return False, None
            seen_scan_ids.append(p_scan)

    # All supplied scan_id representations across identity, column/field, and payload must agree.
    if len(set(seen_scan_ids)) > 1:
        return False, None
    effective_scan_id = seen_scan_ids[0] if seen_scan_ids else None
    # PR #374 5-component array identities MUST carry a canonical effective scan_id (never None).
    if is_pr374_array and effective_scan_id is None:
        return False, None
    return True, effective_scan_id


class WatchedSqliteAlertV1(BaseModel):
    """Read-only projection of one PR #374 `watched.sqlite3` alert identity row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int = Field(ge=1)
    identity: str = Field(min_length=2)
    emitted_utc: str
    feed: str
    pool: str
    scan_id: str | None = None
    symbol: str = Field(min_length=1)
    stage: str | None = None
    entry_price: Decimal | None = None
    side: AlertSide | None = None

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_watched_symbol(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v


def load_watched_sqlite_alerts(db_path: Path) -> tuple[WatchedSqliteAlertV1, ...]:
    """Read PR #374 `watched.sqlite3` alerts strictly read-only (`mode=ro`)."""
    if not db_path.is_file():
        return ()
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=2.0)
    # R18 #7: Retrieve SQLite text columns as raw bytes so invalid UTF-8 bytes in one row
    # (e.g. CAST(X'FF' AS TEXT)) are isolated per row rather than aborting the entire load.
    con.text_factory = bytes
    try:
        tables: set[str] = set()
        for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            raw_t = r[0]
            if isinstance(raw_t, bytes):
                try:
                    tables.add(raw_t.decode("utf-8", errors="strict"))
                except UnicodeDecodeError:
                    continue
            elif raw_t is not None:
                tables.add(str(raw_t))
        if "alerts" not in tables:
            return ()
        raw_rows = con.execute(
            "SELECT seq, identity, emitted, feed, pool, payload FROM alerts ORDER BY seq ASC"
        ).fetchall()
    finally:
        con.close()

    def _decode_sqlite_text(raw: Any) -> str:
        if raw is None:
            return ""
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="strict")
        return str(raw)

    parsed: list[WatchedSqliteAlertV1] = []
    for seq, raw_identity, raw_emitted, raw_feed, raw_pool, raw_payload in raw_rows:
        try:
            ident_str = _decode_sqlite_text(raw_identity)
            emitted = _decode_sqlite_text(raw_emitted)
            feed = _decode_sqlite_text(raw_feed)
            pool = _decode_sqlite_text(raw_pool)
            payload_raw = _decode_sqlite_text(raw_payload)
        except (UnicodeDecodeError, ValueError, TypeError):
            continue
        scan_id: str | None = None
        sym_from_id: str | None = None
        stage_from_id: str | None = None
        try:
            parts = json.loads(ident_str)
            if isinstance(parts, list):
                if len(parts) != 5:
                    continue
                if parts[0] is not None and not isinstance(parts[0], str):
                    continue
                scan_id = parts[0] if isinstance(parts[0], str) else None
                sym_from_id = str(parts[3]).strip().upper() if parts[3] else None
                stage_from_id = (
                    str(parts[4]).strip()
                    if parts[4] is not None and str(parts[4]).strip()
                    else None
                )
        except (ValueError, RecursionError):
            if ident_str.strip().startswith("["):
                continue

        payload: dict[str, Any] = {}
        try:
            loaded = json.loads(str(payload_raw or "{}"))
            if isinstance(loaded, dict):
                payload = loaded
            elif payload_raw is not None and str(payload_raw).strip():
                continue
        except (ValueError, RecursionError):
            continue

        sym = sym_from_id or str(payload.get("symbol") or "").strip().upper()
        if not sym:
            continue
        eff_feed = str(feed or "")
        eff_pool = str(pool or "")
        eff_stage = stage_from_id or (str(payload.get("stage")) if payload.get("stage") else None)
        id_ok, effective_scan_id = _inspect_watched_identity(
            identity=ident_str,
            symbol=sym,
            feed=eff_feed,
            pool=eff_pool,
            stage=eff_stage,
            scan_id=scan_id,
            payload=payload,
        )
        if not id_ok:
            continue
        if effective_scan_id is not None and parse_canonical_scan_id(effective_scan_id) is None:
            continue
        scan_id = effective_scan_id
        raw_w_side = payload.get("side") or payload.get("direction")
        side: AlertSide | None = _normalize_side_optional(raw_w_side)
        entry_px = _opt_decimal(
            payload.get("entry_price") or payload.get("price") or payload.get("last_price")
        )
        if entry_px is not None and entry_px <= ZERO_DECIMAL:
            entry_px = None

        try:
            parsed.append(
                WatchedSqliteAlertV1(
                    seq=int(seq),
                    identity=ident_str,
                    emitted_utc=str(emitted or ""),
                    feed=str(feed or ""),
                    pool=str(pool or ""),
                    scan_id=scan_id,
                    symbol=sym,
                    stage=(
                        stage_from_id
                        or (str(payload.get("stage")) if payload.get("stage") else None)
                    ),
                    entry_price=entry_px,
                    side=side,
                )
            )
        except (ValidationError, ValueError, TypeError):
            continue
    return tuple(parsed)


class AfterAlertLiveRankRowV1(BaseModel):
    """Single symbol row joining live rank, open-alert MTM, and rolling mature scorecard."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    watched_alert_identity: str | None = None
    watched_seq: int | None = None
    case_id: str | None = None
    scan_id: str | None = None
    feed: str | None = None
    pool: str | None = None
    stage: str | None = None
    side: AlertSide = "LONG"
    # Live symbol rank & pre-gate telemetry
    grand_rank: int | None = None
    grand_rank_score: float | None = None
    xs_pct_rank_1m: float | None = None
    xs_rank_jump_3m: float | None = None
    h128_advisory_band: str | None = None
    mtf_alignment_ratio: str = "0/5"
    mtf_five_of_five: bool = False
    calibration_pin: str | None = None
    det_pregate_verdict: str | None = None
    det_pregate_passed: bool = False
    vpin: float | None = None
    # Shared ranking gate contract enforcement
    shared_gate_eligible: bool = False
    shared_gate_disarmed: bool = False
    shared_gate_entry_authorized_long: bool = False
    shared_gate_entry_authorized_short: bool = False
    # Live open-alert MTM return (strictly using alert's own original side)
    has_open_alert: bool = False
    open_alert_side: AlertSide | None = None
    open_alert_ts_utc: str | None = None
    open_alert_entry_price: Decimal | None = None
    latest_price: Decimal | None = None
    open_alert_mtm_bps: Decimal | None = None
    open_alert_age_sec: Decimal | None = None
    # Rolling mature after-alert scorecard
    mature_alert_count: int = Field(default=0, ge=0)
    mfe_bps: Decimal | None = None
    mae_bps: Decimal | None = None
    net_expectancy_bps: Decimal | None = None
    profit_factor: Decimal | None = None
    rule612_survival: Decimal | None = None
    tca_shortfall_bps: Decimal | None = None
    alpha_half_life_sec: Decimal | None = None
    compounding_verdict: CompoundingVerdict = "INSUFFICIENT_DATA"
    # Hard safety locks
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False

    @field_validator("symbol")
    @classmethod
    def _upper_symbol(cls, value: str) -> str:
        clean = value.strip().upper()
        if not clean:
            raise ValueError("symbol must be non-empty")
        return clean


class AfterAlertLiveRankSummaryV1(BaseModel):
    """Aggregate summary across all joined symbols."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows_total: int = Field(ge=0)
    eligible_count: int = Field(ge=0)
    disarmed_count: int = Field(ge=0)
    mtf_five_of_five_count: int = Field(ge=0)
    open_alert_count: int = Field(ge=0)
    mature_alert_total: int = Field(ge=0)
    mean_mfe_bps: Decimal | None = None
    mean_mae_bps: Decimal | None = None
    net_expectancy_bps: Decimal | None = None
    profit_factor: Decimal | None = None
    rule612_survival: Decimal | None = None
    mean_tca_shortfall_bps: Decimal | None = None
    median_alpha_half_life_sec: Decimal | None = None
    compounding_verdict: CompoundingVerdict = "INSUFFICIENT_DATA"


class AfterAlertPerformanceLiveRankManifestV1(BaseModel):
    """Atomic manifest contract `tier0.after-alert-performance-live-rank.v1`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.after-alert-performance-live-rank.v1"] = (
        AFTER_ALERT_LIVE_RANK_SCHEMA
    )
    generated_at_utc: str
    mode: PreGateMode = "prospective_paper"
    scan_id: str | None = None
    ranking_gate_source_available: bool = False
    ranking_gate_source_reason: str | None = None
    ranking_gate_disarmed_count: int = Field(default=0, ge=0)
    ranking_scan_code_digest: str | None = None
    ranking_generated_at_utc: str | None = None
    calibration_pin: str | None = None
    watched_sqlite_rows_bridged: int = Field(default=0, ge=0)
    ducklake_snapshot_version: int | None = None
    ducklake_format_version: str | None = None
    ducklake_backend: Literal["ducklake", "duckdb_fallback"] | None = None
    parquet_filename: str | None = None
    parquet_sha256: str | None = None
    rows: tuple[AfterAlertLiveRankRowV1, ...] = ()
    summary: AfterAlertLiveRankSummaryV1
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    risk_kernel_sha256: str = RISK_KERNEL_SHA256


def _extract_mtf_ratio(
    ranking_row: Mapping[str, Any], gate_row: Mapping[str, Any] | None
) -> tuple[str, bool]:
    if isinstance(gate_row, Mapping):
        if gate_row.get("mega_trend_unanimous") is True:
            return "5/5", True
        raw_inv = gate_row.get("mtf_inventory")
        if isinstance(raw_inv, Mapping) and raw_inv.get("can_emit_unanimity_entry") is True:
            return "5/5", True
    raw_aligned = ranking_row.get("mtf_aligned_count")
    if isinstance(raw_aligned, int) and not isinstance(raw_aligned, bool):
        clamped = max(0, min(5, raw_aligned))
        return f"{clamped}/5", clamped == 5
    mtf_obj = ranking_row.get("mtf_mega_trend")
    if isinstance(mtf_obj, Mapping):
        aligned = mtf_obj.get("aligned_count")
        if isinstance(aligned, int) and not isinstance(aligned, bool):
            clamped = max(0, min(5, aligned))
            return f"{clamped}/5", clamped == 5
    return "0/5", False


def _determine_compounding_verdict(
    *,
    disarmed: bool,
    mature_count: int,
    net_expectancy_bps: Decimal | None,
    profit_factor: Decimal | None,
    rule612_survival: Decimal | None,
) -> CompoundingVerdict:
    if disarmed:
        return "QUARANTINE"
    if mature_count <= 0:
        return "INSUFFICIENT_DATA"
    if mature_count >= PROMOTE_MIN_MATURE_ALERTS:
        if (net_expectancy_bps is not None and net_expectancy_bps < ZERO_DECIMAL) or (
            rule612_survival is not None and rule612_survival < QUARANTINE_MAX_RULE612_SURVIVAL
        ):
            return "QUARANTINE"
        if (
            net_expectancy_bps is not None
            and net_expectancy_bps > ZERO_DECIMAL
            and (profit_factor is None or profit_factor >= PROMOTE_MIN_PF)
            and (rule612_survival is None or rule612_survival >= PROMOTE_MIN_RULE612_SURVIVAL)
        ):
            return "PROMOTE"
    return "MONITOR"


_RANKING_ROW_COLLECTION_KEYS: Final[tuple[str, ...]] = tuple(
    dict.fromkeys(
        (
            *GRAND_RANKING_ROW_COLLECTION_KEYS,
            *SCAN_ROW_COLLECTION_KEYS,
            "rows",
            "grand_ranking",
            "ranked_candidates",
            "candidates",
            "leaders",
            "early_momentum_movers",
            "fast_snapshot_top_movers",
            "mtf_50",
            "mtf_50_candidates",
            "disarmed_candidates",
        )
    )
)


def _is_tz_aware(dt: Any) -> bool:
    return isinstance(dt, datetime) and dt.tzinfo is not None and dt.utcoffset() is not None


def _decode_sqlite_text(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    if isinstance(raw, str):
        return raw
    raise ValueError(f"Expected SQLite text/bytes, got {type(raw).__name__}")


def load_mature_outcomes_from_alert_ledger(
    db_path: Path | str | None,
    *,
    mode: PreGateMode = "prospective_paper",
    as_of_utc: datetime | None = None,
    limit: int = 5000,
) -> list[SipForwardOutcome]:
    """Load mature causal SipForwardOutcome rows from the daemon's SQLite alert ledger.

    Fail-closed per row on corrupt UTF-8, JSON, or schema errors; excludes `offline_synthetic`
    rows in prospective_paper mode and filters every row via `_outcome_is_mature_and_causal`.
    """
    if db_path is None:
        return []
    path = Path(db_path)
    if not path.is_file():
        return []
    now = (as_of_utc or datetime.now(UTC)).astimezone(UTC)
    max_rows = max(1, int(limit))
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        con.text_factory = bytes
        tables = {
            _decode_sqlite_text(r[0])
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "alert_grading_queue" not in tables:
            return []
        raw_rows = con.execute(
            """
            SELECT case_id, mode, feed, symbol, alert_ts_utc, entry_price, side,
                   right_censored, outcome_json
            FROM alert_grading_queue
            WHERE mode = ? AND outcome_json IS NOT NULL
            ORDER BY alert_ts_utc DESC
            LIMIT ?
            """,
            (mode, max_rows),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        if con is not None:
            con.close()

    outcomes: list[SipForwardOutcome] = []
    for row in raw_rows:
        try:
            case_id = _decode_sqlite_text(row[0]).strip()
            row_feed = _decode_sqlite_text(row[2]).strip()
            symbol = _decode_sqlite_text(row[3]).strip().upper()
            alert_ts_raw = _decode_sqlite_text(row[4]).strip()
            entry_px_raw = _decode_sqlite_text(row[5]).strip()
            side_raw = _decode_sqlite_text(row[6]).strip().upper()
            right_censored_flag = bool(row[7])
            outcome_json_text = _decode_sqlite_text(row[8])
        except (UnicodeDecodeError, ValueError, IndexError):
            continue
        if mode == "prospective_paper" and row_feed == "offline_synthetic":
            continue
        if not case_id or not symbol:
            continue
        try:
            doc = json.loads(outcome_json_text)
        except (ValueError, RecursionError):
            continue
        if not isinstance(doc, Mapping):
            continue

        parsed_outcome: SipForwardOutcome | None = None
        embedded = doc.get("sip_forward_outcome")
        if isinstance(embedded, Mapping):
            try:
                parsed_outcome = SipForwardOutcome.model_validate(embedded)
            except (ValidationError, ValueError, TypeError):
                parsed_outcome = None

        if parsed_outcome is None:
            # Backwards-compatible reconstruction from legacy horizon_map rows.
            alert_dt = _parse_strict_utc_iso(alert_ts_raw)
            entry_dec = _opt_decimal(entry_px_raw)
            if alert_dt is None or entry_dec is None or entry_dec <= ZERO_DECIMAL:
                continue
            if side_raw not in ("LONG", "SHORT"):
                continue
            horizons_raw = doc.get("horizons")
            horizons: Mapping[str, Any] = horizons_raw if isinstance(horizons_raw, Mapping) else {}

            def _h_val(
                h_map: Mapping[str, Any], hk: str
            ) -> tuple[Decimal | None, datetime | None, bool]:
                rec = h_map.get(hk)
                if not isinstance(rec, Mapping):
                    return None, None, False
                bps = _opt_decimal(rec.get("fwd_bps"))
                bar_dt = _parse_strict_utc_iso(rec.get("bar_ts_utc"))
                return bps, bar_dt, bool(rec.get("rth_clamped", False))

            f5, t5, c5 = _h_val(horizons, "5m")
            f15, t15, c15 = _h_val(horizons, "15m")
            f60, t60, c60 = _h_val(horizons, "60m")
            shortfall_raw = doc.get("horizon_shortfall")
            shortfall = (
                tuple(str(x) for x in shortfall_raw if isinstance(x, str))
                if isinstance(shortfall_raw, list)
                else ()
            )
            try:
                parsed_outcome = SipForwardOutcome(
                    case_id=case_id,
                    symbol=symbol,
                    alert_ts_utc=alert_dt,
                    rth_close_utc=compute_et_rth_close_utc(alert_dt),
                    side=side_raw,  # type: ignore[arg-type]
                    entry_price=entry_dec,
                    right_censored=right_censored_flag,
                    fwd_5m_bps=f5,
                    fwd_15m_bps=f15,
                    fwd_60m_bps=f60,
                    fwd_5m_bar_ts_utc=t5,
                    fwd_15m_bar_ts_utc=t15,
                    fwd_60m_bar_ts_utc=t60,
                    rth_clamped_5m=c5,
                    rth_clamped_15m=c15,
                    rth_clamped_60m=c60,
                    horizon_shortfall=shortfall,
                )
            except (ValidationError, ValueError, TypeError):
                continue

        if parsed_outcome.case_id != case_id or parsed_outcome.symbol.strip().upper() != symbol:
            continue
        if _outcome_is_mature_and_causal(parsed_outcome, mode=mode, as_of_utc=now):
            outcomes.append(parsed_outcome)
    return outcomes


def _extract_ranking_rows_map(ranking_doc: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows_map: dict[str, Mapping[str, Any]] = {}
    for key in _RANKING_ROW_COLLECTION_KEYS:
        seq = ranking_doc.get(key)
        if isinstance(seq, (list, tuple)):
            for item in seq:
                if isinstance(item, Mapping):
                    sym = str(item.get("symbol") or "").strip().upper()
                    if sym and sym not in rows_map:
                        rows_map[sym] = item
    return rows_map


def _outcome_is_mature_and_causal(
    outcome: SipForwardOutcome,
    *,
    mode: PreGateMode,
    as_of_utc: datetime,
) -> bool:
    """Strictly verify temporal wall, zero future lookahead, and finalized maturity."""
    if outcome.right_censored:
        return False
    # R8 #8: Validate timezone awareness before any datetime comparison (never crash on naive dt).
    if not (
        _is_tz_aware(as_of_utc)
        and _is_tz_aware(outcome.alert_ts_utc)
        and _is_tz_aware(outcome.rth_close_utc)
    ):
        return False
    # Enforce prewall_pit <= Oct 1, holdout Oct 2-15 ban, and prospective_paper >= Dec 1.
    try:
        assert_sip_timestamp_allowed(
            outcome.alert_ts_utc, mode=mode, context=f"outcome:{outcome.case_id}"
        )
    except ValueError:
        return False
    # P2-2: Independently enforce Sep 24 pre-wall right-censor boundary even if manually uncensored.
    if (
        mode == "prewall_pit"
        and outcome.alert_ts_utc.astimezone(NY_TZ).date() > PREWALL_RIGHT_CENSOR_DATE
    ):
        return False
    if outcome.alert_ts_utc > as_of_utc:
        return False
    if outcome.counterfactual_exit_reason not in MATURE_EXIT_REASONS:
        return False
    if outcome.counterfactual_net_return_bps is None:
        return False
    if outcome.counterfactual_exit_ts_utc is None or not _is_tz_aware(
        outcome.counterfactual_exit_ts_utc
    ):
        return False
    canonical_close = compute_et_rth_close_utc(outcome.alert_ts_utc)
    # P2-2: Strict post-alert exit timestamp bounded by canonical 16:00 ET session close.
    if outcome.counterfactual_exit_ts_utc <= outcome.alert_ts_utc:
        return False
    if outcome.counterfactual_exit_ts_utc > canonical_close:
        return False
    if outcome.counterfactual_exit_reason == "EOD_CLOSE":
        if (
            outcome.rth_close_utc < canonical_close
            or canonical_close > as_of_utc
            or outcome.rth_close_utc > as_of_utc
        ):
            return False
        if not (
            canonical_close - HORIZON_BAR_SPACING_TOLERANCE
            <= outcome.counterfactual_exit_ts_utc
            <= canonical_close
        ):
            return False

    delta_asof = as_of_utc - outcome.alert_ts_utc
    max_elapsed_us = (
        delta_asof.days * 86_400 + delta_asof.seconds
    ) * 1_000_000 + delta_asof.microseconds
    if max_elapsed_us < 0:
        return False
    max_elapsed_sec = Decimal(max_elapsed_us) / Decimal(1_000_000)

    for dur in (outcome.time_to_mfe_sec, outcome.time_to_mae_sec, outcome.alpha_half_life_sec):
        if dur is not None and (not dur.is_finite() or dur < ZERO_DECIMAL or dur > max_elapsed_sec):
            return False
    if outcome.alpha_half_life_sec is not None:
        if outcome.time_to_mfe_sec is None:
            return False
        mfe_t = outcome.time_to_mfe_sec.as_tuple()
        hl_t = outcome.alpha_half_life_sec.as_tuple()
        max_t = max_elapsed_sec.as_tuple()
        exps = [int(t.exponent) for t in (mfe_t, hl_t, max_t) if isinstance(t.exponent, int)]
        hi_digits = [
            (int(t.exponent) if isinstance(t.exponent, int) else 0) + len(t.digits)
            for t in (mfe_t, hl_t, max_t)
        ]
        needed_prec = max(64, (max(hi_digits) - min(exps)) + 16) if exps else 64
        with localcontext() as ctx:
            ctx.prec = needed_prec
            if outcome.time_to_mfe_sec + outcome.alpha_half_life_sec > max_elapsed_sec:
                return False

    def _safe_offset_ts(sec: Decimal) -> datetime:
        us_ceil = int((sec * Decimal(1_000_000)).to_integral_value(rounding=ROUND_CEILING))
        return outcome.alert_ts_utc + timedelta(microseconds=us_ceil)

    derived_ts: list[datetime] = []
    if outcome.time_to_mfe_sec is not None:
        derived_ts.append(_safe_offset_ts(outcome.time_to_mfe_sec))
        if outcome.alpha_half_life_sec is not None:
            derived_ts.append(
                _safe_offset_ts(outcome.time_to_mfe_sec + outcome.alpha_half_life_sec)
            )
    if outcome.time_to_mae_sec is not None:
        derived_ts.append(_safe_offset_ts(outcome.time_to_mae_sec))

    for ts in (
        outcome.counterfactual_exit_ts_utc,
        outcome.fwd_eod_bar_ts_utc,
        outcome.fwd_60m_bar_ts_utc,
        outcome.fwd_15m_bar_ts_utc,
        outcome.fwd_5m_bar_ts_utc,
        outcome.fwd_1m_bar_ts_utc,
    ):
        if ts is not None:
            if not _is_tz_aware(ts):
                return False
            try:
                assert_sip_timestamp_allowed(ts, mode=mode, context=f"outcome_ts:{outcome.case_id}")
            except ValueError:
                return False
            if ts <= outcome.alert_ts_utc or ts > as_of_utc or ts > canonical_close:
                return False
    for ts in derived_ts:
        try:
            assert_sip_timestamp_allowed(
                ts, mode=mode, context=f"outcome_derived:{outcome.case_id}"
            )
        except ValueError:
            return False
        if ts < outcome.alert_ts_utc or ts > as_of_utc or ts > canonical_close:
            return False
    return True


_TEMPORAL_TS_KEYS: Final[tuple[str, ...]] = (
    "generated_at_utc",
    "ranking_generated_at_utc",
    "scan_ts_utc",
    "as_of_utc",
    "timestamp_utc",
    "wall_utc",
    "captured_at_utc",
    "bar_close_utc",
    "source_bar_close_utc",
    "mtf_bar_close_utc",
    "current_session_1m_bar_close_utc",
    "prior_close_utc",
    "bar_open_utc",
    "bar_ts_utc",
    "last_bar_utc",
    "quote_ts_utc",
    "trade_ts_utc",
    "fit_end_exclusive_utc",
    "cutoff_utc",
    "open_alert_ts_utc",
    "alert_ts_utc",
    "emitted_utc",
    "exit_ts_utc",
)


_FUTURE_ALLOWED_UTC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "bound_expires_at_utc",
        "bound_valid_until_utc",
        "expires_at_utc",
        "valid_until_utc",
    }
)
_UTC_TIMESTAMP_MAP_KEYS: Final[frozenset[str]] = frozenset({"replacement_visible_utc"})


_OCCURRENCE_COLLECTION_KEY_SET: Final[frozenset[str]] = frozenset(UNIFIED_GATE_COLLECTION_KEYS)
# Complete grammar for native occurrence UTC timestamps: fullmatch ONLY!
# Rejects separatorless fractions (T2359599999991Z) and fractional offsets (-00:00:00.0000001).
_NATIVE_OCC_UTC_FULL_RE: Final[re.Pattern[str]] = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt ][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:[.,]([0-9]+))?(?:[Zz]|[+-]00(?:(?::00){1,2}|00(?:00)?)?)$"
)


def _submicrosecond_precision_status(raw: Any) -> Literal["none", "nonzero", "unknown"]:
    """Validate complete native occurrence UTC grammar & classify excess sub-microsecond digits."""
    if not isinstance(raw, str):
        return "unknown"
    m = _NATIVE_OCC_UTC_FULL_RE.fullmatch(raw)
    if m is None:
        return "unknown"
    frac = m.group(1)
    if not frac:
        return "none"
    return "nonzero" if any(ch != "0" for ch in frac[6:]) else "none"


def _validate_doc_temporal_bounds(
    doc: Mapping[str, Any] | None,
    *,
    mode: PreGateMode | None,
    as_of_utc: datetime,
    allow_occurrence_context: bool = True,
) -> bool:
    """Recursively validate ALL nested *_utc & temporal fields against strict UTC & <= as_of.

    R20 #5 + R21 #5 + R22 #1/#2: Occurrence-list recognition is strictly monotonic and allowed
    ONLY at actual ranking/movers document roots (`in_document_ctx=True`, including direct
    `grand_market_ranking`), NEVER inside governance subtrees (`scan_clock_evidence`, etc.).
    Excess sub-microsecond digits across ALL native ISO-8601 formats (compact offsets, decimal
    commas) enforce exact `[dt, dt + 1us]` bounds or fail closed if precision cannot be established.
    """
    if not isinstance(doc, Mapping) or not doc:
        return True

    def _check_scalar_ts(raw_val: Any, ctx_key: str, *, use_native_occ: bool = False) -> bool:
        dt = _rc_parse_utc_instant(raw_val) if use_native_occ else _parse_strict_utc_iso(raw_val)
        if dt is None:
            return False
        if use_native_occ:
            sub_status = _submicrosecond_precision_status(raw_val)
            if sub_status == "unknown":
                return False
            if sub_status == "nonzero":
                try:
                    dt_ceil = dt + timedelta(microseconds=1)
                except OverflowError:
                    return False
            else:
                dt_ceil = dt
        else:
            dt_ceil = dt
        if mode is not None:
            try:
                assert_sip_timestamp_allowed(dt, mode=mode, context=f"ranking_doc:{ctx_key}")
                if dt_ceil != dt:
                    assert_sip_timestamp_allowed(
                        dt_ceil, mode=mode, context=f"ranking_doc:{ctx_key}:sub_us"
                    )
            except ValueError:
                return False
        return dt_ceil <= as_of_utc

    def _walk(
        obj: Any,
        depth: int,
        *,
        in_document_ctx: bool = False,
        is_occurrence_row: bool = False,
        is_occurrence_list: bool = False,
        in_tracks_map: bool = False,
    ) -> bool:
        if depth > 24:
            return False
        if isinstance(obj, Mapping):
            for key, raw_val in obj.items():
                if isinstance(key, str) and key in _UTC_TIMESTAMP_MAP_KEYS:
                    # R14 #1: Timestamp-map keys must ALWAYS be a Mapping (never None/scalar);
                    # optional None values are permitted only inside the mapping.
                    if not isinstance(raw_val, Mapping):
                        return False
                    for sub_k, sub_v in raw_val.items():
                        if sub_v is not None and not _check_scalar_ts(sub_v, f"{key}.{sub_k}"):
                            return False
                    continue
                if isinstance(key, str) and raw_val is not None:
                    if key in _FUTURE_ALLOWED_UTC_KEYS:
                        if _parse_strict_utc_iso(raw_val) is None:
                            return False
                        continue
                    if key in _TEMPORAL_TS_KEYS or key.endswith("_utc"):
                        use_native = is_occurrence_row and key == "generated_at_utc"
                        if not _check_scalar_ts(raw_val, key, use_native_occ=use_native):
                            return False
                        continue
                    if key == "open_alert_age_sec":
                        age_dec = _opt_decimal(raw_val)
                        if age_dec is None or age_dec < ZERO_DECIMAL:
                            return False
                        continue
                if isinstance(raw_val, (Mapping, list, tuple)):
                    # Monotonic privilege lattice: ONLY document roots recognize embedded
                    # grand_market_ranking, tracks maps, and occurrence collection lists!
                    child_in_doc = (
                        in_document_ctx
                        and depth == 0
                        and obj.get("schema_version") != "tier0.grand-market-ranking.v1"
                        and isinstance(key, str)
                        and key == "grand_market_ranking"
                        and isinstance(raw_val, Mapping)
                    )
                    child_in_tracks = (
                        in_document_ctx
                        and isinstance(key, str)
                        and key == "tracks"
                        and isinstance(raw_val, Mapping)
                    )
                    child_is_occ_list = isinstance(raw_val, (list, tuple)) and (
                        in_tracks_map
                        or (
                            in_document_ctx
                            and isinstance(key, str)
                            and key in _OCCURRENCE_COLLECTION_KEY_SET
                        )
                    )
                    if not _walk(
                        raw_val,
                        depth + 1,
                        in_document_ctx=child_in_doc,
                        is_occurrence_row=False,
                        is_occurrence_list=child_is_occ_list,
                        in_tracks_map=child_in_tracks,
                    ):
                        return False
            return True
        if isinstance(obj, (list, tuple)):
            for item in obj:
                if isinstance(item, Mapping):
                    if not _walk(
                        item,
                        depth + 1,
                        in_document_ctx=False,
                        is_occurrence_row=is_occurrence_list,
                    ):
                        return False
                elif isinstance(item, (list, tuple)) and not _walk(
                    item, depth + 1, in_document_ctx=False
                ):
                    return False
            return True
        return True

    return _walk(doc, 0, in_document_ctx=allow_occurrence_context)


def _open_alert_matches_watched(
    open_info: Mapping[str, Any], w_alert: WatchedSqliteAlertV1
) -> bool:
    """Return True only when open_info explicitly and consistently matches w_alert identity."""
    if "symbol" in open_info and open_info.get("symbol") is not None:
        raw_sym = open_info.get("symbol")
        if not isinstance(raw_sym, str) or raw_sym.strip().upper() != w_alert.symbol:
            return False

    ident_matched = False
    for ident_key in ("watched_alert_identity", "identity"):
        if ident_key in open_info and open_info.get(ident_key) is not None:
            raw_ident = open_info.get(ident_key)
            if not isinstance(raw_ident, str) or raw_ident.strip() != w_alert.identity:
                return False
            ident_matched = True

    raw_seq = open_info.get("watched_seq")
    seq_matched = False
    if raw_seq is not None:
        if isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq != w_alert.seq:
            return False
        seq_matched = True

    raw_scan_id = open_info.get("scan_id")
    scan_matched = False
    if raw_scan_id is not None:
        if (
            not isinstance(raw_scan_id, str)
            or not w_alert.scan_id
            or raw_scan_id.strip() != w_alert.scan_id
        ):
            return False
        scan_matched = True

    for attr in ("feed", "pool", "stage"):
        if attr in open_info and open_info.get(attr) is not None:
            raw_attr = open_info.get(attr)
            expected_attr = getattr(w_alert, attr)
            if (
                not isinstance(raw_attr, str)
                or expected_attr is None
                or raw_attr.strip() != expected_attr
            ):
                return False

    w_dt = _parse_strict_utc_iso(w_alert.emitted_utc)
    ts_matched = False
    for ts_key in ("alert_ts_utc", "emitted_utc"):
        if ts_key in open_info and open_info.get(ts_key) is not None:
            open_dt = _parse_strict_utc_iso(open_info.get(ts_key))
            if open_dt is None or w_dt is None or open_dt != w_dt:
                return False
            ts_matched = True

    return ident_matched or seq_matched or (scan_matched and ts_matched)


def build_after_alert_performance_live_rank_manifest(
    *,
    ranking_doc: Mapping[str, Any],
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    mature_outcomes: Sequence[SipForwardOutcome] = (),
    watched_alerts: Sequence[WatchedSqliteAlertV1] = (),
    open_alerts_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    latest_prices: Mapping[str, Decimal | float | str] | None = None,
    xs_telemetry_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    vpin_by_symbol: Mapping[str, float] | None = None,
    mode: PreGateMode = "prospective_paper",
    now_utc: datetime | None = None,
    expected_code_digest: str | None = None,
    observed_clock: Mapping[str, Any] | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
) -> AfterAlertPerformanceLiveRankManifestV1:
    """Build the unified manifest joining live rank, open-alert MTM, and mature scorecard."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)

    # P1-4 + R24: Resolve effective observer clock (explicit OR auto-captured) BEFORE temporal
    # validation so auto-captured clocks face the exact same strict allow_occurrence_context=False
    # mode-wall & <= as_of_utc check as explicit observer clocks!
    ranking_doc_map: Mapping[str, Any] = ranking_doc if isinstance(ranking_doc, Mapping) else {}
    eff_clock = observed_clock
    if eff_clock is None and isinstance(ranking_doc_map.get("scan_clock_evidence"), Mapping):
        eff_clock = capture_observer_clock_evidence(wall_utc=now.isoformat())

    observer_temporally_ok = True
    if eff_clock is not None:
        if not isinstance(eff_clock, Mapping) or (
            eff_clock.get("wall_utc") is None and eff_clock.get("captured_at_utc") is None
        ):
            observer_temporally_ok = False
        else:
            # R8 #2 + R12 #4 + R24: Validate wall_utc, captured_at_utc, and all nested *_utc
            # strictly against zero-offset UTC, mode wall, and <= as_of_utc.
            observer_temporally_ok = _validate_doc_temporal_bounds(
                eff_clock, mode=mode, as_of_utc=now, allow_occurrence_context=False
            )
    ranking_temporally_ok = (
        observer_temporally_ok
        and _validate_doc_temporal_bounds(ranking_doc, mode=mode, as_of_utc=now)
        and _validate_doc_temporal_bounds(movers_doc, mode=mode, as_of_utc=now)
        and _validate_doc_temporal_bounds(standalone_ranking_doc, mode=mode, as_of_utc=now)
    )

    if ranking_temporally_ok:
        raw_gate = evaluate_shared_ranking_gate_unified(
            ranking_doc=ranking_doc,
            movers_doc=movers_doc,
            standalone_ranking_doc=standalone_ranking_doc,
            expected_code_digest=expected_code_digest,
            observed_clock=eff_clock,
            calibration_pin=calibration_pin,
            calibration_raw_bytes=calibration_raw_bytes,
            calibration_expected_sha256=calibration_expected_sha256,
        )
        gate_view = parse_shared_ranking_gate_result(raw_gate)
        gate_rows: Mapping[str, Mapping[str, Any]] = gate_view["rows_by_sym"]
        disarmed_set: set[str] = gate_view["disarmed_symbols"]
        source_available: bool = gate_view["source_available"]
        source_reason_out: str | None = gate_view["source_reason"]
        scan_id_out: str | None = gate_view["scan_id"]
        ranking_rows_map = (
            _extract_ranking_rows_map(ranking_doc_map) if isinstance(ranking_doc, Mapping) else {}
        )
        ranking_digest_out = (
            str(ranking_doc_map.get("scan_code_digest")).strip()
            if isinstance(ranking_doc_map.get("scan_code_digest"), str)
            and str(ranking_doc_map.get("scan_code_digest")).strip()
            else None
        )
        ranking_gen_out = (
            str(ranking_doc_map.get("generated_at_utc")).strip()
            if isinstance(ranking_doc_map.get("generated_at_utc"), str)
            and str(ranking_doc_map.get("generated_at_utc")).strip()
            else None
        )
    else:
        gate_rows = {}
        disarmed_set = set()
        source_available = False
        source_reason_out = "UNAVAILABLE_TEMPORAL_VIOLATION"
        scan_id_out = None
        ranking_rows_map = {}
        ranking_digest_out = None
        ranking_gen_out = None

    # Index PR #374 watched.sqlite3 latest causal alert per symbol (strictly emitted <= now)
    watched_by_sym: dict[str, WatchedSqliteAlertV1] = {}
    causal_watched_count = 0
    for w in watched_alerts:
        w_sym = w.symbol.strip().upper()
        if not w_sym:
            continue
        w_dt = _parse_strict_utc_iso(w.emitted_utc)
        if w_dt is None or w_dt > now:
            continue
        id_ok, effective_scan_id = _inspect_watched_identity(
            identity=w.identity,
            symbol=w_sym,
            feed=w.feed,
            pool=w.pool,
            stage=w.stage,
            scan_id=w.scan_id,
        )
        if not id_ok:
            continue
        if effective_scan_id is not None and (
            parse_canonical_scan_id(
                effective_scan_id,
                mode=mode,
                as_of_utc=now,
                context=f"watched_scan_id:{w_sym}",
            )
            is None
        ):
            continue
        try:
            assert_sip_timestamp_allowed(w_dt, mode=mode, context=f"watched:{w_sym}:{w.seq}")
        except ValueError:
            continue
        w_norm = (
            w
            if (w.symbol == w_sym and w.scan_id == effective_scan_id)
            else w.model_copy(update={"symbol": w_sym, "scan_id": effective_scan_id})
        )
        causal_watched_count += 1
        prev = watched_by_sym.get(w_sym)
        if prev is None or w_norm.seq > prev.seq:
            watched_by_sym[w_sym] = w_norm

    # Strictly filter rolling mature SipForwardOutcome records by mode, causality <= now, maturity
    mature_by_sym: dict[str, list[SipForwardOutcome]] = defaultdict(list)
    all_mature: list[SipForwardOutcome] = []
    for outcome in mature_outcomes:
        if not _outcome_is_mature_and_causal(outcome, mode=mode, as_of_utc=now):
            continue
        sym_key = outcome.symbol.strip().upper()
        mature_by_sym[sym_key].append(outcome)
        all_mature.append(outcome)

    open_map: dict[str, Mapping[str, Any]] = {}
    rejected_open_syms: set[str] = set()
    for k, v in (open_alerts_by_symbol or {}).items():
        norm_k = str(k).strip().upper()
        if not norm_k:
            continue
        if not isinstance(v, Mapping):
            rejected_open_syms.add(norm_k)
            continue
        if "symbol" in v and v.get("symbol") is not None:
            raw_v_sym = v.get("symbol")
            if not isinstance(raw_v_sym, str) or raw_v_sym.strip().upper() != norm_k:
                rejected_open_syms.add(norm_k)
                continue
        raw_open_sid = v.get("scan_id")
        if raw_open_sid is not None and (
            parse_canonical_scan_id(
                raw_open_sid, mode=mode, as_of_utc=now, context=f"open_alert_scan_id:{norm_k}"
            )
            is None
        ):
            rejected_open_syms.add(norm_k)
            continue
        raw_alert_ts = v.get("alert_ts_utc")
        raw_emit_ts = v.get("emitted_utc")
        # Require at least one valid timestamp; validate ALL supplied timestamps causally & by mode.
        present_raw = [t for t in (raw_alert_ts, raw_emit_ts) if t is not None]
        if not present_raw:
            rejected_open_syms.add(norm_k)
            continue
        valid_open = True
        for raw_t in present_raw:
            parsed_t = _parse_strict_utc_iso(raw_t)
            if parsed_t is None or parsed_t > now:
                valid_open = False
                break
            try:
                assert_sip_timestamp_allowed(parsed_t, mode=mode, context=f"open_alert:{norm_k}")
            except ValueError:
                valid_open = False
                break
        if valid_open:
            open_map[norm_k] = v
        else:
            rejected_open_syms.add(norm_k)
    price_map = {k.strip().upper(): _opt_decimal(v) for k, v in (latest_prices or {}).items()}
    xs_map = {k.strip().upper(): v for k, v in (xs_telemetry_by_symbol or {}).items()}
    vpin_map = {k.strip().upper(): _opt_finite_float(v) for k, v in (vpin_by_symbol or {}).items()}

    doc_cal_pin = (
        (
            str(
                ranking_doc_map.get("calibration_pin_sha256")
                or ranking_doc_map.get("calibration_pin")
                or (calibration_expected_sha256 or "")
            ).strip()
            or None
        )
        if ranking_temporally_ok
        else None
    )

    all_symbols = sorted(
        set(ranking_rows_map)
        | set(gate_rows)
        | set(watched_by_sym)
        | set(open_map)
        | set(mature_by_sym)
    )

    built_rows: list[AfterAlertLiveRankRowV1] = []
    for sym in all_symbols:
        r_row = ranking_rows_map.get(sym, {})
        g_row = gate_rows.get(sym)
        w_alert = None if sym in rejected_open_syms else watched_by_sym.get(sym)
        xs_row = xs_map.get(sym, {})
        raw_h128 = r_row.get("h128_detpregate")
        h128_proj: Mapping[str, Any] = raw_h128 if isinstance(raw_h128, Mapping) else {}

        is_disarmed = sym in disarmed_set or (
            bool(g_row.get("disarmed")) if isinstance(g_row, Mapping) else False
        )
        is_eligible = (
            source_available
            and isinstance(g_row, Mapping)
            and bool(g_row.get("eligible"))
            and not is_disarmed
        )
        raw_entry_auth = (
            g_row.get("entry_authorized_by_side") if isinstance(g_row, Mapping) else None
        )
        entry_auth: Mapping[str, Any] = (
            raw_entry_auth if isinstance(raw_entry_auth, Mapping) else {}
        )
        auth_long = source_available and bool(entry_auth.get("LONG", False)) and not is_disarmed
        auth_short = source_available and bool(entry_auth.get("SHORT", False)) and not is_disarmed

        open_info = open_map.get(sym)
        open_matches_watched = (
            isinstance(open_info, Mapping)
            and w_alert is not None
            and _open_alert_matches_watched(open_info, w_alert)
        )
        # Preserve original alert side independently of current ranking direction, and NEVER borrow
        # an unrelated older watched alert's side for a distinct side-less open alert.
        alert_side: AlertSide | None = None
        if isinstance(open_info, Mapping):
            if open_info.get("side") or open_info.get("direction"):
                alert_side = _normalize_side_optional(
                    open_info.get("side") or open_info.get("direction")
                )
            elif open_matches_watched and w_alert is not None and w_alert.side is not None:
                alert_side = w_alert.side
        elif w_alert is not None and w_alert.side is not None:
            alert_side = w_alert.side

        rank_side = _normalize_side(
            r_row.get("side") or (alert_side or "LONG"),
            default=alert_side or "LONG",
        )

        mtf_ratio, mtf_five = _extract_mtf_ratio(r_row, g_row)

        # Open alert MTM return using original alert side (never flipped by newer rank direction)
        open_ts_raw = (
            open_info.get("alert_ts_utc") or open_info.get("emitted_utc")
            if isinstance(open_info, Mapping)
            else (w_alert.emitted_utc if w_alert is not None else None)
        )
        open_entry_px = _opt_decimal(
            open_info.get("entry_price")
            if isinstance(open_info, Mapping)
            else (w_alert.entry_price if w_alert is not None else None)
        )
        if open_entry_px is not None and open_entry_px <= ZERO_DECIMAL:
            open_entry_px = None
        latest_px = price_map.get(sym) or _opt_decimal(
            r_row.get("last_price") or r_row.get("price")
        )
        if latest_px is not None and latest_px <= ZERO_DECIMAL:
            latest_px = None

        has_open = (open_info is not None) or (w_alert is not None and open_entry_px is not None)
        # R9 #7: Require an independently established original alert side before computing MTM
        # (never inherit the current ranking direction when the open alert omitted side).
        eff_open_side: AlertSide | None = alert_side if has_open else None
        open_mtm_bps: Decimal | None = None
        if has_open and open_entry_px is not None and latest_px is not None and eff_open_side:
            open_mtm_bps = compute_exact_decimal_return_bps(
                open_entry_px, latest_px, side=eff_open_side
            )
        open_age_sec: Decimal | None = None
        open_dt = _parse_strict_utc_iso(open_ts_raw)
        if has_open and open_dt is not None:
            delta = now - open_dt
            us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
            open_age_sec = max(ZERO_DECIMAL, Decimal(us) / Decimal(1_000_000))

        # Mature after-alert scorecard (strictly finalized counterfactual outcomes)
        sym_mature = mature_by_sym.get(sym, [])
        sym_net_returns = [o.counterfactual_net_return_bps for o in sym_mature]
        sym_survival = [o.rule612_survival for o in sym_mature if o.rule612_survival is not None]
        sym_survival_rate = (
            Decimal(sum(1 for s in sym_survival if s)) / Decimal(len(sym_survival))
            if sym_survival
            else None
        )
        sym_mfe = _mean_decimal([o.mfe_bps for o in sym_mature])
        sym_mae = _mean_decimal([o.mae_bps for o in sym_mature])
        sym_net_exp = _mean_decimal(sym_net_returns)
        sym_pf = compute_decimal_profit_factor(sym_net_returns)
        sym_tca = _mean_decimal([o.tca_shortfall_bps for o in sym_mature])
        sym_hl = _median_decimal([o.alpha_half_life_sec for o in sym_mature])
        verdict = _determine_compounding_verdict(
            disarmed=is_disarmed,
            mature_count=len(sym_mature),
            net_expectancy_bps=sym_net_exp,
            profit_factor=sym_pf,
            rule612_survival=sym_survival_rate,
        )

        det_verdict = (
            str(h128_proj.get("pregate_verdict"))
            if h128_proj.get("pregate_verdict") is not None
            else (
                str(xs_row.get("det_pregate_verdict"))
                if xs_row.get("det_pregate_verdict")
                else None
            )
        )
        det_passed = bool(
            h128_proj.get("pregate_passed")
            if "pregate_passed" in h128_proj
            else xs_row.get("det_pregate_passed", False)
        )

        raw_grand_rank = r_row.get("grand_rank")
        grand_rank = (
            int(raw_grand_rank)
            if isinstance(raw_grand_rank, int) and not isinstance(raw_grand_rank, bool)
            else None
        )

        matched_w_alert: WatchedSqliteAlertV1 | None = (
            w_alert
            if (w_alert is not None and (open_info is None or open_matches_watched))
            else None
        )
        built_rows.append(
            AfterAlertLiveRankRowV1(
                symbol=sym,
                watched_alert_identity=(
                    matched_w_alert.identity if matched_w_alert is not None else None
                ),
                watched_seq=matched_w_alert.seq if matched_w_alert is not None else None,
                case_id=(
                    str(open_info.get("case_id"))
                    if isinstance(open_info, Mapping) and open_info.get("case_id")
                    else (sym_mature[-1].case_id if sym_mature else None)
                ),
                scan_id=(
                    (
                        str(open_info.get("scan_id"))
                        if isinstance(open_info, Mapping) and open_info.get("scan_id")
                        else (matched_w_alert.scan_id if matched_w_alert is not None else None)
                    )
                    or scan_id_out
                ),
                feed=(
                    str(open_info.get("feed"))
                    if isinstance(open_info, Mapping) and open_info.get("feed")
                    else (matched_w_alert.feed if matched_w_alert is not None else None)
                ),
                pool=(
                    str(open_info.get("pool"))
                    if isinstance(open_info, Mapping) and open_info.get("pool")
                    else (matched_w_alert.pool if matched_w_alert is not None else None)
                ),
                stage=(
                    str(open_info.get("stage"))
                    if isinstance(open_info, Mapping) and open_info.get("stage")
                    else (matched_w_alert.stage if matched_w_alert is not None else None)
                ),
                side=rank_side,
                grand_rank=grand_rank,
                grand_rank_score=_opt_finite_float(r_row.get("grand_rank_score")),
                xs_pct_rank_1m=_opt_finite_float(
                    xs_row.get("xs_pct_rank_1m")
                    if "xs_pct_rank_1m" in xs_row
                    else h128_proj.get("xs_pct_rank_1m")
                ),
                xs_rank_jump_3m=_opt_finite_float(
                    xs_row.get("xs_rank_jump_3m")
                    if "xs_rank_jump_3m" in xs_row
                    else h128_proj.get("xs_rank_jump_3m")
                ),
                h128_advisory_band=(
                    str(h128_proj.get("advisory_band"))
                    if h128_proj.get("advisory_band") is not None
                    else (
                        str(xs_row.get("h128_advisory_band"))
                        if xs_row.get("h128_advisory_band") is not None
                        else None
                    )
                ),
                mtf_alignment_ratio=mtf_ratio,
                mtf_five_of_five=mtf_five,
                calibration_pin=(str(r_row.get("calibration_pin") or "").strip() or doc_cal_pin),
                det_pregate_verdict=det_verdict,
                det_pregate_passed=det_passed,
                vpin=(
                    vpin_map.get(sym) if sym in vpin_map else _opt_finite_float(r_row.get("vpin"))
                ),
                shared_gate_eligible=is_eligible,
                shared_gate_disarmed=is_disarmed,
                shared_gate_entry_authorized_long=auth_long,
                shared_gate_entry_authorized_short=auth_short,
                has_open_alert=has_open,
                open_alert_side=eff_open_side,
                open_alert_ts_utc=open_dt.isoformat()
                if (has_open and open_dt is not None)
                else None,
                open_alert_entry_price=open_entry_px if has_open else None,
                latest_price=latest_px,
                open_alert_mtm_bps=open_mtm_bps,
                open_alert_age_sec=open_age_sec,
                mature_alert_count=len(sym_mature),
                mfe_bps=sym_mfe,
                mae_bps=sym_mae,
                net_expectancy_bps=sym_net_exp,
                profit_factor=sym_pf,
                rule612_survival=sym_survival_rate,
                tca_shortfall_bps=sym_tca,
                alpha_half_life_sec=sym_hl,
                compounding_verdict=verdict,
            )
        )

    built_rows.sort(
        key=lambda r: (
            0 if r.shared_gate_eligible else 1,
            1 if r.shared_gate_disarmed else 0,
            -(r.grand_rank_score if r.grand_rank_score is not None else -1e9),
            r.grand_rank if r.grand_rank is not None else 10**9,
            r.symbol,
        )
    )

    all_net_returns = [o.counterfactual_net_return_bps for o in all_mature]
    all_surv = [o.rule612_survival for o in all_mature if o.rule612_survival is not None]
    agg_surv = Decimal(sum(1 for s in all_surv if s)) / Decimal(len(all_surv)) if all_surv else None
    agg_net_exp = _mean_decimal(all_net_returns)
    agg_pf = compute_decimal_profit_factor(all_net_returns)
    agg_verdict = _determine_compounding_verdict(
        disarmed=False,
        mature_count=len(all_mature),
        net_expectancy_bps=agg_net_exp,
        profit_factor=agg_pf,
        rule612_survival=agg_surv,
    )

    summary = AfterAlertLiveRankSummaryV1(
        rows_total=len(built_rows),
        eligible_count=sum(1 for r in built_rows if r.shared_gate_eligible),
        disarmed_count=sum(1 for r in built_rows if r.shared_gate_disarmed),
        mtf_five_of_five_count=sum(1 for r in built_rows if r.mtf_five_of_five),
        open_alert_count=sum(1 for r in built_rows if r.has_open_alert),
        mature_alert_total=len(all_mature),
        mean_mfe_bps=_mean_decimal([o.mfe_bps for o in all_mature]),
        mean_mae_bps=_mean_decimal([o.mae_bps for o in all_mature]),
        net_expectancy_bps=agg_net_exp,
        profit_factor=agg_pf,
        rule612_survival=agg_surv,
        mean_tca_shortfall_bps=_mean_decimal([o.tca_shortfall_bps for o in all_mature]),
        median_alpha_half_life_sec=_median_decimal([o.alpha_half_life_sec for o in all_mature]),
        compounding_verdict=agg_verdict,
    )

    return AfterAlertPerformanceLiveRankManifestV1(
        generated_at_utc=now.isoformat(),
        mode=mode,
        scan_id=scan_id_out,
        ranking_gate_source_available=source_available,
        ranking_gate_source_reason=source_reason_out,
        ranking_gate_disarmed_count=len(disarmed_set),
        ranking_scan_code_digest=ranking_digest_out,
        ranking_generated_at_utc=ranking_gen_out,
        calibration_pin=doc_cal_pin,
        watched_sqlite_rows_bridged=causal_watched_count,
        rows=tuple(built_rows),
        summary=summary,
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _rows_to_polars_df(rows: Sequence[AfterAlertLiveRankRowV1]) -> pl.DataFrame:
    schema: dict[str, Any] = {
        "symbol": pl.String,
        "watched_alert_identity": pl.String,
        "watched_seq": pl.Int64,
        "case_id": pl.String,
        "scan_id": pl.String,
        "feed": pl.String,
        "pool": pl.String,
        "stage": pl.String,
        "side": pl.String,
        "grand_rank": pl.Int64,
        "grand_rank_score": pl.Float64,
        "xs_pct_rank_1m": pl.Float64,
        "xs_rank_jump_3m": pl.Float64,
        "h128_advisory_band": pl.String,
        "mtf_alignment_ratio": pl.String,
        "mtf_five_of_five": pl.Boolean,
        "calibration_pin": pl.String,
        "det_pregate_verdict": pl.String,
        "det_pregate_passed": pl.Boolean,
        "vpin": pl.Float64,
        "shared_gate_eligible": pl.Boolean,
        "shared_gate_disarmed": pl.Boolean,
        "shared_gate_entry_authorized_long": pl.Boolean,
        "shared_gate_entry_authorized_short": pl.Boolean,
        "has_open_alert": pl.Boolean,
        "open_alert_side": pl.String,
        "open_alert_ts_utc": pl.String,
        "open_alert_entry_price": pl.String,
        "latest_price": pl.String,
        "open_alert_mtm_bps": pl.String,
        "open_alert_age_sec": pl.String,
        "mature_alert_count": pl.Int64,
        "mfe_bps": pl.String,
        "mae_bps": pl.String,
        "net_expectancy_bps": pl.String,
        "profit_factor": pl.String,
        "rule612_survival": pl.String,
        "tca_shortfall_bps": pl.String,
        "alpha_half_life_sec": pl.String,
        "compounding_verdict": pl.String,
        "paper_only": pl.Boolean,
        "live_execution_enabled": pl.Boolean,
        "order_eligible": pl.Boolean,
    }
    records = [r.model_dump(mode="json") for r in rows]
    return pl.DataFrame(records, schema=schema) if records else pl.DataFrame(schema=schema)


def write_after_alert_performance_live_rank_manifest(
    manifest: AfterAlertPerformanceLiveRankManifestV1,
    *,
    manifest_dir: Path,
    ducklake_dir: Path | None = None,
    force_duckdb_fallback: bool = False,
) -> tuple[AfterAlertPerformanceLiveRankManifestV1, Path, Path, dict[str, Any]]:
    """Commit ACID DuckLake 1.1 snapshot and atomically write Parquet + SHA-pinned JSON."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = ducklake_dir or (manifest_dir / "ducklake_after_alert_ledger")
    ledger = DuckLakeSnapshotLedger(dl_dir, force_fallback=force_duckdb_fallback)

    dumped_rows = [r.model_dump(mode="json") for r in manifest.rows]
    batch_digest = hashlib.sha256(
        json.dumps(
            {"generated_at_utc": manifest.generated_at_utc, "rows": dumped_rows},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    batch_id = f"after_alert_live_rank_{batch_digest}"

    dl_receipt = ledger.record_alert_live_rank_snapshot(
        snapshot_batch_id=batch_id,
        generated_at_utc=manifest.generated_at_utc,
        mode=manifest.mode,
        rows=dumped_rows,
    )

    json_path = manifest_dir / AFTER_ALERT_MANIFEST_FILENAME

    # R9 #10: Publish immutable, content-addressed Parquet FIRST, then atomically swap JSON pointer
    # LAST so an interrupted write can never overwrite the Parquet referenced by the prior JSON.
    df = _rows_to_polars_df(manifest.rows)
    fd, tmp_pq = tempfile.mkstemp(
        prefix=".after_alert_live_rank.", suffix=".parquet.tmp", dir=str(manifest_dir)
    )
    os.close(fd)
    tmp_pq_path = Path(tmp_pq)
    try:
        df.write_parquet(tmp_pq_path)
        with tmp_pq_path.open("rb") as fh:
            pq_bytes = fh.read()
            os.fsync(fh.fileno())
        pq_sha256 = hashlib.sha256(pq_bytes).hexdigest()
        parquet_stem = Path(AFTER_ALERT_PARQUET_FILENAME).stem
        parquet_path = manifest_dir / f"{parquet_stem}.{pq_sha256[:16]}.parquet"
        if not parquet_path.exists():
            os.replace(tmp_pq_path, parquet_path)
        else:
            existing_sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
            if existing_sha256 != pq_sha256:
                raise RuntimeError(
                    f"Content-addressed Parquet integrity mismatch at {parquet_path.name}: "
                    f"existing sha256={existing_sha256} != computed sha256={pq_sha256}"
                )
            tmp_pq_path.unlink(missing_ok=True)
    except Exception:
        tmp_pq_path.unlink(missing_ok=True)
        raise

    stamped = manifest.model_copy(
        update={
            "ducklake_snapshot_version": int(dl_receipt["snapshot_version"]),
            "ducklake_format_version": dl_receipt.get("ducklake_format_version"),
            "ducklake_backend": dl_receipt["backend"],
            "parquet_filename": parquet_path.name,
            "parquet_sha256": pq_sha256,
        }
    )

    json_bytes = (
        json.dumps(stamped.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(json_path, json_bytes)

    return stamped, json_path, parquet_path, dl_receipt


__all__ = [
    "AFTER_ALERT_LIVE_RANK_SCHEMA",
    "AFTER_ALERT_MANIFEST_FILENAME",
    "AFTER_ALERT_PARQUET_FILENAME",
    "AfterAlertLiveRankRowV1",
    "AfterAlertLiveRankSummaryV1",
    "AfterAlertPerformanceLiveRankManifestV1",
    "CompoundingVerdict",
    "MATURE_EXIT_REASONS",
    "VALKEY_AFTER_ALERT_RANK_CHANNEL",
    "WatchedSqliteAlertV1",
    "build_after_alert_performance_live_rank_manifest",
    "load_watched_sqlite_alerts",
    "parse_shared_ranking_gate_result",
    "write_after_alert_performance_live_rank_manifest",
]
