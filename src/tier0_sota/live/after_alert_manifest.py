"""Shared ranking gate and timestamp validation for paper and radar."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Final, Literal

from tier0_sota.live.alert_pregate import PreGateMode
from tier0_sota.live.ranking_contract import (
    GRAND_RANKING_ROW_COLLECTION_KEYS,
    MALFORMED_SYMBOL_IDENTITY,
    RANKING_STATUS_CURRENT,
    SCAN_ROW_COLLECTION_KEYS,
    build_scan_id,
    evaluate_shared_ranking_gate,
    resolve_canonical_symbol_identity,
)
from tier0_sota.live.ranking_contract import (
    _parse_utc_instant as _rc_parse_utc_instant,
)
from tier0_sota.live.sip_outcome_grader import (
    assert_sip_timestamp_allowed,
)

ZERO_DECIMAL: Final[Decimal] = Decimal("0")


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
    """Centralized shared-gate evaluator used by radar and paper_farm.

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


def _opt_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val))
    except Exception:
        return None
    return dec if dec.is_finite() else None


_STRICT_ISO_INSTANT_RE: Final[re.Pattern[str]] = re.compile(
    r"^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(Z|[+-][0-9]{2}:[0-9]{2})$"
)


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
    paper_invalid_fields: list[str] | None = None,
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
        if paper_invalid_fields is not None and isinstance(raw_val, str):
            # A paper row may use an explicit exchange offset or nanosecond precision.
            match = re.fullmatch(
                r"\d{4}-\d\d-\d\d[Tt ]\d\d:\d\d:\d\d(?:[.,](\d+))?(?:[Zz]|[+-]\d\d:?[0-5]\d)",
                raw_val,
            )
            if match:
                try:
                    instant = datetime.fromisoformat(raw_val.upper()).astimezone(UTC)
                    if (match[1] or "")[6:].strip("0"):
                        instant += timedelta(microseconds=1)
                    return instant <= as_of_utc
                except (ValueError, OverflowError):
                    return False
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
                            if paper_invalid_fields is None:
                                return False
                            paper_invalid_fields.append(f"{key}.{sub_k}")
                    continue
                if isinstance(key, str) and raw_val is not None:
                    if key in _FUTURE_ALLOWED_UTC_KEYS:
                        if _parse_strict_utc_iso(raw_val) is None:
                            return False
                        continue
                    if key in _TEMPORAL_TS_KEYS or key.endswith("_utc"):
                        use_native = is_occurrence_row and key == "generated_at_utc"
                        if not _check_scalar_ts(raw_val, key, use_native_occ=use_native):
                            if paper_invalid_fields is None:
                                return False
                            paper_invalid_fields.append(key)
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
