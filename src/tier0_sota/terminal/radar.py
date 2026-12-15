"""Linked RVOL + Point-in-Time Catalyst Radar & 10,000-row Perspective benchmark (Item 629A).

Strictly read-only; exposes time-of-day session RVOL references, PIT catalyst provenance
(``catalyst_knowable_at`` <= ``asof_utc``), deterministic disarmer status, and 5-TF
finality summaries ready for Perspective 5.11.0 client/viewer-datagrid rendering.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from tier0_sota.live.after_alert_manifest import (
    _parse_strict_utc_iso,
    _validate_doc_temporal_bounds,
    evaluate_shared_ranking_gate_unified,
    parse_shared_ranking_gate_result,
)
from tier0_sota.live.alert_pregate import (
    H128_DETPREGATE_PROJECTION_SCHEMA,
    H128DetPreGateRowProjectionV1,
    H128DetPreGateSummaryV1,
    evaluate_nms_cross_section_h128_pregate,
)
from tier0_sota.live.ranking_contract import (
    capture_observer_clock_evidence,
)
from tier0_sota.live.xs_ranker import H128_ORIENTATION
from tier0_sota.terminal.manifest import (
    TerminalManifestV1,
    extract_canonical_ranking_rows,
    parse_utc_instant_strict,
    resolve_terminal_manifest_dir,
)

_NY_TZ = ZoneInfo("America/New_York")


def _classify_session_and_tod(asof_utc: str) -> tuple[str, str]:
    try:
        dt = datetime.fromisoformat(asof_utc.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
    except ValueError:
        dt = datetime.now(UTC)
    ny = dt.astimezone(_NY_TZ)
    mins = ny.hour * 60 + ny.minute
    bucket_min = (ny.minute // 15) * 15
    tod_bucket = f"{ny.hour:02d}:{bucket_min:02d}_ET"
    if 240 <= mins < 570:
        return "PRE_MARKET", tod_bucket
    if 570 <= mins < 960:
        return "RTH", tod_bucket
    if 960 <= mins < 1200:
        return "AFTER_HOURS", tod_bucket
    return "OVERNIGHT", tod_bucket


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return None


def _safe_float(raw: Any, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _ns_to_utc_iso(raw_ns: Any) -> str | None:
    if isinstance(raw_ns, bool) or not isinstance(raw_ns, (int, float)):
        return None
    val = float(raw_ns)
    if not math.isfinite(val) or val <= 0.0:
        return None
    sec = val / 1_000_000_000.0 if val >= 1e15 else val
    try:
        return datetime.fromtimestamp(sec, tz=UTC).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _extract_catalyst_map(
    *,
    cat_doc: Mapping[str, Any] | None,
    explicit_events: Sequence[Mapping[str, Any]] | None,
    asof_utc: str,
) -> dict[str, dict[str, Any]]:
    """Index PIT catalyst events (<= asof_utc) from events/openbb_rows/lwc_markers."""
    asof_dt = parse_utc_instant_strict(asof_utc)
    cat_by_sym: dict[str, dict[str, Any]] = {}

    def _is_knowable(knowable_iso: str | None) -> bool:
        if not knowable_iso:
            return True
        if asof_dt is not None:
            k_dt = parse_utc_instant_strict(knowable_iso)
            if k_dt is not None:
                return k_dt <= asof_dt
        return knowable_iso <= asof_utc

    def _record(
        sym: str,
        *,
        cat_type: str,
        headline: str,
        knowable: str | None,
        source: str,
        overwrite: bool = True,
    ) -> None:
        if not sym or (not overwrite and sym in cat_by_sym):
            return
        if not _is_knowable(knowable):
            return
        cat_by_sym[sym] = {
            "catalyst_type": cat_type or "CATALYST",
            "catalyst_headline": headline,
            "catalyst_knowable_at": knowable or None,
            "catalyst_source": source,
        }

    # 1. Explicit events or cat_doc["events"]
    events_src: list[Mapping[str, Any]] = list(explicit_events or ())
    if not events_src and isinstance(cat_doc, Mapping) and isinstance(cat_doc.get("events"), list):
        events_src = [e for e in cat_doc["events"] if isinstance(e, Mapping)]
    for ev in events_src:
        sym = str(ev.get("symbol") or "").strip().upper()
        knowable = str(
            ev.get("knowable_at_utc") or ev.get("published_at_utc") or ev.get("event_utc") or ""
        ).strip() or _ns_to_utc_iso(ev.get("known_at_ns"))
        _record(
            sym,
            cat_type=str(ev.get("event_type") or ev.get("catalyst_type") or "CATALYST"),
            headline=str(ev.get("title") or ev.get("headline") or ""),
            knowable=knowable,
            source=str(ev.get("source") or "local_pit_catalyst_manifest"),
            overwrite=True,
        )

    # 2. cat_doc["openbb_rows"] (real finos_catalyst_schedule.json schema)
    if (
        not explicit_events
        and isinstance(cat_doc, Mapping)
        and isinstance(cat_doc.get("openbb_rows"), list)
    ):
        for ev in cat_doc["openbb_rows"]:
            if not isinstance(ev, Mapping):
                continue
            sym = str(ev.get("symbol") or "").strip().upper()
            knowable = (
                _ns_to_utc_iso(ev.get("known_at_ns"))
                or str(ev.get("knowable_at_utc") or ev.get("scheduled_date_utc") or "").strip()
            )
            _record(
                sym,
                cat_type=str(ev.get("category") or ev.get("sub_type") or "CATALYST"),
                headline=str(ev.get("title") or ev.get("sub_type") or ""),
                knowable=knowable or None,
                source=str(ev.get("citation_id") or "finos_catalyst_schedule:openbb_rows"),
                overwrite=False,
            )

    # 3. cat_doc["lwc_markers"] (fallback LWC chart marker entries)
    if (
        not explicit_events
        and isinstance(cat_doc, Mapping)
        and isinstance(cat_doc.get("lwc_markers"), list)
    ):
        for mk in cat_doc["lwc_markers"]:
            if not isinstance(mk, Mapping):
                continue
            raw_text = str(mk.get("text") or "").strip()
            sym = str(mk.get("symbol") or "").strip().upper()
            if not sym and ":" in raw_text:
                sym = raw_text.split(":", 1)[0].strip().upper()
            knowable = _ns_to_utc_iso(mk.get("time"))
            _record(
                sym,
                cat_type=str(mk.get("category") or "CATALYST"),
                headline=raw_text,
                knowable=knowable,
                source="finos_catalyst_schedule:lwc_markers",
                overwrite=False,
            )

    return cat_by_sym


def _extract_doc_identity(
    doc: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(decision_scan_utc, scan_id, generated_at_utc, scan_code_digest)``."""
    decision_scan_utc: str | None = None
    for k in ("as_of_utc", "asof_utc", "generated_at_utc", "scan_utc", "published_at_utc"):
        if doc.get(k):
            decision_scan_utc = str(doc[k]).strip()
            break
    gen_ts = str(doc.get("generated_at_utc") or "").strip() or None
    digest = str(doc.get("scan_code_digest") or "").strip() or None
    scan_id: str | None = None
    if doc.get("scan_id"):
        scan_id = str(doc["scan_id"]).strip()
    elif gen_ts and digest:
        scan_id = f"{gen_ts}@{digest[:16]}"
    return decision_scan_utc, scan_id, gen_ts, digest


def _instants_equal(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    dt_a = parse_utc_instant_strict(a)
    dt_b = parse_utc_instant_strict(b)
    if dt_a is not None and dt_b is not None:
        return dt_a == dt_b
    return a.strip() == b.strip()


def _load_movers_telemetry_index(
    mdir: Path,
    *,
    expected_generated_at_utc: str | None = None,
    expected_scan_code_digest: str | None = None,
) -> dict[str, Mapping[str, Any]]:
    """Index movers telemetry only on exact (generated_at_utc, scan_code_digest) match."""
    if not expected_generated_at_utc or not expected_scan_code_digest:
        return {}
    doc = _load_json(mdir / "live_whole_market_movers_manifest.json")
    if not isinstance(doc, Mapping):
        return {}
    doc_gen = str(doc.get("generated_at_utc") or "").strip()
    doc_digest = str(doc.get("scan_code_digest") or "").strip()
    if not doc_gen or not doc_digest:
        return {}
    if not _instants_equal(doc_gen, expected_generated_at_utc):
        return {}
    if doc_digest != expected_scan_code_digest.strip():
        return {}
    by_sym: dict[str, Mapping[str, Any]] = {}
    for key in ("entries", "full_market_top_movers", "early_stage_ignition_movers"):
        seq = doc.get(key)
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                if isinstance(item, Mapping):
                    sym = str(item.get("symbol") or "").strip().upper()
                    if sym and sym not in by_sym:
                        by_sym[sym] = item
    return by_sym


def _strict_json_equal(left: Any, right: Any) -> bool:
    """Type-sensitive JSON equality: bool != int, while Python tuples equal JSON lists."""
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_strict_json_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if left.keys() != right.keys():
            return False
        return all(_strict_json_equal(left[k], right[k]) for k in left)
    if type(left) is not type(right):
        return False
    return bool(left == right)


def build_linked_radar_rows(
    *,
    manifest: TerminalManifestV1,
    manifest_dir: Path | None = None,
    ranking_manifest: Mapping[str, Any] | None = None,
    ranking_rows: Sequence[Mapping[str, Any]] | None = None,
    catalyst_events: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build linked RVOL + PIT catalyst radar rows aligned with ``manifest.generation_hash``."""
    mdir = resolve_terminal_manifest_dir(manifest_dir)
    session_name, tod_bucket = _classify_session_and_tod(manifest.asof_utc)

    # R2: Prefer caller-passed ranking snapshot; otherwise enforce exact scan_id/decision_scan_utc.
    rows_by_sym: dict[str, dict[str, Any]] = {}
    ranking_meta: dict[str, Any] = {
        "ranked_symbols_count": manifest.ranked_symbols_count,
        "disarmed_candidates_count": manifest.disarmed_candidates_count,
        "disarmed_symbols_count": manifest.disarmed_symbols_count,
        "disarmed_symbols_set": frozenset(),
        "ranked_disarmed_overlap": 0,
    }
    expected_gen_utc: str | None = None
    expected_digest: str | None = None

    def _doc_matches_manifest(doc: Mapping[str, Any]) -> bool:
        doc_scan_utc, doc_scan_id, _, _ = _extract_doc_identity(doc)
        if manifest.scan_id and doc_scan_id != manifest.scan_id:
            return False
        return not (
            manifest.decision_scan_utc
            and not _instants_equal(doc_scan_utc, manifest.decision_scan_utc)
        )

    def _embedded_ranking_is_malformed(wrapper: Mapping[str, Any] | None) -> bool:
        if not isinstance(wrapper, Mapping) or "grand_market_ranking" not in wrapper:
            return False
        raw_emb = wrapper.get("grand_market_ranking")
        if raw_emb is None:
            return False
        return (
            not isinstance(raw_emb, Mapping)
            or raw_emb.get("schema_version") != "tier0.grand-market-ranking.v1"
        )

    loaded_ranking_doc: Mapping[str, Any] | None = None
    caller_movers_wrapper: Mapping[str, Any] | None = None
    caller_wrapper_malformed = False
    # R19 #4 + R20 #3 + R21 #2/#3: Validate and unwrap caller-supplied ranking/movers wrapper
    # INDEPENDENTLY of `ranking_rows`, rejecting mismatched identities and malformed embedded docs!
    if ranking_manifest is not None and not isinstance(ranking_manifest, Mapping):
        caller_wrapper_malformed = True
    elif isinstance(ranking_manifest, Mapping) and _doc_matches_manifest(ranking_manifest):
        has_caller_emb = "grand_market_ranking" in ranking_manifest
        raw_caller_emb = ranking_manifest.get("grand_market_ranking")
        is_movers_wrapper = (
            ranking_manifest.get("schema_version") == "tier0.whole-market-movers.v2"
            or has_caller_emb
        )
        if _embedded_ranking_is_malformed(ranking_manifest):
            caller_wrapper_malformed = True
            caller_movers_wrapper = ranking_manifest
        elif isinstance(raw_caller_emb, Mapping):
            caller_movers_wrapper = ranking_manifest
            loaded_ranking_doc = raw_caller_emb
            _, _, expected_gen_utc, expected_digest = _extract_doc_identity(raw_caller_emb)
        else:
            if is_movers_wrapper:
                caller_movers_wrapper = ranking_manifest
            if not (ranking_rows and is_movers_wrapper):
                loaded_ranking_doc = ranking_manifest
                _, _, expected_gen_utc, expected_digest = _extract_doc_identity(ranking_manifest)
    elif isinstance(ranking_manifest, Mapping):
        # R21 #2: Reject identity-mismatched caller wrappers unconditionally.
        caller_wrapper_malformed = True

    if ranking_rows:
        rows_by_sym, ranking_meta = extract_canonical_ranking_rows({"rows": list(ranking_rows)})
    elif isinstance(loaded_ranking_doc, Mapping):
        rows_by_sym, ranking_meta = extract_canonical_ranking_rows(loaded_ranking_doc)
    elif ranking_manifest is None:
        for fname in (
            "grand_market_ranking_manifest.json",
            "live_whole_market_movers_manifest.json",
            "live_watchlist_manifest.json",
        ):
            doc = _load_json(mdir / fname)
            if isinstance(doc, Mapping):
                if not _doc_matches_manifest(doc):
                    continue
                # R8 #9: Unwrap movers wrapper to its embedded ranking BEFORE extracting rows
                # and equality/pairing checks so embedded-only scans match explicit ranking loads.
                emb_inner = doc.get("grand_market_ranking")
                target_doc = emb_inner if isinstance(emb_inner, Mapping) else doc
                extracted, meta = extract_canonical_ranking_rows(target_doc)
                if extracted or meta.get("disarmed_symbols_count", 0) > 0:
                    loaded_ranking_doc = target_doc
                    rows_by_sym = extracted
                    ranking_meta = meta
                    _, _, expected_gen_utc, expected_digest = _extract_doc_identity(target_doc)
                    break

    movers_telemetry = _load_movers_telemetry_index(
        mdir,
        expected_generated_at_utc=expected_gen_utc,
        expected_scan_code_digest=expected_digest,
    )
    cat_doc = None if catalyst_events else _load_json(mdir / "finos_catalyst_schedule.json")
    cat_by_sym = _extract_catalyst_map(
        cat_doc=cat_doc if isinstance(cat_doc, Mapping) else None,
        explicit_events=catalyst_events,
        asof_utc=manifest.asof_utc,
    )

    movers_path = mdir / "live_whole_market_movers_manifest.json"
    movers_file_exists = movers_path.exists() or movers_path.is_symlink()
    raw_movers_doc = _load_json(movers_path)
    # R20 #4 + R21 #1/#3: Distinguish missing movers files from malformed JSON / non-Mapping,
    # malformed embedded rankings, or identity-mismatched disk wrappers unconditionally!
    movers_on_disk: Mapping[str, Any] | None = (
        raw_movers_doc if isinstance(raw_movers_doc, Mapping) else None
    )
    movers_mismatched_on_disk = movers_on_disk is not None and not _doc_matches_manifest(
        movers_on_disk
    )
    movers_malformed_on_disk = (
        (movers_file_exists and not isinstance(raw_movers_doc, Mapping))
        or (raw_movers_doc is not None and not isinstance(raw_movers_doc, Mapping))
        or _embedded_ranking_is_malformed(movers_on_disk)
    )
    disk_movers_doc: Mapping[str, Any] | None = (
        movers_on_disk if movers_on_disk is not None and not movers_mismatched_on_disk else None
    )
    movers_wrapper_diverges = (
        caller_movers_wrapper is not None
        and movers_on_disk is not None
        and caller_movers_wrapper is not movers_on_disk
        and not _strict_json_equal(caller_movers_wrapper, movers_on_disk)
    )
    movers_for_gate: Mapping[str, Any] | None = (
        disk_movers_doc if disk_movers_doc is not None else caller_movers_wrapper
    )
    standalone_path = mdir / "grand_market_ranking_manifest.json"
    standalone_file_exists = standalone_path.exists() or standalone_path.is_symlink()
    raw_standalone_doc = _load_json(standalone_path)
    standalone_malformed_on_disk = (
        standalone_file_exists and not isinstance(raw_standalone_doc, Mapping)
    ) or (raw_standalone_doc is not None and not isinstance(raw_standalone_doc, Mapping))
    # Preserve any existing standalone file on disk (even if its scan identity disagrees!) so
    # a mismatched or malformed standalone file is ALWAYS caught as a pairing failure.
    standalone_on_disk: Mapping[str, Any] | None = (
        raw_standalone_doc if isinstance(raw_standalone_doc, Mapping) else None
    )
    embedded_from_movers = (
        movers_for_gate.get("grand_market_ranking")
        if isinstance(movers_for_gate, Mapping)
        and isinstance(movers_for_gate.get("grand_market_ranking"), Mapping)
        else None
    )
    is_synthetic_ranking_rows = False
    if isinstance(embedded_from_movers, Mapping):
        gate_ranking_doc: Mapping[str, Any] = embedded_from_movers
        if standalone_on_disk is not None:
            standalone_arg: Mapping[str, Any] | None = standalone_on_disk
        elif (
            isinstance(loaded_ranking_doc, Mapping)
            and loaded_ranking_doc is not embedded_from_movers
            and (
                caller_movers_wrapper is None
                or not _strict_json_equal(loaded_ranking_doc, embedded_from_movers)
            )
        ):
            standalone_arg = loaded_ranking_doc
        else:
            standalone_arg = None
    elif isinstance(loaded_ranking_doc, Mapping):
        gate_ranking_doc = loaded_ranking_doc
        standalone_arg = (
            standalone_on_disk
            if (standalone_on_disk is not None and standalone_on_disk is not loaded_ranking_doc)
            else None
        )
    elif ranking_rows:
        is_synthetic_ranking_rows = True
        # R21 #4: Preserve validated plain wrapper's scan instant & digest so restrictive
        # occurrence comparisons (including native UTC formats) bind to the wrapper's scan!
        synth_gate_doc: dict[str, Any] = {"rows": list(ranking_rows)}
        if isinstance(movers_for_gate, Mapping):
            if isinstance(movers_for_gate.get("generated_at_utc"), str):
                synth_gate_doc["generated_at_utc"] = movers_for_gate["generated_at_utc"]
            if isinstance(movers_for_gate.get("scan_code_digest"), str):
                synth_gate_doc["scan_code_digest"] = movers_for_gate["scan_code_digest"]
        gate_ranking_doc = synth_gate_doc
        standalone_arg = standalone_on_disk
    else:
        gate_ranking_doc = {}
        standalone_arg = None

    # Type-sensitive divergence check (bool != int) between caller snapshot and disk files.
    caller_diverges_from_disk = (
        movers_wrapper_diverges
        or (
            isinstance(loaded_ranking_doc, Mapping)
            and standalone_on_disk is not None
            and loaded_ranking_doc is not standalone_on_disk
            and not _strict_json_equal(loaded_ranking_doc, standalone_on_disk)
        )
        or (
            isinstance(loaded_ranking_doc, Mapping)
            and isinstance(embedded_from_movers, Mapping)
            and loaded_ranking_doc is not embedded_from_movers
            and not _strict_json_equal(loaded_ranking_doc, embedded_from_movers)
        )
    )
    radar_has_stamped_clock = isinstance(gate_ranking_doc.get("scan_clock_evidence"), Mapping)
    obs_clock = capture_observer_clock_evidence() if radar_has_stamped_clock else None
    radar_as_of = (
        _parse_strict_utc_iso(obs_clock.get("wall_utc")) if isinstance(obs_clock, Mapping) else None
    ) or datetime.now(UTC)
    radar_temporal_ok = (
        _validate_doc_temporal_bounds(gate_ranking_doc, mode=None, as_of_utc=radar_as_of)
        and _validate_doc_temporal_bounds(movers_for_gate, mode=None, as_of_utc=radar_as_of)
        and _validate_doc_temporal_bounds(caller_movers_wrapper, mode=None, as_of_utc=radar_as_of)
        and _validate_doc_temporal_bounds(standalone_arg, mode=None, as_of_utc=radar_as_of)
        and _validate_doc_temporal_bounds(
            loaded_ranking_doc if isinstance(loaded_ranking_doc, Mapping) else None,
            mode=None,
            as_of_utc=radar_as_of,
        )
        and (
            not ranking_rows
            or _validate_doc_temporal_bounds(
                {"rows": list(ranking_rows)}, mode=None, as_of_utc=radar_as_of
            )
        )
        and (
            obs_clock is None
            or _validate_doc_temporal_bounds(
                obs_clock, mode=None, as_of_utc=radar_as_of, allow_occurrence_context=False
            )
        )
    )
    raw_cal_pin = gate_ranking_doc.get("calibration_pin")
    cal_pin_arg: Mapping[str, Any] | None = (
        raw_cal_pin if isinstance(raw_cal_pin, Mapping) else None
    )
    raw_shared_gate = evaluate_shared_ranking_gate_unified(
        ranking_doc=gate_ranking_doc,
        movers_doc=movers_for_gate,
        standalone_ranking_doc=standalone_arg,
        extra_restrictive_rows=ranking_rows,
        observed_clock=obs_clock,
        calibration_pin=cal_pin_arg,
    )
    sg_view = parse_shared_ranking_gate_result(raw_shared_gate)
    shared_gate_rows: Mapping[str, Mapping[str, Any]] = sg_view["rows_by_sym"]
    shared_gate_disarmed: set[str] = sg_view["disarmed_symbols"]
    radar_gate_invalid = (
        caller_diverges_from_disk
        or standalone_malformed_on_disk
        or movers_malformed_on_disk
        or movers_mismatched_on_disk
        or caller_wrapper_malformed
        or _embedded_ranking_is_malformed(movers_for_gate)
        or bool(sg_view["structural_invalid"])
        or (
            not is_synthetic_ranking_rows
            and (
                sg_view["source_reason"] == "UNAVAILABLE_INVALID"
                or sg_view["ranking_status"] == "UNAVAILABLE_INVALID"
            )
        )
    )
    shared_gate_source_available: bool = (
        bool(sg_view["source_available"]) and not radar_gate_invalid and radar_temporal_ok
    )
    if radar_gate_invalid:
        shared_gate_effective_reason: str | None = "UNAVAILABLE_INVALID"
        shared_gate_effective_status = "UNAVAILABLE_INVALID"
    elif not radar_temporal_ok:
        shared_gate_effective_reason = "UNAVAILABLE_TEMPORAL_VIOLATION"
        shared_gate_effective_status = "UNAVAILABLE_TEMPORAL_VIOLATION"
    else:
        shared_gate_effective_reason = sg_view["source_reason"]
        shared_gate_effective_status = sg_view["ranking_status"]

    quarantined_syms = set(ranking_meta.get("disarmed_symbols_set") or ()) | shared_gate_disarmed
    ranking_is_current = manifest.ranking_status == "CURRENT"
    ordered_syms = sorted(set(manifest.symbol_focus_bus.available_symbols) | set(rows_by_sym))

    def _blocked_projection(
        symbol_name: str,
        reason: str,
        mode_val: Any = "prospective_paper",
    ) -> dict[str, Any]:
        eff_mode = (
            mode_val if mode_val in ("prewall_pit", "prospective_paper") else "prospective_paper"
        )
        return H128DetPreGateRowProjectionV1(
            symbol=symbol_name,
            cohort_size=0,
            cohort_valid=False,
            pregate_mode=eff_mode,
            pregate_passed=False,
            pregate_verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
            pregate_reason_codes=(reason,),
        ).model_dump(mode="json")

    def _summary_from_rows(
        rows_map: Mapping[str, Mapping[str, Any]],
        *,
        force_invalid: bool = False,
    ) -> dict[str, Any]:
        band_counts = {
            "CLIMAX_CHASE_EXHAUSTION": 0,
            "ANTICHASE_CAUTION": 0,
            "CROWDED_DAY_DEFER": 0,
            "DAEMON_5S_DEFER": 0,
            "CALM_NON_CHASED_ADMIT": 0,
        }
        for item in rows_map.values():
            b = item.get("h128_advisory_band")
            if isinstance(b, str) and b in band_counts:
                band_counts[b] += 1
        first_item = next(iter(rows_map.values()), None)
        eff_mode = (
            first_item["pregate_mode"]
            if isinstance(first_item, Mapping)
            and first_item.get("pregate_mode") in ("prewall_pit", "prospective_paper")
            else "prospective_paper"
        )
        passed_cnt = (
            0
            if force_invalid
            else sum(1 for item in rows_map.values() if item.get("pregate_passed") is True)
        )
        blocked_cnt = len(rows_map) - passed_cnt
        any_cohort_valid = any(item.get("cohort_valid") is True for item in rows_map.values())
        return H128DetPreGateSummaryV1(
            pregate_mode=eff_mode,
            cohort_size=0
            if force_invalid or not isinstance(first_item, Mapping)
            else int(first_item["cohort_size"]),
            cohort_valid=False
            if force_invalid or not isinstance(first_item, Mapping)
            else any_cohort_valid,
            evaluated_count=len(rows_map),
            pregate_passed_count=passed_cnt,
            pregate_blocked_count=blocked_cnt,
            climax_exhaustion_count=band_counts["CLIMAX_CHASE_EXHAUSTION"],
            antichase_caution_count=band_counts["ANTICHASE_CAUTION"],
            crowded_day_defer_count=band_counts["CROWDED_DAY_DEFER"],
            daemon_5s_defer_count=band_counts["DAEMON_5S_DEFER"],
            calm_admit_count=band_counts["CALM_NON_CHASED_ADMIT"],
        ).model_dump(mode="json")

    precomputed_h128: dict[str, dict[str, Any]] = {}
    has_any_precomputed_field = False
    malformed_precomputed = False
    for sym, r in rows_by_sym.items():
        if "h128_detpregate" in r and r.get("h128_detpregate") is not None:
            has_any_precomputed_field = True
            raw_h128 = r.get("h128_detpregate")
            if not isinstance(raw_h128, Mapping):
                malformed_precomputed = True
                precomputed_h128[sym] = _blocked_projection(
                    sym, "MALFORMED_H128_PREGATE_PROJECTION"
                )
                continue
            try:
                validated = H128DetPreGateRowProjectionV1.model_validate(raw_h128).model_dump(
                    mode="json"
                )
            except (ValidationError, TypeError, ValueError):
                malformed_precomputed = True
                precomputed_h128[sym] = _blocked_projection(
                    sym, "MALFORMED_H128_PREGATE_PROJECTION"
                )
                continue
            if validated["symbol"] != sym:
                malformed_precomputed = True
                precomputed_h128[sym] = _blocked_projection(
                    sym, "H128_PREGATE_SYMBOL_MISMATCH", validated["pregate_mode"]
                )
                continue
            precomputed_h128[sym] = validated

    raw_doc_summary = (
        loaded_ranking_doc.get("h128_detpregate_summary")
        if isinstance(loaded_ranking_doc, Mapping)
        else None
    )
    if raw_doc_summary is not None:
        has_any_precomputed_field = True

    computed_h128_by_sym: dict[str, dict[str, Any]]
    radar_h128_summary: dict[str, Any]
    if has_any_precomputed_field:
        for sym in rows_by_sym:
            if sym not in precomputed_h128:
                malformed_precomputed = True
                precomputed_h128[sym] = _blocked_projection(sym, "MISSING_H128_PREGATE_PROJECTION")
        modes_seen = {item["pregate_mode"] for item in precomputed_h128.values()}
        cohort_sizes_seen = {int(item["cohort_size"]) for item in precomputed_h128.values()}
        valid_cohort_rows = sum(
            1 for item in precomputed_h128.values() if item["cohort_valid"] is True
        )
        if len(modes_seen) > 1 or len(cohort_sizes_seen) > 1:
            malformed_precomputed = True
        elif valid_cohort_rows > 0:
            cohort_size_val = next(iter(cohort_sizes_seen))
            if (
                cohort_size_val < 5
                or valid_cohort_rows != cohort_size_val
                or cohort_size_val > len(precomputed_h128)
            ):
                malformed_precomputed = True
        elif cohort_sizes_seen:
            cohort_size_val = next(iter(cohort_sizes_seen))
            if cohort_size_val > len(precomputed_h128):
                malformed_precomputed = True
        derived_summary = _summary_from_rows(precomputed_h128, force_invalid=malformed_precomputed)
        validated_summary: dict[str, Any] | None = None
        if isinstance(raw_doc_summary, Mapping):
            try:
                validated_summary = H128DetPreGateSummaryV1.model_validate(
                    raw_doc_summary
                ).model_dump(mode="json")
            except (ValidationError, TypeError, ValueError):
                malformed_precomputed = True
                validated_summary = None
            if validated_summary is not None and not malformed_precomputed:
                summary_fields = (
                    "pregate_mode",
                    "cohort_size",
                    "cohort_valid",
                    "evaluated_count",
                    "pregate_passed_count",
                    "pregate_blocked_count",
                    "climax_exhaustion_count",
                    "antichase_caution_count",
                    "crowded_day_defer_count",
                    "daemon_5s_defer_count",
                    "calm_admit_count",
                )
                summary_matches = all(
                    validated_summary[k] == derived_summary[k] for k in summary_fields
                )
                if not summary_matches:
                    malformed_precomputed = True
        elif raw_doc_summary is not None:
            malformed_precomputed = True

        if malformed_precomputed:
            computed_h128_by_sym = {
                sym: (
                    item
                    if item["pregate_passed"] is False
                    else _blocked_projection(
                        sym, "INCONSISTENT_H128_PREGATE_SUMMARY", item["pregate_mode"]
                    )
                )
                for sym, item in precomputed_h128.items()
            }
            radar_h128_summary = _summary_from_rows(computed_h128_by_sym, force_invalid=True)
        else:
            computed_h128_by_sym = precomputed_h128
            radar_h128_summary = (
                validated_summary
                if isinstance(raw_doc_summary, Mapping) and validated_summary is not None
                else derived_summary
            )
    else:
        computed_h128_by_sym, radar_h128_summary = evaluate_nms_cross_section_h128_pregate(
            candidates=list(rows_by_sym.values()),
            snap_meta=movers_telemetry,
            as_of_utc=manifest.asof_utc,
            session_bucket=session_name,
            scan_code_digest=expected_digest,
        )

    out_rows: list[dict[str, Any]] = []
    for sym in ordered_syms:
        in_ranking = sym in rows_by_sym
        row = rows_by_sym.get(sym, {})
        mover = movers_telemetry.get(sym, {})
        slots = manifest.all_symbols_slot_finality.get(sym, {})
        current_cnt = sum(1 for rec in slots.values() if rec.status == "CURRENT")
        worst_status = (
            "CURRENT"
            if current_cnt == 5
            else (
                next((rec.status for rec in slots.values() if rec.status != "CURRENT"), "MISSING")
            )
        )
        clock = manifest.symbol_feed_clocks.get(sym)
        cat = cat_by_sym.get(sym, {})

        raw_dr = row.get("disarm_reasons")
        disarm_reasons = [
            str(r).strip()
            for r in (
                raw_dr
                if isinstance(raw_dr, Sequence) and not isinstance(raw_dr, (str, bytes))
                else ()
            )
            if str(r).strip()
        ]
        # R3, R5-R9: Fail-closed disarm/quarantine/unranked/unverified/stale handling.
        if not in_ranking:
            if sym in quarantined_syms:
                is_disarmed = True
                is_eligible = False
                disarmer_state = "DISARMED"
                if not disarm_reasons:
                    disarm_reasons = ["DISARMED_QUARANTINE"]
            else:
                is_disarmed = False
                is_eligible = False
                disarmer_state = "UNRANKED_NOT_ELIGIBLE"
        else:
            is_disarmed = (
                bool(disarm_reasons) or (row.get("disarmed") is True) or (sym in quarantined_syms)
            )
            if is_disarmed:
                is_eligible = False
                disarmer_state = "DISARMED"
            elif (
                row.get("disarm_unverified") is True
                or row.get("disarmer_state") == "DISARM_UNVERIFIED"
            ):
                is_eligible = False
                disarmer_state = "DISARM_UNVERIFIED"
            elif not ranking_is_current:
                is_eligible = False
                disarmer_state = (
                    str(manifest.ranking_status) if manifest.ranking_status else "UNAVAILABLE_STALE"
                )
            else:
                sg_row_for_sym = shared_gate_rows.get(sym)
                has_governed_ranking = (
                    gate_ranking_doc.get("schema_version") == "tier0.grand-market-ranking.v1"
                    or standalone_arg is not None
                    or radar_has_stamped_clock
                    or radar_gate_invalid
                )
                if radar_gate_invalid:
                    is_eligible = False
                    disarmer_state = "UNAVAILABLE_INVALID"
                elif not radar_temporal_ok:
                    is_eligible = False
                    disarmer_state = "UNAVAILABLE_TEMPORAL_VIOLATION"
                elif has_governed_ranking:
                    # Governed scan requires affirmative shared-gate source + row eligibility.
                    if not shared_gate_source_available:
                        is_eligible = False
                        disarmer_state = str(sg_view["source_reason"] or "UNAVAILABLE_INVALID")
                    elif not (
                        isinstance(sg_row_for_sym, Mapping)
                        and sg_row_for_sym.get("eligible") is True
                    ):
                        is_eligible = False
                        disarmer_state = "DISARMED"
                    else:
                        is_eligible = bool(row.get("eligible", False))
                        disarmer_state = str(row.get("disarmer_state") or "ARMED_DETERMINISTIC")
                elif isinstance(sg_row_for_sym, Mapping) and (
                    sg_row_for_sym.get("forced_ineligible") is True
                    or sg_row_for_sym.get("extreme_mover_eligible") is False
                ):
                    is_eligible = False
                    disarmer_state = "DISARMED"
                else:
                    is_eligible = bool(row.get("eligible", False))
                    disarmer_state = str(row.get("disarmer_state") or "ARMED_DETERMINISTIC")
        raw_rank = row.get("displayable_rank")
        if raw_rank is None:
            raw_rank = row.get("grand_rank")
        displayable_rank = (
            int(raw_rank) if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) else 0
        )
        memberships = [
            str(m).strip()
            for m in (row.get("list_memberships") or [])
            if isinstance(row.get("list_memberships"), Sequence)
            and not isinstance(row.get("list_memberships"), (str, bytes))
            and str(m).strip()
        ]

        rvol_val = _safe_float(
            row.get("rvol")
            or row.get("relative_volume")
            or mover.get("rvol")
            or mover.get("tod_rvol"),
            default=0.0,
        )
        rvol_ref = str(
            row.get("rvol_baseline_method")
            or mover.get("rvol_baseline_source")
            or f"session_tod_20d_median:{session_name}:{tod_bucket}"
        )
        price_val = _safe_float(
            row.get("price")
            or row.get("last_price")
            or row.get("close")
            or mover.get("last_price"),
            0.0,
        )
        chg_val = _safe_float(
            row.get("change_pct")
            or row.get("move_pct")
            or mover.get("change_pct")
            or mover.get("session_move_pct"),
            0.0,
        )
        vol_val = _safe_float(
            row.get("volume") or mover.get("daily_volume") or mover.get("volume"), 0.0
        )

        out_rows.append(
            {
                "symbol": sym,
                "focused": sym == manifest.focused_symbol,
                "displayable_rank": displayable_rank,
                "eligible": is_eligible,
                "disarmed": is_disarmed,
                "disarmer_state": disarmer_state,
                "disarm_reasons_text": "; ".join(disarm_reasons),
                "list_memberships_text": ",".join(memberships),
                "session": session_name,
                "tod_bucket": tod_bucket,
                "last_price": round(price_val, 4),
                "change_pct": round(chg_val, 4),
                "volume": round(vol_val, 2),
                "rvol": round(rvol_val, 3),
                "rvol_baseline_method": rvol_ref,
                "catalyst_type": cat.get("catalyst_type", "NONE"),
                "catalyst_knowable_at": cat.get("catalyst_knowable_at") or "",
                "catalyst_source": cat.get("catalyst_source", ""),
                "finality_5tf_current": current_cnt,
                "finality_status": worst_status,
                "staleness_sec": clock.staleness_sec
                if (clock and clock.staleness_sec is not None)
                else -1.0,
                "h128_orientation": (
                    str(computed_h128_by_sym[sym]["h128_orientation"])
                    if sym in computed_h128_by_sym
                    else H128_ORIENTATION
                ),
                "h128_advisory_band": (
                    str(computed_h128_by_sym[sym]["h128_advisory_band"] or "UNAVAILABLE")
                    if sym in computed_h128_by_sym
                    else "UNAVAILABLE"
                ),
                "xs_pct_rank_1m": (
                    computed_h128_by_sym[sym]["xs_pct_rank_1m"]
                    if sym in computed_h128_by_sym
                    else None
                ),
                "xs_rank_jump_3m": (
                    computed_h128_by_sym[sym]["xs_rank_jump_3m"]
                    if sym in computed_h128_by_sym
                    else None
                ),
                "pregate_passed": (
                    bool(computed_h128_by_sym[sym]["pregate_passed"])
                    if sym in computed_h128_by_sym
                    else False
                ),
                "pregate_verdict": (
                    "PASS"
                    if (
                        sym in computed_h128_by_sym
                        and computed_h128_by_sym[sym].get("pregate_passed") is True
                        and computed_h128_by_sym[sym].get("pregate_verdict") is None
                    )
                    else str(
                        (
                            computed_h128_by_sym[sym].get("pregate_verdict")
                            if sym in computed_h128_by_sym
                            else None
                        )
                        or "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
                    )
                ),
                "pregate_reason_codes_text": (
                    "; ".join(computed_h128_by_sym[sym]["pregate_reason_codes"])
                    if sym in computed_h128_by_sym
                    else "COHORT_SIZE_BELOW_MINIMUM"
                ),
                "shared_gate_source_available": shared_gate_source_available,
                "shared_gate_disarmed": (
                    sym in shared_gate_disarmed
                    or (
                        isinstance(shared_gate_rows.get(sym), Mapping)
                        and bool(shared_gate_rows[sym].get("disarmed"))
                    )
                ),
                "shared_gate_eligible": (
                    shared_gate_source_available
                    and isinstance(shared_gate_rows.get(sym), Mapping)
                    and bool(shared_gate_rows[sym].get("eligible"))
                    and sym not in quarantined_syms
                ),
                "shared_gate_entry_authorized_long": (
                    shared_gate_source_available
                    and isinstance(shared_gate_rows.get(sym), Mapping)
                    and isinstance(shared_gate_rows[sym].get("entry_authorized_by_side"), Mapping)
                    and bool(shared_gate_rows[sym]["entry_authorized_by_side"].get("LONG", False))
                    and sym not in quarantined_syms
                ),
                "shared_gate_entry_authorized_short": (
                    shared_gate_source_available
                    and isinstance(shared_gate_rows.get(sym), Mapping)
                    and isinstance(shared_gate_rows[sym].get("entry_authorized_by_side"), Mapping)
                    and bool(shared_gate_rows[sym]["entry_authorized_by_side"].get("SHORT", False))
                    and sym not in quarantined_syms
                ),
                "h128_order_eligible": False,
                "deterministic_disarmer_triage_only": True,
                "generation_hash": manifest.generation_hash,
                "asof_utc": manifest.asof_utc,
            }
        )

    out_rows.sort(
        key=lambda item: (
            bool(item["disarmed"]),
            int(item["displayable_rank"]) if int(item["displayable_rank"]) > 0 else 10**9,
            -float(item["rvol"]),
            -abs(float(item["change_pct"])),
            str(item["symbol"]),
        )
    )

    return {
        "schema_version": "noesis.terminal-radar.v1",
        "generation_hash": manifest.generation_hash,
        "asof_utc": manifest.asof_utc,
        "session": session_name,
        "tod_bucket": tod_bucket,
        "focused_symbol": manifest.focused_symbol,
        "row_count": len(out_rows),
        "ranked_symbols_count": int(ranking_meta.get("ranked_symbols_count", 0)),
        "disarmed_candidates_count": int(ranking_meta.get("disarmed_candidates_count", 0)),
        "disarmed_symbols_count": int(ranking_meta.get("disarmed_symbols_count", 0)),
        "ranked_disarmed_overlap": int(ranking_meta.get("ranked_disarmed_overlap", 0)),
        "shared_ranking_gate": {
            "source_available": shared_gate_source_available,
            "source_reason": shared_gate_effective_reason,
            "ranking_status": shared_gate_effective_status,
            "disarmed_symbols_count": len(shared_gate_disarmed),
            "scan_id": sg_view["scan_id"],
        },
        "h128_detpregate_schema_version": H128_DETPREGATE_PROJECTION_SCHEMA,
        "h128_detpregate_summary": radar_h128_summary,
        "read_only": True,
        "rows": out_rows,
    }


def build_radar_benchmark_fixture(
    *,
    rows: int = 10_000,
    asof_utc: str = "2026-10-15T14:35:00+00:00",
    generation_hash: str = "benchmark-fixture-v1",
) -> dict[str, Any]:
    """Generate a deterministic 10,000-row Perspective 5.11.0 radar benchmark dataset."""
    session_name, tod_bucket = _classify_session_and_tod(asof_utc)
    n = max(1, int(rows))
    catalysts = ("EARNINGS_BEAT", "FDA_PDUFA", "GUIDANCE_RAISE", "SEC_8K", "NONE")
    statuses = ("CURRENT", "STALE", "REVISING", "UNAVAILABLE")
    out_rows: list[dict[str, Any]] = []
    for i in range(n):
        sym = f"SYM{i:05d}"
        rvol = round(0.5 + ((i * 37) % 1200) / 100.0, 3)
        chg = round((((i * 73) % 4000) - 2000) / 100.0, 3)
        cat = catalysts[i % len(catalysts)]
        st = statuses[0] if (i % 10 < 8) else statuses[i % len(statuses)]
        out_rows.append(
            {
                "symbol": sym,
                "focused": i == 0,
                "displayable_rank": i + 1,
                "eligible": st == "CURRENT",
                "disarmed": False,
                "disarmer_state": "ARMED_DETERMINISTIC",
                "disarm_reasons_text": "",
                "list_memberships_text": "benchmark_fixture",
                "session": session_name,
                "tod_bucket": tod_bucket,
                "last_price": round(10.0 + ((i * 19) % 50000) / 100.0, 2),
                "change_pct": chg,
                "volume": float(100_000 + (i % 500) * 10_000),
                "rvol": rvol,
                "rvol_baseline_method": f"session_tod_20d_median:{session_name}:{tod_bucket}",
                "catalyst_type": cat,
                "catalyst_knowable_at": asof_utc if cat != "NONE" else "",
                "catalyst_source": "benchmark_pit_fixture",
                "finality_5tf_current": 5 if st == "CURRENT" else 3,
                "finality_status": st,
                "staleness_sec": 0.4 if st == "CURRENT" else 12.0,
                "deterministic_disarmer_triage_only": True,
                "generation_hash": generation_hash,
                "asof_utc": asof_utc,
            }
        )
    return {
        "schema_version": "noesis.terminal-radar-benchmark.v1",
        "generation_hash": generation_hash,
        "asof_utc": asof_utc,
        "session": session_name,
        "tod_bucket": tod_bucket,
        "row_count": len(out_rows),
        "read_only": True,
        "rows": out_rows,
    }
