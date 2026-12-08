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
    except (OSError, json.JSONDecodeError):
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

    if ranking_rows:
        rows_by_sym, ranking_meta = extract_canonical_ranking_rows({"rows": list(ranking_rows)})
    elif isinstance(ranking_manifest, Mapping):
        if _doc_matches_manifest(ranking_manifest):
            rows_by_sym, ranking_meta = extract_canonical_ranking_rows(ranking_manifest)
            _, _, expected_gen_utc, expected_digest = _extract_doc_identity(ranking_manifest)
    else:
        for fname in (
            "grand_market_ranking_manifest.json",
            "live_whole_market_movers_manifest.json",
            "live_watchlist_manifest.json",
        ):
            doc = _load_json(mdir / fname)
            if isinstance(doc, Mapping):
                if not _doc_matches_manifest(doc):
                    continue
                extracted, meta = extract_canonical_ranking_rows(doc)
                if extracted or meta.get("disarmed_symbols_count", 0) > 0:
                    rows_by_sym = extracted
                    ranking_meta = meta
                    _, _, expected_gen_utc, expected_digest = _extract_doc_identity(doc)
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

    quarantined_syms = set(ranking_meta.get("disarmed_symbols_set") or ())
    ranking_is_current = manifest.ranking_status == "CURRENT"
    ordered_syms = sorted(set(manifest.symbol_focus_bus.available_symbols) | set(rows_by_sym))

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
