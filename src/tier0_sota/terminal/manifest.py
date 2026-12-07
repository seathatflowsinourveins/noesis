"""Pydantic v2 terminal generation manifest contract (Item 629A / Item 631).

Defines ``noesis.terminal-manifest.v1`` (``tier0-sota-tv-paper-cockpit``), deterministic
content-addressed ``generation_hash``, per-symbol feed clocks, decision scan timestamps,
per-slot 5-TF finality (``CURRENT``, ``STALE``, ``REVISING``, ``MISSING``,
``UNSUBSCRIBED``, ``UNAVAILABLE``), symbol focus bus, 5-TF Dockview layout,
deterministic-only disarmer triage invariant, and read-only safety invariants.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from tier0_sota.live.ranking_contract import (
    BAR_STATE_CLOSED,
    BAR_STATE_FORMING,
    BAR_STATE_UNAVAILABLE,
    DAILY_TIMEFRAME_SLOT,
    INTRADAY_TIMEFRAME_SLOTS,
    MTF_TIMEFRAME_SLOTS,
    RISK_KERNEL_SHA256,
    SOURCE_FRESHNESS_CEILING_SECONDS,
    UNAVAILABLE_INVALID,
    UNAVAILABLE_STALE,
    evaluate_bar_finality,
    evaluate_daily_bar_finality,
)
from tier0_sota.live.terminal_feed_store import (
    ALLOWED_DATA_FEEDS,
    TERMINAL_FEED_MANIFEST_FILENAME,
    load_terminal_feed_snapshot,
)

TERMINAL_MANIFEST_SCHEMA: Final[str] = "noesis.terminal-manifest.v1"
TERMINAL_ID: Final[str] = "tier0-sota-tv-paper-cockpit"
MAX_ALLOWED_STALENESS_SEC: Final[int] = 5
IntradayIntervalLiteral = Literal["1m", "5m", "15m", "1h"]
_INTRADAY_LITERAL_MAP: Final[dict[str, IntradayIntervalLiteral]] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
}
_MOVERS_FALLBACK_KEYS: Final[frozenset[str]] = frozenset(
    {
        "entries",
        "full_market_top_movers",
        "early_stage_ignition_movers",
        "watchlist",
        "top_movers",
    }
)

SlotFinalityState = Literal[
    "CURRENT",
    "STALE",
    "REVISING",
    "MISSING",
    "UNSUBSCRIBED",
    "UNAVAILABLE",
]

LOCKED_UPSTREAM_PINS: Final[dict[str, Any]] = {
    "dockview": {"version": "4.13.1", "license": "MIT"},
    "dockview-core": {"version": "4.13.1", "license": "MIT"},
    "lightweight-charts": {"version": "5.3.0", "license": "Apache-2.0"},
    "@perspective-dev/client": {"version": "5.11.0", "license": "Apache-2.0"},
    "@perspective-dev/server": {"version": "5.11.0", "license": "Apache-2.0"},
    "@perspective-dev/viewer": {"version": "5.11.0", "license": "Apache-2.0"},
    "@perspective-dev/viewer-datagrid": {"version": "5.11.0", "license": "Apache-2.0"},
    "excluded_deprecated_versions": ["3.8.0"],
    "package_lock_sha256": "df30f3e55abf46a28bdd53c6a3c9fec341214365504cd84af94c6bbac6a204f6",
    "package_json_sha256": "fc5489d30f0f0dee2a74196afdb1570d33a282a9be8fd9e9a95227e6c428f99b",
    "validation_json_sha256": "15b69cc81d10ae7137c78bfe20e329809306145f9767a5620067c1d1aa7249ee",
}

DOCKVIEW_LAYOUT_DEFAULT: Final[dict[str, Any]] = {
    "engine": "dockview",
    "version": "4.13.1",
    "orientation": "HORIZONTAL",
    "panels": [
        {
            "id": "chart-1m",
            "title": "1m Execution",
            "timeframe": "1m",
            "kind": "chart",
            "group": "top-left",
        },
        {
            "id": "chart-5m",
            "title": "5m Momentum",
            "timeframe": "5m",
            "kind": "chart",
            "group": "top-mid",
        },
        {
            "id": "chart-15m",
            "title": "15m Structure",
            "timeframe": "15m",
            "kind": "chart",
            "group": "top-right",
        },
        {
            "id": "chart-1h",
            "title": "1h Trend",
            "timeframe": "1h",
            "kind": "chart",
            "group": "mid-left",
        },
        {
            "id": "chart-1D",
            "title": "1D Context",
            "timeframe": "1D",
            "kind": "chart",
            "group": "mid-right",
        },
        {
            "id": "radar-perspective",
            "title": "RVOL + PIT Catalyst Radar",
            "timeframe": None,
            "kind": "perspective_radar",
            "group": "bottom",
        },
    ],
    "linked_crosshair_group": "mtf-5tf-sync",
    "linked_symbol_bus": "symbol-focus-bus-v1",
}


FeedClockStatus = Literal["CURRENT", "STALE", "UNAVAILABLE"]


class SymbolFeedClock(BaseModel):
    """Per-symbol source-stamped feed clock telemetry."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    subscribed: bool = False
    feed: str | None = None
    last_trade_utc: str | None = None
    last_quote_utc: str | None = None
    last_bar_utc: str | None = None
    staleness_sec: float | None = None
    is_stale: bool = True
    feed_status: FeedClockStatus = "UNAVAILABLE"


class SlotFinalityRecord(BaseModel):
    """Per-timeframe bar finality state for a focused symbol."""

    model_config = ConfigDict(extra="forbid")

    interval: Literal["1m", "5m", "15m", "1h", "1D"]
    status: SlotFinalityState
    bar_state: str
    bar_complete: bool
    bar_close_utc: str | None = None
    vote: int | None = None
    revision_count: int = 0
    staleness_sec: float | None = None
    reason: str | None = None
    source_ref: str | None = None


class SymbolFocusBus(BaseModel):
    """Cross-panel symbol focus synchronization state."""

    model_config = ConfigDict(extra="forbid")

    bus_id: str = "symbol-focus-bus-v1"
    focused_symbol: str | None = None
    focus_state: Literal["FOCUSED", "UNAVAILABLE"] = "UNAVAILABLE"
    available_symbols: list[str] = Field(default_factory=list)
    linked_panels: list[str] = Field(
        default_factory=lambda: [
            "chart-1m",
            "chart-5m",
            "chart-15m",
            "chart-1h",
            "chart-1D",
            "radar-perspective",
        ]
    )


class TerminalSafetyInvariants(BaseModel):
    """Immutable read-only safety posture asserted on every generation."""

    model_config = ConfigDict(extra="forbid")

    read_only: Literal[True] = True
    http_write_methods: Literal[0] = 0
    live_execution_enabled: Literal[False] = False
    mac_broker_ports: Literal[0] = 0
    broker_writes_allowed: Literal[False] = False
    risk_kernel_sha256: str = RISK_KERNEL_SHA256
    deterministic_disarmer_triage_only: Literal[True] = True


class TerminalManifestV1(BaseModel):
    """Content-addressed generation manifest shared across browser, REST, WS, and MCP."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["noesis.terminal-manifest.v1"] = TERMINAL_MANIFEST_SCHEMA
    terminal_id: Literal["tier0-sota-tv-paper-cockpit"] = TERMINAL_ID
    generation_hash: str
    asof_utc: str
    evaluated_at_utc: str | None = None
    decision_scan_utc: str | None = None
    scan_id: str | None = None
    ranking_status: str | None = None
    max_allowed_staleness_sec: int = MAX_ALLOWED_STALENESS_SEC
    focused_symbol: str | None = None
    feed_status: FeedClockStatus = "UNAVAILABLE"
    symbol_focus_bus: SymbolFocusBus
    symbol_feed_clocks: dict[str, SymbolFeedClock] = Field(default_factory=dict)
    focused_slot_finality: dict[str, SlotFinalityRecord] = Field(default_factory=dict)
    all_symbols_slot_finality: dict[str, dict[str, SlotFinalityRecord]] = Field(
        default_factory=dict
    )
    fully_evidenced_5tf: bool = False
    ranked_symbols_count: int = 0
    disarmed_candidates_count: int = 0
    disarmed_symbols_count: int = 0
    deterministic_disarmer_triage_only: Literal[True] = True
    dockview_layout: dict[str, Any] = Field(
        default_factory=lambda: json.loads(json.dumps(DOCKVIEW_LAYOUT_DEFAULT))
    )
    upstream_pins: dict[str, Any] = Field(
        default_factory=lambda: json.loads(json.dumps(LOCKED_UPSTREAM_PINS))
    )
    safety: TerminalSafetyInvariants = Field(default_factory=TerminalSafetyInvariants)


def resolve_terminal_manifest_dir(manifest_dir: Path | None = None) -> Path:
    """Resolve the manifest directory preferring native ext4 TIER0_DATA_ROOT over Disk Z."""
    if manifest_dir is not None:
        return Path(manifest_dir)
    env_dir = os.environ.get("TIER0_MANIFEST_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    env_live = os.environ.get("TIER0_LIVE_MANIFEST_DIR", "").strip()
    if env_live:
        return Path(env_live)
    env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root) / "manifests"
    native_ext4_manifests = Path.home() / "sota-data" / "manifests"
    if native_ext4_manifests.is_dir():
        return native_ext4_manifests
    return Path.cwd() / "manifests"


def parse_utc_instant_strict(raw: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp requiring an explicit timezone offset (never assumes UTC)."""
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return None
        return raw.astimezone(UTC)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            return None
        return dt.astimezone(UTC)
    return None


def evaluate_feed_clock_freshness(
    feed_clock_utc: Any,
    evaluated_at_utc: Any,
    *,
    max_allowed_staleness_sec: int | float = MAX_ALLOWED_STALENESS_SEC,
) -> tuple[FeedClockStatus, float | None]:
    """Evaluate feed freshness at native precision with inclusive <= limit boundary.

    - Missing, unparseable, timezone-naive, or future feed clock -> ``("UNAVAILABLE", None)``
    - Exact ``evaluated_at - feed_clock <= timedelta(seconds=limit)`` -> ``("CURRENT", age_sec)``
    - Exact ``evaluated_at - feed_clock > timedelta(seconds=limit)`` -> ``("STALE", age_sec)``
    """
    clock_dt = parse_utc_instant_strict(feed_clock_utc)
    eval_dt = parse_utc_instant_strict(evaluated_at_utc)
    if clock_dt is None or eval_dt is None:
        return "UNAVAILABLE", None
    delta = eval_dt - clock_dt
    if delta < timedelta(0):
        return "UNAVAILABLE", None
    limit_delta = timedelta(seconds=max_allowed_staleness_sec)
    age_sec = delta.total_seconds()
    if delta <= limit_delta:
        return "CURRENT", age_sec
    return "STALE", age_sec


def _parse_utc(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=UTC) if raw.tzinfo is None else raw.astimezone(UTC)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _strip_volatile_clock_fields(obj: Any) -> Any:
    """Strip wall-clock evaluation fields so generation_hash stays content-addressed."""
    if isinstance(obj, Mapping):
        return {
            k: _strip_volatile_clock_fields(v)
            for k, v in obj.items()
            if k not in {"generation_hash", "evaluated_at_utc", "staleness_sec"}
        }
    if isinstance(obj, list):
        return [_strip_volatile_clock_fields(v) for v in obj]
    return obj


def compute_generation_hash(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 content address for a terminal generation payload."""
    normalized = _strip_volatile_clock_fields(payload)
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


GRAND_RANKING_TRACK_PRECEDENCE: Final[tuple[str, ...]] = (
    "mega_trend_mtf_unanimous",
    "early_momentum_ignition",
    "at_decisive_reversal",
    "approaching_reversal_point",
)


def _merge_memberships(existing: Sequence[Any] | None, extra: Sequence[Any] | None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for seq in (existing or (), extra or ()):
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                tok = str(item).strip()
                if tok and tok not in seen:
                    seen.add(tok)
                    merged.append(tok)
    return merged


def _normalize_canonical_row(
    item: Mapping[str, Any],
    *,
    sym: str,
    collection_origin: str,
    from_disarmed_collection: bool,
    movers_fallback: bool = False,
) -> dict[str, Any]:
    row = dict(item)
    row["symbol"] = sym
    raw_dr = row.get("disarm_reasons")
    disarm_reasons = [
        str(r).strip()
        for r in (
            raw_dr if isinstance(raw_dr, Sequence) and not isinstance(raw_dr, (str, bytes)) else ()
        )
        if str(r).strip()
    ]
    is_disarmed = bool(disarm_reasons) or (row.get("disarmed") is True) or from_disarmed_collection
    raw_rank = row.get("grand_rank")
    displayable_rank = (
        int(raw_rank) if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) else None
    )
    if is_disarmed:
        eligible = False
    elif movers_fallback:
        # R9: Movers fallback entries are disarm-unverified and NEVER eligible/armed.
        eligible = False
    elif isinstance(row.get("eligible"), bool):
        eligible = bool(row["eligible"])
    elif isinstance(row.get("mtf_bar_inventory"), Mapping):
        inv = row["mtf_bar_inventory"]
        eligible = bool(inv.get("can_emit_unanimity_entry") or inv.get("four_of_five_actionable"))
    else:
        eligible = False

    memberships = _merge_memberships(
        row.get("list_memberships") if isinstance(row.get("list_memberships"), Sequence) else None,
        None if from_disarmed_collection else [collection_origin],
    )
    row["disarm_reasons"] = disarm_reasons
    row["disarmed"] = is_disarmed
    row["eligible"] = eligible
    row["disarm_unverified"] = bool(movers_fallback and not is_disarmed)
    row["displayable_rank"] = displayable_rank
    row["list_memberships"] = memberships
    row["collection_origin"] = collection_origin
    if is_disarmed:
        row["disarmer_state"] = "DISARMED"
    elif movers_fallback:
        row["disarmer_state"] = "DISARM_UNVERIFIED"
    else:
        row["disarmer_state"] = str(row.get("disarmer_state") or "ARMED_DETERMINISTIC")
    return row


def extract_canonical_ranking_rows(
    ranking_doc: Mapping[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Extract canonical uppercase deduplicated rows from ``tier0.grand-market-ranking.v1``.

    Enforces strict precedence:
    ``top_candidates`` -> ``landscape_extreme_movers`` -> ``lossless_high_liq_mid_large_caps`` ->
    ``tracks.{mega_trend_mtf_unanimous, early_momentum_ignition, at_decisive_reversal,
    approaching_reversal_point}`` -> fallback movers/watchlist keys -> ``disarmed_candidates``.

    Preserves 0 overlap between ranked/eligible union and ``disarmed_candidates``, merges
    ``list_memberships`` without double-counting votes, and exposes ``disarmed_symbols`` as
    count-only without expanding quarantine strings into row objects.
    """
    if not isinstance(ranking_doc, Mapping):
        return {}, {
            "ranked_symbols_count": 0,
            "disarmed_candidates_count": 0,
            "disarmed_symbols_count": 0,
            "disarmed_symbols_set": frozenset(),
            "ranked_disarmed_overlap": 0,
            "primary_focus_symbol": None,
        }

    schema_low = str(ranking_doc.get("schema_version") or "").strip().lower()
    doc_is_movers_fallback = any(tok in schema_low for tok in ("movers", "watchlist"))

    # Support movers manifest embedding grand_market_ranking or entries directly
    rows_by_sym: dict[str, dict[str, Any]] = {}
    ranked_syms: set[str] = set()
    disarmed_candidate_syms: set[str] = set()
    ordered_ranked_syms: list[str] = []

    def _ingest_ranked_seq(seq: Any, origin: str, *, movers_fallback: bool = False) -> None:
        eff_fallback = movers_fallback or doc_is_movers_fallback
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                if not isinstance(item, Mapping):
                    continue
                sym = str(item.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                if sym in rows_by_sym:
                    extra_m = _merge_memberships(
                        item.get("list_memberships")
                        if isinstance(item.get("list_memberships"), Sequence)
                        else None,
                        [origin],
                    )
                    rows_by_sym[sym]["list_memberships"] = _merge_memberships(
                        rows_by_sym[sym].get("list_memberships"), extra_m
                    )
                    continue
                norm = _normalize_canonical_row(
                    item,
                    sym=sym,
                    collection_origin=origin,
                    from_disarmed_collection=False,
                    movers_fallback=eff_fallback,
                )
                rows_by_sym[sym] = norm
                if not norm["disarmed"] and not norm.get("disarm_unverified"):
                    ranked_syms.add(sym)
                    ordered_ranked_syms.append(sym)
                elif norm["disarmed"]:
                    disarmed_candidate_syms.add(sym)
        elif isinstance(seq, Mapping):
            for k, v in seq.items():
                if not isinstance(v, Mapping):
                    continue
                sym = str(v.get("symbol") or k).strip().upper()
                if not sym:
                    continue
                if sym in rows_by_sym:
                    extra_m = _merge_memberships(
                        v.get("list_memberships")
                        if isinstance(v.get("list_memberships"), Sequence)
                        else None,
                        [origin],
                    )
                    rows_by_sym[sym]["list_memberships"] = _merge_memberships(
                        rows_by_sym[sym].get("list_memberships"), extra_m
                    )
                    continue
                norm = _normalize_canonical_row(
                    v,
                    sym=sym,
                    collection_origin=origin,
                    from_disarmed_collection=False,
                    movers_fallback=eff_fallback,
                )
                rows_by_sym[sym] = norm
                if not norm["disarmed"] and not norm.get("disarm_unverified"):
                    ranked_syms.add(sym)
                    ordered_ranked_syms.append(sym)
                elif norm["disarmed"]:
                    disarmed_candidate_syms.add(sym)

    # 1-3: Grand market ranking top-level ranked collections in strict precedence
    for key in (
        "top_candidates",
        "landscape_extreme_movers",
        "lossless_high_liq_mid_large_caps",
    ):
        _ingest_ranked_seq(ranking_doc.get(key), key, movers_fallback=False)

    # 4: Grand market ranking tracks in strict precedence
    tracks = ranking_doc.get("tracks")
    if isinstance(tracks, Mapping):
        for track_key in GRAND_RANKING_TRACK_PRECEDENCE:
            _ingest_ranked_seq(tracks.get(track_key), track_key, movers_fallback=False)

    # 5: Verified legacy/test keys vs R9 disarm-unverified movers fallback collections
    for key in ("ranked_symbols", "symbols", "rows", "candidates"):
        _ingest_ranked_seq(ranking_doc.get(key), key, movers_fallback=False)
    for key in (
        "entries",
        "full_market_top_movers",
        "early_stage_ignition_movers",
        "watchlist",
        "top_movers",
    ):
        _ingest_ranked_seq(ranking_doc.get(key), key, movers_fallback=True)

    # 6: R5/R6 fail-closed disarmed_candidates across ALL ingested rows (even if in top_candidates)
    raw_disarmed = ranking_doc.get("disarmed_candidates")
    if isinstance(raw_disarmed, Sequence) and not isinstance(raw_disarmed, (str, bytes)):
        for item in raw_disarmed:
            if not isinstance(item, Mapping):
                continue
            sym = str(item.get("symbol") or "").strip().upper()
            if not sym:
                continue
            raw_dr = item.get("disarm_reasons")
            item_reasons = [
                str(r).strip()
                for r in (
                    raw_dr
                    if isinstance(raw_dr, Sequence) and not isinstance(raw_dr, (str, bytes))
                    else ()
                )
                if str(r).strip()
            ]
            if sym in rows_by_sym:
                existing = rows_by_sym[sym]
                merged_reasons = _merge_memberships(existing.get("disarm_reasons"), item_reasons)
                if not merged_reasons:
                    merged_reasons = ["DISARMED_CANDIDATE"]
                existing["disarm_reasons"] = merged_reasons
                existing["disarmed"] = True
                existing["eligible"] = False
                existing["disarmer_state"] = "DISARMED"
                ranked_syms.discard(sym)
                if sym in ordered_ranked_syms:
                    ordered_ranked_syms = [s for s in ordered_ranked_syms if s != sym]
                disarmed_candidate_syms.add(sym)
            else:
                norm = _normalize_canonical_row(
                    item,
                    sym=sym,
                    collection_origin="disarmed_candidates",
                    from_disarmed_collection=True,
                )
                if not norm["disarm_reasons"]:
                    norm["disarm_reasons"] = ["DISARMED_CANDIDATE"]
                rows_by_sym[sym] = norm
                disarmed_candidate_syms.add(sym)

    # 7: R5/R6 fail-closed disarmed_symbols quarantine across ALL ingested rows
    #    (count-only exposure: NEVER expand disarmed_symbols strings into new row objects)
    raw_quarantine = ranking_doc.get("disarmed_symbols")
    quarantined_syms: set[str] = set()
    quarantine_count = 0
    if isinstance(raw_quarantine, Sequence) and not isinstance(raw_quarantine, (str, bytes)):
        quarantine_count = len(raw_quarantine)
        for q_sym in raw_quarantine:
            tok = str(q_sym or "").strip().upper()
            if tok:
                quarantined_syms.add(tok)
    for sym in quarantined_syms:
        if sym in rows_by_sym:
            existing = rows_by_sym[sym]
            existing["disarmed"] = True
            existing["eligible"] = False
            existing["disarmer_state"] = "DISARMED"
            if not existing.get("disarm_reasons"):
                existing["disarm_reasons"] = ["DISARMED_QUARANTINE"]
            ranked_syms.discard(sym)
            if sym in ordered_ranked_syms:
                ordered_ranked_syms = [s for s in ordered_ranked_syms if s != sym]
            disarmed_candidate_syms.add(sym)

    raw_summary = ranking_doc.get("summary")
    summary: Mapping[str, Any] = raw_summary if isinstance(raw_summary, Mapping) else {}
    raw_q_cnt = summary.get("disarmed_quarantine_count")
    if isinstance(raw_q_cnt, int) and not isinstance(raw_q_cnt, bool):
        quarantine_count = max(quarantine_count, raw_q_cnt)

    primary_focus: str | None = None
    raw_primary = str(summary.get("primary_focus_symbol") or "").strip().upper()
    if raw_primary and raw_primary in rows_by_sym:
        primary_focus = raw_primary
    elif ordered_ranked_syms:
        primary_focus = ordered_ranked_syms[0]

    meta = {
        "ranked_symbols_count": len(ranked_syms),
        "disarmed_candidates_count": len(disarmed_candidate_syms),
        "disarmed_symbols_count": quarantine_count,
        "disarmed_symbols_set": frozenset(quarantined_syms),
        "ranked_disarmed_overlap": len(ranked_syms & disarmed_candidate_syms),
        "primary_focus_symbol": primary_focus,
    }
    return rows_by_sym, meta


def _extract_ranking_rows(ranking_doc: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    rows_by_sym, _ = extract_canonical_ranking_rows(ranking_doc)
    return rows_by_sym


def _classify_symbol_slots(
    *,
    symbol: str,
    asof_dt: datetime,
    asof_utc: str,
    scan_id: str,
    ranking_row: Mapping[str, Any] | None,
    feed_rec: Mapping[str, Any] | None,
    subscribed_set: set[str],
    max_allowed_staleness_sec: int,
) -> tuple[SymbolFeedClock, dict[str, SlotFinalityRecord]]:
    # R10: Strict feed_rec["symbol"] == symbol check; reject cross-symbol contamination.
    eff_feed_rec: Mapping[str, Any] | None = feed_rec
    if isinstance(eff_feed_rec, Mapping):
        raw_rec_sym = eff_feed_rec.get("symbol")
        if (
            raw_rec_sym is not None
            and str(raw_rec_sym).strip()
            and str(raw_rec_sym).strip().upper() != symbol
        ):
            eff_feed_rec = None

    subscribed = bool(
        (isinstance(eff_feed_rec, Mapping) and eff_feed_rec.get("subscribed") is True)
        or (symbol in subscribed_set)
    )
    last_trade_utc = (
        str(eff_feed_rec.get("last_trade_utc"))
        if isinstance(eff_feed_rec, Mapping) and eff_feed_rec.get("last_trade_utc")
        else None
    )
    last_quote_utc = (
        str(eff_feed_rec.get("last_quote_utc"))
        if isinstance(eff_feed_rec, Mapping) and eff_feed_rec.get("last_quote_utc")
        else None
    )
    last_bar_utc = (
        str(eff_feed_rec.get("last_bar_utc"))
        if isinstance(eff_feed_rec, Mapping) and eff_feed_rec.get("last_bar_utc")
        else None
    )
    raw_feed_val = (
        str(eff_feed_rec.get("feed")).strip().lower()
        if isinstance(eff_feed_rec, Mapping) and eff_feed_rec.get("feed")
        else None
    )
    feed_name = raw_feed_val or None

    # R10: Enforce strict ALLOWED_DATA_FEEDS allowlist (reject tradingview/unallowlisted feeds).
    feed_disallowed = False
    if feed_name is not None and feed_name not in ALLOWED_DATA_FEEDS:
        feed_disallowed = True
    if isinstance(eff_feed_rec, Mapping):
        raw_feeds_seen = eff_feed_rec.get("feeds_seen")
        if isinstance(raw_feeds_seen, Sequence) and not isinstance(raw_feeds_seen, (str, bytes)):
            for fs_item in raw_feeds_seen:
                tok = str(fs_item or "").strip().lower()
                if tok and tok not in ALLOWED_DATA_FEEDS:
                    feed_disallowed = True
                    break

    own_update_utc = (
        str(eff_feed_rec.get("own_update_utc"))
        if isinstance(eff_feed_rec, Mapping) and eff_feed_rec.get("own_update_utc")
        else None
    )
    # C43 / Erratum 01: ONLY authenticated per-symbol trade/quote source timestamps qualify.
    # Never use last_bar_utc, bar-close, heartbeat, dark-pool timestamp, or another symbol's quote.
    raw_clock_candidates = [ts for ts in (own_update_utc, last_trade_utc, last_quote_utc) if ts]
    feed_status: FeedClockStatus = "UNAVAILABLE"
    feed_staleness: float | None = None
    if raw_clock_candidates and not feed_disallowed:
        parsed_clocks: list[datetime] = []
        clock_invalid = False
        for ts in raw_clock_candidates:
            parsed = parse_utc_instant_strict(ts)
            if parsed is None or parsed > asof_dt:
                clock_invalid = True
                break
            parsed_clocks.append(parsed)
        if not clock_invalid and parsed_clocks:
            latest_feed_dt = max(parsed_clocks)
            feed_status, feed_staleness = evaluate_feed_clock_freshness(
                latest_feed_dt,
                asof_dt,
                max_allowed_staleness_sec=max_allowed_staleness_sec,
            )
    feed_is_stale = feed_status != "CURRENT"

    clock = SymbolFeedClock(
        symbol=symbol,
        subscribed=subscribed,
        feed=None if feed_disallowed else feed_name,
        last_trade_utc=None if feed_disallowed else last_trade_utc,
        last_quote_utc=None if feed_disallowed else last_quote_utc,
        last_bar_utc=None if feed_disallowed else last_bar_utc,
        staleness_sec=feed_staleness,
        is_stale=feed_is_stale,
        feed_status=feed_status,
    )

    raw_slots: Mapping[str, Any] = {}
    slots_from_inventory = False
    if isinstance(ranking_row, Mapping):
        cand = ranking_row.get("mtf_bar_slots") or ranking_row.get("bar_finality_slots")
        if not isinstance(cand, Mapping):
            inv = ranking_row.get("mtf_bar_inventory")
            if isinstance(inv, Mapping) and isinstance(inv.get("slots"), Mapping):
                cand = inv["slots"]
                slots_from_inventory = True
        if isinstance(cand, Mapping):
            raw_slots = cand

    revising_map: Mapping[str, Any] = {}
    if isinstance(eff_feed_rec, Mapping) and isinstance(
        eff_feed_rec.get("revising_slots"), Mapping
    ):
        revising_map = eff_feed_rec["revising_slots"]

    slot_records: dict[str, SlotFinalityRecord] = {}
    decided_1m: dict[str, Any] | None = None

    for iv in INTRADAY_TIMEFRAME_SLOTS:
        iv_lit = _INTRADAY_LITERAL_MAP[iv]
        rev_info = revising_map.get(iv)
        raw_slot = raw_slots.get(iv) if isinstance(raw_slots.get(iv), Mapping) else None

        if isinstance(rev_info, Mapping) and rev_info.get("is_revising") is True:
            rev_applies = raw_slot is None or raw_slot.get("bar_state") == BAR_STATE_FORMING
            if (
                not rev_applies
                and not rev_info.get("bar_close_utc")
                and not rev_info.get("revising_buckets")
            ):
                rev_applies = True
            if rev_applies:
                slot_records[iv] = SlotFinalityRecord(
                    interval=iv_lit,
                    status="REVISING",
                    bar_state=BAR_STATE_FORMING,
                    bar_complete=False,
                    revision_count=int(rev_info.get("revision_count") or 1),
                    staleness_sec=feed_staleness,
                    reason="FEED_BAR_REVISING",
                )
                continue

        if raw_slot is None:
            if (eff_feed_rec is not None and not subscribed) or (
                not subscribed and bool(subscribed_set) and symbol not in subscribed_set
            ):
                status: SlotFinalityState = "UNSUBSCRIBED"
                reason = "SYMBOL_UNSUBSCRIBED"
            else:
                status = "MISSING"
                reason = "SLOT_NOT_PUBLISHED"
            slot_records[iv] = SlotFinalityRecord(
                interval=iv_lit,
                status=status,
                bar_state=BAR_STATE_UNAVAILABLE,
                bar_complete=False,
                staleness_sec=feed_staleness,
                reason=reason,
            )
            continue

        if (
            slots_from_inventory
            and str(raw_slot.get("bar_state") or BAR_STATE_UNAVAILABLE) == BAR_STATE_UNAVAILABLE
            and not bool(raw_slot.get("bar_complete", False))
        ):
            slot_records[iv] = SlotFinalityRecord(
                interval=iv_lit,
                status="UNAVAILABLE",
                bar_state=BAR_STATE_UNAVAILABLE,
                bar_complete=False,
                bar_close_utc=None,
                vote=None,
                revision_count=int(raw_slot.get("revision_count") or 0),
                staleness_sec=feed_staleness,
                reason=str(raw_slot.get("reason") or "SOURCE_BAR_FINALITY_NOT_ATTESTED"),
                source_ref=str(raw_slot.get("source_ref")) if raw_slot.get("source_ref") else None,
            )
            continue

        evaluated = evaluate_bar_finality(
            raw_slot,
            expected_symbol=symbol,
            expected_interval=iv,
            expected_scan_id=scan_id,
            as_of_utc=asof_utc,
        )
        if iv == "1m":
            decided_1m = evaluated

        bar_state = str(evaluated.get("bar_state") or BAR_STATE_UNAVAILABLE)
        bar_complete = bool(evaluated.get("bar_complete", False))
        # C13: Never show an observed/unattested source_bar_close_utc as a closed bar_close_utc
        bar_close_utc = (
            str(evaluated.get("bar_close_utc") or raw_slot.get("bar_close_utc"))
            if (
                bar_complete
                and bar_state == BAR_STATE_CLOSED
                and (evaluated.get("bar_close_utc") or raw_slot.get("bar_close_utc"))
            )
            else None
        )
        rev_cnt = int(raw_slot.get("revision_count") or 0)
        vote_raw = evaluated.get("vote")
        vote = (
            int(vote_raw) if isinstance(vote_raw, int) and not isinstance(vote_raw, bool) else None
        )
        source_ref = str(raw_slot.get("source_ref")) if raw_slot.get("source_ref") else None
        eval_reason = str(evaluated.get("reason")) if evaluated.get("reason") else None

        if bar_state == BAR_STATE_FORMING:
            slot_status: SlotFinalityState = "REVISING"
        elif feed_disallowed:
            slot_status = "UNAVAILABLE"
            eval_reason = eval_reason or "UNALLOWLISTED_FEED"
        elif not bar_complete or bar_state != BAR_STATE_CLOSED or vote is None:
            slot_status = "UNAVAILABLE"
        elif eff_feed_rec is not None and not subscribed:
            slot_status = "UNSUBSCRIBED"
            eval_reason = eval_reason or "SYMBOL_UNSUBSCRIBED"
        elif feed_status == "UNAVAILABLE":
            slot_status = "UNAVAILABLE"
            eval_reason = eval_reason or "FEED_CLOCK_UNAVAILABLE"
        elif feed_status == "STALE":
            slot_status = "STALE"
            eval_reason = eval_reason or f"FEED_STALE_GT_{max_allowed_staleness_sec}S"
        else:
            slot_status = "CURRENT"

        slot_records[iv] = SlotFinalityRecord(
            interval=iv_lit,
            status=slot_status,
            bar_state=bar_state,
            bar_complete=bar_complete,
            bar_close_utc=bar_close_utc,
            vote=vote,
            revision_count=rev_cnt,
            staleness_sec=feed_staleness,
            reason=eval_reason,
            source_ref=source_ref,
        )

    # Evaluate 1D daily slot strictly via ranking_contract.evaluate_daily_bar_finality
    raw_1d = (
        raw_slots.get(DAILY_TIMEFRAME_SLOT)
        if isinstance(raw_slots.get(DAILY_TIMEFRAME_SLOT), Mapping)
        else None
    )
    if raw_1d is None:
        d1_status: SlotFinalityState = (
            "UNSUBSCRIBED"
            if (not subscribed and subscribed_set and symbol not in subscribed_set)
            else "MISSING"
        )
        slot_records[DAILY_TIMEFRAME_SLOT] = SlotFinalityRecord(
            interval="1D",
            status=d1_status,
            bar_state=BAR_STATE_UNAVAILABLE,
            bar_complete=False,
            staleness_sec=feed_staleness,
            reason="DAILY_SLOT_NOT_PUBLISHED",
        )
    elif (
        slots_from_inventory
        and str(raw_1d.get("prior_bar_state") or BAR_STATE_UNAVAILABLE) == BAR_STATE_UNAVAILABLE
    ):
        slot_records[DAILY_TIMEFRAME_SLOT] = SlotFinalityRecord(
            interval="1D",
            status="UNAVAILABLE",
            bar_state=BAR_STATE_UNAVAILABLE,
            bar_complete=False,
            bar_close_utc=None,
            vote=None,
            revision_count=0,
            staleness_sec=feed_staleness,
            reason=str(raw_1d.get("reason") or "DAILY_BAR_FINALITY_NOT_ATTESTED"),
            source_ref=str(raw_1d.get("source_ref")) if raw_1d.get("source_ref") else None,
        )
    else:
        d1_eval = evaluate_daily_bar_finality(
            raw_1d,
            expected_symbol=symbol,
            expected_scan_id=scan_id,
            as_of_utc=asof_utc,
            one_minute_slot=decided_1m,
        )
        prior_state = str(d1_eval.get("prior_bar_state") or BAR_STATE_UNAVAILABLE)
        d1_vote_raw = d1_eval.get("vote")
        d1_vote = (
            int(d1_vote_raw)
            if isinstance(d1_vote_raw, int) and not isinstance(d1_vote_raw, bool)
            else None
        )
        d1_reason = str(d1_eval.get("reason")) if d1_eval.get("reason") else None
        d1_complete = prior_state == BAR_STATE_CLOSED and d1_vote is not None
        if not d1_complete or feed_disallowed:
            d1_status = "UNAVAILABLE"
            if feed_disallowed:
                d1_reason = d1_reason or "UNALLOWLISTED_FEED"
        elif eff_feed_rec is not None and not subscribed:
            d1_status = "UNSUBSCRIBED"
            d1_reason = d1_reason or "SYMBOL_UNSUBSCRIBED"
        elif feed_status == "UNAVAILABLE":
            d1_status = "UNAVAILABLE"
            d1_reason = d1_reason or "FEED_CLOCK_UNAVAILABLE"
        elif feed_status == "STALE":
            d1_status = "STALE"
            d1_reason = d1_reason or f"FEED_STALE_GT_{max_allowed_staleness_sec}S"
        else:
            d1_status = "CURRENT"

        slot_records[DAILY_TIMEFRAME_SLOT] = SlotFinalityRecord(
            interval="1D",
            status=d1_status,
            bar_state=prior_state,
            bar_complete=d1_complete,
            bar_close_utc=(
                str(raw_1d.get("prior_close_utc")) if raw_1d.get("prior_close_utc") else None
            ),
            vote=d1_vote,
            revision_count=0,
            staleness_sec=feed_staleness,
            reason=d1_reason,
            source_ref=str(raw_1d.get("source_ref")) if raw_1d.get("source_ref") else None,
        )

    return clock, slot_records


def build_terminal_generation_manifest(
    *,
    manifest_dir: Path | None = None,
    focused_symbol: str | None = None,
    asof_utc: str | None = None,
    evaluated_at_utc: str | None = None,
    feed_snapshot: Mapping[str, Any] | None = None,
    ranking_manifest: Mapping[str, Any] | None = None,
    max_allowed_staleness_sec: int = MAX_ALLOWED_STALENESS_SEC,
) -> TerminalManifestV1:
    """Build a deterministic, content-addressed ``TerminalManifestV1`` snapshot.

    Reads only local manifest files (or caller-supplied in-memory snapshots) with zero
    broker writes and zero external network calls. Evaluates feed liveness strictly
    against ``evaluated_at_utc`` (or explicit ``asof_utc``, else current UTC read time)
    while keeping ``generation_hash`` content-addressed.
    """
    mdir = resolve_terminal_manifest_dir(manifest_dir)
    eff_feed = (
        feed_snapshot
        if feed_snapshot is not None
        else load_terminal_feed_snapshot(manifest_dir=mdir)
    )
    eff_ranking = (
        ranking_manifest
        if ranking_manifest is not None
        else (
            _load_json_safe(mdir / "grand_market_ranking_manifest.json")
            or _load_json_safe(mdir / "live_whole_market_movers_manifest.json")
            or _load_json_safe(mdir / "live_watchlist_manifest.json")
        )
    )

    decision_scan_utc: str | None = None
    scan_id: str | None = None
    ranking_status: str | None = None
    if isinstance(eff_ranking, Mapping):
        for k in ("as_of_utc", "asof_utc", "generated_at_utc", "scan_utc", "published_at_utc"):
            if eff_ranking.get(k):
                decision_scan_utc = str(eff_ranking[k])
                break
        if eff_ranking.get("scan_id"):
            scan_id = str(eff_ranking["scan_id"])
        elif eff_ranking.get("generated_at_utc") and eff_ranking.get("scan_code_digest"):
            gen_ts = str(eff_ranking["generated_at_utc"]).strip()
            digest = str(eff_ranking["scan_code_digest"]).strip()
            scan_id = f"{gen_ts}@{digest[:16]}"
        if eff_ranking.get("ranking_status"):
            ranking_status = str(eff_ranking["ranking_status"])
        elif eff_ranking.get("status"):
            ranking_status = str(eff_ranking["status"])

    feed_pub_utc = (
        str(eff_feed.get("published_at_utc"))
        if isinstance(eff_feed, Mapping) and eff_feed.get("published_at_utc")
        else None
    )

    # Evaluate liveness against actual read evaluation time (now UTC) unless explicitly pinned
    eval_dt = (
        _parse_utc(evaluated_at_utc)
        if evaluated_at_utc is not None
        else (_parse_utc(asof_utc) if asof_utc is not None else datetime.now(UTC))
    )
    if eval_dt is None:
        eval_dt = datetime.now(UTC)
    eff_eval_utc = eval_dt.isoformat()

    # R3 (Erratum 01 C44): Evaluate ranking freshness against eval_dt -> UNAVAILABLE_STALE
    if isinstance(eff_ranking, Mapping):
        raw_rs = str(ranking_status or "").strip().upper()
        if raw_rs and raw_rs not in {"CURRENT", "OK", "ACTIVE"}:
            ranking_status = raw_rs
        else:
            scan_dt = parse_utc_instant_strict(decision_scan_utc) if decision_scan_utc else None
            raw_ceiling = eff_ranking.get("freshness_ceiling_seconds") or eff_ranking.get(
                "max_age_sec"
            )
            ceiling_sec = (
                int(raw_ceiling)
                if isinstance(raw_ceiling, (int, float))
                and not isinstance(raw_ceiling, bool)
                and raw_ceiling > 0
                else SOURCE_FRESHNESS_CEILING_SECONDS
            )
            if scan_dt is None:
                ranking_status = "CURRENT" if raw_rs == "CURRENT" else "UNAVAILABLE"
            else:
                age = eval_dt - scan_dt
                if age < timedelta(0):
                    ranking_status = UNAVAILABLE_INVALID
                elif age >= timedelta(seconds=ceiling_sec):
                    ranking_status = UNAVAILABLE_STALE
                else:
                    ranking_status = "CURRENT"

    content_asof_raw = asof_utc or feed_pub_utc or decision_scan_utc
    content_asof_dt = _parse_utc(content_asof_raw) if content_asof_raw else None
    eff_asof_utc = (
        content_asof_dt.isoformat()
        if content_asof_dt is not None
        else eval_dt.replace(microsecond=0).isoformat()
    )
    eff_scan_id = scan_id or "terminal-unscanned"

    ranking_rows, ranking_meta = extract_canonical_ranking_rows(eff_ranking)
    raw_feed_symbols = eff_feed.get("symbols") if isinstance(eff_feed, Mapping) else None
    feed_symbols: Mapping[str, Any] = (
        raw_feed_symbols if isinstance(raw_feed_symbols, Mapping) else {}
    )
    subscribed_set = {
        str(s).strip().upper()
        for s in (eff_feed.get("subscribed_symbols", []) if isinstance(eff_feed, Mapping) else [])
        if str(s).strip()
    }

    all_symbols = sorted(
        {str(s).strip().upper() for s in ranking_rows}
        | {str(s).strip().upper() for s in feed_symbols}
        | subscribed_set
    )

    # R8: Never inject an arbitrary query focused_symbol into symbol_focus_bus.available_symbols.
    req_sym = str(focused_symbol or "").strip().upper()
    if req_sym:
        eff_focus: str | None = req_sym
        focus_state: Literal["FOCUSED", "UNAVAILABLE"] = (
            "FOCUSED" if req_sym in all_symbols else "UNAVAILABLE"
        )
    elif all_symbols:
        primary_focus = ranking_meta.get("primary_focus_symbol")
        eff_focus = (
            str(primary_focus)
            if isinstance(primary_focus, str) and primary_focus in all_symbols
            else all_symbols[0]
        )
        focus_state = "FOCUSED"
    else:
        # Fail closed: never fabricate a default symbol (e.g. NVDA) when universe is empty
        eff_focus = None
        focus_state = "UNAVAILABLE"

    clocks: dict[str, SymbolFeedClock] = {}
    all_finality: dict[str, dict[str, SlotFinalityRecord]] = {}

    for sym in all_symbols:
        f_rec = feed_symbols.get(sym) if isinstance(feed_symbols.get(sym), Mapping) else None
        r_row = ranking_rows.get(sym)
        clock, slots = _classify_symbol_slots(
            symbol=sym,
            asof_dt=eval_dt,
            asof_utc=eff_eval_utc,
            scan_id=eff_scan_id,
            ranking_row=r_row,
            feed_rec=f_rec,
            subscribed_set=subscribed_set,
            max_allowed_staleness_sec=max_allowed_staleness_sec,
        )
        clocks[sym] = clock
        all_finality[sym] = slots

    focused_clock = clocks.get(eff_focus) if eff_focus is not None else None
    focused_slots = all_finality.get(eff_focus, {}) if eff_focus is not None else {}
    if eff_focus is not None and eff_focus not in clocks:
        focused_clock, focused_slots = _classify_symbol_slots(
            symbol=eff_focus,
            asof_dt=eval_dt,
            asof_utc=eff_eval_utc,
            scan_id=eff_scan_id,
            ranking_row=None,
            feed_rec=None,
            subscribed_set=subscribed_set,
            max_allowed_staleness_sec=max_allowed_staleness_sec,
        )
    focused_feed_status: FeedClockStatus = (
        focused_clock.feed_status if focused_clock is not None else "UNAVAILABLE"
    )
    fully_evidenced = (
        eff_focus is not None
        and focused_feed_status == "CURRENT"
        and all(
            (iv in focused_slots and focused_slots[iv].status == "CURRENT")
            for iv in MTF_TIMEFRAME_SLOTS
        )
    )

    draft_dict: dict[str, Any] = {
        "schema_version": TERMINAL_MANIFEST_SCHEMA,
        "terminal_id": TERMINAL_ID,
        "asof_utc": eff_asof_utc,
        "evaluated_at_utc": eff_eval_utc,
        "decision_scan_utc": decision_scan_utc,
        "scan_id": scan_id,
        "ranking_status": ranking_status,
        "max_allowed_staleness_sec": int(max_allowed_staleness_sec),
        "focused_symbol": eff_focus,
        "feed_status": focused_feed_status,
        "symbol_focus_bus": SymbolFocusBus(
            focused_symbol=eff_focus,
            focus_state=focus_state,
            available_symbols=all_symbols,
        ).model_dump(),
        "symbol_feed_clocks": {k: v.model_dump() for k, v in clocks.items()},
        "focused_slot_finality": {k: v.model_dump() for k, v in focused_slots.items()},
        "all_symbols_slot_finality": {
            sym: {iv: rec.model_dump() for iv, rec in smap.items()}
            for sym, smap in all_finality.items()
        },
        "fully_evidenced_5tf": fully_evidenced,
        "ranked_symbols_count": int(ranking_meta["ranked_symbols_count"]),
        "disarmed_candidates_count": int(ranking_meta["disarmed_candidates_count"]),
        "disarmed_symbols_count": int(ranking_meta["disarmed_symbols_count"]),
        "deterministic_disarmer_triage_only": True,
        "dockview_layout": json.loads(json.dumps(DOCKVIEW_LAYOUT_DEFAULT)),
        "upstream_pins": json.loads(json.dumps(LOCKED_UPSTREAM_PINS)),
        "safety": TerminalSafetyInvariants().model_dump(),
    }
    gen_hash = compute_generation_hash(draft_dict)
    draft_dict["generation_hash"] = gen_hash
    return TerminalManifestV1.model_validate(draft_dict)


__all__ = [
    "DOCKVIEW_LAYOUT_DEFAULT",
    "GRAND_RANKING_TRACK_PRECEDENCE",
    "LOCKED_UPSTREAM_PINS",
    "MAX_ALLOWED_STALENESS_SEC",
    "TERMINAL_FEED_MANIFEST_FILENAME",
    "TERMINAL_ID",
    "TERMINAL_MANIFEST_SCHEMA",
    "FeedClockStatus",
    "SlotFinalityRecord",
    "SlotFinalityState",
    "SymbolFeedClock",
    "SymbolFocusBus",
    "TerminalManifestV1",
    "TerminalSafetyInvariants",
    "build_terminal_generation_manifest",
    "compute_generation_hash",
    "evaluate_feed_clock_freshness",
    "extract_canonical_ranking_rows",
    "parse_utc_instant_strict",
    "resolve_terminal_manifest_dir",
]
