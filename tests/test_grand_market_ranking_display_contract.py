"""Display contract for the Grand Market Ranking and live movers widgets (ADR-0021).

The FINOS/OpenBB adapter that renders ``grand_market_ranking_manifest.json`` and
``live_whole_market_movers_manifest.json`` lives outside this repository. This file pins,
against the real scanner, what that display is allowed to conclude from the two manifests:

* the ranking is advisory: its ``top_candidates`` are shown in rank order and a rank never
  makes a symbol tradable;
* a mover that the ranking disarms, or whose scan is missing, stale or invalid, is never
  shown as eligible, whatever descriptive runtime state it has;
* the two manifests are one scan: when either side is unavailable the ranking widget shows
  one explicit UNAVAILABLE row instead of candidates;
* the scanner keeps emitting the envelope that the adapter validates strictly.

The ``_display_*`` functions below are the reference form of that rule. They are executed
here on every run; nothing in this file depends on the external adapter being present.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pathlib
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from tier0_sota.live import scanner
from tier0_sota.live.stage_manifest import SCAN_CODE_DIGEST_FIELD, is_valid_sha256_hex

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
RANKING_SCHEMA = "tier0.grand-market-ranking.v1"
MOVERS_SCHEMA = "tier0.whole-market-movers.v2"
MAX_RANKING_AGE_SECS = 600.0
MAX_RANKING_FUTURE_SKEW_SECS = 60.0
MISSING = "UNAVAILABLE_MISSING"
STALE = "UNAVAILABLE_STALE"
INVALID = "UNAVAILABLE_INVALID"
DIGEST_MISMATCH = "UNAVAILABLE_DIGEST_MISMATCH"
MOVER_ROW_KEYS = ("full_market_top_movers", "early_stage_ignition_movers", "entries")
HARD_GATE_REASONS = ("PENNY_OR_INVALID_PRICE", "WIDE_SPREAD_NOISE", "ILLIQUID_DOLLAR_VOL")

# The 09:16:22.829719Z scan shape: 12,007 scanned, a 15-row ranking, and 36 distinct movers
# that are all disarmed although 15 of them still carry a raw extreme_mover_eligible flag.
GENERATED_AT = "2026-12-03T09:16:22.829719+00:00"
NOW = datetime(2026, 12, 3, 9, 16, 58, tzinfo=UTC)
SCAN_DIGEST = hashlib.sha256(b"item400-0916-generated-fixture").hexdigest()
OTHER_DIGEST = hashlib.sha256(b"item400-other-release").hexdigest()
RANKED = (
    *("SOXX", "SMH", "QQQ", "TQQQ", "SPY", "IWM", "XLK", "AVGO", "AMD", "MU"),
    *("TSM", "META", "MSFT", "AAPL", "VOO", "PLTR"),
)
RAW_ELIGIBLE = (
    *("JEM", "ARQQ", "SILC", "IONX", "NTSK", "CRWD", "MSTR", "BLBD", "NVDA", "SOXL"),
    *("SOXS", "CORD", "NVDL", "ANT", "NVD"),
)
SWEEP_ONLY = (
    *("EZGO", "BKYI", "CETX", "DGLY", "FFIE", "GFAI", "HOLO", "ICCT", "JAGX", "KTRA"),
    *("LIXT", "MULN", "NUWE", "OCEA", "PRSO", "QLGN", "RELI"),
)
EARLY_ONLY = ("SINT", "TOVX", "UAVS", "VERB")
QUARANTINE_ONLY = ("ATNF", "BTTR", "CYN", "DRMA", "EDBL")
FULL = (*SWEEP_ONLY, *RAW_ELIGIBLE[:8])
EARLY = (*EARLY_ONLY, *SWEEP_ONLY[:7], *RAW_ELIGIBLE[4:8])
MOVERS = (*FULL, *EARLY_ONLY, *RAW_ELIGIBLE[8:])


# --------------------------------------------------------------------------------------
# Reference display rule
# --------------------------------------------------------------------------------------


def _utc_ts(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        return None
    return parsed


def _envelope_status(doc: Mapping[str, Any], schema: str, now: datetime) -> str:
    """Schema, 64-hex scan digest and UTC freshness; "" means current."""
    if doc.get("schema_version") != schema or not is_valid_sha256_hex(doc.get("scan_code_digest")):
        return INVALID
    generated = _utc_ts(doc.get("generated_at_utc"))
    if generated is None:
        return INVALID
    age_secs = (now - generated).total_seconds()
    if age_secs < -MAX_RANKING_FUTURE_SKEW_SECS:
        return INVALID
    return STALE if age_secs > MAX_RANKING_AGE_SECS else ""


def _ranking_status(doc: Mapping[str, Any], now: datetime) -> str:
    """Strict validation of a ranking doc; any safety or structural defect outranks stale."""
    envelope = _envelope_status(doc, RANKING_SCHEMA, now)
    top = doc.get("top_candidates")
    disarmed_symbols = doc.get("disarmed_symbols")
    disarmed_candidates = doc.get("disarmed_candidates")
    universe = doc.get("universe_scanned")
    if (
        envelope == INVALID
        or doc.get("paper_only") is not True
        or doc.get("live_execution_enabled") is not False
        or doc.get("risk_kernel_sha256") != EXPECTED_RISK_SHA256
        or isinstance(universe, bool)
        or not isinstance(universe, int)
        or universe < 0
        or not isinstance(top, list)
        or not isinstance(disarmed_symbols, list)
        or not isinstance(disarmed_candidates, list)
    ):
        return INVALID
    quarantine: set[str] = set()
    for sym in disarmed_symbols:
        if not isinstance(sym, str) or not sym.strip():
            return INVALID
        quarantine.add(sym.strip().upper())
    for cand in disarmed_candidates:
        sym = cand.get("symbol") if isinstance(cand, dict) else None
        if not isinstance(sym, str) or not sym.strip():
            return INVALID
        quarantine.add(sym.strip().upper())
    ranked: set[str] = set()
    for idx, cand in enumerate(top, 1):
        sym = cand.get("symbol") if isinstance(cand, dict) else None
        if not isinstance(sym, str) or not sym.strip():
            return INVALID
        rank = cand.get("grand_rank")
        stamp = cand.get("scan_code_digest", doc.get("scan_code_digest"))
        sym_u = sym.strip().upper()
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank != idx
            or stamp != doc.get("scan_code_digest")
            or sym_u in ranked
            or sym_u in quarantine
        ):
            return INVALID
        ranked.add(sym_u)
    return envelope


def _movers_status(doc: Mapping[str, Any], now: datetime) -> str:
    """The movers manifest has no safety fields of its own: envelope and row lists only."""
    envelope = _envelope_status(doc, MOVERS_SCHEMA, now)
    if envelope == INVALID or any(
        key in doc and not isinstance(doc[key], list) for key in MOVER_ROW_KEYS
    ):
        return INVALID
    return envelope


def _display_gate(
    standalone: Mapping[str, Any] | None,
    movers: Mapping[str, Any] | None,
    now: datetime,
) -> dict[str, Any]:
    """ONE fail-closed gate behind the ranking widget and every movers row.

    ``None`` is an absent manifest. The copy embedded in the movers manifest is read only
    when the standalone ranking is absent; both present but disagreeing on generated_at_utc
    or scan_code_digest is invalid.
    """
    movers_doc: Mapping[str, Any] = movers if movers is not None else {}
    embedded = movers_doc.get("grand_market_ranking")
    ranking: Mapping[str, Any] = standalone if standalone is not None else {}
    if standalone is None and isinstance(embedded, dict):
        ranking = embedded
        ranking_status = _ranking_status(ranking, now)
    elif standalone is None:
        ranking_status = MISSING
    elif isinstance(embedded, dict) and any(
        embedded.get(key) != standalone.get(key) for key in ("generated_at_utc", "scan_code_digest")
    ):
        ranking_status = INVALID
    else:
        ranking_status = _ranking_status(ranking, now)

    movers_status = MISSING if movers is None else _movers_status(movers_doc, now)
    if movers_status:
        reason = movers_status
    elif ranking_status:
        reason = ranking_status
    elif movers_doc.get("scan_code_digest") != ranking.get("scan_code_digest"):
        reason = DIGEST_MISMATCH
    else:
        reason = ""

    disarmed: set[str] = set()
    reasons_by_sym: dict[str, list[str]] = {}
    rank_by_sym: dict[str, int] = {}
    if not ranking_status:
        disarmed.update(str(s).strip().upper() for s in ranking["disarmed_symbols"])
        for cand in ranking["disarmed_candidates"]:
            sym = str(cand["symbol"]).strip().upper()
            disarmed.add(sym)
            reasons_by_sym[sym] = [str(r) for r in cand.get("disarm_reasons") or []]
        for group in (ranking["top_candidates"], *dict(ranking.get("tracks") or {}).values()):
            for cand in group:
                rank_by_sym.setdefault(str(cand["symbol"]).strip().upper(), cand["grand_rank"])
    # One scan: a movers-side failure takes the ranking widget down too. Its sentinel has
    # three statuses, so a digest mismatch reads as invalid there.
    widget_status = ranking_status or (INVALID if reason == DIGEST_MISMATCH else reason)
    return {
        "unavailable_reason": reason,
        "ranking_status": widget_status or "CURRENT",
        "ranking": ranking,
        "scan_code_digest": movers_doc.get("scan_code_digest") or ranking.get("scan_code_digest"),
        "disarmed": disarmed,
        "reasons_by_sym": reasons_by_sym,
        "rank_by_sym": rank_by_sym,
    }


def _display_ranking_rows(gate: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Canonical advisory rows, or one explicit sentinel row when the ranking is unavailable."""
    ranking = gate["ranking"]
    stamp = {
        "scan_generated_at_utc": ranking.get("generated_at_utc") or "",
        "scan_code_digest": ranking.get("scan_code_digest") or "",
    }
    if gate["ranking_status"] != "CURRENT":
        return [
            {
                "grand_rank": None,
                "symbol": "UNAVAILABLE",
                **stamp,
                "status": gate["ranking_status"],
                "advisory_only": True,
                "extreme_mover_eligible": False,
            }
        ]
    keys = ("grand_rank", "symbol", "tv_symbol", "side", "grand_rank_score")
    tiers = ("opportunity_track", "confidence_tier", "symbol_quality_tier")
    return [
        {
            **{key: cand[key] for key in (*keys, *tiers)},
            **stamp,
            "universe_scanned": ranking["universe_scanned"],
            "disarmed_count": ranking["summary"]["disarmed_count"],
            "status": "CURRENT",
            "advisory_only": True,
            "extreme_mover_eligible": False,
        }
        for cand in ranking["top_candidates"]
    ]


def _display_mover_row(
    raw: Mapping[str, Any],
    gate: Mapping[str, Any],
    runtime: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """The eligibility rule: quarantine and availability first, the label afterwards."""
    sym = str(raw.get("symbol") or "").upper()
    reasons = [*gate["reasons_by_sym"].get(sym, []), *(raw.get("disarm_reasons") or [])]
    is_disarmed = sym in gate["disarmed"] or bool(raw.get("disarmed")) or bool(reasons)
    unavailable_reason = str(gate["unavailable_reason"])
    stamp = raw.get("scan_code_digest")
    if not unavailable_reason and stamp is not None and stamp != gate["scan_code_digest"]:
        unavailable_reason = DIGEST_MISMATCH
    effective_eligible = (
        (not is_disarmed)
        and (not unavailable_reason)
        and (bool(raw.get("extreme_mover_eligible")) is True)
    )
    state = dict(runtime or {})
    if sym in state.get("active_positions", {}):
        execution_state = f"ACTIVE_POSITION:{state['active_positions'][sym]}"
    elif sym in state.get("reentry_cooldowns", {}):
        execution_state = f"REENTRY_COOLDOWN:{state['reentry_cooldowns'][sym]}"
    elif sym in state.get("reverse_candidates", {}):
        execution_state = f"REVERSE_CANDIDATE:{state['reverse_candidates'][sym]}"
    elif unavailable_reason:
        execution_state = unavailable_reason
    elif is_disarmed:
        execution_state = "DISARMED"
    elif effective_eligible:
        execution_state = "ELIGIBLE"
    else:
        execution_state = "WATCH"
    return {
        "symbol": sym,
        "execution_state": execution_state,
        "extreme_mover_eligible": effective_eligible,
        "grand_rank": gate["rank_by_sym"].get(sym),
        "disarm_reasons": reasons,
    }


def _row_list(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _display_mover_rows(
    movers: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
    runtime: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Every distinct mover of the manifest, or one sentinel when an unavailable feed is empty."""
    doc: Mapping[str, Any] = movers if movers is not None else {}
    lists = {key: _row_list(doc.get(key)) for key in MOVER_ROW_KEYS}
    entries = {str(r.get("symbol") or "").upper(): r for r in lists["entries"]}
    merged: dict[str, dict[str, Any]] = {}
    for key in MOVER_ROW_KEYS:
        for row in lists[key]:
            sym = str(row.get("symbol") or "").upper()
            if sym and sym not in merged:
                # Sweep fields win; fields only the entries row has (the raw flag) stay.
                merged[sym] = {**entries.get(sym, {}), **row}
    out = [_display_mover_row(row, gate, runtime) for row in merged.values()]
    if not out and gate["unavailable_reason"]:
        out = [
            {
                "symbol": "UNAVAILABLE",
                "execution_state": gate["unavailable_reason"],
                "extreme_mover_eligible": False,
                "grand_rank": None,
                "disarm_reasons": [],
            }
        ]
    return out


# --------------------------------------------------------------------------------------
# Fixture: the real scanner builds the ranking
# --------------------------------------------------------------------------------------


def _ranked_candidate(symbol: str) -> dict[str, Any]:
    """A liquid, fully aligned leader that the real builder ranks."""
    return {
        "symbol": symbol,
        "exchange": "NASDAQ",
        "last_price": 142.50,
        "daily_change_pct": 4.2,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 3.2,
        "tod_rvol": 3.8,
        "bar_vol_ratio": 4.6,
        "vol_zscore": 3.9,
        "vol_buildup_ratio": 2.6,
        "hidden_volume_ratio": 2.4,
        "darkpool_trf_ratio": 0.48,
        "vwap_dist_pct": 1.4,
        "natr_pct": 0.015,
        "technical_alignment_score": 88.0,
        "first_hint_uv_ignition": True,
        "is_flagship_liquid": True,
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
            "intervals_available_count": 5,
        },
        "historical_context": {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "n_ignition_events": 35,
            "n_reconcile_events": 12,
            "ignition_1r_hit_rate": 0.62,
            "ignition_stop_survival_rate": 0.84,
            "reconcile_reversal_hit_rate": 0.72,
        },
    }


def _disarmed_mover(symbol: str, idx: int) -> dict[str, Any]:
    """A mover that one of the builder's hard gates disarms: price, spread or liquidity."""
    row: dict[str, Any] = {
        "symbol": symbol,
        "exchange": "NASDAQ",
        "last_price": 24.0 + idx,
        "daily_change_pct": 9.0 + idx * 0.3,
        "dollar_vol": 30_000_000.0,
        "spread_bps": 9.0,
        "tod_rvol": 3.0,
        "extreme_mover_eligible": symbol in RAW_ELIGIBLE,
    }
    if idx % 3 == 0:
        row["last_price"] = 1.2 + idx * 0.01
    elif idx % 3 == 1:
        row["spread_bps"] = 41.0 + idx
    else:
        row["dollar_vol"] = 600_000.0 + idx * 10_000.0
    return row


def _mover_row(symbol: str, *, entry: bool) -> dict[str, Any]:
    row = _disarmed_mover(symbol, MOVERS.index(symbol)) if symbol in MOVERS else {"symbol": symbol}
    row = {**row, SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    if not entry:
        # As in the scanner's manifest, only ``entries`` rows carry the eligibility flag.
        row.pop("extreme_mover_eligible", None)
    return row


@pytest.fixture(scope="module")
def scan(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the real ``build_grand_market_ranking`` once, with no host manifest in reach."""
    root = tmp_path_factory.mktemp("item400")
    manifest_dir = root / "manifests"
    manifest_dir.mkdir()
    out_file = manifest_dir / scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME
    candidates = [
        *(_ranked_candidate(sym) for sym in RANKED),
        *(_disarmed_mover(sym, idx) for idx, sym in enumerate(MOVERS)),
    ]
    # Not candidates of their own: the builder quarantines them by membership only.
    snap_meta = {
        sym: {"symbol": sym, "last_price": 0.8, "dollar_vol": 100_000.0, "spread_bps": 80.0}
        for sym in QUARANTINE_ONLY
    }
    ranking = scanner.build_grand_market_ranking(
        candidates,
        snap_meta=snap_meta,
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
        macro_regime=1,
        active_session="PRE_MARKET",
        universe_scanned=12007,
        generated_at_utc=GENERATED_AT,
        output_path=out_file,
        calibration_study_path=root / "no_calibration_study.json",
        manifest_dir=manifest_dir,
        top_n=15,
        scan_code_digest=SCAN_DIGEST,
    )
    movers = {
        "schema_version": MOVERS_SCHEMA,
        "generated_at_utc": GENERATED_AT,
        SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST,
        "feed_sources": ["alpaca_boats", "finra_trf_exchange_d"],
        "early_stage_ignition_movers": [_mover_row(sym, entry=False) for sym in EARLY],
        "full_market_top_movers": [_mover_row(sym, entry=False) for sym in FULL],
        "grand_market_ranking": copy.deepcopy(ranking),
        "entries": [_mover_row(sym, entry=True) for sym in RAW_ELIGIBLE],
    }
    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    return {"ranking": ranking, "movers": movers, "persisted": persisted}


def _controls(scan: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
    """Movers plus two undisarmed rows: a raw-eligible one and the rank-1 symbol, not eligible."""
    top = [c["symbol"] for c in scan["ranking"]["top_candidates"]]
    positive, rank_one = top[7], top[0]
    movers = copy.deepcopy(scan["movers"])
    movers["entries"].append(
        {"symbol": positive, "extreme_mover_eligible": True, SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    )
    movers["entries"].append(
        {"symbol": rank_one, "extreme_mover_eligible": False, SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    )
    return movers, positive, rank_one


# --------------------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------------------


def test_real_builder_emits_the_envelope_the_display_validates(scan: dict[str, Any]) -> None:
    ranking = scan["ranking"]
    assert scanner.GRAND_MARKET_RANKING_SCHEMA_VERSION == RANKING_SCHEMA
    assert ranking["schema_version"] == RANKING_SCHEMA
    assert ranking["paper_only"] is True
    assert ranking["live_execution_enabled"] is False
    assert ranking["risk_kernel_sha256"] == EXPECTED_RISK_SHA256 == scanner.RISK_KERNEL_SHA256
    risk_bytes = (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    assert hashlib.sha256(risk_bytes).hexdigest() == EXPECTED_RISK_SHA256
    assert SCAN_CODE_DIGEST_FIELD == "scan_code_digest"
    assert is_valid_sha256_hex(ranking["scan_code_digest"])
    assert ranking["scan_code_digest"] == SCAN_DIGEST
    assert ranking["generated_at_utc"] == GENERATED_AT
    assert _utc_ts(ranking["generated_at_utc"]) is not None
    assert ranking["universe_scanned"] == 12007
    # The file the display reads is the document the scanner embeds in the movers manifest.
    assert scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME == "grand_market_ranking_manifest.json"
    assert scan["persisted"] == ranking == scan["movers"]["grand_market_ranking"]

    top = ranking["top_candidates"]
    assert len(top) == 15
    assert [c["grand_rank"] for c in top] == list(range(1, 16))
    assert {c["symbol"] for c in top} < set(RANKED)
    assert all(c[SCAN_CODE_DIGEST_FIELD] == SCAN_DIGEST for c in top)
    assert [c["grand_rank_score"] for c in top] == sorted(
        (c["grand_rank_score"] for c in top), reverse=True
    )

    disarmed = {c["symbol"]: c for c in ranking["disarmed_candidates"]}
    assert set(disarmed) == set(MOVERS)
    assert len(MOVERS) == 36 and len(set(MOVERS)) == 36
    assert ranking["disarmed_symbols"] == sorted({*MOVERS, *QUARANTINE_ONLY})
    assert ranking["summary"]["disarmed_count"] == len(ranking["disarmed_symbols"]) == 41
    assert set(ranking["disarmed_symbols"]).isdisjoint(c["symbol"] for c in top)
    for cand in disarmed.values():
        assert cand["grand_rank"] is None
        assert cand["confidence_tier"] == "DISARMED_FALSE_ALARM"
        assert isinstance(cand["disarm_reasons"], list) and cand["disarm_reasons"]
        assert all(isinstance(r, str) and r for r in cand["disarm_reasons"])
        assert any(r.startswith(HARD_GATE_REASONS) for r in cand["disarm_reasons"])
        assert cand[SCAN_CODE_DIGEST_FIELD] == SCAN_DIGEST
    # A ranking row never states eligibility: the display cannot read one from it.
    assert not any("extreme_mover_eligible" in c for c in (*top, *disarmed.values()))
    assert _ranking_status(ranking, NOW) == ""
    assert _movers_status(scan["movers"], NOW) == ""


def test_movers_fixture_has_the_0916_shape(scan: dict[str, Any]) -> None:
    movers = scan["movers"]
    assert [len(movers[key]) for key in MOVER_ROW_KEYS] == [25, 15, 15]
    distinct = list(dict.fromkeys(r["symbol"] for key in MOVER_ROW_KEYS for r in movers[key]))
    assert distinct == list(MOVERS)
    raw_eligible = [
        r["symbol"]
        for key in MOVER_ROW_KEYS
        for r in movers[key]
        if r.get("extreme_mover_eligible") is True
    ]
    assert raw_eligible == list(RAW_ELIGIBLE)
    assert len(raw_eligible) == 15
    # The movers manifest carries no safety fields of its own.
    for key in ("paper_only", "live_execution_enabled", "risk_kernel_sha256"):
        assert key not in movers
    assert (NOW - datetime.fromisoformat(GENERATED_AT)).total_seconds() < 60.0


def test_ranking_widget_shows_the_canonical_15_rows_as_advisory_only(scan: dict[str, Any]) -> None:
    ranking = scan["ranking"]
    rows = _display_ranking_rows(_display_gate(ranking, scan["movers"], NOW))
    assert len(rows) == 15
    for row, cand in zip(rows, ranking["top_candidates"], strict=True):
        for key in (
            "grand_rank",
            "symbol",
            "tv_symbol",
            "side",
            "grand_rank_score",
            "opportunity_track",
            "confidence_tier",
            "symbol_quality_tier",
        ):
            assert row[key] == cand[key], (cand["symbol"], key)
        assert row["scan_generated_at_utc"] == GENERATED_AT
        assert row["scan_code_digest"] == SCAN_DIGEST
        assert row["universe_scanned"] == 12007
        assert row["disarmed_count"] == 41
        assert row["status"] == "CURRENT"
        assert row["advisory_only"] is True
        assert row["extreme_mover_eligible"] is False
    # The embedded copy gives the same rows when the standalone file is absent.
    assert _display_ranking_rows(_display_gate(None, scan["movers"], NOW)) == rows


def test_all_36_disarmed_movers_are_cleared_including_the_15_raw_eligible(
    scan: dict[str, Any],
) -> None:
    gate = _display_gate(scan["ranking"], scan["movers"], NOW)
    assert gate["unavailable_reason"] == ""
    rows = _display_mover_rows(scan["movers"], gate)
    assert [r["symbol"] for r in rows] == list(MOVERS)
    assert len(rows) == 36
    for row in rows:
        assert row["execution_state"] == "DISARMED", row["symbol"]
        assert row["extreme_mover_eligible"] is False, row["symbol"]
        assert row["grand_rank"] is None, row["symbol"]
        assert row["disarm_reasons"], row["symbol"]
    by_sym = {r["symbol"]: r for r in rows}
    assert [s for s in RAW_ELIGIBLE if by_sym[s]["execution_state"] == "ELIGIBLE"] == []
    assert sum(1 for s in RAW_ELIGIBLE if by_sym[s]["extreme_mover_eligible"]) == 0

    # Membership in disarmed_symbols is enough: no candidate record, no row-level reasons.
    for sym in QUARANTINE_ONLY:
        row = _display_mover_row({"symbol": sym, "extreme_mover_eligible": True}, gate)
        assert (row["execution_state"], row["extreme_mover_eligible"]) == ("DISARMED", False)
        assert row["disarm_reasons"] == []


@pytest.mark.parametrize(
    ("variant", "fallback_state"),
    [
        ("disarmed", "DISARMED"),
        ("ranking_missing", MISSING),
        ("scan_stale", STALE),
        ("bad_risk_hash", INVALID),
        ("digest_mismatch", DIGEST_MISMATCH),
    ],
)
def test_flag_clears_independently_of_the_descriptive_state(
    scan: dict[str, Any], variant: str, fallback_state: str
) -> None:
    movers, positive, rank_one = _controls(scan)
    standalone: dict[str, Any] | None = copy.deepcopy(scan["ranking"])
    now = NOW
    if variant == "ranking_missing":
        standalone = None
        del movers["grand_market_ranking"]
    elif variant == "scan_stale":
        now = NOW + timedelta(seconds=601)
    elif variant == "bad_risk_hash":
        assert standalone is not None
        standalone["risk_kernel_sha256"] = "0" * 64
        movers["grand_market_ranking"]["risk_kernel_sha256"] = "0" * 64
    elif variant == "digest_mismatch":
        movers[SCAN_CODE_DIGEST_FIELD] = OTHER_DIGEST
    runtime = {
        "active_positions": {"NVDA": "ALPACA_PA1", positive: "ALPACA_PA2"},
        "reentry_cooldowns": {"CRWD": "ALPACA_PA2"},
        "reverse_candidates": {"MSTR": "ALPACA_PA3"},
    }
    expected = {
        "NVDA": "ACTIVE_POSITION:ALPACA_PA1",
        "CRWD": "REENTRY_COOLDOWN:ALPACA_PA2",
        "MSTR": "REVERSE_CANDIDATE:ALPACA_PA3",
        positive: "ACTIVE_POSITION:ALPACA_PA2",
        # The WATCH cell: undisarmed and raw-ineligible. WATCH is the lowest label, so it
        # is displaced by the unavailable reason while the flag stays cleared either way.
        rank_one: "WATCH" if variant == "disarmed" else fallback_state,
    }
    rows = _display_mover_rows(movers, _display_gate(standalone, movers, now), runtime)
    by_sym = {r["symbol"]: r for r in rows}
    assert set(by_sym) == {*MOVERS, positive, rank_one}
    for sym, row in by_sym.items():
        assert row["execution_state"] == expected.get(sym, fallback_state), sym
        if sym == positive and variant == "disarmed":
            # Undisarmed, available and raw-eligible: the flag survives a descriptive label.
            assert row["extreme_mover_eligible"] is True
        else:
            assert row["extreme_mover_eligible"] is False, sym
    assert [s for s, r in by_sym.items() if r["execution_state"] == "ELIGIBLE"] == []


def test_positive_control_and_ranking_confers_no_eligibility(scan: dict[str, Any]) -> None:
    movers, positive, rank_one = _controls(scan)
    gate = _display_gate(scan["ranking"], movers, NOW)
    by_sym = {r["symbol"]: r for r in _display_mover_rows(movers, gate)}
    assert len(by_sym) == 38
    assert by_sym[positive]["execution_state"] == "ELIGIBLE"
    assert by_sym[positive]["extreme_mover_eligible"] is True
    assert by_sym[positive]["grand_rank"] == 8
    assert by_sym[rank_one]["execution_state"] == "WATCH"
    assert by_sym[rank_one]["extreme_mover_eligible"] is False
    assert by_sym[rank_one]["grand_rank"] == 1
    assert [s for s, r in by_sym.items() if r["execution_state"] == "ELIGIBLE"] == [positive]
    # Row-level quarantine markers and a foreign digest stamp block the positive control too.
    for extra, state in (
        ({"disarmed": True}, "DISARMED"),
        ({"disarm_reasons": ["WIDE_SPREAD_NOISE(41.0bps)"]}, "DISARMED"),
        ({SCAN_CODE_DIGEST_FIELD: OTHER_DIGEST}, DIGEST_MISMATCH),
    ):
        row = _display_mover_row(
            {"symbol": positive, "extreme_mover_eligible": True, **extra}, gate
        )
        assert (row["execution_state"], row["extreme_mover_eligible"]) == (state, False)


def _both(mutate: Callable[[dict[str, Any]], Any]) -> Callable[..., tuple[Any, Any]]:
    """Apply one defect to the standalone ranking and to its embedded copy."""

    def _apply(ranking: dict[str, Any], movers: dict[str, Any]) -> tuple[Any, Any]:
        mutate(ranking)
        mutate(movers["grand_market_ranking"])
        return ranking, movers

    return _apply


def _restamp(node: Any, value: Any) -> None:
    if isinstance(node, dict):
        if SCAN_CODE_DIGEST_FIELD in node:
            node[SCAN_CODE_DIGEST_FIELD] = value
        for child in node.values():
            _restamp(child, value)
    elif isinstance(node, list):
        for child in node:
            _restamp(child, value)


def _bad_digest(value: Any) -> Callable[..., tuple[Any, Any]]:
    """One consistent but malformed digest everywhere: only its shape is wrong."""

    def _apply(ranking: dict[str, Any], movers: dict[str, Any]) -> tuple[Any, Any]:
        _restamp(ranking, value)
        _restamp(movers, value)
        return ranking, movers

    return _apply


def _missing_ranking(ranking: dict[str, Any], movers: dict[str, Any]) -> tuple[Any, Any]:
    del movers["grand_market_ranking"]
    return None, movers


def _embedded_differs(key: str, value: Any) -> Callable[..., tuple[Any, Any]]:
    def _apply(ranking: dict[str, Any], movers: dict[str, Any]) -> tuple[Any, Any]:
        movers["grand_market_ranking"][key] = value
        return ranking, movers

    return _apply


def _unavailable_cases() -> list[Any]:
    """(mutation, clock offset secs, ranking status, movers reason, movers sentinel)."""

    def case(
        name: str,
        mutate: Callable[..., tuple[Any, Any]],
        ranking: str = INVALID,
        movers: str = INVALID,
        *,
        offset: int = 0,
        sentinel: bool = False,
    ) -> Any:
        return pytest.param(mutate, offset, ranking, movers, sentinel, id=name)

    def same(ranking: dict[str, Any], movers: dict[str, Any]) -> tuple[Any, Any]:
        return ranking, movers

    return [
        case("missing_ranking", _missing_ranking, MISSING, MISSING),
        case("missing_movers", lambda r, m: (r, None), MISSING, MISSING, sentinel=True),
        case("stale_scan", same, STALE, STALE, offset=566),
        case("future_scan", same, offset=-97),
        case("bad_risk_hash", _both(lambda d: d.update(risk_kernel_sha256="0" * 64))),
        case("risk_hash_absent", _both(lambda d: d.pop("risk_kernel_sha256"))),
        case("paper_only_false", _both(lambda d: d.update(paper_only=False))),
        case("live_execution_enabled", _both(lambda d: d.update(live_execution_enabled=True))),
        case("wrong_schema", _both(lambda d: d.update(schema_version="tier0.other.v1"))),
        case("bad_digest_uppercase", _bad_digest(SCAN_DIGEST.upper())),
        case("bad_digest_63_chars", _bad_digest(SCAN_DIGEST[:63])),
        case("bad_digest_null", _bad_digest(None)),
        case("embedded_digest_differs", _embedded_differs(SCAN_CODE_DIGEST_FIELD, OTHER_DIGEST)),
        case("embedded_generated_differs", _embedded_differs("generated_at_utc", "2026-12-03Z")),
        case(
            "movers_digest_mismatch",
            lambda r, m: (r, {**m, SCAN_CODE_DIGEST_FIELD: OTHER_DIGEST}),
            INVALID,
            DIGEST_MISMATCH,
        ),
        case(
            "movers_wrong_schema",
            lambda r, m: (r, {**m, "schema_version": "tier0.whole-market-movers.v1"}),
        ),
        case(
            "movers_envelope_stale",
            lambda r, m: (r, {**m, "generated_at_utc": "2026-12-03T09:06:22+00:00"}),
            STALE,
            STALE,
        ),
        case("generated_at_naive", _both(lambda d: d.update(generated_at_utc=GENERATED_AT[:-6]))),
        case("disarmed_symbols_absent", _both(lambda d: d.pop("disarmed_symbols"))),
        case("top_rank_gap", _both(lambda d: d["top_candidates"][4].update(grand_rank=7))),
        case(
            "top_candidate_also_disarmed",
            _both(lambda d: d["disarmed_symbols"].append(d["top_candidates"][0]["symbol"])),
        ),
    ]


@pytest.mark.parametrize(
    ("mutate", "clock_offset", "ranking_status", "movers_reason", "movers_sentinel"),
    _unavailable_cases(),
)
def test_unavailable_scans_fail_closed(
    scan: dict[str, Any],
    mutate: Callable[..., tuple[Any, Any]],
    clock_offset: int,
    ranking_status: str,
    movers_reason: str,
    movers_sentinel: bool,
) -> None:
    healthy_movers, positive, rank_one = _controls(scan)
    # Healthy, the positive control is ELIGIBLE: every case below must take that away.
    healthy_gate = _display_gate(scan["ranking"], healthy_movers, NOW)
    healthy = {r["symbol"]: r for r in _display_mover_rows(healthy_movers, healthy_gate)}
    assert healthy[positive]["execution_state"] == "ELIGIBLE"

    standalone, movers = mutate(copy.deepcopy(scan["ranking"]), copy.deepcopy(healthy_movers))
    gate = _display_gate(standalone, movers, NOW + timedelta(seconds=clock_offset))

    ranking_rows = _display_ranking_rows(gate)
    # Whichever side failed, the ranking widget shows its one sentinel row.
    assert ranking_status in {MISSING, STALE, INVALID}
    assert len(ranking_rows) == 1
    assert ranking_rows[0]["symbol"] == "UNAVAILABLE"
    assert ranking_rows[0]["status"] == ranking_status
    assert ranking_rows[0]["grand_rank"] is None
    assert all(r["advisory_only"] is True for r in ranking_rows)
    assert all(r["extreme_mover_eligible"] is False for r in ranking_rows)

    rows = _display_mover_rows(movers, gate)
    if movers_sentinel:
        assert [r["symbol"] for r in rows] == ["UNAVAILABLE"]
    else:
        assert [r["symbol"] for r in rows] == [*MOVERS, positive, rank_one]
    assert {r["execution_state"] for r in rows} == {movers_reason}
    assert all(r["extreme_mover_eligible"] is False for r in rows)
    # A row arriving from any other path is gated the same way, whatever it claims.
    claimed = {"symbol": positive, "extreme_mover_eligible": True, "execution_state": "ELIGIBLE"}
    pushed = _display_mover_row(claimed, gate)
    assert (pushed["execution_state"], pushed["extreme_mover_eligible"]) == (movers_reason, False)


def test_freshness_window_boundaries(scan: dict[str, Any]) -> None:
    movers, positive, _rank_one = _controls(scan)
    generated = datetime.fromisoformat(GENERATED_AT)

    def _states(now: datetime) -> tuple[str, str]:
        gate = _display_gate(scan["ranking"], movers, now)
        by_sym = {r["symbol"]: r for r in _display_mover_rows(movers, gate)}
        return gate["ranking_status"], by_sym[positive]["execution_state"]

    assert _states(generated + timedelta(seconds=600)) == ("CURRENT", "ELIGIBLE")
    assert _states(generated + timedelta(seconds=600, microseconds=1)) == (STALE, STALE)
    assert _states(generated - timedelta(seconds=60)) == ("CURRENT", "ELIGIBLE")
    assert _states(generated - timedelta(seconds=60, microseconds=1)) == (INVALID, INVALID)


def test_real_scan_writes_one_scan_identity_into_both_manifests(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ExtremeMoverScanner.scan`` gives both manifests the envelope the display gate reads."""
    now_utc = datetime(2026, 10, 15, 14, 35, tzinfo=UTC)
    bars_start = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=25)

    def _bars(base_px: float, drift: float, vol: float) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                timestamp=bars_start + timedelta(minutes=idx),
                open=base_px + idx * drift - 0.05,
                high=base_px + idx * drift + 0.15,
                low=base_px + idx * drift - 0.10,
                close=base_px + idx * drift,
                volume=vol * (3.5 if idx == 24 else 1.0),
            )
            for idx in range(25)
        ]

    def _snap(px: float, prev: float, dvol: float) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(price=px),
            latest_quote=SimpleNamespace(bid_price=px - 0.02, ask_price=px + 0.02),
            daily_bar=SimpleNamespace(
                open=prev * 1.01, high=px + 0.2, low=prev, close=px, volume=dvol, vwap=px * 0.99
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev, volume=dvol * 0.35, timestamp=now_utc - timedelta(days=1)
            ),
        )

    bars_by_sym = {
        "SPY": _bars(580.0, 0.05, 50_000.0),
        "QQQ": _bars(500.0, 0.06, 45_000.0),
        "SOXX": _bars(230.0, 0.04, 25_000.0),
        "RSP": _bars(175.0, 0.02, 15_000.0),
        "NVDA": _bars(138.0, 0.22, 120_000.0),
    }
    snaps = {
        "SPY": _snap(581.2, 578.0, 15_000_000.0),
        "QQQ": _snap(501.5, 498.0, 12_000_000.0),
        "SOXX": _snap(231.0, 229.0, 2_000_000.0),
        "RSP": _snap(175.5, 174.8, 1_500_000.0),
        "NVDA": _snap(143.5, 137.0, 18_000_000.0),
    }

    class _FakeScreener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            gainer = SimpleNamespace(symbol="NVDA", price=143.5, percent_change=4.74)
            return SimpleNamespace(gainers=[gainer], losers=[])

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            active = SimpleNamespace(symbol="NVDA", volume=18_000_000.0, trade_count=50_000)
            return SimpleNamespace(most_actives=[active])

    class _FakeData:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            data = {s: bars_by_sym[s] for s in req.symbol_or_symbols if s in bars_by_sym}
            return SimpleNamespace(data=data)

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _FakeTrading:
        def _asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in snaps]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return self._asset(str(sym).upper())

    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))
    out_movers = tmp_path / "live_whole_market_movers_manifest.json"
    sc = scanner.ExtremeMoverScanner(
        screener_client=_FakeScreener(),
        data_client=_FakeData(),
        trading_client=_FakeTrading(),
        pin_symbols=("NVDA",),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "universe_cache.json",
        split_cache_path=tmp_path / "split_cache.json",
        adv20_cache_path=tmp_path / "adv20_cache.json",
        multi_interval_manifest_path=tmp_path / "multi_interval.json",
    )
    sc.scan(top_k=10, output_path=out_movers, now_utc=now_utc)

    movers = json.loads(out_movers.read_text(encoding="utf-8"))
    ranking_file = tmp_path / scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME
    ranking = json.loads(ranking_file.read_text(encoding="utf-8"))
    assert movers["schema_version"] == MOVERS_SCHEMA
    assert movers["grand_market_ranking"] == ranking
    assert movers["generated_at_utc"] == ranking["generated_at_utc"] == now_utc.isoformat()
    assert is_valid_sha256_hex(movers[SCAN_CODE_DIGEST_FIELD])
    assert movers[SCAN_CODE_DIGEST_FIELD] == ranking[SCAN_CODE_DIGEST_FIELD]
    rows = [r for key in MOVER_ROW_KEYS for r in movers[key]]
    assert rows
    assert all(r[SCAN_CODE_DIGEST_FIELD] == movers[SCAN_CODE_DIGEST_FIELD] for r in rows)
    assert all("extreme_mover_eligible" in r for r in movers["entries"])
    for key in ("paper_only", "live_execution_enabled", "risk_kernel_sha256"):
        assert key not in movers

    # Read at scan time, the real pair passes the display gate; ten minutes later it is stale.
    at_scan = now_utc + timedelta(seconds=30)
    gate = _display_gate(ranking, movers, at_scan)
    assert (gate["ranking_status"], gate["unavailable_reason"]) == ("CURRENT", "")
    shown = _display_mover_rows(movers, gate)
    assert {r["symbol"] for r in shown} == {str(r["symbol"]).upper() for r in rows}
    for row in shown:
        quarantined = row["symbol"] in gate["disarmed"] or bool(row["disarm_reasons"])
        assert row["extreme_mover_eligible"] is (row["execution_state"] == "ELIGIBLE")
        assert not (quarantined and row["extreme_mover_eligible"]), row["symbol"]
    late = _display_gate(ranking, movers, now_utc + timedelta(seconds=601))
    assert (late["ranking_status"], late["unavailable_reason"]) == (STALE, STALE)
    assert all(r["extreme_mover_eligible"] is False for r in _display_mover_rows(movers, late))
