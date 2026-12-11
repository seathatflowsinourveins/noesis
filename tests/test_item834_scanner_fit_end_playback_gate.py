"""Item 834: the scanner refuses a playback file cut after the fit end.

Two parts are held here. The as-of of a playback context follows its own cutoff stamp, so a
file stamped at the fit end no longer fails the conviction step. And the playback loader
passes the strict-fit validator, which now also compares the observed maximum bar close as
an instant against the close of the last fit session.

Every fixture is synthetic. Nothing here reads the lake, a ledger or a host manifest.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts import build_persymbol_mtf_playback_manifest as pb_builder
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.summary_fit_receipt_fixtures import (
    SIM_INPUT,
    fit_input,
    fit_receipt,
    write_summary,
)

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota.catalysts import PrePlannedCatalystFactorV1
from tier0_sota.live import execution, node_pilot, runner, scanner, workflow_manifest
from tier0_sota.live import paper_farm as pf

FIT_END_ISO = "2026-10-01"
WALL_ISO = "2026-10-15"
FIT_END_CLOSE_Z = "2026-10-02T00:00:00Z"
FIT_END_DAY_END_NS = conv.resolve_pit_as_of_ns(None, FIT_END_ISO)
SCAN_NOW = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
SYM = "CBRS"
_SCAN_BARS = 20


@pytest.fixture(autouse=True)
def _no_host_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point every default path of the scanner at an empty directory of this test.

    Those defaults are bound to the data root when the module is imported, before the
    per-test data root of ``conftest`` exists, so a scan with no explicit path would
    otherwise look for calibration files under the host's root.
    """
    empty_root = tmp_path / "no-host-data-root"
    for name, value in vars(scanner).items():
        if name.startswith("DEFAULT_") and isinstance(value, Path):
            monkeypatch.setattr(scanner, name, empty_root / "manifests" / value.name)


# --------------------------------------------------------------------------------------
# Fixtures: one accepted file, and files that differ from it in exactly one field
# --------------------------------------------------------------------------------------


def _profile(symbol: str, **over: Any) -> dict[str, Any]:
    """A playback profile with enough events to matter to the conviction step."""
    prof: dict[str, Any] = {
        "symbol": symbol,
        "intervals_available_count": 5,
        "intervals_available_session": 5.0,
        "n_ignition_events": 145,
        "n_reconcile_events": 32,
        "ignition_1r_hit_rate": 0.64,
        "ignition_stop_survival_rate": 0.88,
        "reconcile_reversal_hit_rate": 0.68,
        "max_bar_close_utc": "2026-10-01T19:59:00Z",
    }
    return prof | over


def _fit_end_doc(**over: Any) -> dict[str, Any]:
    """The accepted file: cut at the fit end, observed no later than the last fit close."""
    doc: dict[str, Any] = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "generated_at_utc": "2026-11-20T01:00:00Z",
        "prewall_cutoff_iso": FIT_END_ISO,
        "fit_cutoff_iso": FIT_END_ISO,
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T23:59:00Z",
        "per_symbol_profiles": {SYM: _profile(SYM), "THIN": _profile("THIN", n_ignition_events=2)},
    }
    return doc | over


def _without(doc: dict[str, Any], key: str) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k != key}


def _production_case_doc() -> dict[str, Any]:
    """The file in use on the host, by its stamps and absent keys only (no value is real).

    Stamped at the wall, no fit-cutoff field, and no entry carries ``historical_edge_tier``,
    ``negative_prewall_edge`` or ``calibrated_min_trailing_pct``.
    """
    return {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "generated_at_utc": "2026-12-03T01:24:29Z",
        "prewall_cutoff_iso": WALL_ISO,
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-15T23:59:00Z",
        "per_symbol_profiles": {
            SYM: _profile(SYM, max_bar_close_utc="2026-10-15T23:59:00Z"),
            "THIN": _profile("THIN", n_ignition_events=2, max_bar_close_utc="2026-10-15T23:59:00Z"),
        },
    }


def _wall_doc_with_disarms() -> dict[str, Any]:
    """A wall-stamped file that also carries the disarm keys the production file lacks."""
    doc = _production_case_doc()
    doc["per_symbol_profiles"][SYM] |= {
        "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        "negative_prewall_edge": True,
        "calibrated_min_trailing_pct": 0.0125,
    }
    return doc


def _write(manifest_dir: Path, doc: Any) -> Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def _enrich(playback_ctx: dict[str, Any], **row_over: Any) -> dict[str, Any]:
    """The conviction step of the scan for one symbol, fed one playback context."""
    row = {"session": "RTH", "natr_pct": 0.015, "bar_vol_ratio": 4.2, "vol_zscore": 3.4} | row_over
    return scanner._compute_first_hint_opportunity_enrichment(
        sym=SYM,
        side="BUY",
        row=row,
        hist_ctx=playback_ctx,
        hist_edge_entry=playback_ctx,
        mtf_sum={"mtf_alignment_score": 92.0, "intervals_available_count": 5},
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
        chg=2.6,
        dollar_vol=250_000_000.0,
        spread_bps=4.0,
        tod_rvol=3.4,
        vol_buildup=2.2,
        mtf_score=92.0,
        hist_tier="UNMAPPED",
        sync_state="STRONG_LONG",
        environment="PAPER",
    )


# --------------------------------------------------------------------------------------
# Part A: the as-of follows the playback stamp
# --------------------------------------------------------------------------------------


def test_fit_end_stamped_context_without_as_of_completes_the_conviction_step() -> None:
    out = _enrich(_profile(SYM, prewall_cutoff_date=FIT_END_ISO, prewall_cutoff_iso=FIT_END_ISO))
    assert out["playback_event_count"] == 177
    assert out["recommended_auto_leverage_tier"]


def _spy_inputs(monkeypatch: pytest.MonkeyPatch, model_name: str) -> list[dict[str, Any]]:
    """Record the keyword arguments each construction of a conviction input model receives."""
    seen: list[dict[str, Any]] = []
    real = getattr(conv, model_name)

    def _recording(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(conv, model_name, _recording)
    return seen


def test_wall_stamp_resolves_to_the_wall_instant_exactly() -> None:
    # Bridge rows are stamped at the wall: their as-of is the instant it was before.
    assert scanner.PREWALL_PIT_WALL_DATE == conv.PREWALL_CUTOFF_ISO == WALL_ISO
    assert conv.resolve_pit_as_of_ns(None, WALL_ISO) == conv.PREWALL_CUTOFF_UTC_NS


def test_fit_end_stamp_resolves_inside_the_last_fit_session_as_an_instant() -> None:
    bound = scanner.STRICT_FIT_END_CLOSE_UTC
    assert bound == datetime(2026, 10, 2, 0, 0, tzinfo=UTC)
    assert int(bound.timestamp()) * 1_000_000_000 == disc.FIT_END_CLOSE_UTC_NS
    # One nanosecond before the bound: a comparison of instants, not of the two dates.
    assert FIT_END_DAY_END_NS == disc.FIT_END_CLOSE_UTC_NS - 1


@pytest.mark.parametrize(
    ("stamp_fields", "expected_as_of_ns"),
    [
        ({"prewall_cutoff_date": FIT_END_ISO}, FIT_END_DAY_END_NS),
        ({"prewall_cutoff_iso": FIT_END_ISO}, FIT_END_DAY_END_NS),
        ({"prewall_cutoff_date": WALL_ISO}, conv.PREWALL_CUTOFF_UTC_NS),
        ({}, conv.PREWALL_CUTOFF_UTC_NS),
    ],
)
def test_scan_conviction_as_of_follows_the_context_stamp(
    monkeypatch: pytest.MonkeyPatch, stamp_fields: dict[str, Any], expected_as_of_ns: int
) -> None:
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    _enrich(_profile(SYM) | stamp_fields)
    assert [kw["as_of_ns"] for kw in seen] == [expected_as_of_ns]
    assert seen[0]["as_of_ns"] <= conv.PREWALL_CUTOFF_UTC_NS
    # The date field would switch the evaluator into its calibrated mode: it stays unset.
    assert "as_of_date" not in seen[0]


def test_a_context_with_its_own_as_of_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    own_as_of_ns = FIT_END_DAY_END_NS - 3_600_000_000_000
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    _enrich(_profile(SYM, prewall_cutoff_date=FIT_END_ISO, as_of_ns=own_as_of_ns))
    assert [kw["as_of_ns"] for kw in seen] == [own_as_of_ns]
    # An as-of after its own stamp is still refused: the stamp never replaces a stated as-of.
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        _enrich(_profile(SYM, prewall_cutoff_date=FIT_END_ISO, as_of_ns=FIT_END_DAY_END_NS + 1))


def test_stamp_after_the_wall_is_still_refused_by_the_conviction_step() -> None:
    with pytest.raises(ValueError, match="Post-wall prewall_cutoff_date refused"):
        _enrich(_profile(SYM, prewall_cutoff_date="2026-10-16"))


def _mover_row(hist_ctx: dict[str, Any], **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "symbol": SYM,
        "side": "BUY",
        "session": "RTH",
        "last_price": 117.0,
        "natr_pct": 0.015,
        "spread_bps": 4.0,
        "dollar_vol": 250_000_000.0,
        "daily_change_pct": 2.6,
        "rvol_normalized": 3.4,
        "tod_rvol": 3.4,
        "vol_buildup_ratio": 2.2,
        "bar_vol_ratio": 4.2,
        "vol_zscore": 3.4,
        "extreme_mover_eligible": True,
        "borrow_source": "alpaca_paper_asset",
        "shortable": True,
        "easy_to_borrow": True,
        "avwap_reclaim": True,
        "research_conviction_score": 90.0,
        "historical_context": hist_ctx,
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_available_count": 5,
            "mtf_sync_state": "SYNCHRONIZED_BULL",
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        },
    }
    return row | over


@pytest.mark.parametrize(
    ("hist_ctx", "expected_as_of_ns"),
    [
        (_profile(SYM, prewall_cutoff_date=FIT_END_ISO), FIT_END_DAY_END_NS),
        (_profile(SYM, prewall_cutoff_date=WALL_ISO), conv.PREWALL_CUTOFF_UTC_NS),
        ({}, conv.PREWALL_CUTOFF_UTC_NS),
    ],
)
def test_paper_farm_conviction_as_of_follows_the_row_stamp(
    monkeypatch: pytest.MonkeyPatch, hist_ctx: dict[str, Any], expected_as_of_ns: int
) -> None:
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    row = _mover_row(hist_ctx)
    opportunity = pf.build_opportunity_from_mover_row(
        row, target=SYM, side="LONG", session="RTH", macro_regime=1
    )
    assert opportunity is not None
    assert [kw["as_of_ns"] for kw in seen] == [expected_as_of_ns]
    signal = pf.build_conviction_signal_from_mover_row(
        row,
        target=SYM,
        side="LONG",
        session="RTH",
        macro_regime=1,
        origin="FIRST_HINT",
        opportunity=opportunity,
    )
    assert signal is not None
    assert signal.as_of_ns == expected_as_of_ns


@pytest.mark.parametrize("own_as_of_on", ["row", "historical_context"])
def test_paper_farm_row_with_its_own_as_of_keeps_it(
    monkeypatch: pytest.MonkeyPatch, own_as_of_on: str
) -> None:
    own_as_of_ns = FIT_END_DAY_END_NS - 60_000_000_000
    history = _profile(SYM, prewall_cutoff_date=FIT_END_ISO)
    if own_as_of_on == "row":
        row = _mover_row(history, as_of_ns=own_as_of_ns)
    else:
        row = _mover_row(history | {"as_of_ns": own_as_of_ns})
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    opportunity = pf.build_opportunity_from_mover_row(
        row, target=SYM, side="LONG", session="RTH", macro_regime=1
    )
    assert [kw["as_of_ns"] for kw in seen] == [own_as_of_ns]
    signal = pf.build_conviction_signal_from_mover_row(
        row,
        target=SYM,
        side="LONG",
        session="RTH",
        macro_regime=1,
        origin="FIRST_HINT",
        opportunity=opportunity,
    )
    assert signal is not None and signal.as_of_ns == own_as_of_ns


def _hit_rates_judged(
    monkeypatch: pytest.MonkeyPatch, history: dict[str, Any]
) -> tuple[list[Decimal], list[str]]:
    """The 1R hit rate each site hands to the conviction step, and the tier it then gets."""
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    scan = _enrich(history)
    opportunity = pf.build_opportunity_from_mover_row(
        _mover_row(history), target=SYM, side="LONG", session="RTH", macro_regime=1
    )
    assert opportunity is not None and len(seen) == 2
    tiers = [str(scan["recommended_auto_leverage_tier"]), str(opportunity.leverage_tier)]
    return [Decimal(str(kw["ignition_1r_hit_rate"])) for kw in seen], tiers


def _bridged(history: dict[str, Any], win_rate: float) -> dict[str, Any]:
    """A playback context with the bridge row's wall-stamped win rate merged in."""
    return history | {"historical_win_rate": win_rate, "prewall_cutoff_iso": WALL_ISO}


def test_a_profile_with_a_hit_rate_of_its_own_never_reads_the_bridge_rows_win_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    own = _profile(SYM, prewall_cutoff_date=FIT_END_ISO)
    high = _hit_rates_judged(monkeypatch, _bridged(own, 0.95))
    low = _hit_rates_judged(monkeypatch, _bridged(own, 0.05))
    assert high == low
    assert high[0] == [Decimal("0.64"), Decimal("0.64")]


def test_the_bridge_rows_win_rate_has_no_weight_without_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The case at this release: the file is refused, so every row has no events.
    high = _hit_rates_judged(monkeypatch, _bridged({}, 0.95))
    low = _hit_rates_judged(monkeypatch, _bridged({}, 0.05))
    assert high[0] == [Decimal("0.95")] * 2 and low[0] == [Decimal("0.05")] * 2
    assert high[1] == low[1] == ["SCARCE_OR_LOW_CONFIDENCE"] * 2


def test_open_condition_a_profile_with_events_and_no_hit_rate_weighs_the_bridge_win_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not fixed here: a condition on the first file built to the fit end (see the description).

    An accepted fit-end profile that has events and no 1R hit rate of its own takes the bridge
    row's win rate, which is stamped at the wall, and its event count gives that rate weight.
    This pins the behaviour so the change that closes it has a test to turn over.
    """
    no_rate = _profile(SYM, prewall_cutoff_date=FIT_END_ISO)
    del no_rate["ignition_1r_hit_rate"]
    high = _hit_rates_judged(monkeypatch, _bridged(no_rate, 0.95))
    low = _hit_rates_judged(monkeypatch, _bridged(no_rate, 0.05))
    assert high[0] == [Decimal("0.95")] * 2 and low[0] == [Decimal("0.05")] * 2
    assert high[1] != low[1]


def _paper_farm(
    tmp_path: Path, now_utc: datetime, price: str, *, symbol: str = SYM
) -> tuple[Any, dict[str, Any]]:
    sims = {
        acct: FaultInjectingAlpacaSim(start=now_utc, session="RTH")
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    for sim in sims.values():
        sim.set_account(equity="100000", last_equity="100000", multiplier="4")
        sim.set_asset(
            symbol,
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        sim.set_price(symbol, price)
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    return pf.PaperFarmCoordinator(paper_dir, alpaca_clients=sims), sims


@pytest.mark.parametrize(
    "hist_ctx",
    [
        _profile(SYM, prewall_cutoff_date=FIT_END_ISO, prewall_cutoff_iso=FIT_END_ISO),
        # The scan's merged context: playback stamped at the fit end under a wall bridge row.
        _profile(SYM, prewall_cutoff_date=FIT_END_ISO, prewall_cutoff_iso=WALL_ISO),
        _profile(SYM, prewall_cutoff_date=WALL_ISO, prewall_cutoff_iso=WALL_ISO),
        {},
    ],
    ids=["fit_end", "fit_end_under_wall_bridge", "wall", "no_history"],
)
def test_route_situations_plans_fit_end_rows_instead_of_holding_them_invalid(
    tmp_path: Path, hist_ctx: dict[str, Any]
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    item = _mover_row(hist_ctx)
    plan = farm.route_situations(
        item,
        {SYM: item},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )
    assert not (isinstance(plan, pf.RouteHold) and plan.reason == "HOLD_INVALID_ROW")
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.opportunity_leverage is not None
    assert plan.opportunity_leverage.unprotected_shares_count == 0


# --------------------------------------------------------------------------------------
# Part B: the gate, at the loader
# --------------------------------------------------------------------------------------


def _load(tmp_path: Path, doc: Any, **kw: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    return scanner._load_persymbol_mtf_playback_gated(_write(tmp_path / "pb", doc).parent, **kw)


def _with_profile(doc: dict[str, Any], **profile_over: Any) -> dict[str, Any]:
    profiles = dict(doc["per_symbol_profiles"])
    profiles[SYM] = profiles[SYM] | profile_over
    return doc | {"per_symbol_profiles": profiles}


def _profile_without(doc: dict[str, Any], *keys: str) -> dict[str, Any]:
    profiles = dict(doc["per_symbol_profiles"])
    profiles[SYM] = {k: v for k, v in profiles[SYM].items() if k not in keys}
    return doc | {"per_symbol_profiles": profiles}


def test_fit_end_file_is_accepted_with_its_stamps(tmp_path: Path) -> None:
    lookup, gate = _load(tmp_path, _fit_end_doc())
    assert set(lookup) == {SYM, "THIN"}
    assert lookup[SYM]["n_ignition_events"] == 145
    assert lookup[SYM]["prewall_cutoff_date"] == FIT_END_ISO
    assert lookup[SYM]["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED
    assert gate["reason"] is None
    assert gate["history_symbols_count"] == gate["profiles_in_file_count"] == 2
    assert gate["negative_disarms_in_file_count"] == gate["negative_disarms_kept_count"] == 0
    assert gate["as_of_utc"] is None
    assert gate["fit_end_iso"] == FIT_END_ISO
    assert gate["fit_end_close_utc"] == "2026-10-02T00:00:00+00:00"
    assert gate["prewall_cutoff_iso"] == FIT_END_ISO
    assert gate["max_observed_bar_close_utc"] == "2026-10-01T23:59:00Z"


_CUTOFF_MISSING = "fit_gate:invalid_or_missing_cutoff:prewall_cutoff_iso=missing"
_OBSERVED_MISSING = "fit_gate:missing_observed_close:max_observed_bar_close_utc"
_OBSERVED_UNPARSEABLE = "fit_gate:unparseable_observed_close:max_observed_bar_close_utc"
_OBSERVED_LATE = "fit_gate:observed_close_after_fit_end:max_observed_bar_close_utc="
_PROFILE_LATE = (
    "fit_gate:observed_close_after_fit_end:profile:CBRS:max_bar_close_utc=2026-10-02T00:00:01+00:00"
)

# Each case differs from the accepted file in exactly the one field it names.
_REFUSALS: dict[str, tuple[Any, str]] = {
    "cutoff_missing": (lambda d: _without(d, "prewall_cutoff_iso"), _CUTOFF_MISSING),
    "cutoff_null": (lambda d: d | {"prewall_cutoff_iso": None}, _CUTOFF_MISSING),
    "cutoff_empty": (lambda d: d | {"prewall_cutoff_iso": ""}, _CUTOFF_MISSING),
    "cutoff_blank": (lambda d: d | {"prewall_cutoff_iso": "   "}, _CUTOFF_MISSING),
    "cutoff_unparseable": (
        lambda d: d | {"prewall_cutoff_iso": "2026/10/01"},
        "fit_gate:invalid_or_missing_cutoff:prewall_cutoff_iso='2026/10/01'",
    ),
    "cutoff_not_a_calendar_date": (
        lambda d: d | {"prewall_cutoff_iso": "2026-10-32"},
        "fit_gate:invalid_or_missing_cutoff:prewall_cutoff_iso='2026-10-32'",
    ),
    "cutoff_one_day_after_fit_end": (
        lambda d: d | {"prewall_cutoff_iso": "2026-10-02"},
        "fit_gate:post_fit_cutoff_or_postwall_date:prewall_cutoff_iso=2026-10-02",
    ),
    "cutoff_at_the_wall": (
        lambda d: d | {"prewall_cutoff_iso": WALL_ISO},
        "fit_gate:post_fit_cutoff_or_postwall_date:prewall_cutoff_iso=2026-10-15",
    ),
    "cutoff_date_alias_after_fit_end": (
        lambda d: d | {"prewall_cutoff_date": "2026-10-02"},
        "fit_gate:post_fit_cutoff_or_postwall_date:prewall_cutoff_date=2026-10-02",
    ),
    "fit_cutoff_field_missing": (
        lambda d: _without(d, "fit_cutoff_iso"),
        "fit_gate:missing_fit_cutoff_or_floor_provenance",
    ),
    "fit_cutoff_after_fit_end": (
        lambda d: d | {"fit_cutoff_iso": "2026-10-02"},
        "fit_gate:post_fit_cutoff_or_postwall_date:fit_cutoff_iso=2026-10-02",
    ),
    "observed_max_missing": (
        lambda d: _without(d, "max_observed_bar_close_utc"),
        _OBSERVED_MISSING,
    ),
    "observed_max_null": (lambda d: d | {"max_observed_bar_close_utc": None}, _OBSERVED_MISSING),
    "observed_max_empty": (lambda d: d | {"max_observed_bar_close_utc": ""}, _OBSERVED_MISSING),
    "observed_max_blank": (lambda d: d | {"max_observed_bar_close_utc": "  "}, _OBSERVED_MISSING),
    "observed_max_unparseable": (
        lambda d: d | {"max_observed_bar_close_utc": "the first of October"},
        _OBSERVED_UNPARSEABLE,
    ),
    "observed_max_without_a_zone": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-10-01T23:59:00"},
        _OBSERVED_UNPARSEABLE,
    ),
    "observed_max_a_date_only": (
        lambda d: d | {"max_observed_bar_close_utc": FIT_END_ISO},
        _OBSERVED_UNPARSEABLE,
    ),
    "observed_max_one_second_late": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-10-02T00:00:01Z"},
        _OBSERVED_LATE + "2026-10-02T00:00:01+00:00",
    ),
    "observed_max_offset_whose_local_date_reads_the_fit_end": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-10-01T23:30:00-04:00"},
        _OBSERVED_LATE + "2026-10-02T03:30:00+00:00",
    ),
    "observed_max_finer_than_a_microsecond_late": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-10-02T00:00:00.0000001Z"},
        _OBSERVED_LATE + "2026-10-02T00:00:00+00:00",
    ),
    "observed_max_at_the_wall": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-10-15T23:59:00Z"},
        _OBSERVED_LATE + "2026-10-15T23:59:00+00:00",
    ),
    "second_observed_close_late": (
        lambda d: d | {"last_included_close_utc": "2026-10-02T00:00:01Z"},
        "fit_gate:observed_close_after_fit_end:last_included_close_utc=2026-10-02T00:00:01+00:00",
    ),
    "profile_close_after_the_last_fit_close": (
        lambda d: _with_profile(d, max_bar_close_utc="2026-10-02T00:00:01Z"),
        _PROFILE_LATE,
    ),
    # One late profile refuses the whole file, a disarm on it or on another profile included.
    "late_profile_that_carries_a_disarm": (
        lambda d: _with_profile(
            d,
            max_bar_close_utc="2026-10-02T00:00:01Z",
            historical_edge_tier="NEGATIVE_PREWALL_EDGE",
            negative_prewall_edge=True,
        ),
        _PROFILE_LATE,
    ),
    "late_profile_beside_another_that_carries_a_disarm": (
        lambda d: _with_profile(
            d
            | {
                "per_symbol_profiles": d["per_symbol_profiles"]
                | {"THIN": d["per_symbol_profiles"]["THIN"] | {"negative_prewall_edge": True}}
            },
            max_bar_close_utc="2026-10-02T00:00:01Z",
        ),
        _PROFILE_LATE,
    ),
    "observed_max_in_a_year_that_overflows_utc": (
        lambda d: d | {"max_observed_bar_close_utc": "0001-01-01T00:00:00+01:00"},
        _OBSERVED_UNPARSEABLE,
    ),
    "profile_close_in_a_year_that_overflows_utc": (
        lambda d: _with_profile(d, max_bar_close_utc="9999-12-31T23:59:59-01:00"),
        "fit_gate:unparseable_observed_close:profile:CBRS:max_bar_close_utc",
    ),
    "profile_close_unparseable": (
        lambda d: _with_profile(d, max_bar_close_utc="2026-10-01"),
        "fit_gate:unparseable_observed_close:profile:CBRS:max_bar_close_utc",
    ),
    "profile_stamped_at_the_wall": (
        lambda d: _with_profile(d, prewall_cutoff_iso=WALL_ISO),
        "fit_gate:post_fit_cutoff_or_postwall_date:profile:CBRS:prewall_cutoff_iso=2026-10-15",
    ),
    "quarantined": (
        lambda d: d | {"status": "QUARANTINED_POSTFIT"},
        "fit_gate:quarantined_manifest:status=QUARANTINED_POSTFIT",
    ),
    "strict_causal_pit_not_true": (
        lambda d: d | {"strict_causal_pit": False},
        "strict_causal_pit_not_true",
    ),
    "zero_postwall_data_false": (
        lambda d: d | {"zero_postwall_data": False},
        "zero_postwall_data_false",
    ),
    "profiles_missing": (
        lambda d: _without(d, "per_symbol_profiles"),
        "missing_per_symbol_profiles",
    ),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_gate_refuses_with_the_reason_and_returns_no_history(tmp_path: Path, case: str) -> None:
    mutate, expected_reason = _REFUSALS[case]
    lookup, gate = _load(tmp_path, mutate(_fit_end_doc()))
    assert gate["reason"] == expected_reason
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["history_symbols_count"] == gate["negative_disarms_kept_count"] == 0
    assert lookup == {}


EARLY_ISO = "2026-09-28"
EARLY_CLOSE_Z = "2026-09-29T00:00:00Z"
_OWN_LATE = "fit_gate:observed_close_after_own_cutoff:"


def _early_doc(**over: Any) -> dict[str, Any]:
    """A file cut three days before the fit end, every close inside its own cutoff day."""
    close = "2026-09-28T19:59:00Z"
    doc = _fit_end_doc(
        prewall_cutoff_iso=EARLY_ISO,
        fit_cutoff_iso=EARLY_ISO,
        max_observed_bar_close_utc="2026-09-28T23:59:00Z",
        per_symbol_profiles={
            SYM: _profile(SYM, max_bar_close_utc=close),
            "THIN": _profile("THIN", n_ignition_events=2, max_bar_close_utc=close),
        },
    )
    return doc | over


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d,
        # Exactly the close of the cutoff day: its date prefix reads the day after.
        lambda d: d | {"max_observed_bar_close_utc": EARLY_CLOSE_Z},
        lambda d: d | {"max_observed_bar_close_utc": "2026-09-28T20:00:00-04:00"},
        lambda d: d | {"last_included_close_utc": EARLY_CLOSE_Z},
        lambda d: _with_profile(d, max_bar_close_utc=EARLY_CLOSE_Z),
        # A profile's own stamp is later than the file's: its close is held to its own.
        lambda d: _with_profile(
            d,
            prewall_cutoff_iso="2026-09-30",
            prewall_cutoff_date="2026-09-30",
            max_bar_close_utc="2026-10-01T00:00:00Z",
        ),
        lambda d: _with_profile(d, max_observed_bar_close_utc=EARLY_CLOSE_Z),
        lambda d: _with_profile(d, last_included_close_utc=EARLY_CLOSE_Z),
        # One stamp empty: the key is not filled, the other is the file's, the day is the same.
        lambda d: _with_profile(d, prewall_cutoff_iso=None),
        # No close of its own under the file's own stamp: the file's maximum is already held.
        lambda d: _profile_without(d, "max_bar_close_utc"),
        # A profile's fit cutoff is not the stamp a reader takes as its as-of: no bound.
        lambda d: _with_profile(d, fit_cutoff_iso="2026-09-20"),
    ],
    ids=[
        "inside",
        "max_at_the_close_of_the_cutoff_day",
        "max_at_that_instant_in_new_york_time",
        "second_close_at_the_close_of_the_cutoff_day",
        "profile_close_at_the_close_of_the_cutoff_day",
        "profile_with_a_later_stamp_of_its_own",
        "profile_close_under_its_second_name_at_the_close_of_the_cutoff_day",
        "profile_close_under_its_third_name_at_the_close_of_the_cutoff_day",
        "profile_with_one_stamp_empty",
        "profile_with_no_close_of_its_own_under_the_files_stamp",
        "profile_with_an_earlier_fit_cutoff_of_its_own",
    ],
)
def test_closes_no_later_than_the_close_of_the_files_own_cutoff_day_are_accepted(
    tmp_path: Path, mutate: Any
) -> None:
    lookup, gate = _load(tmp_path, mutate(_early_doc()))
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert lookup[SYM]["n_ignition_events"] == 145


# Every case is inside the two fit-end bounds: only the file's own cutoff day refuses it.
_OWN_CUTOFF_REFUSALS: dict[str, tuple[Any, str]] = {
    "max_one_second_after_the_cutoff_day": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-09-29T00:00:01Z"},
        f"{_OWN_LATE}max_observed_bar_close_utc=2026-09-29T00:00:01+00:00:cutoff={EARLY_ISO}",
    ),
    "max_finer_than_a_microsecond_after_the_cutoff_day": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-09-29T00:00:00.0000001Z"},
        f"{_OWN_LATE}max_observed_bar_close_utc=2026-09-29T00:00:00+00:00:cutoff={EARLY_ISO}",
    ),
    "max_whose_local_date_reads_the_cutoff_day": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-09-28T21:00:00-04:00"},
        f"{_OWN_LATE}max_observed_bar_close_utc=2026-09-29T01:00:00+00:00:cutoff={EARLY_ISO}",
    ),
    "max_at_the_fit_end": (
        lambda d: d | {"max_observed_bar_close_utc": "2026-10-01T23:59:00Z"},
        f"{_OWN_LATE}max_observed_bar_close_utc=2026-10-01T23:59:00+00:00:cutoff={EARLY_ISO}",
    ),
    "second_close_after_the_cutoff_day": (
        lambda d: d | {"last_included_close_utc": "2026-09-29T00:00:01Z"},
        f"{_OWN_LATE}last_included_close_utc=2026-09-29T00:00:01+00:00:cutoff={EARLY_ISO}",
    ),
    "profile_close_one_second_after_the_cutoff_day": (
        lambda d: _with_profile(d, max_bar_close_utc="2026-09-29T00:00:01Z"),
        f"{_OWN_LATE}profile:CBRS:max_bar_close_utc=2026-09-29T00:00:01+00:00:cutoff={EARLY_ISO}",
    ),
    "profile_close_after_its_own_earlier_stamp": (
        lambda d: _with_profile(
            d,
            prewall_cutoff_iso="2026-09-25",
            prewall_cutoff_date="2026-09-25",
            max_bar_close_utc="2026-09-26T00:00:01Z",
        ),
        f"{_OWN_LATE}profile:CBRS:max_bar_close_utc=2026-09-26T00:00:01+00:00:cutoff=2026-09-25",
    ),
    # One stamp of its own, the other filled from the file: the earlier of the two it carries.
    "profile_close_after_the_earlier_of_the_two_stamps_it_carries": (
        lambda d: _with_profile(
            d, prewall_cutoff_date="2026-09-25", max_bar_close_utc="2026-09-27T12:00:00Z"
        ),
        f"{_OWN_LATE}profile:CBRS:max_bar_close_utc=2026-09-27T12:00:00+00:00:cutoff=2026-09-25",
    ),
    "max_after_the_earlier_of_the_files_two_stamps": (
        lambda d: d | {"prewall_cutoff_date": "2026-09-27"},
        f"{_OWN_LATE}max_observed_bar_close_utc=2026-09-28T23:59:00+00:00:cutoff=2026-09-27",
    ),
    "profile_close_under_its_second_name_after_the_cutoff_day": (
        lambda d: _with_profile(d, max_observed_bar_close_utc="2026-09-29T00:00:01Z"),
        f"{_OWN_LATE}profile:CBRS:max_observed_bar_close_utc=2026-09-29T00:00:01+00:00"
        f":cutoff={EARLY_ISO}",
    ),
    "profile_close_under_its_third_name_after_the_cutoff_day": (
        lambda d: _with_profile(d, last_included_close_utc="2026-09-29T00:00:01Z"),
        f"{_OWN_LATE}profile:CBRS:last_included_close_utc=2026-09-29T00:00:01+00:00"
        f":cutoff={EARLY_ISO}",
    ),
    "profile_close_after_the_one_stamp_it_states_as_prewall_cutoff_iso": (
        lambda d: _with_profile(
            d, prewall_cutoff_iso="2026-09-25", max_bar_close_utc="2026-09-27T12:00:00Z"
        ),
        f"{_OWN_LATE}profile:CBRS:max_bar_close_utc=2026-09-27T12:00:00+00:00:cutoff=2026-09-25",
    ),
    # A profile under an earlier stamp that states no close is handed the file's maximum,
    # which is later than the close of the profile's own cutoff day.
    "profile_with_an_earlier_stamp_and_no_close_of_its_own": (
        lambda d: _profile_without(
            _with_profile(d, prewall_cutoff_iso="2026-09-25", prewall_cutoff_date="2026-09-25"),
            "max_bar_close_utc",
        ),
        f"{_OWN_LATE}profile:CBRS:max_observed_bar_close_utc:from_file="
        "2026-09-28T23:59:00+00:00:cutoff=2026-09-25",
    ),
    "profile_with_only_an_earlier_prewall_cutoff_iso_and_no_close_of_its_own": (
        lambda d: _profile_without(
            _with_profile(d, prewall_cutoff_iso="2026-09-25"), "max_bar_close_utc"
        ),
        f"{_OWN_LATE}profile:CBRS:max_observed_bar_close_utc:from_file="
        "2026-09-28T23:59:00+00:00:cutoff=2026-09-25",
    ),
    # Both stamps present and empty: neither is filled from the file, so a reader would take
    # the wall as the as-of. The closes then have no cutoff of their own, and the file is
    # refused with the close named.
    "profile_with_both_stamps_empty": (
        lambda d: _with_profile(d, prewall_cutoff_iso=None, prewall_cutoff_date=""),
        "fit_gate:invalid_or_missing_cutoff:profile:CBRS:max_bar_close_utc:own_cutoff=None",
    ),
    "profile_with_both_stamps_empty_and_no_close_of_its_own": (
        lambda d: _profile_without(
            _with_profile(d, prewall_cutoff_iso=None, prewall_cutoff_date=None),
            "max_bar_close_utc",
        ),
        "fit_gate:invalid_or_missing_cutoff:profile:CBRS:max_observed_bar_close_utc:from_file"
        ":own_cutoff=None",
    ),
}


@pytest.mark.parametrize("case", sorted(_OWN_CUTOFF_REFUSALS))
def test_a_close_later_than_the_close_of_the_files_own_cutoff_day_refuses_the_file(
    tmp_path: Path, case: str
) -> None:
    mutate, expected_reason = _OWN_CUTOFF_REFUSALS[case]
    doc = mutate(_early_doc())
    doc["per_symbol_profiles"]["THIN"] |= {"negative_prewall_edge": True}
    lookup, gate = _load(tmp_path, doc)
    assert gate["reason"] == expected_reason
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    # Refused like any file outside the gate: nothing of it is kept, a disarm included.
    assert lookup == {}
    assert gate["negative_disarms_in_file_count"] == 1
    assert gate["history_symbols_count"] == gate["negative_disarms_kept_count"] == 0


def test_a_profile_under_an_earlier_stamp_is_held_to_the_close_it_leaves_the_loader_with(
    tmp_path: Path,
) -> None:
    # A profile that states a close inside its own earlier cutoff day under another name
    # still has no observed maximum of its own, and the loader hands it the file's. That one
    # is later than the close of the profile's cutoff day, so the file is refused.
    stated_elsewhere = _with_profile(
        _early_doc(),
        prewall_cutoff_iso="2026-09-25",
        prewall_cutoff_date="2026-09-25",
        max_bar_close_utc="2026-09-25T19:59:00Z",
    )
    lookup, gate = _load(tmp_path / "elsewhere", stated_elsewhere)
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["reason"] == (
        f"{_OWN_LATE}profile:CBRS:max_observed_bar_close_utc:from_file="
        "2026-09-28T23:59:00+00:00:cutoff=2026-09-25"
    )
    assert lookup == {}
    # Stating its own observed maximum inside its day, it is accepted and keeps that close.
    own = _with_profile(stated_elsewhere, max_observed_bar_close_utc="2026-09-25T19:59:00Z")
    lookup, gate = _load(tmp_path / "own", own)
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert lookup[SYM]["prewall_cutoff_iso"] == lookup[SYM]["prewall_cutoff_date"] == "2026-09-25"
    assert lookup[SYM]["max_observed_bar_close_utc"] == "2026-09-25T19:59:00Z"


@pytest.mark.parametrize(
    ("file_close", "accepted"),
    [("2026-09-26T00:00:00Z", True), ("2026-09-26T00:00:01Z", False)],
    ids=["file_close_at_the_end_of_the_profiles_day", "file_close_one_second_later"],
)
@pytest.mark.parametrize("close_name", ["max_observed_bar_close_utc", "last_included_close_utc"])
def test_a_profile_with_no_observed_maximum_is_held_to_its_day_on_the_files_closes(
    tmp_path: Path, close_name: str, file_close: str, accepted: bool
) -> None:
    """The loader hands such a profile the later of the file's two closes.

    Each of them is held to the close of the profile's own cutoff day, at the day's last
    instant and one second past it.
    """
    earlier = "2026-09-24T19:59:00Z"
    doc = _early_doc(
        max_observed_bar_close_utc=earlier,
        per_symbol_profiles={
            SYM: _profile(SYM, prewall_cutoff_iso="2026-09-25", prewall_cutoff_date="2026-09-25")
            | {"max_bar_close_utc": earlier},
            "THIN": _profile("THIN", n_ignition_events=2, max_bar_close_utc=earlier),
        },
    ) | {close_name: file_close}
    lookup, gate = _load(tmp_path, doc)
    if accepted:
        assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
        assert lookup[SYM]["prewall_cutoff_iso"] == "2026-09-25"
        assert lookup[SYM]["max_observed_bar_close_utc"] == "2026-09-26T00:00:00+00:00"
    else:
        assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
        assert gate["reason"] == (
            f"{_OWN_LATE}profile:CBRS:{close_name}:from_file="
            "2026-09-26T00:00:01+00:00:cutoff=2026-09-25"
        )
        assert lookup == {}


# --- the four smaller findings of the review of pull request 344 ---------------------------


@pytest.mark.parametrize(
    ("stated", "lacking"),
    [("prewall_cutoff_iso", "prewall_cutoff_date"), ("prewall_cutoff_date", "prewall_cutoff_iso")],
)
def test_a_profile_that_states_one_earlier_stamp_is_read_at_that_stamp_under_both_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stated: str, lacking: str
) -> None:
    """The key the profile lacks is filled from the profile's own stamp, not the file's later one.

    The four as-of sites read ``prewall_cutoff_date`` before ``prewall_cutoff_iso``: a profile
    that states 2026-09-15 under one key alone was read at the file's 2026-10-01 under the
    other. Its closes are held to its own day, so that is the day a reader takes.
    """
    own_day, own_close = "2026-09-15", "2026-09-15T19:59:00Z"
    doc = _with_profile(
        _fit_end_doc(),
        **{
            stated: own_day,
            "max_bar_close_utc": own_close,
            "max_observed_bar_close_utc": own_close,
        },
    )
    assert lacking not in doc["per_symbol_profiles"][SYM]
    lookup, gate = _load(tmp_path, doc)
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert lookup[SYM]["prewall_cutoff_iso"] == lookup[SYM]["prewall_cutoff_date"] == own_day
    # A profile with no stamp of its own still takes the file's.
    assert (
        lookup["THIN"]["prewall_cutoff_iso"]
        == lookup["THIN"]["prewall_cutoff_date"]
        == (FIT_END_ISO)
    )
    # The scan's own as-of site then judges the profile at its own day, not at the file's.
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    _enrich(lookup[SYM])
    own_as_of_ns = conv.resolve_pit_as_of_ns(None, own_day)
    assert [kw["as_of_ns"] for kw in seen] == [own_as_of_ns]
    assert own_as_of_ns < conv.resolve_pit_as_of_ns(None, FIT_END_ISO) == FIT_END_DAY_END_NS


def test_a_profiles_one_stamp_later_than_the_files_holds_its_closes_to_that_stamp(
    tmp_path: Path,
) -> None:
    # The file is cut on 2026-09-28. A profile that states 2026-09-30 under one key is read
    # at 2026-09-30 under both, and its own close is held to that day and no later.
    own = {"prewall_cutoff_iso": "2026-09-30", "max_observed_bar_close_utc": "2026-10-01T00:00:00Z"}
    lookup, gate = _load(tmp_path / "at", _with_profile(_early_doc(), **own))
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert lookup[SYM]["prewall_cutoff_iso"] == lookup[SYM]["prewall_cutoff_date"] == "2026-09-30"
    late = own | {"max_observed_bar_close_utc": "2026-10-01T00:00:01Z"}
    lookup, gate = _load(tmp_path / "past", _with_profile(_early_doc(), **late))
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["reason"] == (
        f"{_OWN_LATE}profile:CBRS:max_observed_bar_close_utc="
        "2026-10-01T00:00:01+00:00:cutoff=2026-09-30"
    )
    assert lookup == {}


_STAMP_KEYS = ("prewall_cutoff_iso", "prewall_cutoff_date")


def _two_stamp_doc(profile_close: str, *, earlier_key: str) -> dict[str, Any]:
    """A file with two stamps: 2026-09-20 under ``earlier_key``, 2026-10-01 under the other."""
    file_close = "2026-09-20T19:59:00Z"
    (later_key,) = (key for key in _STAMP_KEYS if key != earlier_key)
    return _fit_end_doc(
        **{earlier_key: "2026-09-20", later_key: FIT_END_ISO},
        max_observed_bar_close_utc=file_close,
        per_symbol_profiles={
            SYM: _profile(SYM, max_bar_close_utc=profile_close)
            | {"max_observed_bar_close_utc": profile_close},
            "THIN": _profile("THIN", n_ignition_events=2, max_bar_close_utc=file_close),
        },
    )


@pytest.mark.parametrize("earlier_key", _STAMP_KEYS)
def test_an_unstamped_profile_takes_the_files_own_cutoff_not_the_later_of_its_two_stamps(
    tmp_path: Path, earlier_key: str
) -> None:
    """The file's own cutoff is the earlier of its two stamps, whichever key states it."""
    inside = _two_stamp_doc("2026-09-20T19:59:00Z", earlier_key=earlier_key)
    assert sorted(inside[key] for key in _STAMP_KEYS) == ["2026-09-20", FIT_END_ISO]
    for sym_profile in inside["per_symbol_profiles"].values():
        assert "prewall_cutoff_iso" not in sym_profile
        assert "prewall_cutoff_date" not in sym_profile
    lookup, gate = _load(tmp_path / "inside", inside)
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    for sym in (SYM, "THIN"):
        assert (
            lookup[sym]["prewall_cutoff_iso"]
            == lookup[sym]["prewall_cutoff_date"]
            == ("2026-09-20")
        )
    # A close after the file's own cutoff day, under the file's later stamp, refuses the file.
    past = _two_stamp_doc("2026-09-25T19:59:00Z", earlier_key=earlier_key)
    lookup, gate = _load(tmp_path / "past", past)
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["reason"] == (
        f"{_OWN_LATE}profile:CBRS:max_observed_bar_close_utc="
        "2026-09-25T19:59:00+00:00:cutoff=2026-09-20"
    )
    assert lookup == {}


@pytest.mark.parametrize("key", ["prewall_cutoff_iso", "prewall_cutoff_date", "fit_cutoff_iso"])
@pytest.mark.parametrize("blank", [" ", "   ", "\t", "\n"])
def test_a_profile_stamp_that_is_only_whitespace_refuses_the_file_at_the_gate(
    tmp_path: Path, key: str, blank: str
) -> None:
    """Set, and not a date: a reader that takes the first stamp that is set would fail on it."""
    other = {"prewall_cutoff_iso": FIT_END_ISO, "prewall_cutoff_date": FIT_END_ISO}
    lookup, gate = _load(tmp_path, _with_profile(_fit_end_doc(), **(other | {key: blank})))
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["reason"] == f"fit_gate:invalid_or_missing_cutoff:profile:CBRS:{key}={blank!r}"
    assert lookup == {}


def test_the_bundle_reports_a_playback_folder_it_cannot_look_into_as_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundle builder's own look at the playback path goes through the loader's guard."""
    manifest_dir = tmp_path / "manifests"
    _write(manifest_dir, _fit_end_doc())
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))
    scan = _offline_scanner(manifest_dir, (SYM,)).scan(
        top_k=10, output_path=manifest_dir / "live_whole_market_movers_manifest.json"
    )
    playback_path = manifest_dir / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
    real_is_file = Path.is_file

    def _denied(self: Path) -> bool:
        if self == playback_path:
            raise PermissionError("denied")
        return real_is_file(self)

    out = manifest_dir / "live_lane_order_preset_bundle.json"
    seen = scanner.build_live_lane_preset_bundle(scan, output_path=out)
    assert seen[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == scanner.PLAYBACK_GATE_ACCEPTED
    monkeypatch.setattr(Path, "is_file", _denied)
    bundle = scanner.build_live_lane_preset_bundle(scan, output_path=out)
    gate = bundle[scanner.PLAYBACK_GATE_DOC_FIELD]
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["reason"] == "unreadable_manifest_path:PermissionError"
    assert [item["symbol"] for item in bundle["top_potential_symbols"]] == [SYM]
    # A playback file that is simply not there is still reported absent.
    monkeypatch.setattr(Path, "is_file", real_is_file)
    playback_path.unlink()
    absent = scanner.build_live_lane_preset_bundle(scan, output_path=out)
    assert absent[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == scanner.PLAYBACK_GATE_ABSENT


def test_the_own_cutoff_bound_follows_the_pre_wall_stamp_not_the_fit_cutoff(
    tmp_path: Path,
) -> None:
    # The as-of of a reader follows the pre-wall stamp, so that is the day the closes are
    # held to. A fit cutoff earlier than it does not refuse data up to the pre-wall stamp.
    lookup, gate = _load(tmp_path, _fit_end_doc(fit_cutoff_iso="2026-09-15"))
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert lookup[SYM]["prewall_cutoff_date"] == FIT_END_ISO


@pytest.mark.parametrize(
    "observed",
    [
        "2026-10-02T00:00:00Z",  # exactly the bound; its date prefix reads the day after
        "2026-10-02T00:00:00.000000Z",
        "2026-10-01T23:59Z",
        "2026-10-01T20:00:00-04:00",  # the same instant as the bound, written in New York time
        "2026-10-02T02:00:00+02:00",
    ],
)
def test_observed_maximum_no_later_than_the_last_fit_close_is_accepted(
    tmp_path: Path, observed: str
) -> None:
    lookup, gate = _load(tmp_path, _fit_end_doc(max_observed_bar_close_utc=observed))
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert SYM in lookup


def test_profile_close_exactly_at_the_bound_is_accepted(tmp_path: Path) -> None:
    doc = _with_profile(
        _fit_end_doc(max_observed_bar_close_utc=FIT_END_CLOSE_Z), max_bar_close_utc=FIT_END_CLOSE_Z
    )
    lookup, gate = _load(tmp_path, doc, as_of_utc=SCAN_NOW)
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED, gate["reason"]
    assert lookup[SYM]["n_ignition_events"] == 145


def test_absent_file_is_reported_as_absent_not_as_refused(tmp_path: Path) -> None:
    lookup, gate = scanner._load_persymbol_mtf_playback_gated(tmp_path / "nowhere")
    assert lookup == {}
    assert gate["status"] == scanner.PLAYBACK_GATE_ABSENT
    assert gate["reason"] == "playback_manifest_absent"
    assert gate["manifest_path"].endswith(scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME)


@pytest.mark.parametrize(
    ("raw_text", "expected_reason"),
    [
        ("{corrupt-json", "unreadable_or_invalid_json:JSONDecodeError"),
        ("", "unreadable_or_invalid_json:JSONDecodeError"),
        ("[" * 200_000, "unreadable_or_invalid_json:RecursionError"),
        ("[]", "non_object_manifest"),
    ],
    ids=["corrupt", "empty", "nested_past_the_recursion_limit", "not_an_object"],
)
def test_unreadable_file_is_refused_with_a_reason(
    tmp_path: Path, raw_text: str, expected_reason: str
) -> None:
    lookup, gate = _load(tmp_path, raw_text)
    assert (lookup, gate["status"], gate["reason"]) == (
        {},
        scanner.PLAYBACK_GATE_REFUSED,
        expected_reason,
    )


def test_a_path_that_cannot_be_examined_is_refused_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _write(tmp_path / "locked", _fit_end_doc())
    real_is_file = Path.is_file

    def _is_file(self: Path) -> bool:
        if self == target:
            raise PermissionError(13, "Permission denied")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _is_file)
    lookup, gate = scanner._load_persymbol_mtf_playback_gated(target.parent)
    assert (lookup, gate["status"], gate["reason"]) == (
        {},
        scanner.PLAYBACK_GATE_REFUSED,
        "unreadable_manifest_path:PermissionError",
    )


def test_a_file_caught_while_it_is_being_replaced_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _write(tmp_path / "pb", _fit_end_doc())
    real_read_text = Path.read_text
    reads: list[int] = []

    def _read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == target:
            reads.append(1)
            if len(reads) == 1:
                return ""  # the writer has truncated it and not yet written
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _read_text)
    lookup, gate = scanner._load_persymbol_mtf_playback_gated(target.parent)
    assert len(reads) == 2
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED and SYM in lookup


def test_the_production_case_is_refused(tmp_path: Path) -> None:
    doc = _production_case_doc()
    assert "fit_cutoff_iso" not in doc
    for prof in doc["per_symbol_profiles"].values():
        assert not {
            "historical_edge_tier",
            "negative_prewall_edge",
            "calibrated_min_trailing_pct",
        } & (set(prof))
    for as_of in (None, SCAN_NOW):
        lookup, gate = _load(tmp_path, doc, as_of_utc=as_of)
        assert lookup == {}
        assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
        assert gate["reason"] == (
            "fit_gate:post_fit_cutoff_or_postwall_date:prewall_cutoff_iso=2026-10-15"
        )
        assert gate["prewall_cutoff_iso"] == WALL_ISO
        assert gate["generated_at_utc"] == "2026-12-03T01:24:29Z"
        # No entry of the production file carries a disarm: the refusal clears none.
        assert gate["profiles_in_file_count"] == 2
        assert gate["negative_disarms_in_file_count"] == gate["negative_disarms_kept_count"] == 0


@pytest.mark.parametrize(
    "timing_fault",
    [
        {},
        {"generated_at_utc": "not-a-timestamp"},  # today's branch that kept the disarms
        {"generated_at_utc": "2026-12-25T00:00:00Z"},  # published after the as-of
    ],
    ids=["no_timing_fault", "unparseable_publication", "published_after_as_of"],
)
def test_nothing_of_a_refused_file_is_kept_a_disarm_included(
    tmp_path: Path, timing_fault: dict[str, Any]
) -> None:
    doc = _wall_doc_with_disarms() | timing_fault
    assert scanner._extract_negative_disarm_lookup(doc)  # the file does carry a disarm
    for as_of in (None, SCAN_NOW, "not-an-as-of"):
        lookup, gate = _load(tmp_path, doc, as_of_utc=as_of)
        assert lookup == {}
        assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
        assert gate["reason"].startswith("fit_gate:post_fit_cutoff_or_postwall_date:")
        # The record says how many disarms the refusal cleared.
        assert (gate["negative_disarms_in_file_count"], gate["negative_disarms_kept_count"]) == (
            1,
            0,
        )


@pytest.mark.parametrize(
    ("over", "as_of", "expected_reason"),
    [
        (
            {"generated_at_utc": "not-a-timestamp"},
            None,
            "timing:unparseable_publication:generated_at_utc",
        ),
        ({}, "not-an-as-of", "timing:invalid_as_of"),
        ({}, "0001-01-01T00:00:00+01:00", "timing:invalid_as_of"),
        ({}, "2026-11-01T00:00:00Z", "timing:published_after_as_of"),
        ({}, "2026-10-01T15:00:00Z", "timing:observed_close_after_as_of"),
    ],
)
def test_a_file_inside_the_gate_but_not_available_at_the_as_of_keeps_only_its_disarms(
    tmp_path: Path, over: dict[str, Any], as_of: Any, expected_reason: str
) -> None:
    doc = _with_profile(
        _fit_end_doc(**over),
        historical_edge_tier="NEGATIVE_PREWALL_EDGE",
        negative_prewall_edge=True,
    )
    lookup, gate = _load(tmp_path, doc, as_of_utc=as_of)
    assert gate["status"] == scanner.PLAYBACK_GATE_TIMING_REFUSED
    assert gate["reason"] == expected_reason
    assert lookup == {
        SYM: {
            "symbol": SYM,
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
            "negative_prewall_edge": True,
        }
    }
    assert gate["history_symbols_count"] == 0
    assert gate["negative_disarms_in_file_count"] == gate["negative_disarms_kept_count"] == 1
    assert gate["as_of_utc"] == as_of


def test_an_accepted_file_counts_the_profiles_that_gave_no_history(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    doc = _with_profile(
        _fit_end_doc(),
        playback_generated_at_utc="not-a-timestamp",
        historical_edge_tier="NEGATIVE_PREWALL_EDGE",
    )
    with caplog.at_level("WARNING", logger=scanner.__name__):
        lookup, gate = _load(tmp_path, doc, as_of_utc=SCAN_NOW)
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED
    # The malformed profile keeps only its disarm; the other profile is whole.
    assert set(lookup) == {SYM, "THIN"} and "n_ignition_events" not in lookup[SYM]
    assert (gate["profiles_in_file_count"], gate["history_symbols_count"]) == (2, 1)
    assert gate["negative_disarms_kept_count"] == 1
    assert gate["as_of_utc"] == SCAN_NOW.isoformat()
    assert any("1 of 2 profiles gave no history" in r.getMessage() for r in caplog.records)


def test_a_fit_cutoff_the_validator_finds_nested_still_labels_the_profiles_strict_fit(
    tmp_path: Path,
) -> None:
    doc = _without(_fit_end_doc(), "fit_cutoff_iso") | {
        "provenance": {"fit_cutoff_iso": FIT_END_ISO}
    }
    lookup, gate = _load(tmp_path, doc)
    assert gate["status"] == scanner.PLAYBACK_GATE_ACCEPTED
    assert lookup[SYM]["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT


def test_old_loader_name_returns_the_gated_lookup(tmp_path: Path) -> None:
    accepted_dir = _write(tmp_path / "ok", _fit_end_doc()).parent
    refused_dir = _write(tmp_path / "wall", _production_case_doc()).parent
    assert (
        scanner._load_persymbol_mtf_playback_lookup(accepted_dir)
        == scanner._load_persymbol_mtf_playback_gated(accepted_dir)[0]
    )
    assert scanner._load_persymbol_mtf_playback_lookup(accepted_dir, as_of_utc=SCAN_NOW)[SYM]
    assert scanner._load_persymbol_mtf_playback_lookup(refused_dir) == {}
    assert scanner._load_persymbol_mtf_playback_lookup(tmp_path / "nowhere") == {}


def test_refusal_is_logged_and_absence_is_not_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger=scanner.__name__):
        _load(tmp_path, _production_case_doc())
        scanner._load_persymbol_mtf_playback_gated(tmp_path / "nowhere")
    refused = [r for r in caplog.records if "refused" in r.getMessage()]
    absent = [r for r in caplog.records if "absent" in r.getMessage()]
    assert [r.levelname for r in refused] == ["WARNING"]
    assert "post_fit_cutoff_or_postwall_date" in refused[0].getMessage()
    assert [r.levelname for r in absent] == ["INFO"]


# --------------------------------------------------------------------------------------
# Part B: the validator's own new test, and its other callers
# --------------------------------------------------------------------------------------


def _validate(doc: dict[str, Any], **kw: Any) -> tuple[bool, str | None, str | None]:
    return scanner._validate_strict_fit_manifest(
        doc,
        cutoff_fields=scanner._calibration_cutoff_fields(doc),
        require_split_bounds=False,
        **kw,
    )


def test_validator_without_the_keyword_does_not_look_at_observed_closes() -> None:
    doc = _fit_end_doc(max_observed_bar_close_utc="2026-10-15T23:59:00Z")
    assert _validate(doc) == (True, FIT_END_ISO, None)
    assert _validate(_without(doc, "max_observed_bar_close_utc")) == (True, FIT_END_ISO, None)


def test_calibration_loader_is_not_held_to_the_observed_close_bound(tmp_path: Path) -> None:
    # Another caller of the validator: it passes no observed closes and so is unchanged.
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            {
                "fit_cutoff_iso": FIT_END_ISO,
                "calibrated_weights": {"move_weight": 2.5},
                "max_observed_bar_close_utc": "2026-10-15T23:59:00Z",
            }
        ),
        encoding="utf-8",
    )
    weights, _trails, meta = scanner.load_extreme_mover_calibration(path)
    assert meta["manifest_loaded"] is True and "rejected_reason" not in meta
    assert weights["move_weight"] == 2.5


def test_validator_with_the_keyword_requires_every_listed_close_as_an_instant() -> None:
    doc = _fit_end_doc()
    bound = scanner.STRICT_FIT_END_CLOSE_UTC
    ok = (True, FIT_END_ISO, None)
    assert _validate(doc, observed_close_fields=[("max", "2026-10-02T00:00:00Z")]) == ok
    assert _validate(doc, observed_close_fields=[("max", bound)]) == ok
    assert _validate(doc, observed_close_fields=[]) == (
        False,
        FIT_END_ISO,
        "missing_observed_close:no_fields",
    )
    assert _validate(doc, observed_close_fields=[("max", bound + timedelta(microseconds=1))]) == (
        False,
        FIT_END_ISO,
        "observed_close_after_fit_end:max=2026-10-02T00:00:00.000001+00:00",
    )
    assert _validate(
        doc, observed_close_fields=[("max", "2026-10-01T23:59:00Z"), ("alias", None)]
    ) == (False, FIT_END_ISO, "missing_observed_close:alias")
    # A naive datetime is not an instant.
    assert _validate(doc, observed_close_fields=[("max", datetime(2026, 10, 1, 12, 0))]) == (
        False,
        FIT_END_ISO,
        "unparseable_observed_close:max",
    )


def test_validator_holds_a_close_to_its_own_cutoff_only_when_told_which() -> None:
    doc = _early_doc()
    late = [("max", "2026-09-29T00:00:01Z")]
    assert _validate(doc, observed_close_fields=late) == (True, EARLY_ISO, None)
    # A caller that names own cutoffs names one for every close it lists.
    assert _validate(doc, observed_close_fields=late, observed_close_own_cutoffs={}) == (
        False,
        EARLY_ISO,
        "missing_own_cutoff:max",
    )
    assert _validate(
        doc,
        observed_close_fields=[("max", EARLY_CLOSE_Z), ("alias", EARLY_CLOSE_Z)],
        observed_close_own_cutoffs={"max": EARLY_ISO},
    ) == (False, EARLY_ISO, "missing_own_cutoff:alias")
    own = {"max": EARLY_ISO}
    assert _validate(doc, observed_close_fields=late, observed_close_own_cutoffs=own) == (
        False,
        EARLY_ISO,
        "observed_close_after_own_cutoff:max=2026-09-29T00:00:01+00:00:cutoff=2026-09-28",
    )
    at_bound = [("max", EARLY_CLOSE_Z)]
    assert _validate(doc, observed_close_fields=at_bound, observed_close_own_cutoffs=own) == (
        True,
        EARLY_ISO,
        None,
    )
    # A stamp that is not a date is no bound: the close is refused, the stamp named.
    for not_a_date in ("2026/09/28", None, 20260928):
        assert _validate(
            doc, observed_close_fields=at_bound, observed_close_own_cutoffs={"max": not_a_date}
        ) == (False, EARLY_ISO, f"invalid_or_missing_cutoff:max:own_cutoff={not_a_date!r}")
    # A stamp after the fit end is no bound either, whatever the close is.
    for after_fit in ("2026-10-02", WALL_ISO):
        assert _validate(
            doc, observed_close_fields=at_bound, observed_close_own_cutoffs={"max": after_fit}
        ) == (
            False,
            EARLY_ISO,
            f"post_fit_cutoff_or_postwall_date:max:own_cutoff={after_fit}",
        )
    assert _validate(
        doc, observed_close_fields=at_bound, observed_close_own_cutoffs={"max": FIT_END_ISO}
    ) == (True, EARLY_ISO, None)
    # The fit-end bound is checked first.
    assert _validate(
        doc,
        observed_close_fields=[("max", "2026-10-02T00:00:01Z")],
        observed_close_own_cutoffs=own,
    ) == (False, EARLY_ISO, "observed_close_after_fit_end:max=2026-10-02T00:00:01+00:00")


def test_observed_close_check_runs_after_the_cutoff_checks() -> None:
    doc = _fit_end_doc(prewall_cutoff_iso=WALL_ISO)
    ok, cutoff, reason = _validate(doc, observed_close_fields=[("max", "2026-10-15T23:59:00Z")])
    assert (ok, cutoff) == (False, WALL_ISO)
    assert reason == "post_fit_cutoff_or_postwall_date:prewall_cutoff_iso=2026-10-15"


# --------------------------------------------------------------------------------------
# The whole scan: a refused file still writes its entries, with the reason on each
# --------------------------------------------------------------------------------------

_WALL_REASON = "fit_gate:post_fit_cutoff_or_postwall_date:prewall_cutoff_iso=2026-10-15"
# What the gate says for each state of the file the scan finds.
_FILE_STATES: dict[str, tuple[Any, str, str | None]] = {
    "fit_end": (_fit_end_doc, scanner.PLAYBACK_GATE_ACCEPTED, None),
    "refused_production_case": (_production_case_doc, scanner.PLAYBACK_GATE_REFUSED, _WALL_REASON),
    "refused_with_disarms": (_wall_doc_with_disarms, scanner.PLAYBACK_GATE_REFUSED, _WALL_REASON),
    "absent": (None, scanner.PLAYBACK_GATE_ABSENT, "playback_manifest_absent"),
    # Inside both fit-end bounds, but its data run past the day it says it was cut at.
    "refused_data_after_own_cutoff": (
        lambda: _fit_end_doc(prewall_cutoff_iso=EARLY_ISO, fit_cutoff_iso=EARLY_ISO),
        scanner.PLAYBACK_GATE_REFUSED,
        "fit_gate:observed_close_after_own_cutoff:max_observed_bar_close_utc="
        f"2026-10-01T23:59:00+00:00:cutoff={EARLY_ISO}",
    ),
}


def _wall_bridge_rows() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Bridge rows as the scanner builds them: stamped at the line-153 value."""
    stamp = scanner.PREWALL_PIT_WALL_DATE
    row = {
        "prewall_cutoff_iso": stamp,
        "historical_sharpe": 1.1,
        "historical_win_rate": 0.52,
        "historical_profit_factor": 1.3,
        "historical_trade_count": 40,
        "calibrated_category": None,
        "calibrated_min_trailing_pct": None,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "playback_provenance": scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL,
    }
    return {SYM: row}, {"prewall_cutoff_iso": stamp, "pit_safe": True}


class _FixedClockScanner(scanner.ExtremeMoverScanner):
    """The real scan at one instant, so the runner's own call needs no clock argument."""

    def scan(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("now_utc", SCAN_NOW)
        return super().scan(*args, **kwargs)


def _offline_scanner(
    manifest_dir: Path,
    symbols: tuple[str, ...] = (SYM,),
    *,
    summary_parquet: Path | None = None,
    calm_vix: bool = False,
) -> scanner.ExtremeMoverScanner:
    """``ExtremeMoverScanner`` over generated bars and snapshots: no broker, no network.

    Every symbol gets the same bars and snapshot, so two symbols differ only in what the
    playback file, and the edge bridge's summary file if one is given, say of them. With
    ``calm_vix`` the scan also finds a quiet volatility-proxy reading; without one the paper
    read of the movers file assumes stress and caps every plan, which hides other effects.
    """
    bars_start = SCAN_NOW.replace(second=0, microsecond=0) - timedelta(minutes=_SCAN_BARS)
    bars = [
        SimpleNamespace(
            timestamp=bars_start + timedelta(minutes=i),
            open=115.0 + i * 0.08,
            high=115.2 + i * 0.08,
            low=114.9 + i * 0.08,
            close=115.1 + i * 0.08,
            volume=20_000.0 * (4.0 if i == _SCAN_BARS - 1 else 1.0),
        )
        for i in range(_SCAN_BARS)
    ]

    def _snap(px: float, prev: float, volume: float) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(price=px),
            latest_quote=SimpleNamespace(bid_price=px - 0.02, ask_price=px + 0.02),
            daily_bar=SimpleNamespace(
                open=prev, high=px + 0.2, low=px - 0.2, close=px, volume=volume, vwap=px
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev, volume=volume * 0.4, timestamp=SCAN_NOW - timedelta(days=1)
            ),
        )

    snaps = {
        "SPY": _snap(580.0, 579.0, 12_000_000.0),
        "QQQ": _snap(500.0, 499.0, 10_000_000.0),
        "SOXX": _snap(230.0, 229.0, 2_000_000.0),
        "RSP": _snap(175.0, 174.8, 1_500_000.0),
    } | {sym: _snap(117.0, 112.0, 4_000_000.0) for sym in symbols}
    if calm_vix:
        snaps[scanner.VIX_PROXY_SYMBOL] = _snap(30.0, 30.2, 3_000_000.0)

    class _Screener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[
                    SimpleNamespace(symbol=sym, price=117.0, percent_change=4.46) for sym in symbols
                ],
                losers=[],
            )

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(symbol=sym, volume=4_000_000.0, trade_count=5000)
                    for sym in symbols
                ]
            )

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={s: bars for s in req.symbol_or_symbols if s in snaps})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading:
        def _asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in snaps]

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return self._asset(str(symbol).upper())

    cache_dir = manifest_dir.parent / "scanner-caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return _FixedClockScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        pin_symbols=symbols,
        enable_sec_pit_catalysts=False,
        universe_cache_path=cache_dir / "u.json",
        split_cache_path=cache_dir / "s.json",
        adv20_cache_path=cache_dir / "a.json",
        # The scan reads the playback file from this file's directory.
        multi_interval_manifest_path=manifest_dir / "multi_interval_sota_decision_manifest.json",
        persymbol_summary_parquet_path=summary_parquet,
    )


def _scan_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    *,
    bridge: bool = True,
    symbols: tuple[str, ...] = (SYM,),
) -> tuple[scanner.ExtremeMoverScanner, Path]:
    """A scanner whose manifest directory holds the playback file in the given state."""
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    make_doc = _FILE_STATES[state][0]
    if make_doc is not None:
        _write(manifest_dir, make_doc())
    bridge_out = _wall_bridge_rows() if bridge else ({}, {})
    # The bridge reads a parquet summary from the data root: a synthetic one stands in.
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: bridge_out)
    return _offline_scanner(manifest_dir, symbols), manifest_dir


def _ranking_entries(ranking: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [*ranking["top_candidates"], *ranking["disarmed_candidates"]]
    rows += [*ranking["landscape_extreme_movers"], *ranking["lossless_high_liq_mid_large_caps"]]
    for track_rows in ranking["tracks"].values():
        rows += track_rows
    return rows


@pytest.mark.parametrize("state", sorted(_FILE_STATES))
def test_scan_writes_its_entries_with_the_gate_reason_on_document_and_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    _make_doc, status, reason = _FILE_STATES[state]
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, state)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"

    doc = sc.scan(top_k=10, output_path=movers_path)

    written = json.loads(movers_path.read_text(encoding="utf-8"))
    assert [e["symbol"] for e in written["entries"]] == [SYM]
    for movers_doc in (doc, written):
        gate = movers_doc[scanner.PLAYBACK_GATE_DOC_FIELD]
        assert (gate["status"], gate["reason"]) == (status, reason)
    mtf_doc = json.loads(
        (manifest_dir / "multi_interval_sota_decision_manifest.json").read_text(encoding="utf-8")
    )
    assert mtf_doc[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == status
    assert mtf_doc[scanner.PLAYBACK_GATE_DOC_FIELD]["reason"] == reason
    ranking = written["grand_market_ranking"]
    assert ranking[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == status
    assert ranking[scanner.PLAYBACK_GATE_DOC_FIELD]["reason"] == reason

    per_entry = {
        "entries": written["entries"],
        "symbol_mtf_decisions": list(mtf_doc["symbol_mtf_decisions"].values()),
        "first_hint": [
            *written["first_hint_unusual_volume_movers"],
            *written["unusual_volume_anomalies"],
        ],
        "grand_ranking": _ranking_entries(ranking),
    }
    for where, rows in per_entry.items():
        assert rows, where
        for row in rows:
            assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == status, where
            assert row[scanner.PLAYBACK_GATE_REASON_FIELD] == reason, where

    entry = written["entries"][0]
    history = entry["historical_context"]
    if status == scanner.PLAYBACK_GATE_ACCEPTED:
        assert history["n_ignition_events"] == 145
        assert history["prewall_cutoff_date"] == FIT_END_ISO
        assert entry["playback_event_count"] == 177
    else:
        # No history: nothing of the file, the disarm of the wall-stamped file included.
        assert "n_ignition_events" not in history
        assert "negative_prewall_edge" not in history
        assert history.get("prewall_cutoff_date") is None
        assert entry["playback_event_count"] == 0
        assert entry["mtf_summary"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"

    bundle = scanner.build_live_lane_preset_bundle(
        written, output_path=manifest_dir / "live_lane_order_preset_bundle.json"
    )
    assert bundle[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == status
    assert bundle[scanner.PLAYBACK_GATE_DOC_FIELD]["reason"] == reason
    assert bundle["scan_playback_quality_gate"] == written[scanner.PLAYBACK_GATE_DOC_FIELD]
    assert [item["symbol"] for item in bundle["top_potential_symbols"]] == [SYM]
    for item in bundle["top_potential_symbols"]:
        assert item[scanner.PLAYBACK_GATE_STATUS_FIELD] == status
        assert item[scanner.PLAYBACK_GATE_REASON_FIELD] == reason


def test_scan_with_wall_stamped_bridge_rows_and_fit_end_playback_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, "fit_end", symbols=(SYM, "NOPB"))
    doc = sc.scan(top_k=10, output_path=manifest_dir / "movers.json")
    history = next(e for e in doc["entries"] if e["symbol"] == SYM)["historical_context"]
    # The bridge row's statistics are merged in; the stamp and the label stay the file's.
    assert history["prewall_cutoff_iso"] == history["prewall_cutoff_date"] == FIT_END_ISO
    assert history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT
    assert history["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert history["historical_win_rate"] == 0.52
    with_history = [kw for kw in seen if kw["symbol"] == SYM]
    assert with_history and {kw["prewall_cutoff_date"] for kw in with_history} == {FIT_END_ISO}
    assert {kw["as_of_ns"] for kw in with_history} == {FIT_END_DAY_END_NS}
    assert all(kw["as_of_ns"] < disc.FIT_END_CLOSE_UTC_NS for kw in with_history)
    # A symbol the file does not hold is judged at the wall, as before.
    without_history = [kw for kw in seen if kw["symbol"] == "NOPB"]
    assert {kw["as_of_ns"] for kw in without_history} == {conv.PREWALL_CUTOFF_UTC_NS}
    assert {kw["n_ignition_events"] for kw in without_history} == {0}


@pytest.mark.parametrize("state", ["refused_production_case", "absent"])
def test_scan_without_playback_judges_bridge_rows_at_the_wall_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, state)
    sc.scan(top_k=10, output_path=manifest_dir / "movers.json")
    assert seen and {kw["prewall_cutoff_date"] for kw in seen} == {WALL_ISO}
    assert {kw["as_of_ns"] for kw in seen} == {conv.PREWALL_CUTOFF_UTC_NS}
    assert {kw["n_ignition_events"] for kw in seen} == {0}


def test_first_hint_and_ranking_built_alone_carry_the_gate(tmp_path: Path) -> None:
    refused_dir = _write(tmp_path / "wall", _production_case_doc()).parent
    candidate = _mover_row({}, price=117.0)
    first_hint, anomalies, _summary = scanner.compute_first_hint_unusual_volume_movers(
        [candidate], playback_manifest_dir=refused_dir, top_n=5
    )
    rows = [*first_hint, *anomalies]
    assert rows
    for row in rows:
        assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
        assert row[scanner.PLAYBACK_GATE_REASON_FIELD] == _WALL_REASON
        assert row["playback_event_count"] == 0

    # A lookup the caller supplies was not judged here, and the rows say so.
    supplied, _anom, _meta = scanner.compute_first_hint_unusual_volume_movers(
        [candidate], playback_by_symbol={}, top_n=5
    )
    assert supplied[0][scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_NOT_EVALUATED
    assert supplied[0][scanner.PLAYBACK_GATE_REASON_FIELD] == "caller_supplied_lookup"

    ranking = scanner.build_grand_market_ranking(
        [candidate], generated_at_utc=SCAN_NOW.isoformat(), scan_code_digest="ab" * 32
    )
    assert ranking[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == scanner.PLAYBACK_GATE_NOT_EVALUATED
    assert ranking[scanner.PLAYBACK_GATE_DOC_FIELD]["reason"] == "no_playback_lookup"
    assert _ranking_entries(ranking)
    for row in _ranking_entries(ranking):
        assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_NOT_EVALUATED


# --------------------------------------------------------------------------------------
# The trading lead's hard condition: the observe cycle completes and writes the movers file
# --------------------------------------------------------------------------------------


def _stub_cycle_surroundings(monkeypatch: pytest.MonkeyPatch, sc: Any) -> None:
    """Everything of the observe cycle that is not the scan or the preset bundle."""
    from contextlib import nullcontext

    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(
        runner,
        "PaperFarmCoordinator",
        lambda manifest_dir: SimpleNamespace(
            lanes={},
            ibkr=SimpleNamespace(
                status_path=manifest_dir / "ibkr_status.json", rate_budget_max_rpm=3000
            ),
        ),
    )
    monkeypatch.setattr(runner, "ibkr_health", lambda _ibkr: False)
    monkeypatch.setattr(runner, "refresh_accounts", lambda *_a, **_kw: {})
    monkeypatch.setattr(runner, "open_bounded_duckdb", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(runner.ExtremeMoverScanner, "from_env", classmethod(lambda _cls, **_kw: sc))
    monkeypatch.setattr(
        "tier0_sota.live.execution.cost_calibration_allows_entry", lambda _mdir: True
    )
    monkeypatch.setattr(
        runner,
        "reconcile_staged_tv_presets_for_engine",
        lambda *_a, **_kw: {
            "schema_version": "tier0.tv-engine-coordination.v1",
            "staged_alerts_evaluated": 0,
            "ready_for_operator_confirm_count": 0,
            "blocked_count": 0,
            "active_positions_count": 0,
            "adopted_external_positions_count": 0,
            "synthetic_offhours_trailed_count": 0,
            "peak_reverse_armed_count": 0,
            "rapid_reentry_ready_count": 0,
            "any_breaker_tripped": False,
            "venue_order_handles": {"combined_max_rpm": 3000},
        },
    )
    monkeypatch.setattr(
        runner,
        "refresh_tickets_from_paths",
        lambda **_kw: {"staged_count": 0, "standby_presets": []},
    )
    monkeypatch.setattr(
        runner,
        "aggregate_paper_farm_performance",
        lambda *_a, **_kw: {
            "generated_at_utc": SCAN_NOW.isoformat(),
            "summary": {"tca_fills_count": 10},
            "paper_live_deployed": False,
            "per_lane": {},
            "tv_half_auto": {},
        },
    )


@pytest.mark.parametrize("state", sorted(_FILE_STATES))
def test_observe_cycle_completes_and_writes_the_movers_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    _make_doc, status, reason = _FILE_STATES[state]
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, state)
    _stub_cycle_surroundings(monkeypatch, sc)

    runner.run_cycle(manifest_dir, top_k=10, pins=(SYM,))

    movers = json.loads(
        (manifest_dir / "live_whole_market_movers_manifest.json").read_text(encoding="utf-8")
    )
    assert movers["generated_at_utc"] == SCAN_NOW.isoformat()
    assert [e["symbol"] for e in movers["entries"]] == [SYM]
    assert movers[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == status
    assert movers[scanner.PLAYBACK_GATE_DOC_FIELD]["reason"] == reason
    assert movers["entries"][0][scanner.PLAYBACK_GATE_STATUS_FIELD] == status
    assert not (manifest_dir / "observer_failed_intervals.jsonl").exists()
    # The cycle's own bundle ran the conviction step a second time on the same file.
    bundle = json.loads(
        (manifest_dir / "live_lane_order_preset_bundle.json").read_text(encoding="utf-8")
    )
    assert bundle[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == status
    assert [item["symbol"] for item in bundle["top_potential_symbols"]] == [SYM]


# --------------------------------------------------------------------------------------
# Part A: what the conviction step selects at its as-of, and the open-position reader
# --------------------------------------------------------------------------------------


def _ns(moment: datetime) -> int:
    return int(moment.timestamp()) * 1_000_000_000


def _catalyst(known_at: datetime | int) -> dict[str, Any]:
    known_at_ns = known_at if isinstance(known_at, int) else _ns(known_at)
    return {
        "symbol": SYM,
        "as_of_ns": known_at_ns,
        "known_at_ns": known_at_ns,
        "prewall_enforced": True,
        "long_incentive_score": "80",
        "short_incentive_score": "5",
        "net_directional_bias": "0.6",
        "auto_leverage_multiplier_cap": "1.00",
        "binary_event_haircut": "0.1",
        "event_blackout_active": False,
        "trailing_tightness_mult": "1.00",
        "active_event_ids": ["evt-synthetic-1"],
        "citation_ids": ["cite-synthetic-1"],
    }


@pytest.mark.parametrize(
    ("stamp", "known_at", "attached"),
    [
        (FIT_END_ISO, datetime(2026, 9, 30, 15, 0, tzinfo=UTC), True),
        # The last second of the fit-end day: the as-of is the end of that day, not its start.
        (FIT_END_ISO, datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC), True),
        # Known after the end of the fit-end day: not selected, and the row is still planned.
        (FIT_END_ISO, datetime(2026, 10, 2, 0, 0, tzinfo=UTC), False),
        (FIT_END_ISO, datetime(2026, 10, 8, 15, 0, tzinfo=UTC), False),
        # A row judged at the wall (wall-stamped, or with no stamp at all, as every row is when
        # the file is refused or absent) selects nothing known after the close of the last fit
        # session, to the nanosecond; what was known by that close it selects as before.
        (WALL_ISO, datetime(2026, 9, 30, 15, 0, tzinfo=UTC), True),
        (WALL_ISO, disc.FIT_END_CLOSE_UTC_NS, True),
        (WALL_ISO, disc.FIT_END_CLOSE_UTC_NS + 1, False),
        (WALL_ISO, datetime(2026, 10, 8, 15, 0, tzinfo=UTC), False),
        (None, disc.FIT_END_CLOSE_UTC_NS, True),
        (None, disc.FIT_END_CLOSE_UTC_NS + 1, False),
        (None, datetime(2026, 10, 8, 15, 0, tzinfo=UTC), False),
    ],
)
def test_row_catalyst_is_selected_by_the_instant_of_the_row_as_of(
    tmp_path: Path, stamp: str | None, known_at: datetime | int, attached: bool
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    history = (
        _profile(SYM, prewall_cutoff_date=stamp, prewall_cutoff_iso=stamp)
        if stamp is not None
        else {}
    )
    item = _mover_row(history, catalyst_factor=_catalyst(known_at))
    plan = farm.route_situations(
        item,
        {SYM: item},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert (plan.catalyst_factor is not None) is attached
    assert plan.catalyst_factor_applied is attached


def _wall_signal(**over: Any) -> conv.ConvictionSignalInput:
    """A research signal judged one minute before the wall, as an unstamped row's is."""
    fields: dict[str, Any] = {
        "symbol": SYM,
        "as_of_ns": conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000,
        "side": "LONG",
        "session": "RTH",
        "entry_price": Decimal("117.00"),
        "natr_pct": Decimal("0.015"),
        "macro_regime": 1,
        "etb_available": True,
        "research_conviction_score": Decimal("90.0"),
        "archetype": "EARLY_EP_MOMENTUM_BURST",
    }
    return conv.ConvictionSignalInput(**(fields | over))


@pytest.mark.parametrize("offered", ["beside_the_signal", "inside_the_signal", "with_no_signal"])
@pytest.mark.parametrize(
    ("known_at_ns", "taken"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
def test_an_entry_plan_takes_no_catalyst_known_after_the_close_of_the_last_fit_session(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    offered: str,
    known_at_ns: int,
    taken: bool,
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(known_at_ns))
    signal: conv.ConvictionSignalInput | None = None
    beside: PrePlannedCatalystFactorV1 | None = factor
    if offered == "inside_the_signal":
        signal, beside = _wall_signal(catalyst_factor=factor), None
    elif offered == "beside_the_signal":
        signal = _wall_signal()

    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        plan = _door_plan(farm, now_utc, signal=signal, catalyst_factor=beside)

    assert plan is not None
    assert plan.catalyst_factor_applied is taken
    assert (plan.catalyst_factor == factor) is taken
    assert plan.catalyst_event_ids == (("evt-synthetic-1",) if taken else ())
    # One warning for the one catalyst not taken, with what the entry goes without.
    warned = [r.getMessage() for r in caplog.records if "not taken" in r.getMessage()]
    if taken:
        assert warned == []
    else:
        where = "inside the signal" if offered == "inside_the_signal" else "offered for the entry"
        assert len(warned) == 1
        assert f"catalyst factor {where} for {SYM} not taken" in warned[0]
        assert f"known_at_ns={known_at_ns}" in warned[0]
        assert "event_blackout_active=False" in warned[0]
        assert "auto_leverage_multiplier_cap=1.00" in warned[0]
        assert "trailing_tightness_mult=1.00" in warned[0]


def _restricting(known_at_ns: int, **over: Any) -> PrePlannedCatalystFactorV1:
    """A catalyst that restricts an entry: a blackout, a leverage cap and a tighter trail."""
    fields = _catalyst(known_at_ns) | {
        "event_blackout_active": True,
        "auto_leverage_multiplier_cap": "0.60",
        "trailing_tightness_mult": "1.50",
        "active_event_ids": ["evt-restricting"],
    }
    return PrePlannedCatalystFactorV1.model_validate(fields | over)


def _plan_figures(plan: pf.PaperLaneEntryPlan) -> dict[str, Any]:
    """What an entry is sized and protected by."""
    return {
        "qty": plan.qty,
        "stop_price": plan.stop_price,
        "limit_price": plan.limit_price,
        "min_trailing_pct": plan.min_trailing_pct,
        "conviction_stage": plan.conviction_stage,
        "leverage_factor": None
        if plan.auto_leverage is None
        else plan.auto_leverage.leverage_factor,
        "sized_shares": None if plan.auto_leverage is None else plan.auto_leverage.sized_shares,
        "catalyst_leverage_cap": plan.catalyst_leverage_cap,
        "catalyst_trailing_mult": plan.catalyst_trailing_mult,
    }


@pytest.mark.parametrize("offered", ["beside_the_signal", "inside_the_signal", "with_no_signal"])
def test_a_restricting_catalyst_known_after_the_fit_close_restricts_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, offered: str
) -> None:
    """The consequence, in figures: the entry is the one planned with no catalyst at all.

    Known at the fit close the same catalyst restricts the entry, so the comparison is not
    empty. One nanosecond later it is not taken, and the warning names what went unapplied.
    """
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)

    def _figures(root: Path, factor: PrePlannedCatalystFactorV1 | None) -> dict[str, Any]:
        farm, _sims = _paper_farm(root, now_utc, "117.00")
        signal: conv.ConvictionSignalInput | None = None
        beside = factor
        if offered == "inside_the_signal":
            signal, beside = _wall_signal(catalyst_factor=factor), None
        elif offered == "beside_the_signal":
            signal = _wall_signal()
        plan = _door_plan(farm, now_utc, signal=signal, catalyst_factor=beside)
        assert plan is not None
        return _plan_figures(plan)

    bare = _figures(tmp_path / "bare", None)
    at_close = _figures(tmp_path / "at", _restricting(disc.FIT_END_CLOSE_UTC_NS))
    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        late = _figures(tmp_path / "late", _restricting(disc.FIT_END_CLOSE_UTC_NS + 1))

    assert at_close["catalyst_trailing_mult"] == Decimal("1.50")
    assert at_close != bare
    assert late == bare
    assert late["catalyst_leverage_cap"] is None and late["catalyst_trailing_mult"] is None
    warned = [r.getMessage() for r in caplog.records if "not taken" in r.getMessage()]
    assert len(warned) == 1
    assert "event_blackout_active=True" in warned[0]
    assert "auto_leverage_multiplier_cap=0.60" in warned[0]
    assert "trailing_tightness_mult=1.50" in warned[0]


def _door_plan(farm: Any, now_utc: datetime, **kw: Any) -> pf.PaperLaneEntryPlan | None:
    return pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol=SYM,
        side="LONG",
        session="RTH",
        market_rows={SYM: {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")}},
        now_s=now_utc.timestamp(),
        **kw,
    )


@pytest.mark.parametrize(
    ("over", "raised", "message"),
    [
        ({"symbol": "ZZZZ"}, ValueError, "does not match entry symbol"),
        ({"prewall_enforced": False}, PermissionError, "requires prewall_enforced=True"),
    ],
    ids=["for_another_symbol", "not_pre_wall_enforced"],
)
def test_a_late_catalyst_the_entry_plan_refuses_is_still_refused_not_dropped(
    tmp_path: Path, over: dict[str, Any], raised: type[Exception], message: str
) -> None:
    # The bound comes after the refusals: it does not turn one into a silent drop.
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    late = PrePlannedCatalystFactorV1.model_validate(
        _catalyst(disc.FIT_END_CLOSE_UTC_NS + 1) | over
    )
    with pytest.raises(raised, match=message):
        _door_plan(farm, now_utc, catalyst_factor=late)
    # The same catalyst on a routed row is a hold with that refusal's reason, not a plan.
    item = _mover_row({}, catalyst_factor=late)
    held = farm.route_situations(
        item,
        {SYM: item},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )
    # (The route reads the row's catalyst before the plan does and refuses either as a
    # mismatch of its own, as on main.)
    assert isinstance(held, pf.RouteHold) and held.reason == "HOLD_INVALID_ROW"


def test_a_signals_own_catalyst_that_becomes_the_entrys_is_held_to_the_same_refusals(
    tmp_path: Path,
) -> None:
    """With the late one beside it not taken, the signal's own is the entry's, as when none
    is offered; then it is refused where one offered alone would be."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    unenforced = PrePlannedCatalystFactorV1.model_validate(
        _catalyst(disc.FIT_END_CLOSE_UTC_NS) | {"prewall_enforced": False}
    )
    signal = _wall_signal(enforce_prewall=False, catalyst_factor=unenforced)
    # As on main with nothing offered beside it.
    with pytest.raises(PermissionError, match="requires prewall_enforced=True"):
        _door_plan(farm, now_utc, signal=signal)
    # And the same when a late catalyst was offered beside it and not taken.
    late = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS + 1))
    with pytest.raises(PermissionError, match="requires prewall_enforced=True"):
        _door_plan(farm, now_utc, signal=signal, catalyst_factor=late)


def test_two_catalysts_at_once_are_paired_as_if_the_late_one_had_not_been_offered(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    early = PrePlannedCatalystFactorV1.model_validate(
        _catalyst(disc.FIT_END_CLOSE_UTC_NS) | {"active_event_ids": ["evt-early"]}
    )
    late = _restricting(disc.FIT_END_CLOSE_UTC_NS + 1)
    other_late = _restricting(disc.FIT_END_CLOSE_UTC_NS + 2, active_event_ids=["evt-other"])

    def _plan(root: Path, own: Any, beside: Any) -> pf.PaperLaneEntryPlan:
        farm, _sims = _paper_farm(root, now_utc, "117.00")
        signal = _wall_signal() if own is None else _wall_signal(catalyst_factor=own)
        plan = _door_plan(farm, now_utc, signal=signal, catalyst_factor=beside)
        assert plan is not None
        return plan

    def _warned() -> list[str]:
        found = [r.getMessage() for r in caplog.records if "not taken" in r.getMessage()]
        caplog.clear()
        return found

    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        # The signal's own is early, the one beside it late: the signal's own is the entry's.
        own_early = _plan(tmp_path / "a", early, late)
        assert own_early.catalyst_factor == early
        assert [("offered for the entry" in w) for w in _warned()] == [True]
        assert _plan_figures(own_early) == _plan_figures(_plan(tmp_path / "a0", early, None))
        # The signal's own is late, the one beside it early: the early one is the entry's.
        own_late = _plan(tmp_path / "b", late, early)
        assert own_late.catalyst_factor == early
        assert [("inside the signal" in w) for w in _warned()] == [True]
        assert _plan_figures(own_late) == _plan_figures(_plan(tmp_path / "b0", None, early))
        # Both late and different: neither is taken, and each is named once.
        both_late = _plan(tmp_path / "c", late, other_late)
        assert both_late.catalyst_factor is None and not both_late.catalyst_factor_applied
        assert len(_warned()) == 2
        assert _plan_figures(both_late) == _plan_figures(_plan(tmp_path / "c0", None, None))
        # The same late catalyst both ways is named once.
        same_late = _plan(tmp_path / "d", late, late)
        assert same_late.catalyst_factor is None
        assert len(_warned()) == 1
        # The early one is paired with the signal once the late one is out of it, and that
        # pairing is what sizes the entry: with a restricting early catalyst the figures
        # are those of the early one alone, and not those of a plan with none.
        early_restricting = _restricting(
            disc.FIT_END_CLOSE_UTC_NS, active_event_ids=["evt-early-restricting"]
        )
        repaired = _plan_figures(_plan(tmp_path / "e", late, early_restricting))
        alone = _plan_figures(_plan(tmp_path / "e0", None, early_restricting))
        bare = _plan_figures(_plan(tmp_path / "e1", None, None))
        assert repaired == alone
        assert {key for key in alone if alone[key] != bare[key]} - {
            "catalyst_leverage_cap",
            "catalyst_trailing_mult",
        }


@pytest.mark.parametrize("the_signal_has_one_of_its_own", [False, True])
def test_a_catalyst_known_after_the_signals_as_of_is_still_refused_outright(
    tmp_path: Path, the_signal_has_one_of_its_own: bool
) -> None:
    # The older refusal comes first: the new bound does not turn a look-ahead into a silence.
    # With a catalyst of the signal's own, the one beside it is never put into the signal, so
    # only that refusal stands between a look-ahead and a silent drop.
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    as_of_ns = disc.FIT_END_CLOSE_UTC_NS - 60_000_000_000
    own = (
        {"catalyst_factor": PrePlannedCatalystFactorV1.model_validate(_catalyst(as_of_ns))}
        if the_signal_has_one_of_its_own
        else {}
    )
    signal = _wall_signal(as_of_ns=as_of_ns, **own)
    later = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS + 1))
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol=SYM,
            side="LONG",
            session="RTH",
            market_rows={SYM: {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")}},
            signal=signal,
            catalyst_factor=later,
            now_s=now_utc.timestamp(),
        )


@pytest.mark.parametrize("carried", ["inside_the_rows_signal", "on_the_row"])
@pytest.mark.parametrize(
    ("known_at_ns", "taken"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
def test_a_row_that_brings_its_own_signal_selects_no_catalyst_known_after_the_fit_end(
    tmp_path: Path, carried: str, known_at_ns: int, taken: bool
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(known_at_ns))
    if carried == "inside_the_rows_signal":
        item = _mover_row({}, conviction_signal=_wall_signal(catalyst_factor=factor))
    else:
        item = _mover_row({}, conviction_signal=_wall_signal(), catalyst_factor=factor)

    plan = farm.route_situations(
        item,
        {SYM: item},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )

    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.catalyst_factor_applied is taken
    assert (plan.catalyst_factor == factor) is taken


def _route_at(root: Path, item: dict[str, Any]) -> Any:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(root, now_utc, "117.00")
    return farm.route_situations(
        item,
        {SYM: item},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )


@pytest.mark.parametrize(
    ("known_at_ns", "taken"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
def test_a_late_row_catalyst_beside_a_signal_judged_inside_the_fit_is_named_by_the_route(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, known_at_ns: int, taken: bool
) -> None:
    """A signal judged inside the fit never pairs with a row catalyst known after it.

    The route does not offer such a catalyst to the entry plan at all, so the plan cannot
    say that it went untaken. The route says it, with what the entry goes without.
    """
    signal = _wall_signal(as_of_ns=disc.FIT_END_CLOSE_UTC_NS)
    item = _mover_row({}, conviction_signal=signal, catalyst_factor=_catalyst(known_at_ns))

    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        plan = _route_at(tmp_path, item)

    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.catalyst_factor_applied is taken
    warned = [r.getMessage() for r in caplog.records if "not taken" in r.getMessage()]
    if taken:
        assert warned == []
    else:
        assert len(warned) == 1
        assert f"catalyst factor on the row for {SYM} not taken" in warned[0]
        assert f"known_at_ns={known_at_ns}" in warned[0]
        assert "event_blackout_active=False" in warned[0]
        assert "trailing_tightness_mult=1.00" in warned[0]


def test_a_late_row_catalyst_does_not_hide_the_hint_of_the_signals_own(tmp_path: Path) -> None:
    own = PrePlannedCatalystFactorV1.model_validate(
        _catalyst(disc.FIT_END_CLOSE_UTC_NS) | {"archetype_hint": "POST_EARNINGS_DRIFT"}
    )
    late = _catalyst(disc.FIT_END_CLOSE_UTC_NS + 1) | {"archetype_hint": "PARABOLIC_PEAK_REVERSAL"}
    signal = _wall_signal(as_of_ns=disc.FIT_END_CLOSE_UTC_NS, catalyst_factor=own)

    alone = _route_at(tmp_path / "alone", _mover_row({}, conviction_signal=signal))
    both = _route_at(
        tmp_path / "both", _mover_row({}, conviction_signal=signal, catalyst_factor=late)
    )

    assert isinstance(alone, pf.PaperLaneEntryPlan) and isinstance(both, pf.PaperLaneEntryPlan)
    assert alone.archetype == both.archetype == "POST_EARNINGS_DRIFT"
    assert both.catalyst_factor == own


_RANK_ACCEPTED_BEFORE_NS = 600_000_000_000


def _ranked_scan_doc(
    as_of_ns: int,
    *,
    with_acceptance: bool = True,
    allowed: bool = True,
    scan_at: datetime = SCAN_NOW,
    catalyst: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A movers document that embeds a one-entry conviction rank judged at ``as_of_ns``."""
    stamps: dict[str, Any] = {"as_of_ns": as_of_ns}
    if with_acceptance:
        stamps["sec_accepted_ns"] = as_of_ns - _RANK_ACCEPTED_BEFORE_NS
    rank = conv.rank_conviction_universe(
        [_wall_signal(**stamps)],
        scanner_entries=[{"symbol": SYM, "score": 80.0}],
        generated_at_ns=as_of_ns,
    ).model_dump(mode="json")
    if not allowed:
        rank["entries"][0]["leverage_resolution"]["entry_allowed"] = False
    row = _mover_row({}) if catalyst is None else _mover_row({}, catalyst_factor=catalyst)
    return {
        "generated_at_utc": scan_at.isoformat(),
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": "16.0"},
        "entries": [row],
        "conviction_universe_rank": rank,
    }


def _rank_rows(
    tmp_path: Path, scan_doc: dict[str, Any], *, separate_file: bool
) -> dict[str, dict[str, Any]]:
    if not separate_file:
        return pf._paper_scanner_rows(scan_doc, {})
    rank_path = tmp_path / "conviction_potential_universe.json"
    rank_path.write_text(json.dumps(scan_doc["conviction_universe_rank"]), encoding="utf-8")
    return pf._paper_scanner_rows(
        _without(scan_doc, "conviction_universe_rank"), {}, rank_path=rank_path
    )


_RANK_NOT_TAKEN = "conviction rank entry for CBRS not taken"
_RANK_AS_OFS = [
    (disc.FIT_END_CLOSE_UTC_NS - 14 * 86_400_000_000_000, True),
    (disc.FIT_END_CLOSE_UTC_NS, True),
    (disc.FIT_END_CLOSE_UTC_NS + 1, False),
    (conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000, False),
]
_RANK_AS_OF_IDS = [
    "judged_two_weeks_before_the_fit_close",
    "judged_at_the_fit_close",
    "judged_one_nanosecond_later",
    "judged_a_minute_before_the_wall",
]


@pytest.mark.parametrize("separate_file", [False, True], ids=["embedded", "in_its_own_file"])
@pytest.mark.parametrize(("as_of_ns", "taken"), _RANK_AS_OFS, ids=_RANK_AS_OF_IDS)
def test_a_rank_entry_judged_after_the_fit_close_no_longer_authorises(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    as_of_ns: int,
    taken: bool,
    separate_file: bool,
) -> None:
    """On the host's December clock. An entry inside the fit authorises as on main."""
    scan_doc = _ranked_scan_doc(as_of_ns)
    resolution = scan_doc["conviction_universe_rank"]["entries"][0]["leverage_resolution"]
    assert resolution["entry_allowed"] is True and resolution["sized_shares"] > 0

    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        row = _rank_rows(tmp_path, scan_doc, separate_file=separate_file)[SYM]

    # Taken or not, the row stays a candidate: the bound takes the rank's part away only.
    assert row["extreme_mover_eligible"] is True
    if taken:
        signal = row["conviction_signal"]
        assert signal.as_of_ns == as_of_ns
        assert signal.sec_accepted_ns == as_of_ns - _RANK_ACCEPTED_BEFORE_NS
        assert signal.research_conviction_score == Decimal("90.0")
        assert row["conviction_stage"] == resolution["leverage_stage"]
        assert str(row["conviction_leverage_ceiling"]) == resolution["leverage_factor"]
        assert _RANK_NOT_TAKEN not in caplog.text
    else:
        assert "conviction_signal" not in row
        assert "conviction_stage" not in row
        assert "conviction_leverage_ceiling" not in row
        # The warning names what went unapplied.
        assert _RANK_NOT_TAKEN in caplog.text
        assert f"as_of_ns={as_of_ns}" in caplog.text
        assert "entry_allowed=True" in caplog.text
        assert f"sized_shares={resolution['sized_shares']}" in caplog.text
        assert f"leverage_stage={resolution['leverage_stage']}" in caplog.text
        assert f"leverage_factor={resolution['leverage_factor']}" in caplog.text


@pytest.mark.parametrize(("as_of_ns", "taken"), _RANK_AS_OFS, ids=_RANK_AS_OF_IDS)
def test_a_rank_entry_judged_after_the_fit_close_no_longer_restricts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, as_of_ns: int, taken: bool
) -> None:
    """The restriction is lost with the authority, and the warning says so.

    Inside the fit a rank entry marked not allowed makes the row ineligible and the row is
    not planned, as on main. One judged after the fit close is not taken: the row stays
    eligible and is planned without the rank.
    """
    now_utc = datetime(2026, 12, 1, 16, 0, tzinfo=UTC)
    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        rows = pf._paper_scanner_rows(_ranked_scan_doc(as_of_ns, allowed=False), {})
    row = rows[SYM]
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    plan = farm.route_situations(
        row,
        rows,
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )

    assert "conviction_signal" not in row
    if taken:
        assert row["extreme_mover_eligible"] is False
        assert plan is None
        assert _RANK_NOT_TAKEN not in caplog.text
    else:
        assert row["extreme_mover_eligible"] is True
        assert isinstance(plan, pf.PaperLaneEntryPlan)
        assert _RANK_NOT_TAKEN in caplog.text
        assert "entry_allowed=False" in caplog.text


@pytest.mark.parametrize("late_ranks_first", [True, False])
def test_a_rank_entry_not_taken_leaves_the_entries_after_it_as_they_are(
    caplog: pytest.LogCaptureFixture, late_ranks_first: bool
) -> None:
    """One entry judged after the fit close is passed over; the rank is read on.

    The other entry is judged inside the fit and does not allow an entry, so its row is not
    planned, wherever in the rank the late one stands.
    """
    late_ns = disc.FIT_END_CLOSE_UTC_NS + 1
    high, low = Decimal("95.0"), Decimal("72.0")
    signals = [
        _wall_signal(as_of_ns=late_ns, research_conviction_score=high if late_ranks_first else low),
        _wall_signal(
            symbol="THIN",
            as_of_ns=disc.FIT_END_CLOSE_UTC_NS,
            research_conviction_score=low if late_ranks_first else high,
        ),
    ]
    rank = conv.rank_conviction_universe(
        signals,
        scanner_entries=[{"symbol": SYM, "score": 80.0}, {"symbol": "THIN", "score": 80.0}],
        generated_at_ns=late_ns,
    ).model_dump(mode="json")
    assert [e["symbol"] for e in rank["entries"]] == (
        [SYM, "THIN"] if late_ranks_first else ["THIN", SYM]
    )
    next(e for e in rank["entries"] if e["symbol"] == "THIN")["leverage_resolution"][
        "entry_allowed"
    ] = False
    scan_doc = {
        "generated_at_utc": SCAN_NOW.isoformat(),
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": "16.0"},
        "entries": [_mover_row({}), _mover_row({}, symbol="THIN")],
        "conviction_universe_rank": rank,
    }

    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        rows = pf._paper_scanner_rows(scan_doc, {})

    assert _RANK_NOT_TAKEN in caplog.text
    assert rows[SYM]["extreme_mover_eligible"] is True
    assert "conviction_signal" not in rows[SYM]
    assert rows["THIN"]["extreme_mover_eligible"] is False
    assert "conviction_signal" not in rows["THIN"]


@pytest.mark.parametrize("allowed", [True, False], ids=["authorising", "restricting"])
@pytest.mark.parametrize(
    ("as_of_ns", "taken"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["judged_at_the_fit_close", "judged_one_nanosecond_later"],
)
def test_a_rank_entry_with_no_filing_at_all_is_taken_on_its_as_of(
    caplog: pytest.LogCaptureFixture, as_of_ns: int, taken: bool, allowed: bool
) -> None:
    # A missing acceptance for a symbol with no filing is no missing stamp.
    scan_doc = _ranked_scan_doc(as_of_ns, with_acceptance=False, allowed=allowed)
    assert scan_doc["conviction_universe_rank"]["entries"][0]["sec_accepted_ns"] is None

    with caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"):
        row = pf._paper_scanner_rows(scan_doc, {})[SYM]

    if taken:
        assert _RANK_NOT_TAKEN not in caplog.text
        assert row["extreme_mover_eligible"] is allowed
        assert ("conviction_signal" in row) is allowed
        if allowed:
            assert row["conviction_signal"].sec_accepted_ns is None
            assert row["conviction_signal"].as_of_ns == as_of_ns
    else:
        assert row["extreme_mover_eligible"] is True
        assert "conviction_signal" not in row and "conviction_stage" not in row
        assert _RANK_NOT_TAKEN in caplog.text
        assert "sec_accepted_ns=None" in caplog.text
        assert f"entry_allowed={allowed}" in caplog.text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("as_of_ns", None),
        ("as_of_ns", "2026-09-30T20:00:00Z"),
        ("as_of_ns", 1.79e18),
        ("as_of_ns", True),
        ("as_of_ns", 0),
        ("sec_accepted_ns", "2026-09-30T20:00:00Z"),
        ("sec_accepted_ns", 1.79e18),
        ("sec_accepted_ns", True),
        ("sec_accepted_ns", 0),
    ],
)
def test_a_rank_stamp_that_is_not_an_instant_refuses_the_whole_rank_as_on_main(
    field: str, value: Any
) -> None:
    """Not a per-entry case: the rank model refuses the file before any entry is read."""
    scan_doc = _ranked_scan_doc(disc.FIT_END_CLOSE_UTC_NS - 86_400_000_000_000)
    scan_doc["conviction_universe_rank"]["entries"][0][field] = value
    with pytest.raises(ValueError, match=field):
        pf._paper_scanner_rows(scan_doc, {})
    missing = _ranked_scan_doc(disc.FIT_END_CLOSE_UTC_NS - 86_400_000_000_000)
    del missing["conviction_universe_rank"]["entries"][0]["as_of_ns"]
    with pytest.raises(ValueError, match="as_of_ns"):
        pf._paper_scanner_rows(missing, {})


def test_a_filing_accepted_after_the_rank_entrys_as_of_is_still_refused_outright() -> None:
    # Why the acceptance needs no bound of its own: one later than the as-of never gets as
    # far as the bound, so an acceptance that is present is at or before a bounded as-of.
    scan_doc = _ranked_scan_doc(disc.FIT_END_CLOSE_UTC_NS)
    scan_doc["conviction_universe_rank"]["entries"][0]["sec_accepted_ns"] = (
        disc.FIT_END_CLOSE_UTC_NS + 1
    )
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        pf._paper_scanner_rows(scan_doc, {})


@pytest.mark.parametrize(
    ("known_at_ns", "attached"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
def test_a_rank_entry_inside_the_fit_takes_a_row_catalyst_only_up_to_its_own_as_of(
    known_at_ns: int, attached: bool
) -> None:
    # A scan clock before the wall, where a row catalyst passes the ingest. The rank entry is
    # judged at the fit close, so the catalyst its signal takes is bounded with it.
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(known_at_ns))
    scan_doc = _ranked_scan_doc(
        disc.FIT_END_CLOSE_UTC_NS,
        scan_at=datetime(2026, 10, 14, 15, 0, tzinfo=UTC),
        catalyst=factor.model_dump(mode="json"),
    )
    row = pf._paper_scanner_rows(scan_doc, {})[SYM]
    assert (row["conviction_signal"].catalyst_factor == factor) is attached


def test_a_rank_judged_at_the_wall_puts_no_signal_and_no_catalyst_of_its_own_on_the_row() -> None:
    # On main this entry's signal took the row's catalyst, whenever before the wall it became
    # known. Not taken, it leaves the row's catalyst to the bound at the entry plan.
    as_of_ns = conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS + 1))
    scan_doc = _ranked_scan_doc(
        as_of_ns,
        scan_at=datetime.fromtimestamp(as_of_ns / 1e9, tz=UTC),
        catalyst=factor.model_dump(mode="json"),
    )
    row = pf._paper_scanner_rows(scan_doc, {})[SYM]
    assert "conviction_signal" not in row
    assert row["catalyst_factor"] == factor


@pytest.mark.parametrize(
    ("known_at_ns", "read"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
@pytest.mark.parametrize("carried", ["on_the_row", "inside_the_rows_signal"])
def test_nothing_of_a_row_catalyst_known_after_the_fit_end_is_read_when_the_row_is_routed(
    tmp_path: Path, known_at_ns: int, read: bool, carried: str
) -> None:
    """Its archetype hint included, which the routing reads without an as-of comparison."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)

    def _route(root: Path, item: dict[str, Any]) -> Any:
        farm, _sims = _paper_farm(root, now_utc, "117.00")
        return farm.route_situations(
            item,
            {SYM: item},
            macro_regime=1,
            session="RTH",
            market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
            now_s=now_utc.timestamp(),
        )

    hinted = _catalyst(known_at_ns) | {"archetype_hint": "POST_EARNINGS_DRIFT"}
    if carried == "on_the_row":
        without = _route(tmp_path / "without", _mover_row({}))
        with_catalyst = _route(tmp_path / "with", _mover_row({}, catalyst_factor=hinted))
    else:
        factor = PrePlannedCatalystFactorV1.model_validate(hinted)
        without = _route(tmp_path / "without", _mover_row({}, conviction_signal=_wall_signal()))
        with_catalyst = _route(
            tmp_path / "with",
            _mover_row({}, conviction_signal=_wall_signal(catalyst_factor=factor)),
        )

    assert isinstance(without, pf.PaperLaneEntryPlan)
    assert isinstance(with_catalyst, pf.PaperLaneEntryPlan)
    assert without.archetype != "POST_EARNINGS_DRIFT"
    assert (with_catalyst.archetype == "POST_EARNINGS_DRIFT") is read
    assert with_catalyst.catalyst_factor_applied is read
    if not read:
        assert with_catalyst.archetype == without.archetype
        assert with_catalyst.min_trailing_pct == without.min_trailing_pct


def _live_catalyst(*, prewall_enforced: bool) -> dict[str, Any]:
    """A catalyst the live session learns: known one minute before the December scan."""
    known_at_ns = _ns(SCAN_NOW) - 60_000_000_000
    return _catalyst(known_at_ns) | {
        "prewall_enforced": prewall_enforced,
        "event_blackout_active": True,
        "auto_leverage_multiplier_cap": "0.60",
        "trailing_tightness_mult": "1.50",
    }


def test_a_pre_wall_enforced_catalyst_cannot_be_known_in_the_live_session() -> None:
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        PrePlannedCatalystFactorV1.model_validate(_live_catalyst(prewall_enforced=True))


@pytest.mark.parametrize("state", ["refused_production_case", "absent"])
def test_a_catalyst_learned_in_the_live_session_is_refused_at_the_ingest_as_on_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """What a catalyst known today does to an entry: nothing, here as on main.

    On the host clock the scan time is after the wall. A restricting catalyst (blackout,
    leverage cap, tighter trail) the live session learns is refused where the paper lane reads
    the movers file, before any row is routed, and the refusal leaves the whole read: no row
    comes back. This test shows that refusal and nothing further; what the supervisor does
    with a read that raises is its own code and is not exercised here. The fit-end bound on
    catalysts is never reached with such a catalyst, so it takes no restriction away.
    """
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, state)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"

    # The scan itself refuses one marked pre-wall-enforced, whichever way it is handed in.
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        sc.scan(
            top_k=10,
            output_path=movers_path,
            catalyst_factors={SYM: _live_catalyst(prewall_enforced=True)},
        )
    assert not movers_path.exists()

    # One not marked so is written on the row, with the gate's refusal beside it.
    live = PrePlannedCatalystFactorV1.model_validate(_live_catalyst(prewall_enforced=False))
    sc.scan(top_k=10, output_path=movers_path, catalyst_factors={SYM: live})
    written = json.loads(movers_path.read_text(encoding="utf-8"))
    row = written["entries"][0]
    assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == _FILE_STATES[state][1]
    assert PrePlannedCatalystFactorV1.model_validate(row["catalyst_factor"]) == live
    assert live.known_at_ns > conv.PREWALL_CUTOFF_UTC_NS > disc.FIT_END_CLOSE_UTC_NS

    # The paper lane's read of that file refuses it: no rows at all come back.
    with pytest.raises(ValueError, match="Catalyst factor symbol/prewall mismatch"):
        pf._paper_scanner_rows(written, {})

    # The same row with the factor marked enforced by hand is refused there as well.
    forged = json.loads(json.dumps(written))
    forged["entries"][0]["catalyst_factor"]["prewall_enforced"] = True
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        pf._paper_scanner_rows(forged, {})

    # The control: on this clock the read refuses an enforced catalyst known in September
    # just the same, so no row catalyst at all reaches an entry on the host's clock.
    september = json.loads(json.dumps(written))
    september["entries"][0]["catalyst_factor"] = _catalyst(datetime(2026, 9, 15, 15, 0, tzinfo=UTC))
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        pf._paper_scanner_rows(september, {})

    # Without the catalyst the same file is read.
    plain = json.loads(json.dumps(written))
    del plain["entries"][0]["catalyst_factor"]
    assert SYM in pf._paper_scanner_rows(plain, {})


def _rich_opportunity() -> conv.SymbolOpportunityConfidence:
    """The opportunity a symbol with full playback evidence gets."""
    return conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol=SYM,
            side="LONG",
            session="RTH",
            spread_bps=Decimal("4.0"),
            dollar_vol_usd=Decimal("50000000"),
            natr_pct=Decimal("0.015"),
            mtf_alignment_score=Decimal("92.0"),
            intervals_available_count=5,
            tod_rvol=Decimal("3.4"),
            bar_vol_ratio=Decimal("4.2"),
            vol_buildup_ratio=Decimal("2.1"),
            vol_zscore=Decimal("3.4"),
            move_from_open_pct=Decimal("2.6"),
            n_ignition_events=145,
            n_reconcile_events=25,
            ignition_1r_hit_rate=Decimal("0.64"),
            ignition_stop_survival_rate=Decimal("0.88"),
            reconcile_reversal_hit_rate=Decimal("0.68"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("90.0"),
        )
    )


def _fund_profile(**over: Any) -> conv.FundamentalQualityProfile:
    """A fundamental profile judged at the wall, as one with no as-of of its own is."""
    return conv.FundamentalQualityProfile(fundamental_quality_score=Decimal("70"), **over)


_FUND_AT_THE_FIT_CLOSE = _fund_profile(
    sec_accepted_ns=disc.FIT_END_CLOSE_UTC_NS, known_from_date=FIT_END_ISO
)
_FUND_ACCEPTED_LATE = _fund_profile(sec_accepted_ns=disc.FIT_END_CLOSE_UTC_NS + 1)
_FUND_KNOWN_FROM_LATE = _fund_profile(known_from_date="2026-10-02")


@pytest.mark.parametrize(
    ("row_over", "refusal"),
    [
        ({}, None),
        ({"sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS}, None),
        (
            {"sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS + 1},
            "Post-fit sec_accepted_ns refused",
        ),
        (
            {"sec_accepted_ns": conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000},
            "Post-fit sec_accepted_ns refused",
        ),
        ({"known_from_date": FIT_END_ISO}, None),
        ({"known_from_date": disc.FIT_END_DATE}, None),
        # A known-from value is a date: the day after the last fit session is refused whole.
        ({"known_from_date": "2026-10-02"}, "Post-fit known_from_date refused"),
        (
            {"known_from_date": disc.FIT_END_DATE + timedelta(days=1)},
            "Post-fit known_from_date refused",
        ),
        ({"known_from_date": WALL_ISO}, "Post-fit known_from_date refused"),
        # The row's fundamental profile states a filing too, as a model or as a mapping.
        ({"fundamental_quality": _FUND_AT_THE_FIT_CLOSE}, None),
        ({"fundamental_quality": _FUND_ACCEPTED_LATE}, "Post-fit sec_accepted_ns refused"),
        ({"fundamental_quality": _FUND_KNOWN_FROM_LATE}, "Post-fit known_from_date refused"),
        ({"fundamental_quality": _FUND_AT_THE_FIT_CLOSE.model_dump(mode="json")}, None),
        (
            {"fundamental_quality": _FUND_ACCEPTED_LATE.model_dump(mode="json")},
            "Post-fit sec_accepted_ns refused",
        ),
        (
            {"fundamental_quality": _FUND_KNOWN_FROM_LATE.model_dump(mode="json")},
            "Post-fit known_from_date refused",
        ),
        # A filing key of the row's own inside the fit does not hide a later one in the profile.
        (
            {
                "sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS - 1,
                "fundamental_quality": _FUND_ACCEPTED_LATE,
            },
            "Post-fit sec_accepted_ns refused",
        ),
        (
            {"known_from_date": FIT_END_ISO, "fundamental_quality": _FUND_KNOWN_FROM_LATE},
            "Post-fit known_from_date refused",
        ),
        # A value that is present and is not an instant or a date is refused, not passed over.
        ({"sec_accepted_ns": str(disc.FIT_END_CLOSE_UTC_NS + 1)}, "Invalid sec_accepted_ns"),
        ({"sec_accepted_ns": float(disc.FIT_END_CLOSE_UTC_NS + 1)}, "Invalid sec_accepted_ns"),
        ({"sec_accepted_ns": True}, "Invalid sec_accepted_ns"),
        ({"sec_accepted_ns": 0}, "Invalid sec_accepted_ns"),
        (
            {"fundamental_quality": {"sec_accepted_ns": "2026-10-08T12:00:00Z"}},
            "Invalid sec_accepted_ns",
        ),
        (
            {"fundamental_quality": {"known_from_date": 20261008}},
            "Invalid known_from_date",
        ),
    ],
    ids=[
        "no_fundamental_dates",
        "accepted_at_the_fit_close",
        "accepted_one_nanosecond_later",
        "accepted_beside_the_wall",
        "known_from_the_fit_end_day",
        "known_from_the_fit_end_day_as_a_date",
        "known_from_the_day_after",
        "known_from_the_day_after_as_a_date",
        "known_from_the_wall",
        "profile_filed_at_the_fit_close",
        "profile_accepted_one_nanosecond_later",
        "profile_known_from_the_day_after",
        "mapping_profile_filed_at_the_fit_close",
        "mapping_profile_accepted_one_nanosecond_later",
        "mapping_profile_known_from_the_day_after",
        "row_key_inside_the_fit_and_profile_accepted_later",
        "row_key_inside_the_fit_and_profile_known_from_later",
        "acceptance_as_text",
        "acceptance_as_a_float",
        "acceptance_as_a_bool",
        "acceptance_of_zero",
        "mapping_profile_acceptance_as_text",
        "mapping_profile_known_from_as_a_number",
    ],
)
def test_a_signal_synthesized_at_the_wall_admits_no_filing_from_after_the_fit_end(
    tmp_path: Path, row_over: dict[str, Any], refusal: str | None
) -> None:
    """A row with an opportunity and no signal of its own: its signal is judged at the wall."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")

    def _plan() -> Any:
        row = {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")} | row_over
        return pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol=SYM,
            side="LONG",
            session="RTH",
            origin="FIRST_HINT",
            market_rows={SYM: row},
            opportunity=_rich_opportunity(),
            now_s=now_utc.timestamp(),
        )

    if refusal is None:
        plan = _plan()
        assert plan is not None and plan.opportunity_leverage is not None
    else:
        with pytest.raises(ValueError, match=refusal):
            _plan()


def _early_second(fund: conv.FundamentalQualityProfile) -> conv.EarlySecondBreakingPointSignal:
    """An early-second signal for ``SYM`` that brings a fundamental profile with it."""
    return conv.EarlySecondBreakingPointSignal(
        symbol=SYM,
        side="LONG",
        session="RTH",
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("6.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=145,
        hit_1r_rate=Decimal("0.64"),
        hit_2r_rate=Decimal("0.30"),
        stop_survival_rate=Decimal("0.88"),
        fundamental_quality=fund,
        natr_pct=Decimal("0.015"),
        tod_rvol=Decimal("3.2"),
        bar_vol_ratio=Decimal("4.2"),
        vol_zscore=Decimal("3.5"),
        move_from_open_pct=Decimal("2.8"),
        session_count=700,
        research_conviction_score=Decimal("85.0"),
    )


@pytest.mark.parametrize(
    "row_over",
    [{}, {"fundamental_quality": None}, {"fundamental_quality": _FUND_AT_THE_FIT_CLOSE}],
    ids=["row_without_a_profile", "row_profile_key_empty", "row_with_an_earlier_profile"],
)
@pytest.mark.parametrize(
    ("fund", "refusal"),
    [
        (_FUND_AT_THE_FIT_CLOSE, None),
        (_FUND_ACCEPTED_LATE, "Post-fit sec_accepted_ns refused"),
        (_FUND_KNOWN_FROM_LATE, "Post-fit known_from_date refused"),
    ],
    ids=["filed_at_the_fit_close", "accepted_one_nanosecond_later", "known_from_the_day_after"],
)
def test_a_filing_the_early_second_signal_brings_is_held_to_the_fit_end_too(
    tmp_path: Path,
    row_over: dict[str, Any],
    fund: conv.FundamentalQualityProfile,
    refusal: str | None,
) -> None:
    """Whatever the row's own profile key holds, so a key of the row's cannot hide it."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")

    def _plan() -> Any:
        row = {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")} | row_over
        return pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol=SYM,
            side="LONG",
            session="RTH",
            origin="FIRST_HINT",
            market_rows={SYM: row},
            early_second_signal=_early_second(fund),
            now_s=now_utc.timestamp(),
        )

    if refusal is None:
        assert _plan() is not None
    else:
        with pytest.raises(ValueError, match=refusal):
            _plan()


@pytest.mark.parametrize(
    ("fund", "refusal"),
    [
        (_FUND_AT_THE_FIT_CLOSE, None),
        (_FUND_ACCEPTED_LATE, "Post-fit sec_accepted_ns refused"),
        (_FUND_KNOWN_FROM_LATE, "Post-fit known_from_date refused"),
    ],
    ids=["filed_at_the_fit_close", "accepted_one_nanosecond_later", "known_from_the_day_after"],
)
def test_a_late_filing_on_the_early_second_signal_is_refused_beside_a_conviction_signal_too(
    tmp_path: Path, fund: conv.FundamentalQualityProfile, refusal: str | None
) -> None:
    """With a signal supplied nothing is synthesized, but the early-second signal still
    shapes the opportunity and the quality row, so its filing is held to the fit end first."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")

    def _plan() -> Any:
        return _door_plan(
            farm,
            now_utc,
            origin="FIRST_HINT",
            signal=_wall_signal(),
            early_second_signal=_early_second(fund),
        )

    if refusal is None:
        assert _plan() is not None
    else:
        with pytest.raises(ValueError, match=refusal):
            _plan()


def test_a_known_from_value_that_is_an_instant_is_refused_as_not_a_date(tmp_path: Path) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    row = {
        "last_price": Decimal("117.00"),
        "natr_pct": Decimal("0.015"),
        "known_from_date": datetime(2026, 9, 30, 12, 0, tzinfo=UTC),
    }
    with pytest.raises(ValueError, match="known_from_date"):
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol=SYM,
            side="LONG",
            session="RTH",
            origin="FIRST_HINT",
            market_rows={SYM: row},
            opportunity=_rich_opportunity(),
            now_s=now_utc.timestamp(),
        )
    # The helper itself, for the two shapes the validator before it may let through.
    for not_a_date in (datetime(2026, 9, 30, 12, 0, tzinfo=UTC), 20260930, "2026/09/30"):
        with pytest.raises(ValueError, match="Invalid known_from_date refused for CBRS"):
            pf._refuse_filing_after_fit_end(SYM, None, not_a_date)
    for not_an_instant in ("1790899200000000000", 1.79e18, True, 0, -1):
        with pytest.raises(ValueError, match="Invalid sec_accepted_ns refused for CBRS"):
            pf._refuse_filing_after_fit_end(SYM, not_an_instant, None)
    pf._refuse_filing_after_fit_end(SYM, None, None)
    pf._refuse_filing_after_fit_end(SYM, disc.FIT_END_CLOSE_UTC_NS, disc.FIT_END_DATE)
    pf._refuse_filing_after_fit_end(SYM, 1, " 2026-10-01 ")


@pytest.mark.parametrize(
    ("row_over", "warned"),
    [
        ({"sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS + 1}, "accepted after the fit end"),
        ({"known_from_date": "2026-10-02"}, "known from after the fit end"),
    ],
    ids=["filing_accepted_after_the_fit_close", "known_from_the_day_after"],
)
def test_a_filing_refusal_is_logged_with_the_symbol(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, row_over: dict[str, Any], warned: str
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    row = {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")} | row_over
    with (
        caplog.at_level("WARNING", logger="tier0_sota.live.paper_farm"),
        pytest.raises(ValueError, match="Post-fit"),
    ):
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol=SYM,
            side="LONG",
            session="RTH",
            origin="FIRST_HINT",
            market_rows={SYM: row},
            opportunity=_rich_opportunity(),
            now_s=now_utc.timestamp(),
        )
    assert f"row for {SYM} refused" in caplog.text and warned in caplog.text


@pytest.mark.parametrize(
    "row_over",
    [
        {"sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS + 1},
        {"known_from_date": "2026-10-02"},
    ],
    ids=["filing_accepted_after_the_fit_close", "known_from_the_day_after"],
)
def test_open_condition_a_row_whose_signal_is_built_from_the_row_does_not_read_filing_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row_over: dict[str, Any]
) -> None:
    """Pinned as it is, on main and here: the bound is on the synthesized signal only.

    A scan row that yields a signal of its own (``build_conviction_signal_from_mover_row``)
    is planned on that signal, which carries no filing acceptance and no known-from date, so
    a filing key on such a row is not read and the row is planned as without it. Nothing in
    the tree writes those keys on a scan row.
    """
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    synthesized: list[Any] = []
    real = pf._synthesize_opportunity_signal

    def _spy(**kwargs: Any) -> Any:
        synthesized.append(kwargs["row_src"])
        return real(**kwargs)

    monkeypatch.setattr(pf, "_synthesize_opportunity_signal", _spy)

    def _route(root: Path, item: dict[str, Any]) -> Any:
        farm, _sims = _paper_farm(root, now_utc, "117.00")
        return farm.route_situations(
            item,
            {SYM: item},
            macro_regime=1,
            session="RTH",
            market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
            now_s=now_utc.timestamp(),
        )

    plain = _route(tmp_path / "plain", _mover_row({}))
    late = _route(tmp_path / "late", _mover_row({}, **row_over))

    assert synthesized == []
    assert isinstance(plain, pf.PaperLaneEntryPlan) and isinstance(late, pf.PaperLaneEntryPlan)
    assert _plan_figures(late) == _plan_figures(plain)
    assert late.auto_leverage is not None and late.auto_leverage.cost_model is not None


@pytest.mark.parametrize(
    "row_over",
    [
        {"sec_accepted_ns": disc.FIT_END_CLOSE_UTC_NS + 1},
        {"known_from_date": "2026-10-02"},
    ],
    ids=["filing_accepted_after_the_fit_close", "known_from_the_day_after"],
)
def test_a_row_with_a_filing_from_after_the_fit_end_is_held_not_entered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row_over: dict[str, Any]
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    # The routing reaches the synthesized signal only for a row no signal is built from. The
    # fixture row always yields one, so that step is switched off here; the test above pins
    # what the same row does with it on.
    monkeypatch.setattr(pf, "build_conviction_signal_from_mover_row", lambda *_a, **_kw: None)
    synthesized: list[Any] = []
    real = pf._synthesize_opportunity_signal

    def _spy(**kwargs: Any) -> Any:
        synthesized.append(kwargs["row_src"])
        return real(**kwargs)

    monkeypatch.setattr(pf, "_synthesize_opportunity_signal", _spy)

    def _route(root: Path, item: dict[str, Any]) -> Any:
        farm, _sims = _paper_farm(root, now_utc, "117.00")
        return farm.route_situations(
            item,
            {SYM: item},
            macro_regime=1,
            session="RTH",
            market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
            now_s=now_utc.timestamp(),
        )

    assert isinstance(_route(tmp_path / "plain", _mover_row({})), pf.PaperLaneEntryPlan)
    held = _route(tmp_path / "late", _mover_row({}, **row_over))

    assert len(synthesized) == 2
    assert isinstance(held, pf.RouteHold) and held.reason == "HOLD_INVALID_ROW"


def _signals_ranked(
    monkeypatch: pytest.MonkeyPatch,
    *,
    entry_catalyst: Any = None,
    passed_catalyst: Any = None,
    signal: conv.ConvictionSignalInput | None = None,
) -> list[conv.ConvictionSignalInput]:
    """The signals the watchlist blend hands to the ranking, catalysts attached or not."""
    handed: list[conv.ConvictionSignalInput] = []
    real_rank = conv.rank_conviction_universe

    def _rank(signals: Any, **kwargs: Any) -> Any:
        handed.extend(signals)
        return real_rank(signals, **kwargs)

    monkeypatch.setattr(conv, "rank_conviction_universe", _rank)
    entry: dict[str, Any] = {"symbol": SYM, "score": 80.0}
    if entry_catalyst is not None:
        entry["catalyst_factor"] = entry_catalyst
    scanner.blend_scanner_entries_with_conviction(
        [entry],
        [_wall_signal() if signal is None else signal],
        catalyst_factors={SYM: passed_catalyst} if passed_catalyst is not None else None,
    )
    return handed


@pytest.mark.parametrize("offered", ["on_the_scan_entry", "passed_to_the_blend"])
@pytest.mark.parametrize(
    ("known_at_ns", "attached"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
def test_the_watchlist_blend_attaches_no_catalyst_known_after_the_fit_close(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    offered: str,
    known_at_ns: int,
    attached: bool,
) -> None:
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(known_at_ns))
    with caplog.at_level("WARNING", logger="tier0_sota.live.scanner"):
        if offered == "on_the_scan_entry":
            handed = _signals_ranked(monkeypatch, entry_catalyst=factor.model_dump(mode="json"))
        else:
            handed = _signals_ranked(monkeypatch, passed_catalyst=factor)
    assert len(handed) == 1
    assert (handed[0].catalyst_factor == factor) is attached
    assert (handed[0].catalyst_factor is None) is not attached
    assert (f"catalyst factor for {SYM} not attached" in caplog.text) is not attached


def test_the_blend_does_not_fall_back_from_a_late_catalyst_to_an_earlier_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The catalyst passed in is the one the blend chooses, as before. Known after the fit
    # close, it is not attached, and the entry's own earlier one does not take its place.
    early = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS))
    late = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS + 1))
    handed = _signals_ranked(monkeypatch, entry_catalyst=early, passed_catalyst=late)
    assert [sig.catalyst_factor for sig in handed] == [None]


def test_no_catalyst_for_every_symbol_exists_to_be_bounded() -> None:
    # The blend and the entry plan both allow a catalyst whose symbol is "*". The model
    # refuses that symbol, so there is no such catalyst and no bound to prove on one.
    with pytest.raises(ValueError, match="Invalid symbol"):
        PrePlannedCatalystFactorV1.model_validate(
            _catalyst(disc.FIT_END_CLOSE_UTC_NS) | {"symbol": "*"}
        )


@pytest.mark.parametrize(
    ("known_at_ns", "kept"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
@pytest.mark.parametrize("an_earlier_one_is_passed", [False, True])
def test_the_blend_ranks_no_catalyst_a_signal_already_carries_from_after_the_fit_close(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    known_at_ns: int,
    kept: bool,
    an_earlier_one_is_passed: bool,
) -> None:
    own = PrePlannedCatalystFactorV1.model_validate(
        _catalyst(known_at_ns) | {"active_event_ids": ["evt-own"]}
    )
    earlier = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS - 1))
    with caplog.at_level("WARNING", logger="tier0_sota.live.scanner"):
        handed = _signals_ranked(
            monkeypatch,
            signal=_wall_signal(catalyst_factor=own),
            passed_catalyst=earlier if an_earlier_one_is_passed else None,
        )
    # A signal's own catalyst is never replaced by the blend, as before. Known after the fit
    # close it is taken out, with a warning, and an earlier one passed in is not put in.
    assert [sig.catalyst_factor for sig in handed] == [own if kept else None]
    assert (f"catalyst factor inside the signal for {SYM} not ranked" in caplog.text) is not kept
    assert "not attached" not in caplog.text


def test_the_blend_still_refuses_a_catalyst_known_after_the_signals_own_as_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The older refusal is kept: the bound does not turn a look-ahead into a silence.
    after_the_signal = _wall_signal().as_of_ns + 1
    lookahead = PrePlannedCatalystFactorV1.model_validate(_catalyst(after_the_signal))
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        _signals_ranked(monkeypatch, passed_catalyst=lookahead)


def _open_guard(tmp_path: Path, now_utc: datetime) -> tuple[Any, Any, Any]:
    """One open long position in ``SYM`` on a paper lane, opened on rich playback evidence."""
    farm, sims = _paper_farm(tmp_path, now_utc, "117.00")
    lane = farm.lanes["ALPACA_PA1"]
    opportunity = _rich_opportunity()
    signal = conv.ConvictionSignalInput(
        symbol=SYM,
        as_of_ns=conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000,
        side="LONG",
        session="RTH",
        entry_price=Decimal("117.00"),
        natr_pct=Decimal("0.015"),
        macro_regime=1,
        etb_available=True,
        research_conviction_score=Decimal("90.0"),
        archetype="EARLY_EP_MOMENTUM_BURST",
    )
    plan = pf.resolve_lane_entry_plan(
        {"ALPACA_PA1": lane},
        symbol=SYM,
        side="LONG",
        session="RTH",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={SYM: {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")}},
        signal=signal,
        opportunity=opportunity,
        now_s=now_utc.timestamp(),
    )
    assert plan is not None
    assert lane.submit_guarded_entry(
        symbol=SYM,
        side="LONG",
        ref_price=Decimal("117.00"),
        natr_pct=Decimal("0.015"),
        session="RTH",
        origin="FIRST_HINT",
        entry_plan=plan,
        now_s=now_utc.timestamp(),
    )
    guards = execution.restore_guards(
        farm,
        positions={
            "ALPACA_PA1": {SYM: sims["ALPACA_PA1"].get_open_position(SYM)},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
    )
    guard = guards[SYM]
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now_utc)
    guard.fetch()
    return farm, lane, guard


def _climax_row(history: dict[str, Any]) -> dict[str, Any]:
    return {
        "symbol": SYM,
        "climax_bar_vol_ratio": 5.5,
        "rejection_wick_ratio": 0.45,
        "vwap_price": 116.0,
        "reconcile_level_px": 123.5,
        "favorable_r_multiple": 3.0,
        "vwap_extension_natr": 2.4,
        "tod_rvol": 4.2,
        "climax_vol_zscore": 3.8,
        "failed_continuation": True,
        "etb_available": True,
        "historical_context": history,
    }


@pytest.mark.parametrize(
    ("history", "expected_as_of_ns", "expected_events"),
    [
        (_profile(SYM, prewall_cutoff_date=FIT_END_ISO), FIT_END_DAY_END_NS, 32),
        (_profile(SYM, prewall_cutoff_date=WALL_ISO), conv.PREWALL_CUTOFF_UTC_NS, 32),
        ({}, conv.PREWALL_CUTOFF_UTC_NS, 0),
    ],
    ids=["fit_end", "wall", "no_history"],
)
def test_open_position_reconcile_reverse_reads_a_fit_end_row_without_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    history: dict[str, Any],
    expected_as_of_ns: int,
    expected_events: int,
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, _lane, guard = _open_guard(tmp_path, now_utc)
    seen = _spy_inputs(monkeypatch, "ExtremeVolumeReconcileInput")
    stop_before = guard.stop

    candidate = guard.evaluate_live_climax_reconcile_from_row(
        _climax_row(history), current_price=Decimal("123.00"), session="RTH", now_utc=now_utc
    )

    assert [kw["as_of_ns"] for kw in seen] == [expected_as_of_ns]
    assert seen[0]["n_reconcile_events"] == expected_events
    assert candidate is not None  # the climax is strong enough on the code prior alone
    assert guard.stop == stop_before


@pytest.mark.parametrize(
    "climax_over",
    [{}, {"climax_bar_vol_ratio": 4.0}],
    ids=["high_conviction_climax", "climax_at_the_plain_threshold"],
)
def test_on_the_prior_alone_no_reconcile_reverse_is_lost_or_delayed_and_one_is_added(
    tmp_path: Path, climax_over: dict[str, Any]
) -> None:
    """What the open-position reverse does with the file refused, for the lead's record.

    Past the four structural conditions the prior alone gives 0.50 + 0.06, at or above the
    0.55 threshold. So a reverse the history arms is armed on the prior alone, at the same
    evaluation. The change is the other way: a position the history would have held, because
    its reversal hit rate pulls the confidence under the threshold, is reversed without it.
    """
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    histories = {
        "history_arms": _profile(SYM, prewall_cutoff_date=FIT_END_ISO),
        "history_holds": _profile(
            SYM, prewall_cutoff_date=FIT_END_ISO, reconcile_reversal_hit_rate=0.30
        ),
        "no_history": {},
    }
    armed: dict[str, bool] = {}
    confidence: dict[str, Any] = {}
    events_on_record: dict[str, Any] = {}
    for name, history in histories.items():
        _farm, _lane, guard = _open_guard(tmp_path / name, now_utc)
        stop_before = guard.stop
        candidate = guard.evaluate_live_climax_reconcile_from_row(
            _climax_row(history) | climax_over,
            current_price=Decimal("123.00"),
            session="RTH",
            now_utc=now_utc,
        )
        armed[name] = candidate is not None
        confidence[name] = (guard.reconcile_reverse_decision or {}).get("reconcile_confidence")
        events_on_record[name] = (guard.reconcile_reverse_decision or {}).get("n_reconcile_events")
        if candidate is not None:
            # The record that is queued and journaled with the reverse carries the count too.
            queued = candidate["reconcile_reverse_decision"]
            assert queued["n_reconcile_events"] == events_on_record[name], name
        assert guard.stop == stop_before, name

    assert armed == {"history_arms": True, "history_holds": False, "no_history": True}
    # A reverse's own record shows the event count it was armed on: 0 is the prior alone.
    assert events_on_record == {"history_arms": 32, "history_holds": None, "no_history": 0}
    assert Decimal(str(confidence["no_history"])) >= conv.DEFAULT_RECONCILE_CONFIDENCE_MIN
    assert conv.PLAYBACK_PRIOR_RECONCILE + Decimal("0.06") >= conv.DEFAULT_RECONCILE_CONFIDENCE_MIN


@pytest.mark.parametrize(("events", "hit_rate"), [(0, "0.45"), (32, "0.68")])
def test_a_reverse_armed_from_the_guards_own_context_records_its_event_count(
    tmp_path: Path, events: int, hit_rate: str
) -> None:
    """The second way a reverse is armed: from the context a scan row left on the guard."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, lane, guard = _open_guard(tmp_path, now_utc)
    climax = _climax_row({})
    guard.reconcile_context = {
        key: climax[key]
        for key in (
            "reconcile_level_px",
            "vwap_price",
            "favorable_r_multiple",
            "vwap_extension_natr",
            "climax_bar_vol_ratio",
            "tod_rvol",
            "climax_vol_zscore",
            "rejection_wick_ratio",
            "failed_continuation",
            "etb_available",
        )
    } | {"n_reconcile_events": events, "reconcile_reversal_hit_rate": hit_rate}

    stop_before = guard.stop
    request = guard._build_extreme_volume_reconcile_input(Decimal("123.00"), "RTH")
    assert request is not None and request.n_reconcile_events == events
    triggered, _decision, candidate = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        request, now_utc=now_utc, drawdown_breaker=lane.breaker, now_s=now_utc.timestamp()
    )

    assert triggered and candidate is not None
    # Arming a reverse does not move the stop.
    assert guard.stop == stop_before
    assert guard.reconcile_reverse_decision["n_reconcile_events"] == events
    assert candidate["reconcile_reverse_decision"]["n_reconcile_events"] == events
    assert (
        json.loads(guard._reconcile_state_payload())["reconcile_reverse_decision"][
            "n_reconcile_events"
        ]
        == events
    )


@pytest.mark.parametrize(
    "context",
    [None, {}, {"n_reconcile_events": 32, "reconcile_reversal_hit_rate": "0.68"}],
    ids=["no_context", "empty_context", "a_context_with_no_level"],
)
def test_a_guard_with_no_stored_level_is_not_judged_from_a_print_at_all(
    tmp_path: Path, context: dict[str, Any] | None
) -> None:
    """The print path arms nothing and holds nothing: there is no request to judge.

    A guard has a stored context only after a scan row with a reconcile level was copied onto
    it. Until then a print builds no request, so no reverse comes from this path, and the stop
    the print drove is left as it is.
    """
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, _lane, guard = _open_guard(tmp_path, now_utc)
    guard.reconcile_context = context
    stop_before = guard.stop

    assert guard._build_extreme_volume_reconcile_input(Decimal("123.00"), "RTH") is None
    assert guard.stop == stop_before
    assert guard.reverse_candidate is None and guard.reconcile_reverse_decision is None


def test_supervisor_readers_do_not_raise_on_the_no_history_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, "refused_production_case", bridge=False)
    scan = sc.scan(top_k=10, output_path=manifest_dir / "live_whole_market_movers_manifest.json")
    row = scan["entries"][0]
    assert row["playback_event_count"] == 0 and row["historical_context"] == {}
    assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED

    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, _lane, guard = _open_guard(tmp_path, now_utc)
    stop_before = guard.stop
    assert guard.calibrated_min_trailing_pct is None

    execution._sync_guard_pyramid_metadata(
        guard, macro_regime=1, stress_vix_level=None, crash_detected=False, row_meta=row
    )
    snapshot = guard.to_position_snapshot("RTH")
    assert snapshot["symbol"] == SYM and snapshot["calibrated_min_trailing_pct"] is None
    assert execution._merge_guard_runtime_state(guard, guard) is guard
    guard.evaluate_live_climax_reconcile_from_row(
        _climax_row(row["historical_context"]) | row,
        current_price=Decimal("123.00"),
        session="RTH",
        now_utc=now_utc,
    )
    assert guard.stop == stop_before


@pytest.mark.parametrize("own_as_of_on", ["row", "historical_context"])
def test_open_position_reconcile_keeps_a_row_as_of_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_as_of_on: str
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, _lane, guard = _open_guard(tmp_path, now_utc)
    own_as_of_ns = FIT_END_DAY_END_NS - 60_000_000_000
    history = _profile(SYM, prewall_cutoff_date=FIT_END_ISO)
    if own_as_of_on == "row":
        row = _climax_row(history) | {"as_of_ns": own_as_of_ns}
    else:
        row = _climax_row(history | {"as_of_ns": own_as_of_ns})
    seen = _spy_inputs(monkeypatch, "ExtremeVolumeReconcileInput")
    guard.evaluate_live_climax_reconcile_from_row(
        row, current_price=Decimal("123.00"), session="RTH", now_utc=now_utc
    )
    assert [kw["as_of_ns"] for kw in seen] == [own_as_of_ns]


def test_a_stamp_that_is_not_a_date_is_refused_by_name_at_every_site(tmp_path: Path) -> None:
    """No site falls back to the wall for a stamp it cannot read: the model names the field."""
    bad = _profile(SYM, prewall_cutoff_date="not-a-date")
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, _lane, guard = _open_guard(tmp_path, now_utc)
    opportunity = pf.build_opportunity_from_mover_row(
        _mover_row(_profile(SYM, prewall_cutoff_date=FIT_END_ISO)),
        target=SYM,
        side="LONG",
        session="RTH",
        macro_regime=1,
    )
    sites = {
        "scan": lambda: _enrich(bad),
        "paper_farm_opportunity": lambda: pf.build_opportunity_from_mover_row(
            _mover_row(bad), target=SYM, side="LONG", session="RTH", macro_regime=1
        ),
        "paper_farm_signal": lambda: pf.build_conviction_signal_from_mover_row(
            _mover_row(bad),
            target=SYM,
            side="LONG",
            session="RTH",
            macro_regime=1,
            origin="FIRST_HINT",
            opportunity=opportunity,
        ),
        "open_position_reconcile": lambda: guard.evaluate_live_climax_reconcile_from_row(
            _climax_row(bad), current_price=Decimal("123.00"), session="RTH", now_utc=now_utc
        ),
    }
    for site, call in sites.items():
        with pytest.raises(ValueError, match="Invalid prewall_cutoff_date ISO format") as caught:
            call()
        assert "as_of_date" not in str(caught.value), site


def test_a_no_history_row_does_not_clear_a_floor_an_open_position_already_carries(
    tmp_path: Path,
) -> None:
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, _lane, restored = _open_guard(tmp_path, now_utc)
    assert restored.calibrated_min_trailing_pct is None
    # The same position as the supervisor held it before the refresh, with a calibrated floor.
    previous = copy.copy(restored)
    previous.calibrated_min_trailing_pct = Decimal("0.0125")

    merged = execution._merge_guard_runtime_state(restored, previous)

    assert merged.calibrated_min_trailing_pct == Decimal("0.0125")
    assert merged.to_position_snapshot("RTH")["calibrated_min_trailing_pct"] is not None


@pytest.mark.parametrize("state", sorted(_FILE_STATES))
def test_rows_the_scan_emits_are_routed_and_reconciled_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """The scan's own row (bridge row merged in), not a hand-built one, through both readers."""
    _make_doc, status, _reason = _FILE_STATES[state]
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, state)
    row = sc.scan(top_k=10, output_path=manifest_dir / "movers.json")["entries"][0]
    assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == status
    # Beside an accepted file the context keeps the file's stamp; otherwise it is the bridge's.
    assert row["historical_context"]["prewall_cutoff_iso"] == (
        FIT_END_ISO if status == scanner.PLAYBACK_GATE_ACCEPTED else scanner.PREWALL_PIT_WALL_DATE
    )

    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path / "route", now_utc, "117.00")
    plan = farm.route_situations(
        row,
        {SYM: row},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )
    assert not (isinstance(plan, pf.RouteHold) and plan.reason == "HOLD_INVALID_ROW")

    _farm, _lane, guard = _open_guard(tmp_path / "open", now_utc)
    seen = _spy_inputs(monkeypatch, "ExtremeVolumeReconcileInput")
    stop_before = guard.stop
    guard.evaluate_live_climax_reconcile_from_row(
        _climax_row(row["historical_context"]) | row,
        current_price=Decimal("123.00"),
        session="RTH",
        now_utc=now_utc,
    )
    expected_as_of_ns = (
        FIT_END_DAY_END_NS
        if status == scanner.PLAYBACK_GATE_ACCEPTED
        else conv.PREWALL_CUTOFF_UTC_NS
    )
    assert [kw["as_of_ns"] for kw in seen] == [expected_as_of_ns]
    assert guard.stop == stop_before


def test_scan_binds_a_file_inside_the_gate_to_its_own_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fit-end file published after the scan instant: no history, its disarm still acts."""
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, "absent")
    _write(
        manifest_dir,
        _with_profile(
            _fit_end_doc(generated_at_utc="2026-12-02T00:00:00Z"),
            historical_edge_tier="NEGATIVE_PREWALL_EDGE",
            negative_prewall_edge=True,
        ),
    )
    doc = sc.scan(top_k=10, output_path=manifest_dir / "movers.json")
    gate = doc[scanner.PLAYBACK_GATE_DOC_FIELD]
    assert gate["status"] == scanner.PLAYBACK_GATE_TIMING_REFUSED
    assert gate["reason"] == "timing:published_after_as_of"
    assert gate["history_symbols_count"] == 0 and gate["negative_disarms_kept_count"] == 1
    entry = doc["entries"][0]
    assert entry[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_TIMING_REFUSED
    assert entry[scanner.PLAYBACK_GATE_REASON_FIELD] == "timing:published_after_as_of"
    assert "n_ignition_events" not in entry["historical_context"]
    assert entry["playback_event_count"] == 0
    assert entry["historical_context"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    assert entry["mtf_summary"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    disarmed = doc["grand_market_ranking"]["disarmed_candidates"]
    assert [(row["symbol"], row["disarm_reasons"]) for row in disarmed] == [
        (SYM, ["NEGATIVE_PREWALL_EDGE"])
    ]


def test_pending_reverse_runs_to_its_decision_beside_a_refused_playback_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alpaca.data.enums import DataFeed
    from tests.test_early_second_trailing_and_watchlist import (
        _make_fake_broker,
        _make_farm,
        _write_clean_tca_manifest,
    )

    now = SCAN_NOW
    farm_dir = tmp_path / "farm"
    farm, _ = _make_farm(farm_dir, broker=_make_fake_broker(etb_symbols={SYM}, clock_open=True))
    _write_clean_tca_manifest(farm_dir)
    # The supervisor looks the reverse symbol up in the movers file of its manifest directory.
    _write(farm_dir, _production_case_doc())
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))
    movers = _offline_scanner(farm_dir).scan(
        top_k=10, output_path=farm_dir / "live_whole_market_movers_manifest.json", now_utc=now
    )
    assert movers["entries"][0][scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    pending = {
        SYM: execution.PendingReverseCandidate(
            source_symbol=SYM,
            source_side="SHORT",
            source_client_id="cid-item834",
            reverse_symbol=SYM,
            reverse_side="LONG",
            reverse_origin="FIRST_HINT",
            fallback_inverse_symbol="SQQQ",
            session="RTH",
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("117.00"),
            armed_at_utc=now.isoformat(),
            enqueued_at_utc=now.isoformat(),
            preferred_account="ALPACA_PA1",
        )
    }
    assert pending[SYM].calibrated_min_trailing_pct is None
    quotes = SimpleNamespace(
        get_stock_latest_quote=lambda _req: {
            SYM: SimpleNamespace(bid_price=116.98, ask_price=117.02, timestamp=now)
        }
    )
    guards: dict[str, Any] = {}

    admitted, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=farm_dir,
        data=quotes,
        trade=SimpleNamespace(symbol=SYM, price=117.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards,
        pending_reverses=pending,
        reentry_cooldowns={},
        now_utc=now,
    )

    # It ran to its decision on the no-history row and nothing raised.
    assert (admitted, reason) == (True, "AUTO_REVERSE_DISPATCHED")

    # The funded lane judges its reverse on the symbol's row from the same movers file (the
    # paper lane above does not read it): the row is found, it carries the refusal, and the
    # decisive-entry judgement runs on it.
    rev_row, rev_sync, rev_rows = execution._lookup_mover_context(farm_dir, SYM)
    assert rev_row is not None
    assert rev_row[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert rev_row["historical_context"] == {}
    decision = execution.evaluate_mtf_decisive_entry(
        rev_row,
        mtf_sync=rev_sync,
        market_rows=rev_rows,
        side="LONG",
        manifest_dir=farm_dir,
        lane_account="ALPACA_PA1",
    )
    assert "decisive_confidence_score" in decision
    assert guards[SYM].calibrated_min_trailing_pct is None


# --------------------------------------------------------------------------------------
# Part C: the workflow manifest reads the playback file through the same gate
# --------------------------------------------------------------------------------------


def _workflow_doc(tmp_path: Path, playback_doc: Any) -> dict[str, Any]:
    data_root = tmp_path / "wf-root"
    manifest_dir = data_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if playback_doc is not None:
        _write(manifest_dir, playback_doc)
    now = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    # One candidate with no price or volume of its own: only the playback profile can tier it.
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now.isoformat(),
                "entries": [{"symbol": SYM, "side": "BUY"}],
            }
        ),
        encoding="utf-8",
    )
    _path, doc = workflow_manifest.write_1000rpm_lossless_workflow_manifest(
        data_root=data_root, now_utc=now
    )
    return doc


def _liquid_profile_doc(make_doc: Any) -> dict[str, Any]:
    doc = make_doc()
    doc["per_symbol_profiles"][SYM] |= {"dollar_vol_20d_usd": 45_000_000.0, "spread_bps_est": 9.0}
    return doc


def test_workflow_manifest_uses_a_fit_end_playback_file(tmp_path: Path) -> None:
    block = _workflow_doc(tmp_path, _liquid_profile_doc(_fit_end_doc))["decision_quality_scarcity"]
    assert block["persymbol_playback_gate"]["status"] == scanner.PLAYBACK_GATE_ACCEPTED
    assert block["persymbol_playback_gate"]["reason"] is None
    assert block["liquidity_foundation_distribution"]["TIER_2_MID_INSTITUTIONAL_LIQUID"] == 1
    assert block["liquidity_foundation_distribution"]["UNCLASSIFIED"] == 0


@pytest.mark.parametrize(
    ("make_doc", "status", "reason"),
    [
        (_production_case_doc, scanner.PLAYBACK_GATE_REFUSED, _WALL_REASON),
        (_wall_doc_with_disarms, scanner.PLAYBACK_GATE_REFUSED, _WALL_REASON),
        (None, scanner.PLAYBACK_GATE_ABSENT, "playback_manifest_absent"),
        (
            # Inside the gate but with no publication instant: only disarm stubs come back from
            # the loader, and they are not profiles.
            lambda: _with_profile(
                _fit_end_doc(generated_at_utc="not-a-timestamp"),
                historical_edge_tier="NEGATIVE_PREWALL_EDGE",
                negative_prewall_edge=True,
            ),
            scanner.PLAYBACK_GATE_TIMING_REFUSED,
            "timing:unparseable_publication:generated_at_utc",
        ),
    ],
    ids=["refused_production_case", "refused_with_disarms", "absent", "timing_refused"],
)
def test_workflow_manifest_takes_nothing_from_a_refused_playback_file(
    tmp_path: Path, make_doc: Any, status: str, reason: str
) -> None:
    playback_doc = _liquid_profile_doc(make_doc) if make_doc is not None else None
    block = _workflow_doc(tmp_path, playback_doc)["decision_quality_scarcity"]
    assert block["persymbol_playback_gate"]["status"] == status
    assert block["persymbol_playback_gate"]["reason"] == reason
    # The profile's liquidity would have tiered the symbol; refused, it contributes nothing.
    assert block["liquidity_foundation_distribution"]["TIER_2_MID_INSTITUTIONAL_LIQUID"] == 0
    assert block["liquidity_foundation_distribution"]["UNCLASSIFIED"] == 1


# --------------------------------------------------------------------------------------
# Other callers of the gated loader, and the file the in-tree builder writes today
# --------------------------------------------------------------------------------------


def _replay_native_doc(cutoff_iso: str, *, with_fit_cutoff: bool) -> dict[str, Any]:
    close = "2026-10-01T14:55:00Z"
    doc: dict[str, Any] = {
        "prewall_cutoff_iso": cutoff_iso,
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "generated_at_utc": "2026-10-15T14:56:00Z",
        "max_observed_bar_close_utc": close,
        "per_symbol_profiles": {
            "AMD": _profile("AMD", max_bar_close_utc=close, max_observed_bar_close_utc=close)
        },
    }
    if with_fit_cutoff:
        doc["fit_cutoff_iso"] = cutoff_iso
    return doc


@pytest.mark.parametrize(
    ("cutoff_iso", "with_fit_cutoff", "status", "reason", "loaded"),
    [
        (FIT_END_ISO, True, scanner.PLAYBACK_GATE_ACCEPTED, None, ["AMD"]),
        (WALL_ISO, False, scanner.PLAYBACK_GATE_REFUSED, _WALL_REASON, []),
    ],
    ids=["fit_end", "wall"],
)
def test_replay_names_a_gate_refusal_instead_of_counting_a_future_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cutoff_iso: str,
    with_fit_cutoff: bool,
    status: str,
    reason: str | None,
    loaded: list[str],
) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifest = tmp_path / "native_playback.json"
    manifest.write_text(
        json.dumps(_replay_native_doc(cutoff_iso, with_fit_cutoff=with_fit_cutoff)),
        encoding="utf-8",
    )
    bars = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    handed_to_first_hint: list[Any] = []
    real_first_hint = scanner.compute_first_hint_unusual_volume_movers

    def _first_hint(*args: Any, **kwargs: Any) -> Any:
        handed_to_first_hint.append(kwargs.get("playback_gate"))
        return real_first_hint(*args, **kwargs)

    monkeypatch.setattr(scanner, "compute_first_hint_unusual_volume_movers", _first_hint)

    replay = node_pilot.replay_production_scan_and_sizer(
        bars, stage="E2E", playback_manifest_path=manifest
    )

    provenance = replay["playback_lookup_provenance"]
    # The replay's first-hint rows are stamped from the same record.
    assert handed_to_first_hint == [provenance["playback_gate"]]
    assert provenance["symbols_loaded"] == loaded
    # Every profile closed before the replay's decision instant: none of them is a future one.
    assert provenance["future_profiles_excluded_count"] == 0
    assert provenance["playback_gate"]["status"] == status
    assert provenance["playback_gate"]["reason"] == reason
    assert provenance["playback_gate"]["manifest_path"] == str(manifest)


def test_the_file_the_in_tree_builder_writes_today_is_refused(tmp_path: Path) -> None:
    """The builder cuts at the wall and writes no fit cutoff: its file gives no history.

    The builder is not changed here. This pins what the gate says of its output, so a later
    builder change that should produce an accepted file has a test to turn over.
    """
    out_path = tmp_path / "built" / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
    _path, built, skipped = pb_builder.build_persymbol_mtf_playback_manifest(
        mode="smoke", data_root=tmp_path, output_path=out_path
    )
    assert skipped is False
    assert built["prewall_cutoff_iso"] == WALL_ISO and "fit_cutoff_iso" not in built

    lookup, gate = scanner._load_persymbol_mtf_playback_gated(out_path.parent)

    assert lookup == {}
    assert gate["status"] == scanner.PLAYBACK_GATE_REFUSED
    assert gate["reason"] == _WALL_REASON
    assert gate["profiles_in_file_count"] == len(built["per_symbol_profiles"]) > 0


# --------------------------------------------------------------------------------------
# The check before review: the same scan inputs, the file accepted and the file refused
# --------------------------------------------------------------------------------------

_REVIEW_SYMBOLS = ("RICH", "THIN", "NEGX", "NOPB")
# Each refused state is read against the accepted state that carries the same keys.
_REVIEW_PAIRS = (
    ("accepted_fit_end_no_disarm_keys", "refused_production_case_no_disarm_keys"),
    ("accepted_fit_end_with_disarm_keys", "refused_wall_with_disarm_keys"),
)
_LEVERAGE_ORDER = (
    "SCARCE_OR_LOW_CONFIDENCE",
    "STANDARD_CONVICTION",
    "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
)


def _review_doc(state: str) -> dict[str, Any]:
    """The playback file of one review state: three symbols with history, one with none."""
    accepted = state.startswith("accepted")
    close = "2026-10-01T19:59:00Z" if accepted else "2026-10-15T23:59:00Z"
    profiles = {
        "RICH": _profile("RICH", max_bar_close_utc=close),
        "THIN": _profile(
            "THIN", n_ignition_events=2, n_reconcile_events=1, max_bar_close_utc=close
        ),
        "NEGX": _profile("NEGX", max_bar_close_utc=close),
    }
    if state.endswith("with_disarm_keys"):
        profiles["NEGX"] |= {
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
            "negative_prewall_edge": True,
        }
        profiles["RICH"] |= {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "calibrated_min_trailing_pct": 0.0125,
        }
    base = _fit_end_doc() if accepted else _production_case_doc()
    return base | {"per_symbol_profiles": profiles}


def _review_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> dict[str, Any]:
    manifest_dir = tmp_path / state / "manifests"
    _write(manifest_dir, _review_doc(state))
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))
    scan = _offline_scanner(manifest_dir, _REVIEW_SYMBOLS).scan(
        top_k=10, output_path=manifest_dir / "live_whole_market_movers_manifest.json"
    )
    bundle = scanner.build_live_lane_preset_bundle(
        scan, output_path=manifest_dir / "live_lane_order_preset_bundle.json"
    )
    return {
        "entries": {e["symbol"]: e for e in scan["entries"]},
        "bundle": {i["symbol"]: i for i in bundle["top_potential_symbols"]},
        "ranking": {r["symbol"]: r for r in _ranking_entries(scan["grand_market_ranking"])},
    }


@pytest.mark.parametrize(("accepted_state", "refused_state"), _REVIEW_PAIRS)
def test_refusal_changes_no_eligibility_stop_or_trail_and_never_raises_leverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted_state: str, refused_state: str
) -> None:
    accepted = _review_scan(tmp_path, monkeypatch, accepted_state)
    refused = _review_scan(tmp_path, monkeypatch, refused_state)
    assert set(accepted["entries"]) == set(refused["entries"]) == set(_REVIEW_SYMBOLS)

    for sym in _REVIEW_SYMBOLS:
        acc, ref = accepted["entries"][sym], refused["entries"][sym]
        assert acc[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED
        assert ref[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
        # Eligibility, the order side, the stop and the trail do not read playback.
        for key in (
            "extreme_mover_eligible",
            "side",
            "session",
            "score",
            "initial_stop_px",
            "trailing_schedule",
            "min_trailing_pct",
        ):
            assert ref[key] == acc[key], (sym, key)
        acc_item, ref_item = accepted["bundle"][sym], refused["bundle"][sym]
        for key in (
            "entry_eligible",
            "entry_hold_reason",
            "side",
            "order_mode",
            "collar_bps",
            "stop_price",
            "min_trailing_pct",
            "lossless_trailing",
            "session_order_presets",
            "fast_sell_non_noise_reverse_trigger",
        ):
            assert ref_item[key] == acc_item[key], (sym, key)
        assert (
            refused["ranking"][sym]["lossless_protection"]
            == accepted["ranking"][sym]["lossless_protection"]
        ), sym
        # No history: zero events, and leverage never above what the history allowed.
        assert ref["playback_event_count"] == 0
        assert ref["auto_leverage_max_multiplier"] <= acc["auto_leverage_max_multiplier"], sym
        assert _LEVERAGE_ORDER.index(ref["recommended_auto_leverage_tier"]) <= (
            _LEVERAGE_ORDER.index(acc["recommended_auto_leverage_tier"])
        ), sym

    rich_acc, rich_ref = accepted["entries"]["RICH"], refused["entries"]["RICH"]
    assert rich_acc["recommended_auto_leverage_tier"] == "STANDARD_CONVICTION"
    assert rich_ref["recommended_auto_leverage_tier"] == "SCARCE_OR_LOW_CONFIDENCE"
    assert (rich_acc["auto_leverage_max_multiplier"], rich_ref["auto_leverage_max_multiplier"]) == (
        2.0,
        1.0,
    )


def test_production_case_refusal_leaves_every_tier_and_disarm_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = _review_scan(tmp_path, monkeypatch, _REVIEW_PAIRS[0][0])
    refused = _review_scan(tmp_path, monkeypatch, _REVIEW_PAIRS[0][1])
    for sym in _REVIEW_SYMBOLS:
        acc, ref = accepted["entries"][sym], refused["entries"][sym]
        # The production file carries no disarm key and no edge tier: there is none to clear.
        for key in (
            "confidence_tier",
            "symbol_quality_tier",
            "decisive_setup_mode",
            "decisive_confidence_score",
            "disarm_reasons",
        ):
            assert ref[key] == acc[key], (sym, key)
        assert ref["mtf_summary"]["historical_edge_tier"] == "UNMAPPED"
        assert acc["mtf_summary"]["historical_edge_tier"] == "UNMAPPED"
        assert (
            refused["ranking"][sym]["disarm_reasons"] == accepted["ranking"][sym]["disarm_reasons"]
        )


def _add_preflight(tmp_path: Path, row: dict[str, Any]) -> tuple[str | None, str | None, Any]:
    """The pyramid-add preflight of one open position after the supervisor reads ``row``."""
    import time

    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    _farm, lane, guard = _open_guard(tmp_path, now_utc)
    stop_before = guard.stop
    execution._sync_guard_pyramid_metadata(
        guard, macro_regime=1, stress_vix_level=None, crash_detected=False, row_meta=row
    )
    lane.equity_verified_at = now_utc.timestamp()
    lane.margin_snapshot = conv.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        last_equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("400000"),
        effective_buying_power_usd=Decimal("400000"),
        regt_buying_power_usd=Decimal("200000"),
        non_marginable_buying_power_usd=Decimal("100000"),
        multiplier=Decimal("4"),
        intraday_margin_active=True,
    )
    guard.lock_tier = max(int(guard.lock_tier), 1)
    guard.last_pyramid_mono = guard.last_stop_replace_mono = time.monotonic() - 3600
    reason, _ctx = execution._pyramid_in_memory_preflight_reason(
        lane,
        guard,
        session="RTH",
        minute_et=600,
        quote_price=Decimal("118.00"),
        spread_bps=Decimal("3.0"),
        now_s=now_utc.timestamp(),
        check_spread=False,
    )
    assert guard.stop == stop_before
    return reason, guard.confidence_tier, guard.symbol_quality_tier


def test_production_case_refusal_does_not_change_an_open_positions_add_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = _review_scan(tmp_path, monkeypatch, _REVIEW_PAIRS[0][0])
    refused = _review_scan(tmp_path, monkeypatch, _REVIEW_PAIRS[0][1])
    for sym in ("RICH", "NEGX"):
        acc_row = accepted["entries"][sym] | {"symbol": SYM}
        ref_row = refused["entries"][sym] | {"symbol": SYM}
        assert _add_preflight(tmp_path / f"acc-{sym}", acc_row) == _add_preflight(
            tmp_path / f"ref-{sym}", ref_row
        )


def test_a_disarm_the_refused_file_carried_no_longer_forbids_an_open_positions_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reported to MASTER for the trading lead: this is the ruling as built, not a default.

    Only a file that carries a negative-edge disarm can show it; the production file has no
    such key. The disarm lowers the scan row's confidence and quality tier, the supervisor
    copies those onto the open guard, and both gate a pyramid add. Nothing of a refused file
    is kept, so the add is no longer forbidden for that reason.
    """
    accepted = _review_scan(tmp_path, monkeypatch, _REVIEW_PAIRS[1][0])
    refused = _review_scan(tmp_path, monkeypatch, _REVIEW_PAIRS[1][1])
    acc_row = accepted["entries"]["NEGX"] | {"symbol": SYM}
    ref_row = refused["entries"]["NEGX"] | {"symbol": SYM}
    assert accepted["ranking"]["NEGX"]["disarm_reasons"] == ["NEGATIVE_PREWALL_EDGE"]
    assert refused["ranking"]["NEGX"]["disarm_reasons"] == []

    assert _add_preflight(tmp_path / "acc", acc_row) == (
        "LOW_CONFIDENCE_PYRAMID_FORBIDDEN",
        "CONFIDENT_TIER_A",
        "TIER_2_MID_INSTITUTIONAL_LIQUID",
    )
    assert _add_preflight(tmp_path / "ref", ref_row) == (
        None,
        "DECISIVE_TIER_S",
        "TIER_1_MEGA_FLAGSHIP_LIQUID",
    )


# --------------------------------------------------------------------------------------
# The edge bridge: a second stored file, taken only under a fit-end receipt of its own
# --------------------------------------------------------------------------------------

# Statistics only: the loader derives the tier from them (40 trades are enough for one).
_BRIDGE_STATISTICS: dict[str, dict[str, Any]] = {
    "losing": {"sim_win_rate": 0.35, "sim_profit_factor": 0.60, "sim_trades_count": 40},
    "winning": {"sim_win_rate": 0.58, "sim_profit_factor": 1.60, "sim_trades_count": 40},
}
_BRIDGE_TIER = {
    "none": "UNMAPPED",
    "losing": "NEGATIVE_PREWALL_EDGE",
    "winning": "PROVEN_POSITIVE_EDGE",
}
# RICH has full history in the playback file, NOPB is not in it.
_BRIDGE_SYMBOLS = ("RICH", "NOPB")
_BRIDGE_FILE_STATES = ("accepted", "refused", "absent")


def _bridge_scan(
    tmp_path: Path, state: str, bridge: str, *, summary_receipt: bool = True
) -> dict[str, Any]:
    """The real scan with the real bridge loader over a synthetic summary file.

    The loader is not replaced: the summary file is a parquet written here, the loader derives
    the edge tier from the row's own statistics, and the movers file the scan writes is read
    back as the paper lane reads it. The calibration manifests the loader also looks for are
    absent, because this module's shared fixture points every scanner default path at an
    empty folder.

    The summary file carries a fit-end receipt, so the bridge takes it. With
    ``summary_receipt=False`` it is written as today's builder writes it, with none.
    """
    base = tmp_path / f"{state}-{bridge}{'' if summary_receipt else '-unreceipted'}"
    manifest_dir = base / "manifests"
    manifest_dir.mkdir(parents=True)
    if state == "accepted":
        _write(manifest_dir, _fit_end_doc(per_symbol_profiles={"RICH": _profile("RICH")}))
    elif state == "accepted_on_a_floor_span":
        # No fit-cutoff field: accepted on a dated floor-provenance span instead.
        _write(
            manifest_dir,
            _without(_fit_end_doc(per_symbol_profiles={"RICH": _profile("RICH")}), "fit_cutoff_iso")
            | {"floor_date_span": "2026-07-01..2026-10-01"},
        )
    elif state == "refused":
        late = "2026-10-15T23:59:00Z"
        _write(
            manifest_dir,
            _production_case_doc()
            | {"per_symbol_profiles": {"RICH": _profile("RICH", max_bar_close_utc=late)}},
        )
    summary = base / "bridge" / "persymbol_unified_summary.parquet"
    summary.parent.mkdir()
    if bridge != "none":
        write_summary(
            summary,
            [
                {
                    "symbol": sym,
                    "sim_prewall_only": True,
                    "sim_rows_count": 1,
                    **_BRIDGE_STATISTICS[bridge],
                }
                for sym in _BRIDGE_SYMBOLS
            ],
            receipt="fit_end" if summary_receipt else None,
        )
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    scan = _offline_scanner(
        manifest_dir, _BRIDGE_SYMBOLS, summary_parquet=summary, calm_vix=True
    ).scan(top_k=10, output_path=movers_path)
    bundle = scanner.build_live_lane_preset_bundle(
        scan, output_path=manifest_dir / "live_lane_order_preset_bundle.json"
    )
    ranking = scan["grand_market_ranking"]
    return {
        "scan": scan,
        "movers_file": json.loads(movers_path.read_text(encoding="utf-8")),
        "bundle_doc": bundle,
        "entries": {e["symbol"]: e for e in scan["entries"]},
        "bundle": {i["symbol"]: i for i in bundle["top_potential_symbols"]},
        "disarmed": {r["symbol"]: r["disarm_reasons"] for r in ranking["disarmed_candidates"]},
        "paper_rows": pf._paper_scanner_rows(
            json.loads(movers_path.read_text(encoding="utf-8")), {}
        ),
    }


def _paper_plan(root: Path, result: dict[str, Any], sym: str) -> Any:
    """What the paper lane plans for the row it read from the movers file."""
    farm, _sims = _paper_farm(root, SCAN_NOW, "117.00", symbol=sym)
    return farm.route_situations(
        result["paper_rows"][sym],
        result["paper_rows"],
        macro_regime=int(result["scan"]["macro_regime"]["regime"]),
        session="RTH",
        market_indicator_mtf_sync=result["scan"]["market_indicator_mtf_sync"],
        now_s=SCAN_NOW.timestamp(),
    )


# What the bridge does not touch on the scan entry and the bundle item.
_BRIDGE_UNTOUCHED_ENTRY = (
    "extreme_mover_eligible",
    "side",
    "session",
    "score",
    "initial_stop_px",
    "trailing_schedule",
    "min_trailing_pct",
    "disarm_reasons",
    scanner.PLAYBACK_GATE_STATUS_FIELD,
    scanner.PLAYBACK_GATE_REASON_FIELD,
)
_BRIDGE_UNTOUCHED_ITEM = ("order_mode", "collar_bps", "stop_price", "min_trailing_pct", "side")


@pytest.mark.parametrize("state", _BRIDGE_FILE_STATES)
def test_a_losing_bridge_row_blocks_the_symbol_whatever_the_playback_gate_says(
    tmp_path: Path, state: str
) -> None:
    """A losing row of a summary file that carries a fit-end receipt.

    A losing row in the bridge's summary file lowers the symbol's tiers and allocation, puts
    it on the ranking's disarmed list, makes its paper-farm row ineligible (so there is no
    plan) and forbids an add to an open position. It does so with the playback file accepted,
    refused or absent, and for a symbol with playback history as for one without. Stops, the
    minimum trail, the scan's own eligibility flag and the order mode do not change.
    """
    without = _bridge_scan(tmp_path, state, "none")
    losing = _bridge_scan(tmp_path, state, "losing")

    for sym in _BRIDGE_SYMBOLS:
        plain, hit = without["entries"][sym], losing["entries"][sym]
        assert plain["mtf_summary"]["historical_edge_tier"] == "UNMAPPED"
        assert hit["mtf_summary"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
        # The tier and the allocation go down.
        assert (plain["confidence_tier"], hit["confidence_tier"]) == (
            "DECISIVE_TIER_S",
            "CONFIDENT_TIER_A",
        )
        assert (plain["symbol_quality_tier"], hit["symbol_quality_tier"]) == (
            "TIER_1_MEGA_FLAGSHIP_LIQUID",
            "TIER_2_MID_INSTITUTIONAL_LIQUID",
        )
        assert hit["decisive_confidence_score"] < plain["decisive_confidence_score"]
        assert hit["recommended_cash_alloc_pct"] < plain["recommended_cash_alloc_pct"]
        # The ranking disarms it, and the paper lane's read of the file makes it ineligible.
        assert sym not in without["disarmed"]
        assert losing["disarmed"][sym] == ["NEGATIVE_PREWALL_EDGE"]
        assert without["paper_rows"][sym]["extreme_mover_eligible"] is True
        assert losing["paper_rows"][sym]["extreme_mover_eligible"] is False
        assert isinstance(_paper_plan(tmp_path / f"p0-{sym}", without, sym), pf.PaperLaneEntryPlan)
        assert _paper_plan(tmp_path / f"p1-{sym}", losing, sym) is None
        # The add to an open position, from the row the paper supervisor reads.
        assert _add_preflight(
            tmp_path / f"a0-{sym}", without["paper_rows"][sym] | {"symbol": SYM}
        ) == (None, "DECISIVE_TIER_S", "TIER_1_MEGA_FLAGSHIP_LIQUID")
        assert _add_preflight(
            tmp_path / f"a1-{sym}", losing["paper_rows"][sym] | {"symbol": SYM}
        ) == (
            "LOW_CONFIDENCE_PYRAMID_FORBIDDEN",
            "CONFIDENT_TIER_A",
            "TIER_2_MID_INSTITUTIONAL_LIQUID",
        )
        # What does not change.
        for key in _BRIDGE_UNTOUCHED_ENTRY:
            assert hit[key] == plain[key], (sym, key)
        for key in _BRIDGE_UNTOUCHED_ITEM:
            assert losing["bundle"][sym][key] == without["bundle"][sym][key], (sym, key)
        # The gate's own effect is the same with or without the row.
        assert hit["recommended_auto_leverage_tier"] == plain["recommended_auto_leverage_tier"]
        assert hit["playback_event_count"] == plain["playback_event_count"]


@pytest.mark.parametrize("state", _BRIDGE_FILE_STATES)
def test_a_winning_bridge_row_raises_the_score_and_the_plans_leverage_target(
    tmp_path: Path, state: str
) -> None:
    """The other direction, from a summary file that carries a fit-end receipt."""
    without = _bridge_scan(tmp_path, state, "none")
    winning = _bridge_scan(tmp_path, state, "winning")

    for sym in _BRIDGE_SYMBOLS:
        plain, hit = without["entries"][sym], winning["entries"][sym]
        assert hit["mtf_summary"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
        assert hit["decisive_confidence_score"] > plain["decisive_confidence_score"]
        assert hit["confidence_tier"] == plain["confidence_tier"] == "DECISIVE_TIER_S"
        assert sym not in winning["disarmed"]
        assert winning["paper_rows"][sym]["extreme_mover_eligible"] is True
        plan_plain = _paper_plan(tmp_path / f"p0-{sym}", without, sym)
        plan_hit = _paper_plan(tmp_path / f"p1-{sym}", winning, sym)
        assert isinstance(plan_plain, pf.PaperLaneEntryPlan)
        assert isinstance(plan_hit, pf.PaperLaneEntryPlan)
        assert plan_plain.opportunity_leverage is not None
        assert plan_hit.opportunity_leverage is not None
        target_plain = plan_plain.opportunity_leverage.target_cumulative_notional_mult
        target_hit = plan_hit.opportunity_leverage.target_cumulative_notional_mult
        has_history = state == "accepted" and sym == "RICH"
        if has_history:
            # With accepted playback history the target is at the tier's ceiling already.
            assert target_hit == target_plain
        else:
            assert target_hit > target_plain
        # The quantity, the stop and the trail of the plan are the same in this fixture.
        assert (plan_hit.qty, plan_hit.stop_price, plan_hit.min_trailing_pct) == (
            plan_plain.qty,
            plan_plain.stop_price,
            plan_plain.min_trailing_pct,
        )
        assert _add_preflight(
            tmp_path / f"a1-{sym}", winning["paper_rows"][sym] | {"symbol": SYM}
        ) == _add_preflight(tmp_path / f"a0-{sym}", without["paper_rows"][sym] | {"symbol": SYM})
        for key in _BRIDGE_UNTOUCHED_ENTRY:
            assert hit[key] == plain[key], (sym, key)
        for key in _BRIDGE_UNTOUCHED_ITEM:
            assert winning["bundle"][sym][key] == without["bundle"][sym][key], (sym, key)


def _bridge_plan_figures(plan: Any) -> tuple[Any, ...] | None:
    if plan is None:
        return None
    assert plan.opportunity_leverage is not None
    return (
        plan.qty,
        plan.stop_price,
        plan.min_trailing_pct,
        plan.opportunity_leverage.target_cumulative_notional_mult,
    )


@pytest.mark.parametrize("bridge", ["losing", "winning"])
@pytest.mark.parametrize("state", _BRIDGE_FILE_STATES)
def test_a_summary_file_without_a_receipt_is_refused_and_the_scan_goes_on_without_it(
    tmp_path: Path, state: str, bridge: str
) -> None:
    """Today's summary file: nothing of it is taken, the scan says why, paper still enters.

    The scan, the bundle and the paper lane's rows and plans are what they are with no
    summary file at all, whatever the playback gate says. The reason stands in the provenance
    of the scan, of the movers file it writes and of the bundle.
    """
    without = _bridge_scan(tmp_path, state, "none")
    refused = _bridge_scan(tmp_path, state, bridge, summary_receipt=False)
    taken = _bridge_scan(tmp_path, state, bridge)

    for result, status, reason in (
        (refused, scanner.PLAYBACK_GATE_REFUSED, "missing_fit_receipt"),
        (without, scanner.PLAYBACK_GATE_ABSENT, "summary_file_absent"),
        (taken, scanner.PLAYBACK_GATE_ACCEPTED, None),
    ):
        provenance = result["scan"]["historical_manifest_provenance"]
        assert provenance[scanner.SUMMARY_GATE_STATUS_FIELD] == status
        assert provenance[scanner.SUMMARY_GATE_REASON_FIELD] == reason
        assert result["movers_file"]["historical_manifest_provenance"] == provenance
        assert result["bundle_doc"]["historical_manifest_provenance"] == provenance
    assert refused["scan"]["historical_manifest_provenance"]["summary_rows_taken"] == 0
    assert refused["scan"]["historical_manifest_provenance"]["symbols_enriched_count"] == 0
    assert taken["scan"]["historical_manifest_provenance"]["summary_rows_taken"] == 2

    for sym in _BRIDGE_SYMBOLS:
        plain, hit = without["entries"][sym], refused["entries"][sym]
        # The control: the same file under a receipt does move the entry.
        assert taken["entries"][sym]["mtf_summary"]["historical_edge_tier"] == _BRIDGE_TIER[bridge]
        assert (
            taken["entries"][sym]["decisive_confidence_score"]
            != (plain["decisive_confidence_score"])
        )
        # Refused: the entry, the bundle item and the paper row are those of no file.
        assert hit == plain, sym
        assert refused["bundle"][sym] == without["bundle"][sym], sym
        assert refused["paper_rows"][sym] == without["paper_rows"][sym], sym
        assert hit["mtf_summary"]["historical_edge_tier"] == "UNMAPPED"
        # No statistic of the refused file is on the entry, under any key of its context.
        for stat in ("historical_win_rate", "historical_profit_factor", "historical_trade_count"):
            assert hit["historical_context"].get(stat) is None, (sym, stat)
            assert taken["entries"][sym]["historical_context"].get(stat) is not None, (sym, stat)
        # Paper keeps scanning and entering.
        assert refused["paper_rows"][sym]["extreme_mover_eligible"] is True
        plan_plain = _paper_plan(tmp_path / f"p0-{sym}", without, sym)
        plan_hit = _paper_plan(tmp_path / f"p1-{sym}", refused, sym)
        assert isinstance(plan_hit, pf.PaperLaneEntryPlan)
        assert _bridge_plan_figures(plan_hit) == _bridge_plan_figures(plan_plain)
    assert refused["disarmed"] == without["disarmed"]
    assert sorted(refused["entries"]) == sorted(without["entries"]) == sorted(_BRIDGE_SYMBOLS)


# The three lists of the movers file that the funded supervisor merges into its candidates
# (``execution._merge_scanner_candidate_rows``), and the two tier keys its add reads.
_FUNDED_MERGED_LISTS = (
    "entries",
    "first_hint_unusual_volume_movers",
    "early_stage_ignition_movers",
)
_TIER_KEYS = ("confidence_tier", "symbol_quality_tier")


@pytest.mark.parametrize("bridge", ["losing", "winning"])
@pytest.mark.parametrize("state", _BRIDGE_FILE_STATES)
def test_a_refused_summary_file_takes_no_tier_key_from_a_row_the_funded_side_merges(
    tmp_path: Path, state: str, bridge: str
) -> None:
    """A tier key that is missing passes the add's tier checks, so the refusal removes none.

    Read from the movers file as written. Every row of the entries and of the first hints
    carries both tier keys as a tier name, with the file refused as with it taken or absent.
    A row of the early-stage list carries what it carries with the file taken: the sweep
    writes those rows before the bridge is read, and the refusal takes no key from them.
    """
    refused = _bridge_scan(tmp_path, state, bridge, summary_receipt=False)["movers_file"]
    taken = _bridge_scan(tmp_path, state, bridge)["movers_file"]
    without = _bridge_scan(tmp_path, state, "none")["movers_file"]
    provenance = refused["historical_manifest_provenance"]
    assert provenance[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED

    def _tier_keys_by_symbol(doc: dict[str, Any], name: str) -> dict[str, tuple[str, ...]]:
        return {
            row["symbol"]: tuple(key for key in _TIER_KEYS if row.get(key) is not None)
            for row in doc[name]
        }

    for name in _FUNDED_MERGED_LISTS:
        assert refused[name], f"{name} is empty: the checks below would run over no row"
        # The same symbols, each with the same tier keys set, as with the file taken or absent.
        assert _tier_keys_by_symbol(refused, name) == _tier_keys_by_symbol(taken, name), name
        assert _tier_keys_by_symbol(refused, name) == _tier_keys_by_symbol(without, name), name
    for name in ("entries", "first_hint_unusual_volume_movers"):
        for row in refused[name]:
            for key in _TIER_KEYS:
                assert isinstance(row.get(key), str) and row[key].strip(), (
                    name,
                    row["symbol"],
                    key,
                )
    # What the funded supervisor merges from the three lists carries both keys for every symbol
    # that is in the entries or in the first hints, which the merge reads first.
    merged = execution._merge_scanner_candidate_rows(refused)
    assert set(merged) == {row["symbol"] for name in _FUNDED_MERGED_LISTS for row in refused[name]}
    for sym, row in merged.items():
        for key in _TIER_KEYS:
            assert isinstance(row.get(key), str) and row[key].strip(), (sym, key)


# --------------------------------------------------------------------------------------
# Both stored files refused for their bounds, beside neither file
# --------------------------------------------------------------------------------------

# Three symbols, all with full history in the playback file. WINR has a winning summary row,
# LOSR a losing one. NEGP has no summary row: its own playback profile carries the losing label.
_BOTH_SYMBOLS = ("WINR", "LOSR", "NEGP")
_BOTH_SUMMARY_KIND = {"WINR": "winning", "LOSR": "losing"}
# Each summary row carries a trail of its own. The calibration file lists LOSR alone, so the
# summary trail of WINR is the one the bridge would fall back on when the file is taken.
_BOTH_SUMMARY_TRAIL = {"WINR": 0.012, "LOSR": 0.013}
_BOTH_CALIBRATION_TRAIL = {"LOSR": 0.0065}
_BOTH_WALL_CLOSE = "2026-10-15T23:59:00Z"
_BOTH_OPEN_NOW = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
# state -> (the playback file is cut at the wall, the summary file's receipt).
_BOTH_STATES: dict[str, tuple[bool, str] | None] = {
    "neither": None,
    # As the host's files are today: the playback file stamped at the wall, the summary file
    # with no receipt at all.
    "refused_no_receipt": (True, "none"),
    # The summary file under a receipt that states the wall: refused for its bound.
    "refused_wall_receipt": (True, "wall"),
    # The control: the same two files cut at the fit end, and taken.
    "accepted": (False, "fit_end"),
}
_BOTH_SUMMARY_REASON = {
    "refused_no_receipt": "missing_fit_receipt",
    "refused_wall_receipt": (
        f"fit_receipt_input:{SIM_INPUT}:post_fit_cutoff_or_postwall_date:cutoff_iso={WALL_ISO}"
    ),
}


def _both_scan(root: Path, state: str, *, calibration: bool) -> dict[str, Any]:
    """The real scan over generated inputs with the two stored files in one state."""
    base = root / state
    manifest_dir = base / "manifests"
    manifest_dir.mkdir(parents=True)
    # Beside the playback file, as on the host: the scan looks for that file in this folder.
    calibration_path = manifest_dir / "historical_extreme_mover_calibration_manifest.json"
    if calibration:
        calibration_path.write_text(
            json.dumps(
                {
                    "prewall_cutoff_iso": FIT_END_ISO,
                    "fit_cutoff_iso": FIT_END_ISO,
                    "per_symbol_min_trailing_pct": _BOTH_CALIBRATION_TRAIL,
                }
            ),
            encoding="utf-8",
        )
    summary = base / "bridge" / "persymbol_unified_summary.parquet"
    summary.parent.mkdir()
    files = _BOTH_STATES[state]
    if files is not None:
        at_the_wall, receipt_kind = files
        close = _BOTH_WALL_CLOSE if at_the_wall else "2026-10-01T19:59:00Z"
        profiles = {sym: _profile(sym, max_bar_close_utc=close) for sym in _BOTH_SYMBOLS}
        profiles["NEGP"] |= {
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
            "negative_prewall_edge": True,
        }
        playback_base = _production_case_doc() if at_the_wall else _fit_end_doc()
        _write(manifest_dir, playback_base | {"per_symbol_profiles": profiles})
        rows = [
            {
                "symbol": sym,
                "sim_prewall_only": True,
                "sim_rows_count": 1,
                "rth_min_trailing_pct": _BOTH_SUMMARY_TRAIL[sym],
                **_BRIDGE_STATISTICS[kind],
            }
            for sym, kind in _BOTH_SUMMARY_KIND.items()
        ]
        receipt: Any = {"none": None, "fit_end": "fit_end"}.get(receipt_kind)
        if receipt_kind == "wall":
            receipt = fit_receipt(
                tuple(rows[0]),
                inputs=[fit_input(cutoff_iso=WALL_ISO, max_observed_close_utc=_BOTH_WALL_CLOSE)],
            )
        write_summary(summary, rows, receipt=receipt)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    sc = dataclasses.replace(
        _offline_scanner(manifest_dir, _BOTH_SYMBOLS, summary_parquet=summary, calm_vix=True),
        calibration_manifest_path=calibration_path,
    )
    scan = sc.scan(top_k=10, output_path=movers_path)
    bundle = scanner.build_live_lane_preset_bundle(
        scan, output_path=manifest_dir / "live_lane_order_preset_bundle.json"
    )
    written = json.loads(movers_path.read_text(encoding="utf-8"))
    # The supervisor hands the paper ingest and its open guards the calibration file's trails.
    _weights, calibration_trails, _meta = scanner.load_extreme_mover_calibration(calibration_path)
    by_hist, _prov = scanner.load_historical_edge_bridge(
        parquet_path=summary, calibration_manifest_path=calibration_path
    )
    ranking = scan["grand_market_ranking"]
    return {
        "scan": scan,
        "entries": {e["symbol"]: e for e in scan["entries"]},
        "bundle": {i["symbol"]: i for i in bundle["top_potential_symbols"]},
        "ranking": {r["symbol"]: r for r in _ranking_entries(ranking)},
        "disarmed": {r["symbol"] for r in ranking["disarmed_candidates"]},
        "bridge": by_hist,
        "calibration_path": calibration_path,
        "calibration_trails": dict(calibration_trails),
        "paper_rows": pf._paper_scanner_rows(written, dict(calibration_trails)),
        # The rows the supervisor's own pass over open guards reads.
        "merged_rows": execution._merge_scanner_candidate_rows(written),
    }


def _both_protective_orders(lane: Any) -> list[str]:
    """The orders the broker stand-in holds for the lane: type, side, quantity, stop, trail."""
    return sorted(
        "/".join(
            [
                # An order type and a side print as "OrderType.STOP": the name alone is kept.
                *(
                    str(getattr(order, key, None)).rsplit(".", 1)[-1]
                    for key in ("order_type", "side")
                ),
                *(str(getattr(order, key, None)) for key in ("qty", "stop_price", "trail_percent")),
            ]
        )
        for order in lane.trading_client.get_orders()
    )


def _both_print(guard: Any, lane: Any, farm: Any) -> dict[str, Any]:
    """One print above the entry, delivered to the guard as the stream delivers it."""
    lane.trading_client.set_price(SYM, "118.00")
    execution.drive_guard_price(
        guard, Decimal("118.00"), "RTH", trade_ts=_BOTH_OPEN_NOW, now_utc=_BOTH_OPEN_NOW
    )
    execution.ensure_native_protective_stops(
        farm, {SYM: guard}, session="RTH", now_utc=_BOTH_OPEN_NOW
    )
    return {
        "stop": str(guard.stop),
        "trail": str(guard.non_noise_min_trail_pct),
        "orders": _both_protective_orders(lane),
    }


def _both_adopted_position_cells(
    root: Path, merged_row: dict[str, Any], calibration_trail: Any
) -> dict[str, Any]:
    """An open position the owner opened, on the reconcile path and then on a print.

    The reconcile pass adopts it and takes its trail from the scan row, or from the calibration
    file's trail for the symbol when the row carries none.
    """
    farm, sims = _paper_farm(root, _BOTH_OPEN_NOW, "117.00")
    sims["ALPACA_PA1"].open_position(SYM, 10, "117.00")
    (adopted,) = execution.adopt_unmanaged_broker_positions(
        farm,
        {},
        session="RTH",
        movers_by_symbol={SYM: merged_row | {"symbol": SYM}},
        calibration_trails={} if calibration_trail is None else {SYM: calibration_trail},
        now_utc=_BOTH_OPEN_NOW,
    )
    lane = farm.lanes["ALPACA_PA1"]
    execution.ensure_native_protective_stops(
        farm, {SYM: adopted}, session="RTH", now_utc=_BOTH_OPEN_NOW
    )
    return {
        "adopted_position_reconcile_calibrated_trail": str(adopted.calibrated_min_trailing_pct),
        "adopted_position_reconcile_trail": str(adopted.non_noise_min_trail_pct),
        "adopted_position_reconcile_stop": str(adopted.stop),
        "adopted_position_reconcile_orders": _both_protective_orders(lane),
        "adopted_position_print": _both_print(adopted, lane, farm),
    }


def _both_cells(root: Path, result: dict[str, Any], sym: str) -> dict[str, Any]:
    """Every cell of the table for one symbol, the plan's leverage target, and the open trails."""
    entry, item = result["entries"][sym], result["bundle"][sym]
    ranking_row = result["ranking"].get(sym) or {}
    paper_row = result["paper_rows"][sym]
    # A ranking row that is not a scan entry carries no trail of its own: the bridge's is used.
    bare = {k: v for k, v in entry.items() if k not in ("min_trailing_pct", "historical_context")}
    bare_ranking = scanner.build_grand_market_ranking(
        [bare],
        historical_edge_by_symbol=result["bridge"],
        active_session="RTH",
        macro_regime=int(result["scan"]["macro_regime"]["regime"]),
        generated_at_utc=result["scan"]["generated_at_utc"],
        top_n=5,
    )
    (bare_row,) = (
        r
        for r in (*bare_ranking["top_candidates"], *bare_ranking["disarmed_candidates"])
        if r["symbol"] == sym
    )
    plan = _paper_plan(root / "plan", result, sym)
    cells: dict[str, Any] = {
        "entry_eligible": entry["extreme_mover_eligible"],
        "entry_label": entry["mtf_summary"]["historical_edge_tier"],
        "entry_confidence_tier": entry["confidence_tier"],
        "entry_quality_tier": entry["symbol_quality_tier"],
        "entry_decisive_score": entry["decisive_confidence_score"],
        "entry_disarm_reasons": entry["disarm_reasons"],
        "entry_initial_stop": entry["initial_stop_px"],
        "entry_min_trail": entry["min_trailing_pct"],
        "entry_trailing_schedule": entry["trailing_schedule"],
        "bundle_order_mode": item["order_mode"],
        "bundle_stop": item["stop_price"],
        "bundle_min_trail": item["min_trailing_pct"],
        "ranking_trail_floor": (ranking_row.get("lossless_protection") or {}).get(
            "non_noise_min_trail_pct"
        ),
        "ranking_trail_floor_of_a_row_that_is_no_entry": (
            bare_row.get("lossless_protection") or {}
        ).get("non_noise_min_trail_pct"),
        "ranking_disarmed": sym in result["disarmed"],
        "paper_row_eligible": paper_row["extreme_mover_eligible"],
        "paper_row_min_trail": str(paper_row.get("min_trailing_pct")),
        "plan": type(plan).__name__,
        # Quantity, stop, minimum trail and the leverage target of a new entry.
        "plan_figures": (
            _bridge_plan_figures(plan) if isinstance(plan, pf.PaperLaneEntryPlan) else None
        ),
    }

    # An open position the supervisor opened itself: it has its plan, and its trail is the
    # plan's. The reconcile pass copies the row's tiers onto its guard; a print moves its stop.
    farm, lane, guard = _open_guard(root / "own", _BOTH_OPEN_NOW)
    stop_before, orders_before = guard.stop, _both_protective_orders(lane)
    execution._sync_guard_pyramid_metadata(
        guard,
        macro_regime=1,
        stress_vix_level=None,
        crash_detected=False,
        row_meta=paper_row | {"symbol": SYM},
    )
    execution.ensure_native_protective_stops(
        farm, {SYM: guard}, session="RTH", now_utc=_BOTH_OPEN_NOW
    )
    cells |= {
        "own_position_reconcile_tiers": (guard.confidence_tier, guard.symbol_quality_tier),
        "own_position_reconcile_stop_unchanged": guard.stop == stop_before,
        "own_position_reconcile_trail": str(guard.non_noise_min_trail_pct),
        "own_position_reconcile_orders_unchanged": (
            bool(orders_before) and _both_protective_orders(lane) == orders_before
        ),
        "own_position_print": _both_print(guard, lane, farm),
        "own_position_add": _add_preflight(root / "add", paper_row | {"symbol": SYM})[0],
    }

    cells |= _both_adopted_position_cells(
        root / "adopted", result["merged_rows"][sym], result["calibration_trails"].get(sym)
    )
    return cells


# The only places in which a row of the refused state may differ from the row of the state with
# neither file: the gate's own report of the playback file, written on every row, and the path
# of the calibration file, which lies in each state's own folder here.
_BOTH_CALIBRATION_SOURCE = "early_detection.calibration_source"
_BOTH_REPORT_PATHS = frozenset(
    {
        scanner.PLAYBACK_GATE_STATUS_FIELD,
        scanner.PLAYBACK_GATE_REASON_FIELD,
        _BOTH_CALIBRATION_SOURCE,
    }
)


# The control: the cells the two files move when they are cut at the fit end and taken.
_BOTH_MOVED_BY_A_WINNING_ROW = ["entry_decisive_score", "entry_label", "plan_figures"]
# The same cells for a losing summary row and for a losing label in the playback profile.
_BOTH_MOVED_BY_A_LOSING_LABEL = [
    "entry_confidence_tier",
    "entry_decisive_score",
    "entry_label",
    "entry_quality_tier",
    "own_position_add",
    "own_position_reconcile_tiers",
    "paper_row_eligible",
    "plan",
    "plan_figures",
    "ranking_disarmed",
]
# A summary row's own trail is taken only beside an accepted calibration file that does not
# list the symbol, and only by a ranking row that is no scan entry.
_BOTH_MOVED_BY_A_SUMMARY_TRAIL = ["ranking_trail_floor_of_a_row_that_is_no_entry"]
# No file moves these, taken or refused: stops, trails, order modes, and everything of an open
# position but its tiers and its add. Their equality below has no control in the files; the
# trail an adopted position takes from its row has one of its own at the end of the test.
_BOTH_MOVED_BY_NO_FILE = frozenset(
    {
        "entry_eligible",
        "entry_disarm_reasons",
        "entry_initial_stop",
        "entry_min_trail",
        "entry_trailing_schedule",
        "bundle_order_mode",
        "bundle_stop",
        "bundle_min_trail",
        "ranking_trail_floor",
        "paper_row_min_trail",
        "own_position_reconcile_stop_unchanged",
        "own_position_reconcile_trail",
        "own_position_reconcile_orders_unchanged",
        "own_position_print",
        "adopted_position_reconcile_calibrated_trail",
        "adopted_position_reconcile_trail",
        "adopted_position_reconcile_stop",
        "adopted_position_reconcile_orders",
        "adopted_position_print",
    }
)


def _both_differing_paths(left: Any, right: Any, path: str = "") -> set[str]:
    """Every place, down to the leaves, in which two rows differ."""
    if isinstance(left, dict) and isinstance(right, dict):
        return {
            found
            for key in left.keys() | right.keys()
            for found in _both_differing_paths(
                left.get(key, "<no key>"), right.get(key, "<no key>"), f"{path}.{key}".lstrip(".")
            )
        }
    return set() if left == right else {path}


@pytest.mark.parametrize("calibration", [True, False], ids=["calibration", "no_calibration"])
def test_both_files_refused_for_their_bounds_leave_every_cell_as_with_neither_file(
    tmp_path: Path, calibration: bool
) -> None:
    """The trading lead's test before the switch: both refusals together equal neither file.

    The playback file is refused for its bound (stamped at the wall, as the host's file is).
    The summary file is refused once as the host's file is today, with no receipt, and once
    under a receipt that states the wall. Every cell of the lead's table, the plan's leverage
    target and the trail of an open position on the reconcile path and on a print are then
    what they are with neither file. The same two files cut at the fit end are the control:
    taken, they move cells of every symbol, so the equality is not one of empty states.

    Of the two open positions, the adopted one is the reader of the row: its trail comes from
    the scan row. The position the supervisor opened takes its trail from its plan and reads
    the row for its tiers and its add only, so its stop, trail and orders are equal in every
    state by the code's design and not by anything the files could show here.
    """
    neither = _both_scan(tmp_path / "s", "neither", calibration=calibration)
    accepted = _both_scan(tmp_path / "s", "accepted", calibration=calibration)
    neither_cells = {
        sym: _both_cells(tmp_path / "c" / "neither" / sym, neither, sym) for sym in _BOTH_SYMBOLS
    }
    accepted_cells = {
        sym: _both_cells(tmp_path / "c" / "accepted" / sym, accepted, sym) for sym in _BOTH_SYMBOLS
    }
    assert accepted["scan"][scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == (
        scanner.PLAYBACK_GATE_ACCEPTED
    )
    assert accepted["scan"]["historical_manifest_provenance"][
        scanner.SUMMARY_GATE_STATUS_FIELD
    ] == (scanner.PLAYBACK_GATE_ACCEPTED)

    for state, summary_reason in _BOTH_SUMMARY_REASON.items():
        refused = _both_scan(tmp_path / "s", state, calibration=calibration)
        # Each file is refused, and for its bound or its missing receipt, not for its timing.
        gate = refused["scan"][scanner.PLAYBACK_GATE_DOC_FIELD]
        assert (gate["status"], gate["reason"]) == (scanner.PLAYBACK_GATE_REFUSED, _WALL_REASON)
        provenance = refused["scan"]["historical_manifest_provenance"]
        assert provenance[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
        assert provenance[scanner.SUMMARY_GATE_REASON_FIELD] == summary_reason
        for sym in _BOTH_SYMBOLS:
            # The rows as wholes: nothing but the gate's own report differs.
            for rows in ("entries", "paper_rows", "merged_rows", "bundle", "ranking"):
                differing = _both_differing_paths(refused[rows][sym], neither[rows][sym])
                assert differing <= _BOTH_REPORT_PATHS, (state, sym, rows, sorted(differing))
                if _BOTH_CALIBRATION_SOURCE in differing:
                    # The same file name, each in its own state's folder: no other difference.
                    for result in (refused, neither):
                        assert result[rows][sym]["early_detection"]["calibration_source"] == str(
                            result["calibration_path"]
                        )
            cells = _both_cells(tmp_path / "c" / state / sym, refused, sym)
            assert cells == neither_cells[sym], (
                state,
                sym,
                sorted(k for k in cells if cells[k] != neither_cells[sym][k]),
            )

    # The control. Taken, the files move these cells and no others.
    moved = {
        sym: sorted(k for k, v in accepted_cells[sym].items() if v != neither_cells[sym][k])
        for sym in _BOTH_SYMBOLS
    }
    assert moved == {
        "WINR": sorted(
            _BOTH_MOVED_BY_A_WINNING_ROW + (_BOTH_MOVED_BY_A_SUMMARY_TRAIL if calibration else [])
        ),
        "LOSR": _BOTH_MOVED_BY_A_LOSING_LABEL,
        "NEGP": _BOTH_MOVED_BY_A_LOSING_LABEL,
    }, json.dumps(moved)
    for sym in _BOTH_SYMBOLS:
        # The ranking row read here carries a trail floor: the cell is not empty on both sides.
        assert neither_cells[sym]["ranking_trail_floor"] is not None, sym
    every_moved_cell = {cell for cells in moved.values() for cell in cells}
    assert set(neither_cells["WINR"]) - every_moved_cell - set(_BOTH_MOVED_BY_A_SUMMARY_TRAIL) == (
        _BOTH_MOVED_BY_NO_FILE
    )
    # Both paths of an open position are real readers: the own position holds its orders and
    # moves its stop on the print, and the adopted one takes its trail from its row.
    own = neither_cells["LOSR"]
    assert own["own_position_reconcile_orders_unchanged"] is True
    assert own["own_position_reconcile_stop_unchanged"] is True
    assert own["own_position_print"]["orders"], "the own position holds no protective order"
    adopted_row = neither["merged_rows"]["LOSR"]
    other_trail = adopted_row | {"min_trailing_pct": 0.019}
    assert adopted_row["min_trailing_pct"] != other_trail["min_trailing_pct"]
    with_other_trail = _both_adopted_position_cells(
        tmp_path / "c" / "other-trail", other_trail, neither["calibration_trails"].get("LOSR")
    )
    for cell in ("adopted_position_reconcile_calibrated_trail", "adopted_position_reconcile_trail"):
        assert with_other_trail[cell] != neither_cells["LOSR"][cell], cell
    assert neither_cells["LOSR"]["adopted_position_reconcile_orders"]


def test_without_a_bridge_row_the_gate_alone_decides_the_plan_on_the_paper_path(
    tmp_path: Path,
) -> None:
    # The first-day figures, on the row the paper lane reads from the movers file.
    plans = {
        state: _paper_plan(tmp_path / f"p-{state}", _bridge_scan(tmp_path, state, "none"), "RICH")
        for state in _BRIDGE_FILE_STATES
    }
    assert all(isinstance(plan, pf.PaperLaneEntryPlan) for plan in plans.values())
    assert {state: plan.qty for state, plan in plans.items()} == {
        "accepted": 561,
        "refused": 247,
        "absent": 247,
    }
    assert len({(plan.stop_price, plan.min_trailing_pct) for plan in plans.values()}) == 1


@pytest.mark.parametrize("bridge", ["losing", "winning"])
def test_a_bridge_row_does_not_restamp_history_from_an_accepted_playback_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bridge: str
) -> None:
    seen = _spy_inputs(monkeypatch, "SymbolPlaybackQualityInput")
    accepted = _bridge_scan(tmp_path, "accepted", bridge)

    history = accepted["entries"]["RICH"]["historical_context"]
    # The stamp a reader takes as its as-of, and the label, are the playback file's.
    assert history["prewall_cutoff_iso"] == history["prewall_cutoff_date"] == FIT_END_ISO
    assert history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT
    # The bridge's statistics and its tier are still in the context beside them.
    assert history["historical_edge_tier"] == _BRIDGE_TIER[bridge]
    assert history["historical_win_rate"] == _BRIDGE_STATISTICS[bridge]["sim_win_rate"]
    assert history["n_ignition_events"] == 145
    with_history = [kw for kw in seen if kw["symbol"] == "RICH"]
    assert with_history and {kw["as_of_ns"] for kw in with_history} == {FIT_END_DAY_END_NS}
    # The paper lane reads the same context from the movers file, and so does the bundle.
    paper_history = accepted["paper_rows"]["RICH"]["historical_context"]
    assert paper_history["prewall_cutoff_iso"] == FIT_END_ISO
    assert paper_history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT
    # A symbol the playback file does not hold has only the bridge row: stamped at the wall.
    alone = accepted["entries"]["NOPB"]["historical_context"]
    assert alone["prewall_cutoff_iso"] == WALL_ISO
    assert alone["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL
    assert "prewall_cutoff_date" not in alone


@pytest.mark.parametrize("state", ["refused", "absent"])
def test_beside_a_refused_or_absent_playback_file_a_bridge_row_keeps_its_wall_stamp(
    tmp_path: Path, state: str
) -> None:
    history = _bridge_scan(tmp_path, state, "winning")["entries"]["RICH"]["historical_context"]
    assert history["prewall_cutoff_iso"] == WALL_ISO
    assert history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL
    assert "n_ignition_events" not in history


@pytest.mark.parametrize("row_context", ["none_of_its_own", "the_bridge_row"])
def test_first_hint_built_alone_keeps_the_playback_stamp_against_a_bridge_row(
    tmp_path: Path, row_context: str
) -> None:
    accepted_dir = _write(tmp_path / "fit", _fit_end_doc()).parent
    bridge_rows, _provenance = _wall_bridge_rows()
    candidate = _mover_row(bridge_rows[SYM], price=117.0)
    if row_context == "none_of_its_own":
        del candidate["historical_context"]

    first_hint, anomalies, _summary = scanner.compute_first_hint_unusual_volume_movers(
        [candidate],
        playback_manifest_dir=accepted_dir,
        historical_edge_by_symbol=bridge_rows,
        top_n=5,
    )

    rows = [*first_hint, *anomalies]
    assert rows
    for row in rows:
        assert row[scanner.PLAYBACK_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED
        history = row["historical_context"]
        assert history["prewall_cutoff_iso"] == history["prewall_cutoff_date"] == FIT_END_ISO
        assert history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT
        # The bridge row's own fields are still there.
        assert history["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
        assert history["historical_win_rate"] == 0.52
        assert history["n_ignition_events"] == 145


@pytest.mark.parametrize("row_context_rejected", [False, True])
def test_the_bundle_keeps_the_playback_stamp_against_a_row_context_that_is_the_bridges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row_context_rejected: bool
) -> None:
    """The bundle reads the playback file itself, possibly from another folder than the scan.

    Here the scan found no playback file, so the row's context is the bridge row alone, and
    the bundle is built beside an accepted file. With the row's context rejected at the
    bundle's as-of (published later), its stamp and label are still the bridge's.
    """
    sc, manifest_dir = _scan_setup(tmp_path, monkeypatch, "absent")
    scan = sc.scan(top_k=10, output_path=manifest_dir / "movers.json")
    entry = next(e for e in scan["entries"] if e["symbol"] == SYM)
    assert entry["historical_context"]["prewall_cutoff_iso"] == WALL_ISO
    if row_context_rejected:
        entry["historical_context"] = entry["historical_context"] | {
            "generated_at_utc": (SCAN_NOW + timedelta(days=30)).isoformat()
        }
    accepted_dir = _write(tmp_path / "fit", _fit_end_doc()).parent

    bundle = scanner.build_live_lane_preset_bundle(
        scan, output_path=tmp_path / "bundle.json", playback_manifest_dir=accepted_dir
    )

    assert bundle[scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == scanner.PLAYBACK_GATE_ACCEPTED
    item = next(i for i in bundle["top_potential_symbols"] if i["symbol"] == SYM)
    history = item["historical_context"]
    assert history["prewall_cutoff_iso"] == history["prewall_cutoff_date"] == FIT_END_ISO
    assert history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_STRICT_FIT
    assert history["n_ignition_events"] == 145


@pytest.mark.parametrize("bridge", ["losing", "winning"])
def test_a_bridge_row_does_not_restamp_a_file_accepted_on_a_floor_provenance_span(
    tmp_path: Path, bridge: str
) -> None:
    """A file with no fit-cutoff field can be accepted on a dated floor-provenance span.

    Its profiles then carry the same label as a bridge row, so the label cannot tell the two
    apart. The file's stamp is kept all the same, and the bridge row's fields are merged in.
    """
    result = _bridge_scan(tmp_path, "accepted_on_a_floor_span", bridge)
    assert result["scan"][scanner.PLAYBACK_GATE_DOC_FIELD]["status"] == (
        scanner.PLAYBACK_GATE_ACCEPTED
    )
    history = result["entries"]["RICH"]["historical_context"]
    assert history["prewall_cutoff_iso"] == history["prewall_cutoff_date"] == FIT_END_ISO
    assert history["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL
    assert history["n_ignition_events"] == 145
    assert history["historical_edge_tier"] == _BRIDGE_TIER[bridge]
    # NOPB is not in the file: its context is the bridge row alone, stamped at the wall.
    alone = result["entries"]["NOPB"]["historical_context"]
    assert alone["prewall_cutoff_iso"] == WALL_ISO
    assert alone["playback_provenance"] == scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL


def test_the_merge_keeps_a_playback_stamp_only_against_a_bridge_row() -> None:
    strict = scanner.PLAYBACK_PROVENANCE_STRICT_FIT
    frozen = scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL
    playback = {
        "prewall_cutoff_iso": FIT_END_ISO,
        "prewall_cutoff_date": FIT_END_ISO,
        "playback_provenance": strict,
        "n_ignition_events": 145,
        "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
    }
    bridge_row = {
        "prewall_cutoff_iso": WALL_ISO,
        "playback_provenance": frozen,
        "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        "historical_win_rate": 0.35,
    }
    merged = scanner._bridge_over_playback_context(playback, bridge_row)
    assert merged == playback | {
        "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        "historical_win_rate": 0.35,
    }
    # Everything else is the plain merge it was: the later mapping wins.
    for over in (
        {},
        {"prewall_cutoff_iso": WALL_ISO},
        {"prewall_cutoff_iso": "2026-09-28", "playback_provenance": strict},
    ):
        assert scanner._bridge_over_playback_context(playback, over) == playback | over
    # History from an accepted file is known by its own cutoff, not by its label: a file
    # accepted on a floor-provenance span carries the bridge's label, and a context a reader
    # takes by its date alone keeps what it has.
    for under in (
        playback | {"playback_provenance": frozen},
        {"prewall_cutoff_iso": None, "prewall_cutoff_date": FIT_END_ISO},
        {"prewall_cutoff_iso": "2026-09-28"},
    ):
        merged = scanner._bridge_over_playback_context(under, bridge_row)
        for key in ("prewall_cutoff_iso", "prewall_cutoff_date", "playback_provenance"):
            assert merged.get(key) == (under[key] if key in under else bridge_row.get(key))
        assert merged["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    # A context cut later than the fit end, or with no cutoff a reader could take, is not
    # such history: the bridge row's stamp wins, as in the plain merge.
    for under in (
        {},
        {"prewall_cutoff_iso": "2026-10-02", "playback_provenance": strict},
        {"prewall_cutoff_iso": "2026-10-10", "playback_provenance": frozen},
        {"prewall_cutoff_iso": WALL_ISO, "prewall_cutoff_date": WALL_ISO},
        {"prewall_cutoff_iso": "not-a-date"},
    ):
        assert scanner._bridge_over_playback_context(under, bridge_row) == under | bridge_row
        assert (
            scanner._bridge_over_playback_context(under, bridge_row)["prewall_cutoff_iso"]
            == WALL_ISO
        )
    # A bridge row that states the second cutoff key does not restamp through that one either.
    twice_stamped = bridge_row | {"prewall_cutoff_date": WALL_ISO}
    assert (
        scanner._bridge_over_playback_context(playback, twice_stamped)["prewall_cutoff_date"]
        == FIT_END_ISO
    )
    # Neither argument is changed.
    assert playback["prewall_cutoff_iso"] == FIT_END_ISO
    assert bridge_row["prewall_cutoff_iso"] == WALL_ISO


@pytest.mark.parametrize("state", ["refused", "absent"])
def test_a_bridge_row_changes_nothing_in_a_paper_reverse_without_playback(
    tmp_path: Path, state: str
) -> None:
    """Both ways a paper reverse is armed read the playback history only.

    The reconcile pass judges the row's event count and reversal hit rate, and the print path
    judges the context the supervisor stored from the row's playback statistics. A bridge row
    carries neither, losing or winning, so with the playback file refused or absent the
    reverse is the one armed on the code's prior alone.
    """
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    judged = ("n_reconcile_events", "shrunk_reconcile_hit_rate", "reconcile_confidence")
    from_the_row: dict[str, Any] = {}
    from_a_print: dict[str, Any] = {}
    stored: dict[str, Any] = {}
    for bridge in ("none", "losing", "winning"):
        row = _bridge_scan(tmp_path, state, bridge)["paper_rows"]["RICH"]
        climax = _climax_row(row["historical_context"]) | {
            "playback_scarcity": row.get("playback_scarcity"),
        }
        # The reconcile pass: judged from the row.
        _farm, _lane, guard = _open_guard(tmp_path / f"g-{bridge}", now_utc)
        candidate = guard.evaluate_live_climax_reconcile_from_row(
            climax, current_price=Decimal("123.00"), session="RTH", now_utc=now_utc
        )
        assert candidate is not None
        from_the_row[bridge] = {key: guard.reconcile_reverse_decision[key] for key in judged}
        # A print: judged from the context the supervisor stored from the same row.
        _farm2, lane2, stored_guard = _open_guard(tmp_path / f"s-{bridge}", now_utc)
        execution._sync_guard_pyramid_metadata(stored_guard, macro_regime=1, row_meta=climax)
        stored[bridge] = {
            key: stored_guard.reconcile_context[key]
            for key in ("n_reconcile_events", "reconcile_reversal_hit_rate")
        }
        request = stored_guard._build_extreme_volume_reconcile_input(Decimal("123.00"), "RTH")
        assert request is not None
        triggered, _decision, _candidate = (
            stored_guard.maybe_trigger_extreme_volume_reconcile_reverse(
                request, now_utc=now_utc, drawdown_breaker=lane2.breaker, now_s=now_utc.timestamp()
            )
        )
        assert triggered
        from_a_print[bridge] = {key: stored_guard.reconcile_reverse_decision[key] for key in judged}

    assert from_the_row["losing"] == from_the_row["winning"] == from_the_row["none"]
    assert from_the_row["none"]["n_reconcile_events"] == 0
    assert from_a_print["losing"] == from_a_print["winning"] == from_a_print["none"]
    assert from_a_print["none"]["n_reconcile_events"] == 0
    # Pinned as it is: the stored context is not the same in form. A symbol with a losing
    # row is on the ranking's disarmed list, so its paper-farm row carries no playback
    # statistics block and the context falls to its defaults; with no event the rate has no
    # weight either way, which is why the decisions above are equal.
    assert stored["winning"] == stored["none"]
    assert stored["none"]["n_reconcile_events"] in (None, 0)
    assert stored["losing"]["n_reconcile_events"] == 0


@pytest.mark.parametrize("state", ["refused", "absent"])
def test_a_bridge_rows_win_rate_is_not_read_as_a_reversal_hit_rate(
    tmp_path: Path, state: str
) -> None:
    """The control for the test above, where no event gives a rate any weight.

    Here the row states thirty-two reconcile events and no reversal hit rate. A losing and a
    winning bridge row still give the same shrunk rate on both paths, and a stated rate moves
    it: a bridge win rate read in its place would have shown.
    """
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)

    def _shrunk(root: Path, bridge: str, **stated: Any) -> tuple[Any, Any]:
        row = _bridge_scan(root / "scan", state, bridge)["paper_rows"]["NOPB"]
        # The row states the events itself. The scan's statistics block would outrank that
        # with its own count of none, so its two reconcile figures are left out of it.
        statistics = {
            key: value
            for key, value in (row.get("playback_scarcity") or {}).items()
            if key not in ("reconcile_events_n", "shrunk_reconcile_hit_rate")
        }
        climax = (
            _climax_row(row["historical_context"])
            | {"n_reconcile_events": 32, "playback_scarcity": statistics}
            | stated
        )
        _farm, _lane, guard = _open_guard(root / "row", now_utc)
        assert (
            guard.evaluate_live_climax_reconcile_from_row(
                climax, current_price=Decimal("123.00"), session="RTH", now_utc=now_utc
            )
            is not None
        )
        from_the_row = dict(guard.reconcile_reverse_decision)
        _farm2, lane2, stored_guard = _open_guard(root / "print", now_utc)
        execution._sync_guard_pyramid_metadata(stored_guard, macro_regime=1, row_meta=climax)
        request = stored_guard._build_extreme_volume_reconcile_input(Decimal("123.00"), "RTH")
        assert request is not None
        stored_guard.maybe_trigger_extreme_volume_reconcile_reverse(
            request, now_utc=now_utc, drawdown_breaker=lane2.breaker, now_s=now_utc.timestamp()
        )
        from_a_print = dict(stored_guard.reconcile_reverse_decision)
        assert from_the_row["n_reconcile_events"] == from_a_print["n_reconcile_events"] == 32
        return (
            from_the_row["shrunk_reconcile_hit_rate"],
            from_a_print["shrunk_reconcile_hit_rate"],
        )

    winning = _shrunk(tmp_path / "w", "winning")
    assert _shrunk(tmp_path / "l", "losing") == winning == _shrunk(tmp_path / "n", "none")
    # With events on the record a rate has weight: a stated one moves both figures.
    stated = _shrunk(tmp_path / "s", "winning", reconcile_reversal_hit_rate=0.95)
    assert stated[0] != winning[0] and stated[1] != winning[1]
