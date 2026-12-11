"""Item 834: the scanner refuses a playback file cut after the fit end.

Two parts are held here. The as-of of a playback context follows its own cutoff stamp, so a
file stamped at the fit end no longer fails the conviction step. And the playback loader
passes the strict-fit validator, which now also compares the observed maximum bar close as
an instant against the close of the last fit session.

Every fixture is synthetic. Nothing here reads the lake, a ledger or a host manifest.
"""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts import build_persymbol_mtf_playback_manifest as pb_builder
from tests.alpaca_sim import FaultInjectingAlpacaSim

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


def _paper_farm(tmp_path: Path, now_utc: datetime, price: str) -> tuple[Any, dict[str, Any]]:
    sims = {
        acct: FaultInjectingAlpacaSim(start=now_utc, session="RTH")
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    for sim in sims.values():
        sim.set_account(equity="100000", last_equity="100000", multiplier="4")
        sim.set_asset(
            SYM,
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        sim.set_price(SYM, price)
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
    ],
    ids=[
        "inside",
        "max_at_the_close_of_the_cutoff_day",
        "max_at_that_instant_in_new_york_time",
        "second_close_at_the_close_of_the_cutoff_day",
        "profile_close_at_the_close_of_the_cutoff_day",
        "profile_with_a_later_stamp_of_its_own",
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
    assert _validate(doc, observed_close_fields=late, observed_close_own_cutoffs={}) == (
        True,
        EARLY_ISO,
        None,
    )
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
    manifest_dir: Path, symbols: tuple[str, ...] = (SYM,)
) -> scanner.ExtremeMoverScanner:
    """``ExtremeMoverScanner`` over generated bars and snapshots: no broker, no network.

    Every symbol gets the same bars and snapshot, so two symbols differ only in what the
    playback file says of them.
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
    # The bridge row's wall stamp and the playback's fit-end stamp travel together.
    assert history["prewall_cutoff_iso"] == scanner.PREWALL_PIT_WALL_DATE
    assert history["prewall_cutoff_date"] == FIT_END_ISO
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
    tmp_path: Path, offered: str, known_at_ns: int, taken: bool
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

    plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol=SYM,
        side="LONG",
        session="RTH",
        market_rows={SYM: {"last_price": Decimal("117.00"), "natr_pct": Decimal("0.015")}},
        signal=signal,
        catalyst_factor=beside,
        now_s=now_utc.timestamp(),
    )

    assert plan is not None
    assert plan.catalyst_factor_applied is taken
    assert (plan.catalyst_factor == factor) is taken
    assert plan.catalyst_event_ids == (("evt-synthetic-1",) if taken else ())


def test_a_catalyst_known_after_the_signals_as_of_is_still_refused_outright(
    tmp_path: Path,
) -> None:
    # The older refusal comes first: the new bound does not turn a look-ahead into a silence.
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    farm, _sims = _paper_farm(tmp_path, now_utc, "117.00")
    signal = _wall_signal(as_of_ns=disc.FIT_END_CLOSE_UTC_NS - 60_000_000_000)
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


@pytest.mark.parametrize(
    ("known_at_ns", "taken"),
    [(disc.FIT_END_CLOSE_UTC_NS, True), (disc.FIT_END_CLOSE_UTC_NS + 1, False)],
    ids=["known_at_the_fit_close", "known_one_nanosecond_later"],
)
def test_a_ranked_signal_judged_at_the_wall_selects_no_row_catalyst_known_after_the_fit_end(
    known_at_ns: int, taken: bool
) -> None:
    signal = _wall_signal()
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(known_at_ns))
    scan_doc = {
        "generated_at_utc": datetime.fromtimestamp(signal.as_of_ns / 1e9, tz=UTC).isoformat(),
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": "16.0"},
        "entries": [_mover_row({}, catalyst_factor=factor.model_dump(mode="json"))],
        "conviction_universe_rank": conv.rank_conviction_universe(
            [signal],
            scanner_entries=[{"symbol": SYM, "score": 80.0}],
            generated_at_ns=signal.as_of_ns,
        ).model_dump(mode="json"),
    }

    rows = pf._paper_scanner_rows(scan_doc, {})

    assert (rows[SYM]["conviction_signal"].catalyst_factor == factor) is taken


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
    the movers file, before any row is routed: the refusal leaves the whole ingest, which the
    supervisor counts as a reconcile fault and abandons. The fit-end bound on catalysts is
    never reached with it, so it takes no restriction away that main applies.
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
    # A row no conviction signal is built from: its opportunity's signal is synthesized.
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
        [_wall_signal()],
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
    monkeypatch: pytest.MonkeyPatch, offered: str, known_at_ns: int, attached: bool
) -> None:
    factor = PrePlannedCatalystFactorV1.model_validate(_catalyst(known_at_ns))
    if offered == "on_the_scan_entry":
        handed = _signals_ranked(monkeypatch, entry_catalyst=factor.model_dump(mode="json"))
    else:
        handed = _signals_ranked(monkeypatch, passed_catalyst=factor)
    assert len(handed) == 1
    assert (handed[0].catalyst_factor == factor) is attached
    assert (handed[0].catalyst_factor is None) is not attached


def test_the_blend_does_not_fall_back_from_a_late_catalyst_to_an_earlier_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The catalyst passed in is the one the blend chooses, as before. Known after the fit
    # close, it is not attached, and the entry's own earlier one does not take its place.
    early = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS))
    late = PrePlannedCatalystFactorV1.model_validate(_catalyst(disc.FIT_END_CLOSE_UTC_NS + 1))
    handed = _signals_ranked(monkeypatch, entry_catalyst=early, passed_catalyst=late)
    assert [sig.catalyst_factor for sig in handed] == [None]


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

    request = guard._build_extreme_volume_reconcile_input(Decimal("123.00"), "RTH")
    assert request is not None and request.n_reconcile_events == events
    triggered, _decision, candidate = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        request, now_utc=now_utc, drawdown_breaker=lane.breaker, now_s=now_utc.timestamp()
    )

    assert triggered and candidate is not None
    assert guard.reconcile_reverse_decision["n_reconcile_events"] == events
    assert candidate["reconcile_reverse_decision"]["n_reconcile_events"] == events
    assert (
        json.loads(guard._reconcile_state_payload())["reconcile_reverse_decision"][
            "n_reconcile_events"
        ]
        == events
    )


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
    assert row["historical_context"]["prewall_cutoff_iso"] == scanner.PREWALL_PIT_WALL_DATE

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
