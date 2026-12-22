"""Offline NATR observations. Nothing in these fields selects a price or an order."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests import test_paper_lane_strategy_assignment as strategy
from tests import test_scanner_feedback_policy_snapshot as fixtures

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as farm
from tier0_sota.live import scanner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
FIELDS = ("natr_status", "natr_valid_bars", "natr_invalid_bars", "natr_gaps", "natr_cause")
NOW = datetime(2026, 9, 23, 15, tzinfo=UTC)


def _bars(n: int, kind: str) -> list[Any]:
    bars = [
        SimpleNamespace(
            timestamp=NOW - timedelta(minutes=n - i),
            open=112.2,
            high=112.4,
            low=112.1,
            close=112.3,
            volume=200000,
        )
        for i in range(n)
    ]
    if bars and kind != "clean":
        if kind == "gap":
            bars[0].timestamp -= timedelta(minutes=3)
        else:
            index = {"first": 0, "middle": n // 2, "last": -1}[kind]
            bars[index].close = 0.0
    return bars


def _scan(tmp_path: Path, patch: pytest.MonkeyPatch, n: int, kind: str) -> dict[str, Any]:
    original = scanner.ExtremeMoverScanner._fetch_bars_batched

    def fetch(self, symbols, *args, **kwargs):
        data = original(self, symbols, *args, **kwargs)
        if "TWIN" in symbols:
            data["TWIN"] = _bars(n, kind)
        return data

    patch.setattr(scanner.ExtremeMoverScanner, "_fetch_bars_batched", fetch)
    doc, _ = fixtures._session_document(
        tmp_path,
        patch,
        "11:00",
        day="2026-09-23",
        prior_day="2026-09-22",
    )
    return doc


@pytest.mark.parametrize(
    ("n", "kind", "status", "valid", "invalid", "gaps", "cause"),
    [
        (0, "clean", "none", 0, 0, 0, "no_bars"),
        (1, "clean", "none", 1, 0, 0, "fewer_than_14"),
        (2, "clean", "short", 2, 0, 0, "fewer_than_14"),
        (13, "clean", "short", 13, 0, 0, "fewer_than_14"),
        (14, "clean", "measured", 14, 0, 0, None),
        (14, "gap", "measured", 14, 0, 1, None),
        (13, "first", "invalid_bars", 12, 1, 0, "invalid_bars"),
        (14, "middle", "invalid_bars", 13, 1, 1, "invalid_bars"),
        (15, "last", "none", 14, 1, 0, "snapshot_replaced_bars"),
    ],
)
def test_scan_window(tmp_path, monkeypatch, n, kind, status, valid, invalid, gaps, cause):
    doc = _scan(tmp_path, monkeypatch, n, kind)
    row = fixtures._twin(doc)
    expected = dict(zip(FIELDS, (status, valid, invalid, gaps, cause), strict=True))
    assert {k: row[k] for k in FIELDS} == expected
    assert {k: row["technicals"][k] for k in FIELDS} == expected
    assert (row["natr_pct"] is None) == (status == "none")
    for key in (
        *fixtures._READ_LISTS,
        "full_market_top_movers",
        "unusual_volume_anomalies",
        "unknown_moves",
    ):
        for item in doc[key]:
            assert expected.keys() <= item.keys()
            if item["symbol"] == "TWIN":
                assert {k: item[k] for k in FIELDS} == expected
    ranking = doc["grand_market_ranking"]
    for item in [*ranking["top_candidates"], *ranking["disarmed_candidates"]]:
        assert expected.keys() <= item.keys()


def test_valid_prices_and_volume():
    bar = dict(open=2, high=2, low=2, close=2, volume=0)
    assert scanner._valid_natr_bar(bar)
    for key in bar:
        for bad in (None, True, float("inf"), float("nan"), -1):
            assert not scanner._valid_natr_bar(bar | {key: bad})
        assert not scanner._valid_natr_bar({k: v for k, v in bar.items() if k != key})
    for key in ("open", "close"):
        for bad in (1, 3):
            assert not scanner._valid_natr_bar(bar | {key: bad})
        assert not scanner._valid_natr_bar(bar | {key: 0, "low": 0})
    assert not scanner._valid_natr_bar(bar | {"low": 0})


def test_count_gap_runs_between_valid_bars():
    bars = _bars(20, "clean")
    for i in (0, 3, 4, 9, 19):
        bars[i].open = None
    observed = scanner._natr_observation(bars, 1.0)
    assert observed["natr_gaps"] == 2
    assert observed["natr_invalid_bars"] == 5
    assert observed["natr_status"] == "invalid_bars"
    assert scanner._natr_observation(_bars(14, "clean"), None)["natr_cause"] == "no_positive_range"


def test_short_fallback_skipped_bar_and_unscored_discovery():
    bars = _bars(3, "clean")
    bars[1].high = 0
    included = []
    atr = scanner._nautilus_short_history_atr(bars, included=included)
    obs = scanner._natr_observation(bars, atr, fallback=included)
    assert obs["natr_status"] == "short" and obs["natr_invalid_bars"] == 1
    assert scanner._natr_observation(bars, None)["natr_cause"] == "invalid_bars"
    assert scanner._natr_observation(bars, None, evaluated=False)["natr_cause"] == "not_evaluated"


def _journal(lane):
    with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        columns = (*FIELDS, "natr_width_source")
        record = db.execute(
            "SELECT natr_status,natr_valid_bars,natr_invalid_bars,natr_gaps,natr_cause,"
            "natr_width_source FROM paper_entry_decisions"
        ).fetchone()
        assert record
        return dict(zip(columns, record, strict=True))


@pytest.mark.parametrize("source", ["row", "fixed_0.015", "conviction_signal"])
def test_width_source(tmp_path, source):
    paper, _ = strategy._make_farm(tmp_path)
    measured = source == "row"
    obs = scanner._natr_observation(
        _bars(14, "clean") if measured else [], 0.3 if measured else None
    )
    row = dict(obs, last_price=50, natr_pct=0.015 if measured else None)
    signal = strategy.signal("IBM", natr_pct="0.024") if source == "conviction_signal" else None
    plan = farm.resolve_lane_entry_plan(
        paper.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": row},
        signal=signal,
        now_s=NOW.timestamp(),
    )
    assert plan and plan.natr_pct == D("0.024" if signal else "0.015")
    lane = paper.lanes[plan.account]
    result = lane.submit_guarded_entry(
        symbol="IBM",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        entry_plan=plan,
        now_s=NOW.timestamp(),
    )
    assert result
    expected = obs | {"natr_width_source": source}
    assert _journal(lane) == expected
    assert {k: result[k] for k in expected} == expected
    assert not set(expected).intersection(plan.model_dump())
    assert D(str(lane.trading_client.submitted_requests[0].stop_loss.stop_price)) == plan.stop_price


@pytest.mark.parametrize("ibkr", [True, False])
@pytest.mark.parametrize("present", [True, False])
def test_burst_record(tmp_path, ibkr, present):
    paper, _ = strategy._make_farm(tmp_path)
    obs = scanner._natr_observation(_bars(3, "middle") if present else [], 0.3 if present else None)
    row = dict(obs, symbol="ABC", side="LONG", last_price=90, natr_pct=0.015 if present else None)
    out = paper.dispatch_high_throughput(
        [row], macro_regime=1, session="RTH", include_ibkr=ibkr, now_s=NOW.timestamp()
    )
    (result,) = out["admitted"]
    assert (result["account"] == farm.IBKR_PAPER_ACCOUNT) is ibkr
    expected = obs | {"natr_width_source": "row" if present else "fixed_0.015"}
    assert {k: result[k] for k in expected} == expected
    if not ibkr:
        assert _journal(paper.lanes[result["account"]]) == expected


@pytest.mark.parametrize("present", [True, False])
def test_adoption(tmp_path, present):
    from tests.test_live_tiers import FaultInjectingAlpacaSim

    sims = {a: FaultInjectingAlpacaSim(session="RTH") for a in farm.ALPACA_LANE_PROFILES}
    paper = farm.PaperFarmCoordinator(tmp_path, alpaca_clients=sims, auto_wire_ibkr_submitter=False)
    account = next(iter(sims))
    sims[account].open_position("ABC", 2, "90")
    sims[account].set_price("ABC", "90.20")
    obs = scanner._natr_observation(
        _bars(13, "clean") if present else [], 0.25 if present else None
    )
    rows = {"ABC": dict(obs, natr_pct=0.015 if present else None)}
    (guard,) = ex.adopt_unmanaged_broker_positions(
        paper, {}, session="RTH", movers_by_symbol=rows, now_utc=NOW, attach_stops=False
    )
    assert guard.natr == D("0.015")
    assert _journal(paper.lanes[account]) == obs | {
        "natr_width_source": "row" if present else "fixed_0.015"
    }
