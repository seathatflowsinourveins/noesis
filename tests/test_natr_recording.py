"""Offline controls for row-local NATR evidence and durable entry observations."""

from decimal import Decimal as D

import pytest
from tests import test_ibkr_paper_native_submitter as ibkr
from tests import test_live_tiers as tiers
from tests import test_natr_provenance as obs
from tests import test_paper_lane_strategy_assignment as strategy
from tests import test_rule201 as rule
from tests import test_scanner_feedback_policy_snapshot as fixtures

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as farm
from tier0_sota.live import scanner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
NOW = obs.NOW
FIELDS = (*obs.FIELDS, "natr_width_source")


def test_ibkr_upgrade_and_restart(tmp_path):
    paper, _ = strategy._make_farm(tmp_path)
    adapter = paper.ibkr
    transport = ibkr._StubIbkrTransport()
    adapter.attach_native_submitter(account_id=ibkr._du_test_account(), transport=transport)
    adapter.write_status(gateway_ready=True, equity=100000, tcp_reachable=True, now_utc=NOW)
    submitter = adapter.submitter
    assert submitter

    def send(symbol):
        return adapter.submit_guarded_entry(
            symbol=symbol, side="LONG", ref_price=D(100), session="RTH", now_utc=NOW
        )

    assert send("IBM")["admitted"]
    with submitter._connect_db() as db:
        for column in FIELDS:
            db.execute(f"ALTER TABLE ibkr_paper_orders DROP COLUMN {column}")
    submitter._ensure_tables()
    submitter._ensure_tables()
    sent = send("AMD")
    assert sent["admitted"]
    transport.reject_code = 201
    refused = send("ABC")
    assert not refused["admitted"] and set(FIELDS).isdisjoint(refused)
    submitter._load_persisted_state()
    submitter._persist_order(submitter._orders_by_cid[sent["client_order_id"]])
    with submitter._connect_db() as db:
        rows = db.execute(
            "SELECT symbol,natr_status,natr_valid_bars,natr_invalid_bars,natr_gaps,"
            "natr_cause,natr_width_source FROM ibkr_paper_orders WHERE NOT is_exit ORDER BY symbol"
        ).fetchall()
    assert rows == [
        ("ABC", *([None] * 6)),
        ("AMD", "none", None, None, None, "unavailable", "fixed_0.015"),
        ("IBM", *([None] * 6)),
    ]


def test_used_bar_bound_and_full_window_cause():
    bars = obs._bars(14, "clean")
    bars[5].high = 0
    used = []
    value = scanner._nautilus_short_history_atr(bars, included=used)
    assert value and len(used) == 13
    seen = scanner._natr_observation(bars, value, fallback=used)
    assert seen["natr_status"] == "short"
    assert seen["natr_cause"] == "invalid_bars"
    assert seen["natr_valid_bars"] == 13 and seen["natr_invalid_bars"] == 1


@pytest.mark.parametrize(("price", "group"), [(102, "top_losers"), (118, "top_gainers")])
def test_row_without_width_and_signed_lists(tmp_path, monkeypatch, price, group):
    doc, _ = fixtures._session_document(
        tmp_path, monkeypatch, "11:00", price=price, day="2026-09-23", prior_day="2026-09-22"
    )
    assert fixtures._twin(doc)["natr_status"] == "measured"
    signed = doc["full_market_sweep_summary"]["pure_signed_pct_movers"]
    assert signed[group]
    for row in signed[group]:
        assert set(obs.FIELDS) <= row.keys()
        assert row["natr_status"] == "none"
    (discovery,) = (row for row in signed[group] if row["symbol"] == "TWIN")
    assert "natr_pct" not in discovery and discovery["natr_cause"] == "not_on_row"
    assert discovery["natr_valid_bars"] >= 14
    ranking = doc["grand_market_ranking"]
    rows = ranking["top_candidates"] + ranking["disarmed_candidates"]
    assert rows and all(row["natr_status"] == "none" for row in rows)
    merged = ex._merge_scanner_candidate_rows({"early_stage_ignition_movers": [discovery]})
    item = merged["TWIN"]
    paper, _ = strategy._make_farm(tmp_path / "paper")
    lane = next(iter(paper.lanes.values()))
    assert lane.submit_guarded_entry(
        symbol="TWIN",
        side="LONG",
        ref_price=D(price),
        natr_pct=D(str(item["natr_pct"])),
        natr_row=item,
        entry_authority="OWNER_LINEAGE",
        now_s=NOW.timestamp(),
    )
    record = obs._journal(lane)
    assert record["natr_width_source"] == "fixed_0.015"
    assert record["natr_status"] == "none" and record["natr_cause"] == "not_on_row"


def test_unknown_unrequested_and_ranking(tmp_path, monkeypatch):
    original = scanner.ExtremeMoverScanner._bound_enrichment_candidates

    def exclude(self, raw, priority):
        candidates = original(self, raw, priority)
        candidates.pop("CBRS", None)
        return candidates

    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_bound_enrichment_candidates", exclude)
    doc, calls = fixtures._session_document(
        tmp_path, monkeypatch, "09:14", day="2026-09-23", prior_day=None
    )
    requested_symbols = {
        s
        for req in calls
        if req.timeframe.value == scanner.TimeFrame.Minute.value and req.adjustment is None
        for s in req.symbol_or_symbols
    }
    assert "TWIN" in requested_symbols and "CBRS" not in requested_symbols
    unknown = next(r for r in doc["unknown_moves"] if r["symbol"] == "CBRS")
    requested = next(r for r in doc["unknown_moves"] if r["symbol"] == "TWIN")
    assert requested["natr_cause"] == "not_evaluated" and requested["natr_valid_bars"] == 20
    expected = dict(zip(obs.FIELDS, ("none", 0, 0, 0, "not_evaluated"), strict=True))
    assert {k: unknown[k] for k in obs.FIELDS} == expected
    direct = scanner.build_grand_market_ranking(
        [dict(symbol="TEST", last_price=100, side="BUY")],
        natr_by_symbol={},
        manifest_dir=tmp_path,
        generated_at_utc=NOW.isoformat(),
        scan_code_digest=fixtures.SCAN_DIGEST,
    )
    (row,) = direct["top_candidates"] + direct["disarmed_candidates"]
    assert {k: row[k] for k in obs.FIELDS} == expected


def test_legacy_and_malformed_observations():
    row = dict(natr_pct=0.02)
    assert farm._entry_natr(row, "row") == dict(
        natr_status="unrecorded",
        natr_cause="unavailable",
        natr_width_source="row",
        natr_valid_bars=None,
        natr_invalid_bars=None,
        natr_gaps=None,
    )
    assert farm._entry_natr({}, "fixed_0.015")["natr_status"] == "none"
    bad = dict(row, natr_status="bogus", natr_valid_bars=-1, natr_invalid_bars="2", natr_gaps=True)
    safe = farm._entry_natr(bad, "row")
    assert safe["natr_status"] == "none"
    assert all(safe[k] is None for k in obs.FIELDS[1:4])


@pytest.mark.parametrize("width", [-0.03, "unreadable"])
def test_invalid_burst_width(tmp_path, width):
    paper, _ = strategy._make_farm(tmp_path)
    row = dict(symbol="ABC", side="LONG", last_price=90, natr_pct=width)
    result = paper.dispatch_high_throughput(
        [row], macro_regime=1, session="RTH", include_ibkr=False, now_s=NOW.timestamp()
    )
    (sent,) = result["admitted"]
    assert sent["natr_width_source"] == "fixed_0.015"
    assert obs._journal(paper.lanes[sent["account"]])["natr_width_source"] == "fixed_0.015"


@pytest.mark.parametrize("adopt", [True, False])
def test_live_records_null(tmp_path, monkeypatch, adopt):
    sim = tiers._live_sim(session="RTH", start=NOW)
    live, lane = tiers._live_farm(tmp_path, sim)
    sim.set_price("ABC", "90")
    row = dict(scanner._natr_observation(obs._bars(14, "clean"), 0.3), natr_pct=0.02)
    if adopt:
        sim.open_position("ABC", 2, "90")
        guards = ex.adopt_unmanaged_broker_positions(
            live, {}, session="RTH", movers_by_symbol={"ABC": row}, now_utc=NOW, attach_stops=False
        )
        assert len(guards) == 1
    else:
        spy = rule.Broker(True)
        monkeypatch.setattr(sim, "submit_order", spy.submit_order)
        lane.equity_verified_at = NOW.timestamp()
        assert lane.submit_guarded_entry(
            symbol="ABC",
            side="LONG",
            ref_price=D(90),
            natr_pct=D("0.02"),
            natr_row=row,
            entry_authority="OWNER_LINEAGE",
            now_s=NOW.timestamp(),
        )
        assert len(spy.sent) == 1
    assert obs._journal(lane) == dict.fromkeys(FIELDS)


def test_signal_default_and_explicit_equal_width(tmp_path):
    paper, _ = strategy._make_farm(tmp_path)
    row = dict(scanner._natr_observation([], None), symbol="IBM", last_price=50, natr_pct=None)
    for explicit in (False, True):
        signal = strategy.signal("IBM", **({"natr_pct": "0.015"} if explicit else {}))
        plan = farm.resolve_lane_entry_plan(
            paper.lanes,
            symbol="IBM",
            side="LONG",
            session="RTH",
            market_rows={"IBM": row},
            signal=signal,
            now_s=NOW.timestamp(),
        )
        assert plan and plan.natr_pct == D("0.015")
        assert plan._natr["natr_width_source"] == (
            "conviction_signal" if explicit else "fixed_0.015"
        )


def test_non_paper_plan_has_no_observation(tmp_path):
    paper, _ = strategy._make_farm(tmp_path)
    plan = farm.resolve_lane_entry_plan(
        paper.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": {"last_price": 50, "natr_pct": 0.02}},
        environment="LIVE",
        now_s=NOW.timestamp(),
    )
    assert plan and not plan._natr


@pytest.mark.parametrize("case", ["inverse", "signal_default", "source_row"])
def test_routed_width(tmp_path, case):
    paper, _ = strategy._make_farm(tmp_path)
    inverse = case == "inverse"
    symbol = "NVDA" if inverse else "IBM"
    source = dict(
        strategy.MOVER_ADMISSION_EVIDENCE,
        symbol=symbol,
        side="SELL" if inverse else "BUY",
        last_price=100,
        daily_change_pct=-3.2 if inverse else 3.2,
        dollar_vol=4.5e8,
        spread_bps=4,
        shortable=False,
        easy_to_borrow=False,
        borrow_status="hard_to_borrow",
        rvol=3,
        rvol_normalized=3.4,
        tod_rvol=3.4,
        vol_buildup_ratio=2.2,
        bar_vol_ratio=3.1,
        vol_zscore=3.1,
        mtf_aligned_count=5,
        substantiated_count=5,
        daily_aligned=True,
        is_flagship_liquid=True,
        setup_archetype="VCP_BREAKOUT",
        natr_pct=0.031,
        mtf_summary=dict(
            mtf_alignment_score=92,
            intervals_aligned_long=0 if inverse else 5,
            intervals_aligned_short=5 if inverse else 0,
            substantiated_count=5,
            intervals_available_count=5,
        ),
    )
    if case == "signal_default":
        source["conviction_signal"] = strategy.signal("IBM").model_dump(exclude_unset=True)
        source["natr_pct"] = None
    target = "NVDS" if inverse else "IBM"
    row = dict(source, symbol=target, side="BUY", last_price=25, natr_pct=None)
    plan = paper.route_situations(
        source,
        {symbol: source, target: row},
        macro_regime=-1 if inverse else 1,
        session="RTH",
        now_s=NOW.timestamp(),
    )
    assert isinstance(plan, farm.PaperLaneEntryPlan) and plan.symbol == target
    assert plan.natr_pct == D("0.031" if case == "source_row" else "0.015")
    assert plan._natr["natr_width_source"] == (
        "source_row" if case == "source_row" else "fixed_0.015"
    )


def test_legacy_adoption(tmp_path):
    sims = {a: tiers.FaultInjectingAlpacaSim(session="RTH") for a in farm.ALPACA_LANE_PROFILES}
    paper = farm.PaperFarmCoordinator(tmp_path, alpaca_clients=sims, auto_wire_ibkr_submitter=False)
    account = next(iter(sims))
    sims[account].open_position("ABC", 2, "90")
    sims[account].set_price("ABC", "90.20")
    (guard,) = ex.adopt_unmanaged_broker_positions(
        paper,
        {},
        session="RTH",
        movers_by_symbol={"ABC": {"natr_pct": 0.02}},
        now_utc=NOW,
        attach_stops=False,
    )
    assert guard.natr == D("0.02")
    row = obs._journal(guard.lane)
    assert (row["natr_status"], row["natr_cause"], row["natr_width_source"]) == (
        "unrecorded",
        "unavailable",
        "row",
    )
    assert all(row[name] is None for name in obs.FIELDS[1:4])


def test_default_early_signal_width(tmp_path):
    from tests.test_early_second_trailing_and_watchlist import _build_auto_lev_decision

    paper, _ = strategy._make_farm(tmp_path)
    early, opportunity, *_ = _build_auto_lev_decision(
        symbol="IBM", side="LONG", session="RTH", margin_snapshot=None
    )
    signal = type(early).model_validate(early.model_dump(exclude={"natr_pct"}))
    plan = farm.resolve_lane_entry_plan(
        paper.lanes,
        symbol="IBM",
        side="LONG",
        session="RTH",
        market_rows={"IBM": {"last_price": 50}},
        early_second_signal=signal,
        opportunity=opportunity,
        now_s=NOW.timestamp(),
    )
    assert plan and plan.natr_pct == D("0.015")
    assert plan._natr["natr_width_source"] == "fixed_0.015"
