"""Wave 24 offline paper-decision lineage and TV structural-disarm parity regressions."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal, FloatOperation, localcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests import test_live_tiers as tiers
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim
from tests.tv_pack_fixtures import scan_json

from tier0_sota.live import execution, merit, paper_farm
from tier0_sota.live.scanner import ExtremeMoverScanner
from tier0_sota.tv import bridge, tickets

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_NOW = datetime(2026, 10, 14, 14, 0, tzinfo=UTC)
_PRESET_NOW = datetime(2026, 9, 30, 14, 0, tzinfo=UTC)
_RISK_SHA = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _farm(tmp_path: Path) -> paper_farm.PaperFarmCoordinator:
    clients = {acct: FaultInjectingAlpacaSim() for acct in paper_farm.ALPACA_LANE_PROFILES}
    return paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)


def _binding(path: Path, hypothesis: str) -> dict[str, Any]:
    tables = merit._read_ledger_tables(path.read_bytes())
    assert tables is not None
    table = tables["paper_entry_decisions"]
    assert table is not None
    view = merit._LedgerView((), None, merged=True, entry_columns=table.columns, entries=table.rows)
    source = merit._Source("dossier", True, None, _NOW, doc={"hypothesis_id": hypothesis})
    criteria, *_ = merit._paper_criteria(
        "LONG",
        view,
        merit._Checked(source, None, _NOW, "MISSING"),
        merit.LivePromotionThresholds(forward_audit_freeze_utc=None),
        None,
    )
    return criteria["dossier_leg_binding"]


def test_production_decision_binds_only_the_supplied_hypothesis(tmp_path: Path) -> None:
    farm = _farm(tmp_path)
    doc = {
        "generated_at_utc": _NOW.isoformat(),
        "macro_regime": {"regime": 1},
        "scan_id": "scan-24",
        "dossier_binding": {"symbol": "NVDA", "scan_id": "scan-24", "hypothesis_id": "hyp-24"},
        "entries": [{"symbol": "NVDA", "last_price": 100, "side": "BUY", "scan_id": "scan-24"}],
    }
    rows = paper_farm._paper_scanner_rows(doc, {})
    result = farm.dispatch_high_throughput(
        list(rows.values()),
        macro_regime=1,
        session="RTH",
        include_ibkr=False,
        now_s=_NOW.timestamp(),
    )
    assert result["admitted_count"] == 1
    lane = farm.lanes[result["admitted"][0]["account"]]
    with paper_farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        cols = {c[0]: c[1:3] for c in db.execute("DESCRIBE paper_entry_decisions").fetchall()}
        assert cols.get("dossier_hypothesis_id") == cols.get("scan_id") == ("VARCHAR", "YES")
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [("hyp-24", "scan-24")]
    binding = _binding(lane.duckdb_path, "hyp-24")
    assert binding["status"] == "pass"
    assert binding["observed"] == {"hypothesis_id": "hyp-24", "bound_rows": 1}
    assert _binding(lane.duckdb_path, "other")["status"] == "missing"


def test_legacy_and_unbound_decisions_stay_unqualified(tmp_path: Path) -> None:
    lane = _farm(tmp_path).lanes["ALPACA_PA1"]
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "CREATE TABLE paper_entry_decisions (client_order_id VARCHAR PRIMARY KEY, "
            "symbol VARCHAR, side VARCHAR, origin VARCHAR, entry_authority VARCHAR, "
            "closed_at TIMESTAMPTZ, decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,origin,entry_authority) "
            "VALUES ('old','NVDA','LONG','TREND_ALIGNED_LONG','AUTONOMOUS')"
        )
        paper_farm._ensure_entry_decisions_table(db)
        paper_farm._ensure_entry_decisions_table(db)
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [(None, None)]
    assert _binding(lane.duckdb_path, "hyp-24")["status"] == "missing"


def test_supervisor_keeps_candidate_binding_on_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc, symbol, side = tiers._scan_with_one_mover("RTH", "LONG")
    doc["scan_id"] = "supervisor-scan"
    doc["entries"][0]["scan_id"] = "supervisor-scan"
    doc["entries"][0]["dossier_hypothesis_id"] = "hyp-supervisor"
    monkeypatch.setattr(tiers, "_scan_with_one_mover", lambda *_: (doc, symbol, side))
    run = tiers._drive_paper_supervisor(tmp_path)
    assert run.entry_origins == ["TREND_ALIGNED_LONG"]
    lane = next(
        lane for lane in run.farm.lanes.values() if lane.trading_client.calls("submit_order")
    )
    with paper_farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [("hyp-supervisor", "supervisor-scan")]


_ESTIMATE = {"expected_hit_rate_1r", "n_ignition_events", "estimate_symbol", "choice_set"}


def _stored_plans(run: SimpleNamespace) -> dict[str, str]:
    """The plan in the ledger for each symbol that the runner entered."""
    plans: dict[str, str] = {}
    for lane in run.farm.lanes.values():
        if lane.trading_client.calls("submit_order"):
            with paper_farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
                plans |= db.execute(
                    "SELECT symbol, strategy_assignment FROM paper_entry_decisions"
                ).fetchall()
    return plans


def _rank(hit_rate: float, events: int) -> dict[str, Any]:
    """What the estimate needs from a rank of the scan."""
    return {
        "playback_scarcity": {
            "n_ignition_events": events,
            "reconcile_events_n": 0,
            "mtf_intervals_available": 5,
            "shrunk_hit_1r_rate": hit_rate,
            "shrunk_rule612_survival_rate": 0.8,
            "shrunk_reconcile_hit_rate": 0.5,
        },
        "mtf_alignment_score": 90.0,
        "move_from_open_pct": 3.0,
        "research_conviction_score": 80.0,
        "crash_detected": False,
        "bar_vol_ratio": 4.0,
        "vol_zscore": 3.0,
    }


def test_entry_keeps_its_estimate_and_the_candidates_it_was_picked_from(tmp_path: Path) -> None:
    # score, past events, their hit rate, estimate = (events * rate + 15 * 0.4095) / (events + 15)
    ranked = {
        "NVDA": (90.0, 35, 0.6, "0.542850"),
        "AMD": (80.0, 15, 0.2, "0.304750"),
        "IBM": (70.0, 0, 0.0, "0.409500"),
        **{f"X{n:02}": (60.0 - n, 0, 0.0, "0.409500") for n in range(20)},
    }
    doc = tiers._scan_with_movers("KO", *sorted(ranked))
    for row in doc["entries"]:
        score, events, hit_rate, _ = ranked.get(row["symbol"], (95.0, 50, 0.9, ""))
        row.update(
            extreme_mover_eligible=row["symbol"] in ranked,
            potential_priority_score=score,
            n_ignition_events=events,
            ignition_1r_hit_rate=hit_rate,
        )
    sims = tiers._paper_sims()
    for sim in sims.values():
        sim.set_price("AMD", "100.00")
        sim.set_price("NVDA", "100.00")
    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=6,
        scan_doc=doc,
        script={  # the second-best prints first
            3: lambda ctx: ctx.sip.deliver("AMD", "100.00"),
            4: lambda ctx: ctx.sip.deliver("NVDA", "100.00"),
        },
    )
    plans = _stored_plans(run)
    for symbol in ("AMD", "NVDA"):
        stored = json.loads(plans[symbol])
        _, events, _, estimate = ranked[symbol]
        assert (stored["expected_hit_rate_1r"], stored["n_ignition_events"]) == (estimate, events)
        assert stored["choice_set"] == [  # NVDA's list still has AMD, which was bought before it
            {
                "symbol": other,
                "source_symbol": other,
                "side": "LONG",
                "ref_price": "100",
                "potential_priority_score": str(score),
                "expected_hit_rate_1r": estimate,
                "n_ignition_events": events,
                "estimate_symbol": other,
            }
            for other, (score, events, _, estimate) in ranked.items()
        ]
        # Only the ledger keeps the list: the status file is written again with every report.
        position = run.status["paper_lane_assignments"]["positions"][symbol]
        assert position == {k: v for k, v in stored.items() if k != "choice_set"}
        reloaded = paper_farm.PaperLaneEntryPlan.model_validate_json(plans[symbol])
        assert reloaded == run.ctx.guards[symbol].strategy_assignment


@pytest.mark.parametrize("fund_ranked", [False, True])
def test_entry_into_a_fund_keeps_whose_estimate_it_is(tmp_path: Path, fund_ranked: bool) -> None:
    doc, _, _ = tiers._scan_with_one_mover("RTH", "SHORT")
    stock, fund = doc["entries"]
    # Neither stock can be borrowed, so both lead to the same inverse fund.
    stock |= {
        "easy_to_borrow": False,
        "shortable": False,
        "peak_confirmed": True,
        "last_price": 140,
    }
    fund |= {"symbol": "SOXS", "potential_priority_score": 50.0}
    if fund_ranked:  # and it is a candidate of its own
        fund |= {"extreme_mover_eligible": True} | _rank(0.2, 50)
    doc["entries"] = [
        stock | {"symbol": "AMD", "potential_priority_score": 90.0} | _rank(0.7, 35),
        stock | {"symbol": "MU", "potential_priority_score": 80.0} | _rank(0.6, 25),
        fund,
    ]
    sims = tiers._paper_sims()
    for sim in sims.values():
        sim.set_price("SOXS", "100.00")
    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=5,
        scan_doc=doc,
        script={3: lambda ctx: ctx.sip.deliver("SOXS", "100.00")},
    )
    stored = json.loads(_stored_plans(run)["SOXS"])
    owner, estimate, events = ("SOXS", "0.200000", 50) if fund_ranked else ("AMD", "0.700000", 35)
    row = {
        "symbol": "SOXS",
        "source_symbol": "AMD",
        "side": "LONG",
        "ref_price": "100",
        "potential_priority_score": "50.0",
        "expected_hit_rate_1r": estimate,
        "n_ignition_events": events,
        "estimate_symbol": owner,
    }
    assert stored["choice_set"] == [row]  # one row for the fund, with the first of its signals
    assert {key: stored[key] for key in row} == row | {"ref_price": "100.01"}  # the tick's price


def test_leveraged_fund_keeps_the_estimate_of_its_stock(tmp_path: Path) -> None:
    doc = tiers._scan_with_movers("NVDA", "NVDL")
    doc["macro_regime"]["stress_vix_level"] = 15
    stock, fund = doc["entries"]
    stock |= {"conviction_stage": "STAGE1_ETF_PROXY"} | _rank(0.7, 35)
    fund |= _rank(0.2, 50)
    rows = paper_farm._paper_scanner_rows(doc, {})
    farm = _farm(tmp_path)
    plan = farm.route_situations(rows["NVDA"], rows, macro_regime=1, session="RTH")
    assert isinstance(plan, paper_farm.PaperLaneEntryPlan)
    assert (plan.symbol, plan.source_symbol, plan.estimate_symbol) == ("NVDL", "NVDA", "NVDA")
    assert (plan.expected_hit_rate_1r, plan.n_ignition_events) == (Decimal("0.7"), 35)
    # A queued reverse is planned without a confidence and gets none of the new values.
    bare = paper_farm.resolve_lane_entry_plan(
        farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows=rows
    )
    assert bare is not None
    assert not _ESTIMATE & bare.model_dump().keys()


def test_first_ledger_layout_takes_an_estimate_and_keeps_its_rows(tmp_path: Path) -> None:
    farm = _farm(tmp_path)
    doc = tiers._scan_with_movers("NVDA")
    doc["entries"][0] |= {"n_ignition_events": 35, "ignition_1r_hit_rate": 0.6}
    rows = paper_farm._paper_scanner_rows(doc, {})
    plan = farm.route_situations(rows["NVDA"], rows, macro_regime=1, session="RTH")
    assert isinstance(plan, paper_farm.PaperLaneEntryPlan)
    assert plan.expected_hit_rate_1r == Decimal("0.542850")
    lane = farm.lanes[plan.account]
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "initial_stop DECIMAL(18,6), natr_pct DECIMAL(18,8), closed_at TIMESTAMPTZ, "
            "active_stop DECIMAL(18,6), exit_triggered BOOLEAN DEFAULT false, "
            "decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, closed_at) "
            "VALUES ('first-layout', 'IBM', 'LONG', now())"
        )
        (old_row,) = db.execute("SELECT * FROM paper_entry_decisions").fetchall()
    assert lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        client_order_id="noesis-new",
        entry_plan=plan,
    )
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as db:
        kept, _ = db.execute("SELECT * FROM paper_entry_decisions ORDER BY decided_at").fetchall()
        assert kept[: len(old_row)] == old_row
        stored = dict(
            db.execute(
                "SELECT client_order_id, strategy_assignment FROM paper_entry_decisions"
            ).fetchall()
        )
        assert set(stored) == {"first-layout", "noesis-new"} and stored["first-layout"] is None
        assert paper_farm.PaperLaneEntryPlan.model_validate_json(stored["noesis-new"]) == plan
        # A plan stored before these values existed: a restart reads it as it was written.
        before = plan.model_dump_json(exclude=_ESTIMATE)
        db.execute(
            "UPDATE paper_entry_decisions SET strategy_assignment = ? "
            "WHERE client_order_id = 'noesis-new'",
            [before],
        )
    restored = execution.restore_guards(farm, {plan.account: {}})["NVDA"].strategy_assignment
    assert restored is not None and restored.model_dump_json() == before


def test_scanner_lineage_respects_row_identity_and_missing_binding() -> None:
    doc = {
        "macro_regime": {"regime": 1},
        "generated_at_utc": _NOW.isoformat(),
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": _RISK_SHA,
            "scan_id": "scan-24",
        },
        "entries": [
            {"symbol": "AMD", "scan_id": "scan-23", "dossier_hypothesis_id": "hyp-23"},
        ],
        "first_hint_unusual_volume_movers": [{"symbol": "NVDA", "last_price": 100}],
    }
    for rows in (
        paper_farm._paper_scanner_rows(doc, {}),
        execution._merge_scanner_candidate_rows(doc),
    ):
        assert rows["AMD"]["scan_id"] == "scan-23"
        assert rows["AMD"]["dossier_hypothesis_id"] == "hyp-23"
        assert rows["NVDA"].get("scan_id") is None
        assert rows["NVDA"].get("dossier_hypothesis_id") is None


@pytest.mark.parametrize("key", ["dossier", "dossier_binding"])
@pytest.mark.parametrize("bound_scan", [None, "  ", "other", "original"])
def test_dossier_requires_its_own_matching_scan(key: str, bound_scan: str | None) -> None:
    candidate = {"scan_id": "original"}
    binding = {"hypothesis_id": "hyp"}
    if bound_scan is not None:
        binding["scan_id"] = bound_scan
    source = {**candidate, key: binding}
    expected = {"scan_id": "original"}
    if bound_scan == "original":
        expected["dossier_hypothesis_id"] = "hyp"
    assert paper_farm._decision_lineage(source) == expected
    assert paper_farm._decision_lineage(candidate, source) == candidate
    aapl = {**candidate, "symbol": "AAPL"}
    foreign = {**source, key: {**binding, "symbol": "NVDA"}}
    assert paper_farm._decision_lineage(aapl, foreign) == candidate
    assert paper_farm._decision_lineage({**foreign, **aapl}) == candidate
    assert (
        paper_farm._decision_lineage(aapl, {**source, key: {**binding, "symbol": "AAPL"}})
        == expected
    )
    preset = {**aapl, "dossier_hypothesis_id": "hyp"}
    assert paper_farm._verified_preset_lineage(preset, {**preset, "symbol": "NVDA"}) == {}
    assert paper_farm._verified_preset_lineage(preset, {**preset, "symbol": "aapl"}) == {
        "scan_id": "original",
        "dossier_hypothesis_id": "hyp",
    }
    assert paper_farm._verified_preset_lineage(aapl, None) == {}
    assert paper_farm._verified_preset_lineage(aapl, {"scan_id": "later"}) == {}


def test_scanless_candidate_cannot_acquire_lineage_from_another_document() -> None:
    current = {"scan_id": "fresh", "dossier_hypothesis_id": "hyp"}
    assert paper_farm._decision_lineage({}, current) == {}
    assert paper_farm._decision_lineage({"scan_id": " ", "dossier": current}, current) == {}
    assert paper_farm._decision_lineage({"dossier_hypothesis_id": "orphan"}) == {}
    assert paper_farm._decision_lineage({"scan_id": "old"}, {"dossier_hypothesis_id": "hyp"}) == {
        "scan_id": "old"
    }


def test_unrelated_or_malformed_binding_never_supplies_merit(tmp_path: Path) -> None:
    farm = _farm(tmp_path)
    doc = {
        "generated_at_utc": _NOW.isoformat(),
        "macro_regime": {"regime": 1},
        "scan_id": "unrelated",
        "dossier_hypothesis_id": "wrong",
        "entries": [
            {
                "symbol": "AMD",
                "last_price": 100,
                "scan_id": "original",
                "dossier_hypothesis_id": "stale",
                "dossier_binding": {"scan_id": "different", "hypothesis_id": "wrong"},
            }
        ],
    }
    rows = paper_farm._paper_scanner_rows(doc, {})
    assert "dossier_hypothesis_id" not in rows["AMD"]
    assert "dossier_hypothesis_id" not in execution._merge_scanner_candidate_rows(doc)["AMD"]
    result = farm.dispatch_high_throughput(
        list(rows.values()),
        macro_regime=1,
        session="RTH",
        include_ibkr=False,
        now_s=_NOW.timestamp(),
    )
    path = farm.lanes[result["admitted"][0]["account"]].duckdb_path
    with paper_farm.open_bounded_duckdb(path, read_only=True) as db:
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [(None, "original")]
    assert _binding(path, "wrong")["status"] == "missing"


def test_adoption_never_claims_current_mover_lineage(tmp_path: Path) -> None:
    farm = _farm(tmp_path)
    lane = farm.lanes["ALPACA_PA1"]
    lane.trading_client.open_position("AMD", 10, "100.00")
    lane.trading_client.open_position("NVDA", 5, "200.00")
    execution.adopt_unmanaged_broker_positions(
        farm,
        {},
        session="RTH",
        attach_stops=False,
        now_utc=_NOW,
        movers_by_symbol={"AMD": {"dossier_hypothesis_id": "hyp-a", "scan_id": "scan-a"}},
    )
    with paper_farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT symbol, dossier_hypothesis_id, scan_id "
            "FROM paper_entry_decisions ORDER BY symbol"
        ).fetchall() == [("AMD", None, None), ("NVDA", None, None)]
    assert _binding(lane.duckdb_path, "hyp-a")["status"] == "missing"


@pytest.mark.parametrize(
    ("scenario", "original_scan", "expected_row"),
    [
        ("same_scan", "original", ("original-hyp", "original")),
        ("refreshed_scan", "original", (None, None)),
        ("forged_hypothesis", "original", (None, "original")),
        ("scanless", None, (None, None)),
    ],
)
def test_confirmed_paper_preset_requires_manifest_corroboration_and_never_borrows_refreshed_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    original_scan: str | None,
    expected_row: tuple[str | None, str | None],
) -> None:
    farm = _farm(tmp_path)
    mover = MOVER_ADMISSION_EVIDENCE | {"symbol": "NVDA", "last_price": 100, "session_move_pct": 4}
    if original_scan:
        mover["scan_id"] = original_scan
    doc = {
        "entries": [mover],
        "macro_regime": {"regime": 1},
        "scan_id": "original",
        "dossier": {"symbol": "NVDA", "scan_id": "original", "hypothesis_id": "original-hyp"},
    }
    ticket = tickets.build_half_auto_tickets(doc, now_utc=_NOW, venue="ALPACA")["tickets"][0]
    reason = ticket["tv_alert_preset"]["momentum_trigger_reason"]
    assert reason.get("scan_id") == original_scan
    assert reason.get("dossier_hypothesis_id") == ("original-hyp" if original_scan else None)
    if scenario == "forged_hypothesis":
        reason["dossier_hypothesis_id"] = "forged-hyp"
    preset = bridge.stage_tv_alert_preset(
        ticket["tv_alert_preset"],
        origin=bridge.PresetOrigin.SCAN,
        now_utc=_NOW,
        staged_path=tmp_path / "staged_tv_presets.json",
        watchlist_path=tmp_path / "missing.json",
        venue="ALPACA",
    )
    if scenario in ("same_scan", "forged_hypothesis"):
        manifest_doc = doc
    else:
        manifest_doc = {
            "entries": [mover | {"scan_id": "later"}],
            "scan_id": "later",
            "dossier_hypothesis_id": "later-hyp",
        }
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(json.dumps(manifest_doc))
    quote = SimpleNamespace(bid_price=100, ask_price=100.01, timestamp=_NOW)
    data = SimpleNamespace(get_stock_latest_quote=lambda _: {"NVDA": quote})
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=data))
    result = execution.submit_confirmed_tv_preset_paper(
        tmp_path, alert_id=preset["alert_id"], now_utc=_NOW
    )
    assert result["submitted"] and result["live_execution_enabled"] is False
    path = farm.lanes[result["lane_account"]].duckdb_path
    with paper_farm.open_bounded_duckdb(path, read_only=True) as db:
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [expected_row]


@pytest.mark.parametrize(
    ("reconcile_meta", "expected_row"),
    [
        (None, (None, None)),
        (
            {"scan_id": "queued-scan", "dossier_hypothesis_id": "queued-hyp"},
            ("queued-hyp", "queued-scan"),
        ),
    ],
)
def test_pending_reverse_never_borrows_refreshed_manifest_lineage(
    tmp_path: Path,
    reconcile_meta: dict[str, Any] | None,
    expected_row: tuple[str | None, str | None],
) -> None:
    from alpaca.data.enums import DataFeed

    farm = _farm(tmp_path)
    lane = next(iter(farm.lanes.values()))
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "entries": [
                    MOVER_ADMISSION_EVIDENCE
                    | {
                        "symbol": "AMD",
                        "last_price": 100.0,
                        "session_move_pct": 5.0,
                        "scan_id": "refreshed-scan",
                        "dossier_hypothesis_id": "refreshed-long-hyp",
                    }
                ],
                "scan_id": "refreshed-scan",
                "dossier": {
                    "scan_id": "refreshed-scan",
                    "hypothesis_id": "refreshed-long-hyp",
                },
            }
        )
    )
    pending_rev = execution.PendingReverseCandidate(
        source_symbol="AMD",
        source_side="LONG",
        source_client_id="noesis-src-rev-001",
        reverse_symbol="AMD",
        reverse_side="SHORT",
        reverse_origin="FAST_SELL_PEAK_REVERSAL",
        fallback_inverse_symbol="SOXS",
        session="RTH",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("2.0"),
        trigger_px=Decimal("100.0"),
        armed_at_utc=_NOW.isoformat(),
        enqueued_at_utc=_NOW.isoformat(),
        preferred_account=lane.account,
        reconcile_reverse_decision=reconcile_meta,
    )
    pending_reverses = {"AMD": pending_rev}
    guards: dict[str, Any] = {}
    quote = SimpleNamespace(bid_price=100.0, ask_price=100.01, timestamp=_NOW)
    trade = SimpleNamespace(symbol="AMD", price=100.0, timestamp=_NOW)
    data = SimpleNamespace(get_stock_latest_quote=lambda _: {"AMD": quote})
    admitted, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=trade,
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards,
        pending_reverses=pending_reverses,
        reentry_cooldowns={},
        now_utc=_NOW,
        unprotected_shares_count=0,
    )
    assert admitted, reason
    with paper_farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [expected_row]


@pytest.mark.parametrize(("spread", "hold"), [(25, False), (26, True), (30, True), (35, True)])
@pytest.mark.parametrize("cached", [True, False])
def test_structural_spread_admission_matches_tickets_and_cards(
    spread: int, hold: bool, cached: bool
) -> None:
    row = MOVER_ADMISSION_EVIDENCE | {
        "symbol": "NVDA",
        "scan_id": "tv-scan",
        "side": "BUY",
        "last_price": 100,
        "session_move_pct": 4,
        "mtf_aligned_count": None,
        "spread_bps": spread,
        "decisive_confidence_score": 95,
    }
    if cached:
        row.update(
            decisive_setup_mode="MTF_CONFIDENT_MOVER_LONG",
            confidence_tier="DECISIVE_TIER_S",
            recommended_cash_alloc_pct=10,
            disarm_reasons=[],
        )
    paper = paper_farm.evaluate_mtf_decisive_entry(row, side="LONG", environment="PAPER")
    assert paper["admitted"] is True
    assert paper["disarm_reasons"] == (["WIDE_SPREAD"] if hold else [])
    doc = tickets.build_half_auto_tickets(
        {
            "entries": [row],
            "macro_regime": {"regime": 1},
            "scan_id": "tv-scan",
            "dossier_binding": {
                "symbol": "NVDA",
                "scan_id": "tv-scan",
                "hypothesis_id": "tv-dossier",
            },
        },
        now_utc=_NOW,
        venue="ALPACA",
    )
    ticket = doc["tickets"][0]
    card = tickets.build_tv_order_presets(doc)["symbol_order_cards"][0]
    for advice in (ticket, card):
        assert advice["hold"] is hold
        assert advice["suggested_qty"] == (0 if hold else 1)
        assert advice["order_eligible"] is False
        assert advice["disarm_reasons"] == paper["disarm_reasons"]
        if hold:
            assert advice["action_gate"] == "HOLD"
            assert advice["recommended_qty_25k"] == advice["recommended_qty_100k"] == 0
        else:
            assert advice["recommended_qty_25k"] > 0
    preset = bridge.validate_tv_alert_payload(ticket["tv_alert_preset"], venue="ALPACA")
    assert preset["momentum_trigger_reason"]["scan_id"] == "tv-scan"
    assert preset["momentum_trigger_reason"]["dossier_hypothesis_id"] == "tv-dossier"
    assert tickets._row_is_disarmed_or_wide_spread(row) is hold
    assert card["qty"] == 1 and card["live_execution_enabled"] is False


@pytest.mark.parametrize(
    ("evidence", "reason"),
    [
        ({}, "HOLD_SPARSE_EVIDENCE"),
        (MOVER_ADMISSION_EVIDENCE | {"mtf_aligned_count": 1}, "MTF_CONFLUENCE_WEAK"),
        (MOVER_ADMISSION_EVIDENCE | {"rvol": 1.2, "vol_buildup_ratio": 1}, "LOW_VOLUME_CONVICTION"),
        (MOVER_ADMISSION_EVIDENCE | {"disarm_reasons": ["DILUTION_RISK"]}, "DILUTION_RISK"),
    ],
)
def test_every_paper_disarm_holds_advice_and_blocks_staging(
    tmp_path: Path, evidence: dict[str, Any], reason: str
) -> None:
    row = {
        "symbol": "NVDA",
        "side": "BUY",
        "last_price": 100,
        "session_move_pct": 4,
        "rvol": 3,
        "extreme_mover_eligible": True,
        "bar_close_utc": _NOW.isoformat(),
        **evidence,
    }
    paper = paper_farm.evaluate_mtf_decisive_entry(row, side="LONG", environment="PAPER")
    assert not paper["admitted"] and reason in paper["disarm_reasons"]
    movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": _NOW.isoformat(),
        "entries": [row],
        "macro_regime": {"regime": 1},
    }
    path = tmp_path / "movers.json"
    path.write_text(scan_json(movers))
    doc = tickets.refresh_tickets_from_paths(
        movers_path=path, out_dir=tmp_path / "out", now_utc=_NOW, venue="ALPACA"
    )
    card = tickets.build_tv_order_presets(doc)["symbol_order_cards"][0]
    for advice in (doc["tickets"][0], card):
        assert reason in advice["disarm_reasons"]
        assert advice["hold"] is True and advice["action_gate"] == "HOLD"
        assert advice["suggested_qty"] == advice["recommended_qty_25k"] == 0
        assert advice["recommended_qty_100k"] == 0
    assert doc["staged_count"] == 0


def test_tv_spread_comparison_respects_decimal_float_trap() -> None:
    with localcontext() as ctx:
        ctx.traps[FloatOperation] = True
        assert not tickets._row_is_disarmed_or_wide_spread({"spread_bps": 25.0})
        assert tickets._row_is_disarmed_or_wide_spread({"spread_bps": 25.01})


@pytest.mark.parametrize("spread, hold", [(30, False), (120, False), (121, True)])
def test_stage_based_runner_exemption_survives_ticket_to_card(spread: int, hold: bool) -> None:
    row = {
        "symbol": "AMD",
        "stage": "EARLY_RUNNER_SCOUT",
        "last_price": 100,
        "session_move_pct": 1,
        "daily_change_pct": 5,
        "tod_rvol": 8,
        "dollar_volume": 5_000_000,
        "spread_bps": spread,
        "decisive_confidence_score": 95,
        "extreme_mover_eligible": True,
    }
    paper = paper_farm.evaluate_mtf_decisive_entry(row, environment="PAPER")
    assert paper["admitted"] is not hold
    doc = tickets.build_half_auto_tickets({"entries": [row]}, now_utc=_NOW, venue="ALPACA")
    ticket = doc["tickets"][0]
    card = tickets.build_tv_order_presets(doc)["symbol_order_cards"][0]
    for advice in (ticket, card):
        assert advice["disarm_reasons"] == paper["disarm_reasons"]
        assert advice["hold"] is hold
        assert advice["suggested_qty"] == (0 if hold else 1)


@pytest.mark.parametrize("held", [{"hold": True}, {"action_gate": "HOLD"}])
def test_upstream_hold_cannot_be_rearmed_by_tv_routing(held: dict[str, Any]) -> None:
    row = MOVER_ADMISSION_EVIDENCE | {"symbol": "AMD", "last_price": 100, "session_move_pct": 4}
    doc = tickets.build_half_auto_tickets({"entries": [row | held]}, now_utc=_NOW, venue="ALPACA")
    ticket = doc["tickets"][0]
    assert ticket["action_gate"] == "HOLD" and ticket["suggested_qty"] == 0
    assert tickets._row_is_disarmed_or_wide_spread(row | held)


def test_lazy_tv_scoring_cannot_disarm_admitted_boundary() -> None:
    row = MOVER_ADMISSION_EVIDENCE | {
        "symbol": "NVDA",
        "last_price": 100,
        "spread_bps": 25,
        "first_hint_uv_ignition": True,
    }
    assert paper_farm.evaluate_mtf_decisive_entry(row, side="LONG", environment="PAPER")["admitted"]
    advice = tickets._resolve_row_decisive_metrics(
        row, entry_px=Decimal("100"), side="LONG", regime_int=0
    )
    assert advice["hold"] is False and advice["suggested_qty"] == 1
    assert advice["disarm_reasons"] == []


def test_runner_exemption_and_explicit_disarms_survive_tv_resolution() -> None:
    row = MOVER_ADMISSION_EVIDENCE | {
        "symbol": "AMD",
        "last_price": 100,
        "early_ignition_detected": True,
        "daily_change_pct": 5,
        "rvol": 10,
        "spread_bps": 30,
        "decisive_confidence_score": 95,
        "recommended_cash_alloc_pct": 10,
    }
    assert paper_farm.evaluate_mtf_decisive_entry(row, environment="PAPER")["admitted"]
    assert not tickets._row_is_disarmed_or_wide_spread(row)
    for reasons in ([], ["WIDE_SPREAD"]):
        advice = tickets._resolve_row_decisive_metrics(
            row | {"disarm_reasons": reasons}, entry_px=Decimal("100"), side="LONG", regime_int=1
        )
        assert advice["hold"] is bool(reasons)
        assert advice["suggested_qty"] == (0 if reasons else 1)
        assert advice["disarm_reasons"] == reasons


def test_preset_setup_rejects_direct_and_redirected_9p_before_side_effects_and_accepts_ext4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ninep_root = tmp_path / "mnt_z"
    ninep_root.mkdir()
    ext4_root = tmp_path / "ext4_home"
    ext4_root.mkdir()
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"22 1 8:16 / / rw - ext4 /dev/sdc rw\n"
        f"45 22 0:39 / {ninep_root.resolve()} rw - 9p drvfs rw\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TIER0_MOUNTINFO_PATH", str(mountinfo))

    # Failing control 1: direct non-existent 9p destination rejected before mkdir/prune/write.
    direct_out = ninep_root / "new_pack_direct"
    sentinel_staged = ext4_root / "staged_tv_presets.json"
    sentinel_body = json.dumps({"schema_version": "tier0.staged-tv-presets.v1", "presets": []})
    sentinel_staged.write_text(sentinel_body, encoding="utf-8")
    with pytest.raises(ValueError, match="non-native filesystem path"):
        tickets.run_preset_setup_automation(
            manifest_dir=ext4_root,
            out_dir=direct_out,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            now_utc=_PRESET_NOW,
            live_intake=False,
        )
    assert not direct_out.exists()
    assert sentinel_staged.read_text(encoding="utf-8") == sentinel_body

    # Failing control 2: symlink-redirected 9p destination rejected before mkdir/prune/write.
    redirect_out = ext4_root / "redirect_pack"
    redirect_target = ninep_root / "new_pack_redirect"
    redirect_out.symlink_to(redirect_target, target_is_directory=True)
    with pytest.raises(ValueError, match="non-native filesystem path"):
        tickets.run_preset_setup_automation(
            manifest_dir=ext4_root,
            out_dir=redirect_out,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            now_utc=_PRESET_NOW,
            live_intake=False,
        )
    assert not redirect_target.exists()
    assert sentinel_staged.read_text(encoding="utf-8") == sentinel_body

    # Passing control: native ext4 destination with genuine current receipt-backed universe.
    ext4_out = ext4_root / "tv_sota_pack"
    (ext4_root / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": _PRESET_NOW.isoformat(),
                "feed_sources": ["alpaca_sip"],
                "entries": [],
                "macro_regime": {"regime": 0},
            }
        ),
        encoding="utf-8",
    )
    movers_path = ext4_root / "live_whole_market_movers_manifest.json"
    valid: dict[str, Any] = dict(
        json.loads(movers_path.read_bytes()), status="AVAILABLE", ranked_count=0
    )
    for changes in (
        {"schema_version": "tier0.whole-market-movers.invalid"},
        {"status": "UNAVAILABLE"},
        {"status": None},
        {"available": False},
        {"ranked_count": 12},
        {"ranked_count": False},
        {"status": "FAILED", "entries": [{"symbol": "XYZ"}], "ranked_count": 1},
    ):
        movers_path.write_text(json.dumps(valid | changes))
        refused = tickets.run_preset_setup_automation(manifest_dir=ext4_root, now_utc=_PRESET_NOW)
        assert not refused["ok"] and not (ext4_out / "live_half_auto_tickets.json").exists(), (
            changes
        )
    # The scanner emits its feed and matching scan clock instead of a success status.
    valid.pop("status")
    movers_path.write_text(json.dumps(valid))
    assert not tickets.run_preset_setup_automation(manifest_dir=ext4_root, now_utc=_PRESET_NOW)[
        "ok"
    ]
    valid.update(
        market_data_feed="sip",
        scan_code_digest="a" * 64,
        scan_clock_evidence={
            "scan_code_digest": "a" * 64,
            "generated_at_utc": valid["generated_at_utc"],
        },
    )
    movers_path.write_text(json.dumps(valid))
    ok_res = tickets.run_preset_setup_automation(
        manifest_dir=ext4_root,
        out_dir=ext4_out,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=_PRESET_NOW,
        live_intake=False,
    )
    assert ok_res["ok"] is True
    assert ok_res["refreshed"] is True
    assert ok_res["input_status"] == "VALID_EMPTY_UNIVERSE"
    assert ext4_out.is_dir()


@pytest.mark.parametrize(
    ("case", "expected_status"),
    [
        ("missing", "UNAVAILABLE_MOVERS_MISSING"),
        ("stale", "STALE_MOVERS_TIMESTAMP"),
        ("future", "FUTURE_MOVERS_TIMESTAMP"),
        ("mismatched", "MISMATCHED_BUNDLE_SCAN_ID"),
    ],
)
def test_preset_setup_distinguishes_bad_inputs_from_receipt_backed_empty_universe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, expected_status: str
) -> None:
    import sys

    manifest_dir = tmp_path / "manifests"
    out_dir = manifest_dir / "tv_sota_pack"
    manifest_dir.mkdir(parents=True)
    if case == "stale":
        (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.whole-market-movers.v2",
                    "generated_at_utc": (_PRESET_NOW - timedelta(hours=2)).isoformat(),
                    "entries": [],
                }
            ),
            encoding="utf-8",
        )
    elif case == "future":
        (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.whole-market-movers.v2",
                    "generated_at_utc": (_PRESET_NOW + timedelta(minutes=5)).isoformat(),
                    "entries": [],
                }
            ),
            encoding="utf-8",
        )
    elif case == "mismatched":
        (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.whole-market-movers.v2",
                    "generated_at_utc": _PRESET_NOW.isoformat(),
                    "scan_id": "scan-A",
                    "entries": [],
                }
            ),
            encoding="utf-8",
        )
        (manifest_dir / "live_lane_order_preset_bundle.json").write_text(
            json.dumps({"scan_id": "scan-B", "top_potential_symbols": []}),
            encoding="utf-8",
        )

    bad = tickets.run_preset_setup_automation(
        manifest_dir=manifest_dir,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=_PRESET_NOW,
        live_intake=False,
    )
    assert bad["ok"] is False
    assert bad["prune_ok"] is True
    assert bad["refreshed"] is False
    assert bad["input_status"] == expected_status
    assert bad["refresh_status"] == f"PRUNE_ONLY_{expected_status}"

    # Verify CLI --preset-setup also fails closed (exit 1) on unavailable/stale/mismatched input.
    if case == "missing":
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "tickets.py",
                "--manifest-dir",
                str(manifest_dir),
                "--out-dir",
                str(out_dir),
                "--venue",
                "ALPACA",
                "--venue-profile",
                "ALPACA_PAPER_1000",
                "--preset-setup",
            ],
        )
        with pytest.raises(SystemExit) as exc_info:
            tickets.main()
        assert exc_info.value.code == 1

    # Passing control: genuine current receipt-backed empty universe succeeds with ok=True.
    bundle_file = manifest_dir / "live_lane_order_preset_bundle.json"
    if bundle_file.exists():
        bundle_file.unlink()
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": _PRESET_NOW.isoformat(),
                "scan_id": "scan-empty-ok",
                "feed_sources": ["alpaca_sip"],
                "entries": [],
                "macro_regime": {"regime": 0},
            }
        ),
        encoding="utf-8",
    )
    path = manifest_dir / "live_whole_market_movers_manifest.json"
    valid = dict(json.loads(path.read_bytes()), status="AVAILABLE", ranked_count=0)
    path.write_text(json.dumps(valid))
    original = tickets._publish_tickets

    def replace_before_refresh(inputs: tuple[bytes, bytes | None], **kwargs: Any) -> dict[str, Any]:
        path.write_text(json.dumps(dict(valid, generated_at_utc="2026-01-01T00:00:00Z")))
        return original(inputs, **kwargs)

    monkeypatch.setattr(tickets, "_publish_tickets", replace_before_refresh)
    good = tickets.run_preset_setup_automation(
        manifest_dir=manifest_dir,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=_PRESET_NOW,
        live_intake=False,
    )
    assert good["ok"] is True
    published = json.loads((out_dir / "live_half_auto_tickets.json").read_bytes())
    assert published["movers_generated_at_utc"] == valid["generated_at_utc"]
    assert good["refreshed"] is True
    assert good["input_status"] == "VALID_EMPTY_UNIVERSE"
    assert good["refresh_status"] == "REFRESHED_EMPTY_UNIVERSE"
    assert good["tickets_count"] == 0


@pytest.mark.parametrize(
    ("evidence", "expect_staged"),
    [
        ({}, False),
        (MOVER_ADMISSION_EVIDENCE | {"mtf_aligned_count": 1}, False),
        (MOVER_ADMISSION_EVIDENCE | {"rvol": 1.2, "vol_buildup_ratio": 1}, False),
        (MOVER_ADMISSION_EVIDENCE | {"disarm_reasons": ["DILUTION_RISK"]}, False),
        (MOVER_ADMISSION_EVIDENCE, True),
    ],
)
def test_preset_setup_cli_blocks_held_low_evidence_rows_and_admits_control(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    evidence: dict[str, Any],
    expect_staged: bool,
) -> None:
    import sys

    manifest_dir = tmp_path / "manifests"
    out_dir = manifest_dir / "tv_sota_pack"
    manifest_dir.mkdir(parents=True)
    bar_close = _PRESET_NOW
    row = {
        "symbol": "NVDA",
        "side": "BUY",
        "last_price": 100.0,
        "spread_bps": 4.0,
        "natr_pct": 0.015,
        "session_move_pct": 4.0,
        "rvol": 3.0,
        "extreme_mover_eligible": True,
        "bar_close_utc": bar_close.isoformat(),
        **evidence,
    }
    entries = [row]
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": _PRESET_NOW.isoformat(),
                "status": "AVAILABLE",
                "ranked_count": len(entries),
                "feed_sources": ["alpaca_sip"],
                "entries": entries,
                "macro_regime": {"regime": 1},
            }
        ),
        encoding="utf-8",
    )
    orig_run = tickets.run_preset_setup_automation
    monkeypatch.setattr(
        tickets,
        "run_preset_setup_automation",
        lambda **kw: orig_run(**kw, now_utc=_PRESET_NOW, live_intake=False),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tickets.py",
            "--manifest-dir",
            str(manifest_dir),
            "--out-dir",
            str(out_dir),
            "--venue",
            "ALPACA",
            "--venue-profile",
            "ALPACA_PAPER_1000",
            "--max-stage",
            "1",
            "--preset-setup",
        ],
    )
    tickets.main()
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["paper_only"] is True
    assert cli_out["live_execution_enabled"] is False

    tv_staged_path = out_dir / "staged_tv_presets.json"
    tv_staged = (
        json.loads(tv_staged_path.read_text(encoding="utf-8"))
        if tv_staged_path.is_file()
        else {"presets": []}
    )
    scan_staged = json.loads((out_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    tv_syms = [p["symbol"] for p in tv_staged.get("presets") or ()]
    scan_syms = [p["symbol"] for p in scan_staged.get("presets") or ()]
    if expect_staged:
        assert tv_syms == ["NVDA"]
        assert scan_syms == ["NVDA"]
    else:
        assert tv_syms == []
        assert scan_syms == []


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize(
    ("preset_hyp", "expected_hyp"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("wrong-hyp", None),
        ("exact-hyp", "exact-hyp"),
    ],
)
def test_confirmed_tv_preset_exact_match_hypothesis_on_both_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    preset_hyp: str | None,
    expected_hyp: str | None,
) -> None:
    from unittest import mock

    farm_dir = tmp_path / "farm"
    farm_dir.mkdir(parents=True)
    farm = _farm(farm_dir)
    mover = MOVER_ADMISSION_EVIDENCE | {
        "symbol": "NVDA",
        "side": "BUY",
        "last_price": 100.0,
        "session_move_pct": 4.0,
        "rvol": 3.0,
        "extreme_mover_eligible": True,
        "bar_close_utc": _NOW.isoformat(),
        "scan_id": "exact-scan",
        "dossier_hypothesis_id": "exact-hyp",
    }
    doc = {
        "entries": [mover],
        "macro_regime": {"regime": 1},
        "scan_id": "exact-scan",
        "dossier_hypothesis_id": "exact-hyp",
    }
    ticket = tickets.build_half_auto_tickets(doc, now_utc=_NOW, venue="ALPACA")["tickets"][0]
    reason = dict(ticket["tv_alert_preset"]["momentum_trigger_reason"])
    reason["scan_id"] = "exact-scan"
    if preset_hyp is None:
        reason.pop("dossier_hypothesis_id", None)
    else:
        reason["dossier_hypothesis_id"] = preset_hyp
    preset_payload = dict(ticket["tv_alert_preset"])
    preset_payload["momentum_trigger_reason"] = reason

    # Direct helper check matches both confirmed execution paths.
    direct = paper_farm._verified_preset_lineage(reason, mover)
    assert direct.get("scan_id") == "exact-scan"
    assert direct.get("dossier_hypothesis_id") == expected_hyp

    shared_dir = tmp_path / "shared"
    live_dir = tmp_path / "live"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    staged = bridge.stage_tv_alert_preset(
        preset_payload,
        origin=bridge.PresetOrigin.SCAN,
        now_utc=_NOW,
        staged_path=shared_dir / "staged_tv_presets.json",
        watchlist_path=shared_dir / "missing.json",
        venue="ALPACA",
    )
    (shared_dir / "live_whole_market_movers_manifest.json").write_text(json.dumps(doc))
    (live_dir / "live_whole_market_movers_manifest.json").write_text(json.dumps(doc))

    quote = SimpleNamespace(bid_price=100.0, ask_price=100.01, timestamp=_NOW)
    data = SimpleNamespace(get_stock_latest_quote=lambda _: {"NVDA": quote})
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=data))

    if live:
        sim = tiers._live_sim(session="RTH")
        sim.set_price("NVDA", "100")
        farm, _ = tiers._live_farm(live_dir, sim)
        live_staged = dict(staged)
        live_staged["venue_profile"] = execution.engine.LIVE_TIERED_VENUE_ID
        with (
            mock.patch.object(
                execution,
                "_load_staged_tv_preset",
                return_value=(live_staged, shared_dir / "staged_tv_presets.json"),
            ),
            mock.patch.object(execution.runner, "verify_live_environment", return_value=False),
            mock.patch.object(execution, "cost_calibration_allows_entry", return_value=True),
        ):
            result = execution.submit_confirmed_tv_preset_live(
                shared_dir,
                live_manifest_dir=live_dir,
                alert_id=staged["alert_id"],
                qty=1,
                now_utc=_NOW,
                dry_run=False,
                farm=farm,
                data_client=data,
                expected_preset_sha256=execution._preset_sha256(live_staged),
                price_limit=Decimal("101"),
            )
    else:
        result = execution.submit_confirmed_tv_preset_paper(
            shared_dir, alert_id=staged["alert_id"], now_utc=_NOW
        )
    assert result["submitted"]
    db_path = farm.lanes[result["lane_account"]].duckdb_path
    with paper_farm.open_bounded_duckdb(db_path, read_only=True) as db:
        assert db.execute(
            "SELECT dossier_hypothesis_id, scan_id FROM paper_entry_decisions"
        ).fetchall() == [(expected_hyp, "exact-scan")]


def test_risk_kernel_unchanged() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == _RISK_SHA
