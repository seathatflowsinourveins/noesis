"""Wave 24 offline paper-decision lineage and TV structural-disarm parity regressions."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal, FloatOperation, localcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests import test_live_tiers as tiers
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim

from tier0_sota.live import execution, merit, paper_farm
from tier0_sota.live.scanner import ExtremeMoverScanner
from tier0_sota.tv import bridge, tickets

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_NOW = datetime(2026, 10, 14, 14, 0, tzinfo=UTC)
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
        "dossier_binding": {"scan_id": "scan-24", "hypothesis_id": "hyp-24"},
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
    assert paper_farm._decision_lineage(candidate, source) == expected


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
                "dossier_hypothesis_id": "  ",
                "dossier_binding": {"scan_id": "different", "hypothesis_id": "wrong"},
            }
        ],
    }
    rows = paper_farm._paper_scanner_rows(doc, {})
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
        ("refreshed_scan", "original", (None, "original")),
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
        "dossier": {"scan_id": "original", "hypothesis_id": "original-hyp"},
    }
    ticket = tickets.build_half_auto_tickets(doc, now_utc=_NOW, venue="ALPACA")["tickets"][0]
    reason = ticket["tv_alert_preset"]["momentum_trigger_reason"]
    assert reason.get("scan_id") == original_scan
    assert reason.get("dossier_hypothesis_id") == ("original-hyp" if original_scan else None)
    if scenario == "forged_hypothesis":
        reason["dossier_hypothesis_id"] = "forged-hyp"
    preset = bridge.stage_tv_alert_preset(
        ticket["tv_alert_preset"],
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
    assert paper["admitted"] is not hold
    assert paper["disarm_reasons"] == (["WIDE_SPREAD"] if hold else [])
    doc = tickets.build_half_auto_tickets(
        {
            "entries": [row],
            "macro_regime": {"regime": 1},
            "scan_id": "tv-scan",
            "dossier_hypothesis_id": "tv-dossier",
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
    path.write_text(json.dumps(movers))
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


def test_risk_kernel_unchanged() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == _RISK_SHA
