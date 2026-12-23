"""Offline Paper Farm admission, reversal lineage and resting-entry regressions."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.models import Order
from tests import test_execution_auto_reverse_reentry as reversals
from tests import test_live_tiers as tiers
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim, _api_error

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_NOW = datetime(2026, 10, 15, 15, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("evidence", "score", "reason"),
    [
        (
            {
                "rvol": 1.4,
                "vol_buildup_ratio": 1.4,
                "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
            },
            65,
            "LOW_VOLUME_CONVICTION",
        ),
        (
            {"first_hint_uv_ignition": True, "negative_prewall_edge": True},
            80,
            "NEGATIVE_PREWALL_EDGE",
        ),
        (
            {"mtf_aligned_count": None, "spread_bps": 30, "decisive_confidence_score": 95},
            95,
            "WIDE_SPREAD",
        ),
        ({"mtf_aligned_count": None, "decisive_confidence_score": 65}, 65, None),
        (
            {"first_hint_uv_ignition": True, "negative_prewall_edge": True, "daily_change_pct": 2},
            78,
            None,
        ),
    ],
)
def test_decisive_admission_requires_clear_structural_checks(
    evidence: dict[str, Any],
    score: int,
    reason: str | None,
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    from tests.test_item785_paper_farm_routing import _make_farm

    base = MOVER_ADMISSION_EVIDENCE | {
        "symbol": "NVDA",
        "last_price": 100,
        "side": "BUY",
        "natr_pct": 0.015,
    }
    cases = [(evidence, [reason] if reason else [], True)]
    if reason == "WIDE_SPREAD":
        weak = {
            "mtf_aligned_count": 1,
            "first_hint_uv_ignition": True,
            "hidden_volume_ratio": 2,
            "positive_prewall_edge": True,
        }
        cases.extend(
            [
                (weak, ["MTF_CONFLUENCE_WEAK"], True),
                (
                    evidence | {"spread_bps": 35, "negative_prewall_edge": True},
                    ["WIDE_SPREAD", "NEGATIVE_PREWALL_EDGE"],
                    True,
                ),
                (
                    evidence | {"adverse_selection_watch": True},
                    ["WIDE_SPREAD", "ADVERSE_SELECTION_NO_TRIGGER"],
                    True,  # Item 862: PAPER records the watch, LIVE and SIM refuse.
                ),
                (evidence | {"spread_bps": 35.01}, ["WIDE_SPREAD"], False),
                (
                    evidence | {"decisive_confidence_score": 64},
                    ["WIDE_SPREAD", "SCORE_BELOW_65"],
                    False,
                ),
                (evidence | {"disarm_reasons": ["WIDE_SPREAD"]}, ["WIDE_SPREAD"], False),
            ]
        )
    for i, (inputs, reasons, admitted) in enumerate(cases):
        with subtests.test(inputs=inputs):
            row = base | inputs
            for environment in ("LIVE", "SIM", "PAPER"):
                decision = pf.evaluate_mtf_decisive_entry(row, side="LONG", environment=environment)
                if not i:
                    assert decision["decisive_confidence_score"] == score
                assert decision["disarm_reasons"] == reasons
                assert decision["admitted"] is (
                    admitted and (environment == "PAPER" or not reasons)
                )
                if not decision["admitted"]:
                    assert (
                        decision["decisive_setup_mode"]
                        == decision["confidence_tier"]
                        == "DISARMED_FALSE_ALARM"
                    )
            coordinator, _ = _make_farm(tmp_path / str(i))
            plan = coordinator.route_situations(row, {"NVDA": row}, macro_regime=1, session="RTH")
            if not admitted:
                assert plan is None
                continue
            assert isinstance(plan, pf.PaperLaneEntryPlan)
            assert plan.decisive_confidence_score == decision["decisive_confidence_score"]
            tags = [w for w in plan.decisive_warnings if w.startswith(pf.ADVERSE_WATCH_OBSERVED)]
            assert len(tags) == ("ADVERSE_SELECTION_NO_TRIGGER" in reasons)
            assert plan.model_dump(mode="json").get("decisive_warnings", []) == reasons + tags
            if reasons:
                lane = coordinator.lanes[plan.account]
                assert lane.submit_guarded_entry(
                    symbol="NVDA",
                    side="LONG",
                    ref_price=plan.ref_price,
                    natr_pct=plan.natr_pct,
                    session="RTH",
                    origin=plan.origin,
                    entry_plan=plan,
                )
                with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
                    assert db.execute(
                        "SELECT strategy_assignment FROM paper_entry_decisions"
                    ).fetchall() == [(plan.model_dump_json(),)]


@pytest.mark.parametrize(
    ("short_close", "long_count", "expected_origin"),
    [
        (_NOW - timedelta(days=20), 2, None),
        (_NOW.replace(hour=3, minute=59), 0, "TREND_ALIGNED_LONG"),  # 23:59 NY yesterday
        (_NOW.replace(hour=4), 0, "TREND_ALIGNED_LONG_AUTO_REVERSE"),  # midnight NY
        (_NOW + timedelta(minutes=10), 2, None),
        (_NOW - timedelta(hours=2), 1, None),  # superseded by a more recent long
        (_NOW - timedelta(minutes=10), 1, "TREND_ALIGNED_LONG_AUTO_REVERSE"),
    ],
)
def test_only_current_ny_session_reversal_can_waive_third_entry_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    short_close: datetime,
    long_count: int,
    expected_origin: str | None,
) -> None:
    reversals._anchor_execution_clock(monkeypatch, _NOW)
    monkeypatch.setattr(tiers, "datetime", ex.datetime)

    def seed_history(lane: pf.AlpacaPaperLane, symbol: str, side: str) -> None:
        closes = [(side, short_close)]
        closes.extend(("LONG", _NOW - timedelta(minutes=30 + 15 * i)) for i in range(long_count))
        with pf.open_bounded_duckdb(lane.duckdb_path) as db:
            pf._ensure_entry_decisions_table(db)
            for i, (direction, closed) in enumerate(closes):
                db.execute(
                    "INSERT INTO paper_entry_decisions "
                    "(client_order_id, symbol, side, decided_at, closed_at) VALUES (?, ?, ?, ?, ?)",
                    [f"earlier-{i}", symbol, direction, closed - timedelta(minutes=5), closed],
                )

    monkeypatch.setattr(tiers, "_seed_closed_round_trip", seed_history)
    paper = tiers._drive_paper_supervisor(tmp_path, reverse_candidate=True)
    assert paper.status["entry_fault"] is False
    assert paper.status["tick_admission_skips"].get("H130_SAME_SESSION_FIRE_CAP", 0) == (
        1 if expected_origin is None else 0
    )
    assert paper.entry_origins == ([expected_origin] if expected_origin else [])
    assert tiers._entry_submits(paper.sims, paper.symbol) == (["ok"] if expected_origin else [])


def _resting_entry(
    tmp_path: Path, initial: Decimal = Decimal("100.05")
) -> tuple[FaultInjectingAlpacaSim, ex.PendingEntryRepeg]:
    sims = tiers._paper_sims()
    sim = sims["ALPACA_PA1"] = FaultInjectingAlpacaSim(session="RTH", start=_NOW, auto_fill=False)
    sim.set_price("NVDA", "100.20")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes["ALPACA_PA1"]
    order = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.05"),
        session="RTH",
        client_order_id="noesis-ttl",
        entry_limit_override=initial,
    )
    assert order and Decimal(str(order["limit_price"])) == initial
    return sim, ex.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        session="RTH",
        client_order_id="noesis-ttl",
        broker_order_id=order["broker_order_id"],
        initial_limit_price=initial,
        current_limit_price=initial,
        hard_limit_price=Decimal("100.10"),
        qty=order["qty"],
        max_repegs=1,
        cadence_secs=ex.PAPER_PRIORITY_FAST_FILL_REPEG_SECS,
        last_repeg_mono=10.0,
        submitted_mono=10.0,
        ttl_secs=ex.PAPER_PRIORITY_FAST_FILL_TTL_SECS,
        is_priority_fast_fill=True,
    )


def _poll(tracker: ex.PendingEntryRepeg, elapsed: float) -> str:
    return ex.reconcile_pending_entry_repeg(
        tracker, data=None, feed=DataFeed.SIP, now_mono=10.0 + elapsed
    )


@pytest.mark.parametrize(
    ("fill", "outcome"),
    [("none", "TTL_CANCELED_UNFILLED"), ("partial", "TTL_CANCELED_PARTIAL"), ("full", "FILLED")],
)
def test_final_repeg_keeps_original_deadline_and_collar(
    tmp_path: Path, fill: str, outcome: str
) -> None:
    sim, tracker = _resting_entry(tmp_path)
    original = tracker.broker_order_id
    assert _poll(tracker, 1.4) == "CADENCE_WAIT"
    assert _poll(tracker, 1.6) == "REPEGGED"
    sim.complete_replace()
    successor = tracker.broker_order_id
    assert successor != original
    assert Decimal(str(sim.inspect_order(successor).limit_price)) == Decimal("100.10")
    assert tracker.hard_limit_price == tracker.current_limit_price == Decimal("100.10")
    assert not tracker.completed
    if fill == "full":
        sim.fill(successor)
        assert _poll(tracker, 2.0) == outcome
    else:
        if fill == "partial":
            sim.fill_partial(successor, 1)
        assert _poll(tracker, 3.99) == "MAX_REPEGS_REACHED"
        assert not tracker.completed
        assert _poll(tracker, 4.0) == outcome
    assert tracker.completed and _poll(tracker, 5.0) == "COMPLETED"
    assert sim.inspect_order(successor).status.value == ("filled" if fill == "full" else "canceled")
    assert len(sim.calls("replace_order_by_id")) == 1
    assert len(sim.calls("cancel_order_by_id")) == (0 if fill == "full" else 1)


def test_unchanged_final_price_does_not_waive_ttl(tmp_path: Path) -> None:
    sim, tracker = _resting_entry(tmp_path, Decimal("100.10"))
    assert _poll(tracker, 1.6) == "NOOP_UNCHANGED"
    assert not tracker.completed and not sim.calls("replace_order_by_id")
    sim.defer_cancels()
    assert _poll(tracker, 4.0) == "CANCEL_PENDING"
    assert not tracker.completed
    sim.complete_cancel()
    assert _poll(tracker, 5.0) == "TTL_CANCELED_UNFILLED"
    assert tracker.completed
    assert sim.inspect_order(tracker.broker_order_id).status.value == "canceled"

    broker, missing = _resting_entry(tmp_path / "missing")
    with mock.patch.object(broker, "get_order_by_id", side_effect=_api_error(404, "missing")):
        assert _poll(missing, 5) == "CANCEL_OUTCOME_UNKNOWN"
        broker.external_cancel(missing.broker_order_id)
        assert _poll(missing, 40) == "CANCEL_OUTCOME_UNKNOWN"
        for clock, method, result in (
            (
                70,
                "get_orders",
                [SimpleNamespace(id="other", client_order_id=missing.client_order_id)],
            ),
            (101, "get_all_positions", [SimpleNamespace(symbol="NVDA", qty="NaN")]),
        ):
            with mock.patch.object(broker, method, return_value=result):
                assert _poll(missing, clock) == "CANCEL_OUTCOME_UNKNOWN"
            assert _poll(missing, clock + 1) == "CANCEL_OUTCOME_UNKNOWN"
        # Even if the other half of the read fails, observed shares restart the wait.
        with (
            mock.patch.object(
                broker, "get_all_positions", return_value=[SimpleNamespace(symbol="NVDA", qty="-1")]
            ),
            mock.patch.object(broker, "get_orders", side_effect=OSError),
        ):
            assert _poll(missing, 132) == "CANCEL_OUTCOME_UNKNOWN"
        assert _poll(missing, 133) == "CANCEL_OUTCOME_UNKNOWN"
        for elapsed in range(135, 163, 2):
            if elapsed % 10 == 3:
                with mock.patch.object(
                    broker, "get_all_positions", side_effect=_api_error(500, "fault")
                ):
                    assert _poll(missing, elapsed) == "CANCEL_OUTCOME_UNKNOWN"
            else:
                assert _poll(missing, elapsed) == "CANCEL_OUTCOME_UNKNOWN"
        assert _poll(missing, 162.9) == "CANCEL_OUTCOME_UNKNOWN"
        with mock.patch.object(broker, "get_orders", return_value=None):
            assert _poll(missing, 163) == "CANCEL_OUTCOME_UNKNOWN"
        assert not missing.completed
        assert _poll(missing, 163) == "TTL_CONFIRMED_FLAT"
        assert missing.completed

    # A terminal order can lack a usable fill quantity on every poll.
    payload = broker.inspect_order(missing.broker_order_id).model_dump()
    live_broker = tiers._live_sim(start=_NOW)
    live = replace(
        missing, lane=tiers._live_lane(tmp_path / "live", live_broker), qty=1, completed=False
    )
    for status, qty in (("canceled", None), ("expired", None), ("filled", "0")):
        terminal = Order.model_validate({**payload, "status": status, "filled_qty": qty})
        waiting = replace(missing, completed=False, flat_since_mono=None)
        with mock.patch.object(broker, "get_order_by_id", return_value=terminal):
            assert _poll(waiting, 5) == "CANCEL_OUTCOME_UNKNOWN"
            assert _poll(waiting, 34.9) == "CANCEL_OUTCOME_UNKNOWN"
            assert _poll(waiting, 35) == "TTL_CONFIRMED_FLAT"
            assert waiting.completed
        with (
            mock.patch.object(ex, "is_live_micro_1share_enabled", return_value=True),
            mock.patch.object(live_broker, "get_order_by_id", return_value=terminal),
            mock.patch.object(live_broker, "get_all_positions") as positions,
        ):
            assert _poll(replace(live), 5) == ("FILLED" if status == "filled" else "TERMINAL")
            positions.assert_not_called()
    with (
        mock.patch.object(ex, "is_live_micro_1share_enabled", return_value=True),
        mock.patch.object(live_broker, "get_order_by_id", side_effect=_api_error(404, "missing")),
        mock.patch.object(live_broker, "get_all_positions") as positions,
    ):
        assert _poll(live, 5) == "ORDER_MISSING"
        positions.assert_not_called()

    broker, held = _resting_entry(tmp_path / "held")
    guard = ex.Guard(
        lane=held.lane,
        client_id=held.entry_client_id,
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=broker.inspect_order(held.broker_order_id),
    )
    broker.external_cancel(held.broker_order_id)
    broker.open_position("NVDA", 2, "100.00")
    with mock.patch.object(broker, "get_order_by_id", return_value=SimpleNamespace(id="other")):
        assert (
            ex.reconcile_pending_entry_repeg(
                held,
                guard=guard,
                data=None,
                feed=DataFeed.SIP,
                now_mono=15,
                now_utc=broker.now,
            )
            == "CANCEL_OUTCOME_UNKNOWN"
        )
    assert not held.completed and tiers._stop_cover_qty(broker, "NVDA") == 2

    for fill in ("partial", "full"):
        broker, pending = _resting_entry(tmp_path / fill)
        broker.defer_cancels()
        assert _poll(pending, 4.0) == "CANCEL_PENDING"
        assert not pending.completed
        if fill == "partial":
            broker.fill_partial(pending.broker_order_id, 1)
            broker.complete_cancel()
            assert _poll(pending, 5.0) == "TTL_CANCELED_PARTIAL"
            assert pending.filled_qty == 1
        else:
            broker.fill(pending.broker_order_id)
            assert _poll(pending, 5.0) == "FILLED"
            assert pending.filled_qty == pending.qty
        assert pending.completed


def test_passive_steps_never_move_original_expiry(tmp_path: Path) -> None:
    sim, tracker = _resting_entry(tmp_path)
    tracker.is_priority_fast_fill = False
    tracker.max_repegs = 3
    tracker.cadence_secs = 1.0
    for elapsed in (1.0, 2.0, 3.0):
        assert _poll(tracker, elapsed) == "REPEGGED"
        sim.complete_replace()
        assert tracker.current_limit_price <= Decimal("100.10")
    assert _poll(tracker, 4.0) == "TTL_CANCELED_UNFILLED"
    assert sim.inspect_order(tracker.broker_order_id).status.value == "canceled"


def test_risk_kernel_unchanged() -> None:
    risk = Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "risk.py"
    assert hashlib.sha256(risk.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
