"""Item 665: parked fills clear inside the observe cycle; "not ours" only when true (PAPER).

A fill no decision owns is the engine's, a test script's or foreign (``_unowned_verdict``). A test
script's fill is a terminal counted row on both paths, a fully read foreign chain may be written
off, and the engine's order never is. The observe cycle's last rotated lane tries up to three
open parked rows under the lock it already holds. Offline broker stubs and temporary DuckDB only.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
from alpaca.common.exceptions import APIError
from alpaca.trading.enums import OrderGroupRole
from tests.test_item665_bug9_reconcile_resolver import (
    _GROUP_LEG_ROW,
    ADOPTED_CID,
    AUDIT,
    LANE,
    NOW,
    QUOTE_MID_PX,
    ROOT_CID,
    ROOT_UUID,
    _attempts,
    _candidate_lookups,
    _cursor_token,
    _db_fingerprint,
    _entries_with_own_legs,
    _fill,
    _group_leg,
    _http_error,
    _lane,
    _leg_uuid,
    _order,
    _order_lookups,
    _OwnedExitBroker,
    _PagedFillBroker,
    _parked,
    _parked_rows,
    _QuoteData,
    _seed_decision_rows,
    _seed_decisions,
    _seed_group_decisions,
    _seed_ledger_identity,
    _seed_parked,
    _tca_exec_ids,
    _tca_rows,
)

from tier0_sota.live import paper_farm, runner
from tier0_sota.live.scanner import ObserverCycle

TEST_CID = "noesis-e2e-w2-5f1c0ffee0a1"  # the bracket harness outside the repo
FLAT_CID = "adr0040-flat-0a1b2c3d4e5f"  # scripts/run_adr0040_real_order_e2e.py
TEST_GROUP = uuid.UUID("6f0e1d2c-0000-4000-8000-0000000000e2")  # that bracket's order group
UNKNOWN_UUID = "0a1b2c3d-0000-4000-8000-0000000009ff"  # an order the broker does not know
OTHER_CID = "noesis-7b310998-amd"  # a decision on another symbol


def _set_decision(db: Path, cid: str, **cols: Any) -> None:
    """Give the decisions table its lifecycle columns and set some of them on one row."""
    statements = {
        "status": "UPDATE paper_entry_decisions SET status = ? WHERE client_order_id = ?",
        "closed_at": "UPDATE paper_entry_decisions SET closed_at = ? WHERE client_order_id = ?",
        "decided_at": "UPDATE paper_entry_decisions SET decided_at = ? WHERE client_order_id = ?",
        "oto_group_id": (
            "UPDATE paper_entry_decisions SET oto_group_id = ? WHERE client_order_id = ?"
        ),
        "close_cause": (
            "UPDATE paper_entry_decisions SET close_cause = ? WHERE client_order_id = ?"
        ),
    }
    con = duckdb.connect(str(db))
    try:
        con.execute("ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS status VARCHAR")
        con.execute(
            "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS closed_at TIMESTAMPTZ"
        )
        con.execute(
            "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS oto_group_id VARCHAR"
        )
        con.execute(
            "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS close_cause VARCHAR"
        )
        for col, value in cols.items():
            con.execute(statements[col], [value, cid])
    finally:
        con.close()


def _row_groups(db: Path) -> dict[str, Any]:
    con = duckdb.connect(str(db))
    try:
        return dict(
            con.execute(
                "SELECT execution_id, order_group_id FROM paper_parked_fills ORDER BY execution_id"
            ).fetchall()
        )
    finally:
        con.close()


def _seed_test_group_row(db: Path, group: uuid.UUID) -> None:
    """An earlier test entry's terminal row, which registers its bracket's order group."""
    con = duckdb.connect(str(db))
    try:
        paper_farm.ensure_parked_fills_table(con)
        con.execute(
            "INSERT INTO paper_parked_fills (lane, execution_id, order_id, reason, parked_at_utc, "
            "resolved_at_utc, resolution_reason, order_group_id) VALUES "
            "(?, 'ex-te-0', 'ord-te-0', 'test_order_fill', ?, ?, 'test_order_fill', ?)",
            [LANE, NOW.isoformat(), NOW.isoformat(), str(group)],
        )
    finally:
        con.close()


def _adjudicate(lane: paper_farm.AlpacaPaperLane, tmp_path: Path, **kw: Any) -> dict[str, Any]:
    kw.setdefault("now_utc", NOW + timedelta(hours=1))
    return runner.adjudicate_parked_fills(
        lane, _QuoteData(), manifest_dir=tmp_path, audit_ref=AUDIT, lock_attempts=1, **kw
    )


def _outcomes(out: dict[str, Any]) -> list[tuple[str, str | None]]:
    return [(o["outcome"], o["detail"]) for o in out["outcomes"]]


def _stop(oid: str, cid: str, **kw: Any) -> SimpleNamespace:
    order = _order(oid, cid, side="sell", **kw)
    order.stop_price = Decimal("118.25")
    return order


# ---------------------------------------------------------------------------
# Observe path: a test script's fill is a terminal counted row
# ---------------------------------------------------------------------------


def test_adr0040_flat_sell_is_a_counted_test_row_and_a_later_foreign_fill_gets_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    flat = _order("ord-flat", FLAT_CID, side="sell")  # no replaces, no replaced_by, no group
    entry = _order(ROOT_UUID, ROOT_CID)
    entry.legs = []
    broker = _PagedFillBroker(
        {"ord-flat": flat, ROOT_UUID: entry},
        [_fill("ex-flat", "ord-flat", side="sell")],
        by_cid={ROOT_CID: entry},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    with caplog.at_level(logging.WARNING, logger="tier0_sota.live.runner"):
        assert runner.reconcile_fills(lane, _QuoteData()) == 0
    rows = _parked_rows(lane.duckdb_path)
    assert set(rows) == {"ex-flat"}
    row = rows["ex-flat"]
    assert (row["reason"], row["resolution_reason"], row["resolution_audit_ref"]) == (
        "test_order_fill",
        "test_order_fill",
        None,
    )
    assert row["resolved_at_utc"] is not None and row["resolved_at_utc"] == row["parked_at_utc"]
    assert row["details"] == {"root_cid": FLAT_CID, "client_order_id": FLAT_CID}
    assert (row["order_id"], row["side"], row["qty"], row["price"]) == ("ord-flat", "sell", 1, 120)
    assert _row_groups(lane.duckdb_path) == {"ex-flat": None}  # NULL, never ''
    assert _tca_exec_ids(lane.duckdb_path) == []
    # The fill's own order is the only lookup: no candidate parent is read for it.
    assert _order_lookups(broker) == [("get_order_by_id", "ord-flat")]
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_parked_fills_count"] == 0
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-flat" and cursor[1] is not None
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert [m for m in messages if "recorded test-order fill" in m] == [
        "Lane ALPACA_PA1 recorded test-order fill execution_id=ex-flat order_id=ord-flat: an "
        "order a test script placed outside the engine's ledger, so the fill is a terminal "
        "paper_parked_fills row (test_order_fill), counted and not a reconcile fault"
    ]
    assert not [m for m in messages if "404" in m or "gone" in m]
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["test_order_fills_count"] == 1 and status["reconcile_status"] == "OK"
    assert status["unattributable_fills_count"] == 0
    assert status["unresolved_parked_fills_count"] == 0

    # A later foreign fill without a group: the test row's NULL group matches nothing.
    # Updated for Item 1027 (B-1027w): the unrecognized foreign fill is now parked as an open
    # ``unrecognized_fill`` fault (never written to TCA and never misclassified as a test order),
    # while ``test_order_fills_count`` stays 1.
    broker.orders["ord-man"] = _order("ord-man", "manual-1")
    broker.fills.append(_fill("ex-man", "ord-man"))
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    rows_after = _parked_rows(lane.duckdb_path)
    assert set(rows_after) == {"ex-flat", "ex-man"}
    assert rows_after["ex-man"]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert rows_after["ex-man"]["resolved_at_utc"] is None
    assert _tca_exec_ids(lane.duckdb_path) == []
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=False)
    assert status["test_order_fills_count"] == 1 and status["reconcile_status"] == "FAILING"


def test_test_bracket_buy_on_a_symbol_with_five_short_decisions_costs_no_lookup(
    tmp_path: Path,
) -> None:
    # A BUY can exit a SHORT, so each SHORT decision's entry would be a candidate: five of them
    # fill the cap of six lookups and park the fill. Its test name settles it at no lookup.
    rows = [(f"noesis-2a200407-s{n}", "NVDA", "SHORT") for n in range(1, 6)]
    orders, by_cid = _entries_with_own_legs(rows)
    buy = _order("ord-w2", TEST_CID)
    broker = _OwnedExitBroker({**orders, "ord-w2": buy}, [_fill("ex-w2", "ord-w2")], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, rows, {})

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-w2"]
    assert (row["reason"], row["resolution_reason"]) == ("test_order_fill", "test_order_fill")
    assert row["resolved_at_utc"] is not None
    assert row["details"] == {"root_cid": TEST_CID, "client_order_id": TEST_CID}
    assert _candidate_lookups(broker) == []
    assert _order_lookups(broker) == [("get_order_by_id", "ord-w2")]
    assert _tca_exec_ids(lane.duckdb_path) == []
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_exit_context_capped"] == 0


@pytest.mark.parametrize("leg_pass", ["same_pass", "later_pass"])
def test_test_entry_then_its_take_profit_leg_are_two_terminal_rows(
    tmp_path: Path, leg_pass: str
) -> None:
    # The take-profit leg has a broker-assigned id and the bracket's group only: the group the
    # entry's test row registered makes it a test fill too, in the same pass or a later one.
    entry = _order("ord-te", TEST_CID)
    entry.group_id, entry.group_role = TEST_GROUP, OrderGroupRole.ENTRY
    tp_cid = "5d1e9a77-0000-4000-8000-0000000000e3"
    leg = _order("ord-tp", tp_cid, side="sell")
    leg.group_id, leg.group_role = TEST_GROUP, OrderGroupRole.TAKE_PROFIT
    owner = _order(ROOT_UUID, ROOT_CID)
    owner.legs = []
    fills = [_fill("ex-te", "ord-te"), _fill("ex-tp", "ord-tp", side="sell", price="121.00")]
    broker = _PagedFillBroker(
        {"ord-te": entry, "ord-tp": leg, ROOT_UUID: owner},
        fills if leg_pass == "same_pass" else fills[:1],  # noqa: S105
        by_cid={ROOT_CID: owner},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    if leg_pass == "later_pass":  # noqa: S105
        broker.fills.append(fills[1])
        assert runner.reconcile_fills(lane, _QuoteData()) == 0
    rows = _parked_rows(lane.duckdb_path)
    assert {eid: (r["reason"], r["resolution_reason"]) for eid, r in rows.items()} == {
        "ex-te": ("test_order_fill", "test_order_fill"),
        "ex-tp": ("test_order_fill", "test_order_fill"),
    }
    assert rows["ex-tp"]["details"] == {"root_cid": tp_cid, "client_order_id": tp_cid}
    assert _row_groups(lane.duckdb_path) == {"ex-te": str(TEST_GROUP), "ex-tp": str(TEST_GROUP)}
    assert _candidate_lookups(broker) == []  # the SELL leg never read the LONG entry
    assert _tca_exec_ids(lane.duckdb_path) == []
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["test_order_fills_count"] == 2 and status["reconcile_status"] == "OK"


def test_repriced_test_entry_without_a_decision_on_its_symbol_names_its_root(
    tmp_path: Path,
) -> None:
    root = _order("ord-r0", TEST_CID)
    root.replaced_by = "ord-r1"
    repl_cid = "3fa3ae17-0000-4000-8000-0000000000e4"  # broker-assigned on replace
    repl = _order("ord-r1", repl_cid, replaces="ord-r0")
    broker = _OwnedExitBroker(
        {"ord-r0": root, "ord-r1": repl}, [_fill("ex-r1", "ord-r1")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(OTHER_CID, "AMD", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-r1"]
    assert (row["reason"], row["resolution_reason"]) == ("test_order_fill", "test_order_fill")
    assert row["resolved_at_utc"] is not None
    assert row["details"] == {
        "root_cid": TEST_CID,
        "replaces": "ord-r0",
        "client_order_id": repl_cid,
    }
    # Its own order and its root: the chain is read, no candidate is.
    assert _order_lookups(broker) == [("get_order_by_id", "ord-r1"), ("get_order_by_id", "ord-r0")]
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True


# ---------------------------------------------------------------------------
# Never written off: the engine shows in the chain, by name, by decision or by time
# ---------------------------------------------------------------------------


def test_test_named_order_that_is_a_rejected_decision_stays_open(tmp_path: Path) -> None:
    # The test cid is a decision row (rejected, so not admitted): a decision of any status makes
    # it the engine's. Observe parks it open; the adjudicator leaves it parked.
    order = _order("ord-tr", TEST_CID)
    broker = _OwnedExitBroker({"ord-tr": order}, [_fill("ex-tr", "ord-tr")], by_cid={})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(
        lane.duckdb_path,
        [
            (TEST_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG"),
            (ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG"),
        ],
    )
    _set_decision(lane.duckdb_path, TEST_CID, status="rejected")

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-tr"]
    assert (row["reason"], row["resolved_at_utc"], row["resolution_reason"]) == (
        "replaced_chain_unproven",
        None,
        None,
    )
    assert _candidate_lookups(broker) == []
    out = _adjudicate(lane, tmp_path)
    assert _outcomes(out) == [("left_parked_engine_order", f"root_cid={TEST_CID}")]
    assert _parked(lane.duckdb_path)["ex-tr"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize("fill_on", ["test_root", "stop_link"])
def test_fill_on_either_link_of_a_test_chain_with_a_harness_stop_link_stays_open(
    tmp_path: Path, fill_on: str
) -> None:
    # A test stop re-priced into a harness ``stop-<uuid>-<8hex>`` order. On the observe path the
    # root's successor is not read, so the open decision on the symbol keeps it the engine's; the
    # adjudicator reads the successor and finds the engine's name.
    stop_cid = f"stop-{UNKNOWN_UUID}-1a2b3c4d"
    t0 = _stop("ord-t0", TEST_CID)
    t0.replaced_by = "ord-s1"
    s1 = _stop("ord-s1", stop_cid, replaces="ord-t0")
    oid = "ord-t0" if fill_on == "test_root" else "ord-s1"
    broker = _OwnedExitBroker(
        {"ord-t0": t0, "ord-s1": s1}, [_fill("ex-t", oid, side="sell")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-t"]
    assert (row["reason"], row["resolved_at_utc"]) == ("replaced_chain_unproven", None)
    out = _adjudicate(lane, tmp_path)
    assert _outcomes(out) == [("left_parked_engine_order", f"root_cid={TEST_CID}")]
    assert ("get_order_by_id", "ord-s1") in broker.calls
    assert _parked(lane.duckdb_path)["ex-t"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize("variant", ["owner_stop", "test_leg_in_group"])
@pytest.mark.parametrize("overlap", [True, False], ids=["adopted_open", "adopted_closed_before"])
def test_stop_replaced_without_a_cid_while_an_adopted_lifecycle_overlaps_is_the_engines(
    tmp_path: Path, variant: str, overlap: bool
) -> None:
    # An adopted guard ratchets any resting exit-side stop it finds (the owner's or a test's) and
    # the replacement S1 gets a broker id. While the adopted lifecycle overlaps the chain, S1 may
    # be the engine's own order: never written off. The control closes that lifecycle before S0.
    s0_cid = "7e57ab1e-0000-4000-8000-0000000000a6"  # broker-assigned
    s1_cid = "3fa3ae17-0000-4000-8000-0000000000a7"
    s0 = _stop("ord-s0", s0_cid)
    s0.replaced_by = "ord-s1"
    s1 = _stop("ord-s1", s1_cid, replaces="ord-s0")
    if variant == "test_leg_in_group":
        for node in (s0, s1):
            node.group_id, node.group_role = TEST_GROUP, OrderGroupRole.STOP_LOSS
    broker = _OwnedExitBroker(
        {"ord-s0": s0, "ord-s1": s1}, [_fill("ex-s1", "ord-s1", side="sell")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ADOPTED_CID, "NVDA", "LONG", "ADOPTED")])
    if variant == "test_leg_in_group":
        _seed_test_group_row(lane.duckdb_path, TEST_GROUP)
    if overlap:
        _set_decision(lane.duckdb_path, ADOPTED_CID, decided_at=NOW - timedelta(minutes=10))
    else:
        _set_decision(
            lane.duckdb_path,
            ADOPTED_CID,
            decided_at=NOW - timedelta(hours=2),
            closed_at=NOW - timedelta(hours=1),
        )

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-s1"]
    assert (row["reason"], row["resolved_at_utc"]) == ("replaced_chain_unproven", None)
    out = _adjudicate(lane, tmp_path)
    if overlap:
        assert _outcomes(out) == [("left_parked_engine_order", f"root_cid={s0_cid}")]
        assert _parked(lane.duckdb_path)["ex-s1"] == (None, None, None)
    elif variant == "owner_stop":
        assert _outcomes(out) == [("adjudicated_unowned", f"root_cid={s0_cid}")]
        assert _parked(lane.duckdb_path)["ex-s1"][1:] == ("adjudicated_unowned", AUDIT)
    else:
        assert _outcomes(out) == [("test_order_fill", f"root_cid={s0_cid}")]
        assert _parked(lane.duckdb_path)["ex-s1"][1:] == ("test_order_fill", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize("mark", ["test_named_root", "test_group", "no_test_mark"])
@pytest.mark.parametrize("clock", ["decided_1s_after_the_fill", "closed_1s_before_the_root"])
def test_a_host_clock_a_second_off_keeps_an_unnamed_replacement_the_engines(
    tmp_path: Path, mark: str, clock: str
) -> None:
    # Decision times are written from the host clock, order and fill times come from the broker.
    # S0 is a test stop (by name or by a test-registered group) or carries no test mark; an
    # adopted guard ratchets it and the replacement S1 gets a broker id. With the decision a
    # second outside the chain by the host clock, the allowance the candidate walk uses (60 s)
    # keeps S1 the engine's: never closed as a test row or as not ours, on either path.
    s0_cid = TEST_CID if mark == "test_named_root" else "7e57ab1e-0000-4000-8000-0000000000b6"
    s0 = _stop("ord-s0", s0_cid)
    s0.replaced_by = "ord-s1"
    s1 = _stop("ord-s1", "3fa3ae17-0000-4000-8000-0000000000b7", replaces="ord-s0")
    if mark == "test_group":
        for node in (s0, s1):
            node.group_id, node.group_role = TEST_GROUP, OrderGroupRole.STOP_LOSS
    broker = _OwnedExitBroker(
        {"ord-s0": s0, "ord-s1": s1}, [_fill("ex-s1", "ord-s1", side="sell")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ADOPTED_CID, "NVDA", "LONG", "ADOPTED")])
    if mark == "test_group":
        _seed_test_group_row(lane.duckdb_path, TEST_GROUP)
    if clock == "decided_1s_after_the_fill":  # the fill is at NOW
        _set_decision(lane.duckdb_path, ADOPTED_CID, decided_at=NOW + timedelta(seconds=1))
    else:
        _set_decision(
            lane.duckdb_path,
            ADOPTED_CID,
            decided_at=NOW - timedelta(hours=1),
            closed_at=s0.submitted_at - timedelta(seconds=1),
        )

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-s1"]
    assert (row["reason"], row["resolved_at_utc"], row["resolution_reason"]) == (
        "replaced_chain_unproven",
        None,
        None,
    )
    out = _adjudicate(lane, tmp_path)
    assert _outcomes(out) == [("left_parked_engine_order", f"root_cid={s0_cid}")]
    assert _parked(lane.duckdb_path)["ex-s1"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


# ---------------------------------------------------------------------------
# Adjudicator: a chain read to its root and head
# ---------------------------------------------------------------------------


def _foreign_chain() -> dict[str, SimpleNamespace]:
    """R0 -> R1 -> R2: a manual order re-priced twice, each replacement with a broker id."""
    r0 = _order("ord-r0", "manual-r0", side="sell")
    r1 = _order("ord-r1", "3fa3ae17-0000-4000-8000-0000000000f1", side="sell", replaces="ord-r0")
    r2 = _order("ord-r2", "3fa3ae17-0000-4000-8000-0000000000f2", side="sell", replaces="ord-r1")
    r0.replaced_by, r1.replaced_by = "ord-r1", "ord-r2"
    return {"ord-r0": r0, "ord-r1": r1, "ord-r2": r2}


def test_foreign_chain_read_to_root_and_head_is_written_off_naming_its_root(
    tmp_path: Path,
) -> None:
    broker = _OwnedExitBroker(_foreign_chain(), [_fill("ex-r1", "ord-r1", side="sell")], by_cid={})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(OTHER_CID, "AMD", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-r1", "ord-r1", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert _outcomes(out) == [("adjudicated_unowned", "root_cid=manual-r0")]
    assert _parked(lane.duckdb_path)["ex-r1"][1:] == ("adjudicated_unowned", AUDIT)
    # Read back to the root and forward to the head.
    assert _order_lookups(broker) == [
        ("get_order_by_id", "ord-r1"),
        ("get_order_by_id", "ord-r0"),
        ("get_order_by_id", "ord-r2"),
    ]
    assert _tca_exec_ids(lane.duckdb_path) == []


def test_stop_leg_whose_parent_lists_only_its_second_reprice_is_recorded(tmp_path: Path) -> None:
    # No group is stored, and the entry lists only L2: the leg L0 was re-priced to L1, then L2.
    # Uncapped, the fill's own chain is read to its head, so the entry owns the L0 fill.
    entry = _order(ROOT_UUID, ROOT_CID)
    entry.legs = [SimpleNamespace(id="ord-l2")]
    l0 = _stop("ord-l0", "5d1e9a77-0000-4000-8000-0000000003a0")
    l1 = _stop("ord-l1", "5d1e9a77-0000-4000-8000-0000000003a1", replaces="ord-l0")
    l2 = _stop("ord-l2", "5d1e9a77-0000-4000-8000-0000000003a2", replaces="ord-l1")
    l0.replaced_by, l1.replaced_by = "ord-l1", "ord-l2"
    broker = _OwnedExitBroker(
        {ROOT_UUID: entry, "ord-l0": l0, "ord-l1": l1, "ord-l2": l2},
        [_fill("ex-l0", "ord-l0", side="sell", price="117.25")],
        by_cid={ROOT_CID: entry},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _set_decision(lane.duckdb_path, ROOT_CID)  # the group column exists, the value is NULL
    _seed_parked(lane.duckdb_path, [("ex-l0", "ord-l0", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert _outcomes(out) == [("owned_recorded", None)]
    assert _tca_rows(lane.duckdb_path) == {"ex-l0": {"broker_order_id": "ord-l0", **_GROUP_LEG_ROW}}
    assert _GROUP_LEG_ROW["arrival_price"] == QUOTE_MID_PX
    assert _parked(lane.duckdb_path)["ex-l0"][1:] == ("owned_recorded", AUDIT)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("engine_named_middle_link", "left_parked_engine_order"),
        ("rejected_root_decision", "left_parked_engine_order"),
        ("group_of_a_decision", "left_parked_engine_order"),
        ("successor_404", "left_parked_replaced_unproven"),
    ],
)
def test_chains_that_are_not_foreign_or_not_fully_read_stay_parked(
    tmp_path: Path, case: str, expected: str
) -> None:
    # No decision on the fill's symbol unless the case adds one, so only the case's own
    # signal keeps the fill from being written off.
    orders = _foreign_chain()
    fill_oid = "ord-r1"
    decisions = [(OTHER_CID, "AMD", "LONG", "TREND_ALIGNED_LONG")]
    if case == "engine_named_middle_link":
        orders["ord-r1"].client_order_id = "noesis-5e1f00d0c0ffee"
        fill_oid = "ord-r2"
    elif case == "rejected_root_decision":
        orders["ord-r0"].client_order_id = "noesis-2a200407-rej"
        decisions.append(("noesis-2a200407-rej", "NVDA", "LONG", "TREND_ALIGNED_LONG"))
    elif case == "group_of_a_decision":
        for node in orders.values():
            node.group_id, node.group_role = TEST_GROUP, OrderGroupRole.STOP_LOSS
    else:
        del orders["ord-r2"]  # R1's successor is gone at the broker
    broker = _OwnedExitBroker(orders, [_fill("ex-x", fill_oid, side="sell")], by_cid={})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, decisions)
    if case == "rejected_root_decision":
        # Closed long before the chain: only its id ties the chain to the engine.
        _set_decision(
            lane.duckdb_path,
            "noesis-2a200407-rej",
            status="rejected",
            decided_at=NOW - timedelta(hours=3),
            closed_at=NOW - timedelta(hours=2),
        )
    elif case == "group_of_a_decision":
        _set_decision(lane.duckdb_path, OTHER_CID, oto_group_id=str(TEST_GROUP))
    _seed_parked(lane.duckdb_path, [("ex-x", fill_oid, NOW)])

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == [expected], out["outcomes"]
    assert out["adjudicated_unowned"] == 0 and out["test_order_fill"] == 0
    assert _parked(lane.duckdb_path)["ex-x"] == (None, None, None)
    assert _attempts(lane.duckdb_path)["ex-x"][1] == 1
    assert _tca_exec_ids(lane.duckdb_path) == []


def test_only_an_uncapped_read_of_the_whole_chain_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orders = _foreign_chain()
    broker = _OwnedExitBroker(orders, [], by_cid={})
    lane = _lane(tmp_path, broker)
    common: dict[str, Any] = {
        "max_lookups": None,
        "max_replaces_hops": None,
        "return_deferred_sentinel": True,
        "return_parent_404_sentinel": True,
    }
    decisions = {OTHER_CID: ("AMD", "LONG")}

    capped = runner.exit_context(
        lane, orders["ord-r1"], decisions, None, max_candidate_lookups=6, **common
    )
    assert isinstance(capped, runner._ExitContextReplacedChainUnproven)
    assert capped.complete is False
    # Under the cap the successor is the free hop: known by its id, not read.
    assert capped.chain_client_order_ids == ("manual-r0", orders["ord-r1"].client_order_id, None)
    assert ("get_order_by_id", "ord-r2") not in broker.calls

    uncapped = runner.exit_context(
        lane, orders["ord-r1"], decisions, None, max_candidate_lookups=None, **common
    )
    assert isinstance(uncapped, runner._ExitContextReplacedChainUnproven)
    assert uncapped.complete is True
    assert uncapped.chain_client_order_ids == tuple(
        orders[oid].client_order_id for oid in ("ord-r0", "ord-r1", "ord-r2")
    )
    assert uncapped.root_submitted_at == NOW - timedelta(seconds=5)

    # A LIVE lane, or a call without sentinels, answers as before: no chain is read.
    broker.calls.clear()
    assert runner.exit_context(lane, orders["ord-r1"], decisions, None) is None
    _as_live(monkeypatch)
    live = runner.exit_context(
        lane, orders["ord-r1"], decisions, None, max_candidate_lookups=None, **common
    )
    assert isinstance(live, runner._ExitContextReplacedChainUnproven)
    assert live.chain_client_order_ids == () and live.complete is False
    assert broker.calls == []


def test_own_chain_with_a_purged_candidate_reads_as_unproven_not_as_a_purge(
    tmp_path: Path,
) -> None:
    # P2-2: the decision's own order is gone (404), but the fill's own order is a re-price.
    prev = _stop("ord-prev", "9c0ffee0-0000-4000-8000-0000000000d9")
    order = _stop("ord-pf", "9c0ffee0-0000-4000-8000-0000000000d0", replaces="ord-prev")
    prev.replaced_by = "ord-pf"
    broker = _OwnedExitBroker(
        {"ord-prev": prev, "ord-pf": order}, [_fill("ex-pf", "ord-pf", side="sell")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-pf", "ord-pf", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert _outcomes(out) == [("left_parked_replaced_unproven", "replaces=ord-prev;replaced_by=")]
    assert ("get_order_by_client_id", ROOT_CID) in broker.calls  # the candidate did 404
    assert _parked(lane.duckdb_path)["ex-pf"] == (None, None, None)


def test_unchained_engine_named_add_stays_parked_and_a_manual_order_is_written_off(
    tmp_path: Path,
) -> None:
    # A pyramid add no decision owns yet is the engine's: never written off. A manual order on
    # the same symbol, outside any chain, is foreign and resolves as before.
    rows = [(cid, "NVDA", "LONG") for cid in (f"noesis-2a200407-g{n}" for n in range(1, 6))]
    orders, by_cid = _entries_with_own_legs(rows)
    add = _order("ord-pyr", "noesis-pyr-2a200407-1")
    manual = _order("ord-man", "manual-1")
    broker = _OwnedExitBroker(
        {**orders, "ord-pyr": add, "ord-man": manual},
        [_fill("ex-pyr", "ord-pyr"), _fill("ex-man", "ord-man")],
        by_cid=by_cid,
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, rows, {})
    _seed_parked(lane.duckdb_path, [("ex-pyr", "ord-pyr", NOW), ("ex-man", "ord-man", NOW)])

    out = _adjudicate(lane, tmp_path)
    by_eid = {o["execution_id"]: (o["outcome"], o["detail"]) for o in out["outcomes"]}
    assert by_eid == {
        "ex-pyr": ("left_parked_engine_order", "root_cid=noesis-pyr-2a200407-1"),
        "ex-man": ("adjudicated_unowned", None),
    }
    parked = _parked(lane.duckdb_path)
    assert parked["ex-pyr"] == (None, None, None)
    assert parked["ex-man"][1:] == ("adjudicated_unowned", AUDIT)
    assert _candidate_lookups(broker) == []  # a BUY cannot exit a LONG: no candidate either way


def test_adjudicator_resolves_a_parked_test_fill_and_stores_its_group(tmp_path: Path) -> None:
    # A test fill parked before this change (an open row without a group): resolved at no
    # candidate lookup, and its group then marks the bracket's other legs in the same run.
    entry = _order("ord-te", TEST_CID)
    entry.group_id, entry.group_role = TEST_GROUP, OrderGroupRole.ENTRY
    leg = _order("ord-tp", "5d1e9a77-0000-4000-8000-0000000000e3", side="sell")
    leg.group_id, leg.group_role = TEST_GROUP, OrderGroupRole.TAKE_PROFIT
    broker = _OwnedExitBroker(
        {"ord-te": entry, "ord-tp": leg},
        [_fill("ex-te", "ord-te"), _fill("ex-tp", "ord-tp", side="sell")],
        by_cid={},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(
        lane.duckdb_path, [("ex-te", "ord-te", NOW), ("ex-tp", "ord-tp", NOW + timedelta(1))]
    )

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["test_order_fill", "test_order_fill"]
    assert out["unresolved_parked_fills_remaining"] == 0
    assert _row_groups(lane.duckdb_path) == {"ex-te": str(TEST_GROUP), "ex-tp": str(TEST_GROUP)}
    assert _candidate_lookups(broker) == []
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as con:
        assert paper_farm.count_test_order_fills(con, LANE) == {"test_order_fill": 2}
        assert paper_farm.count_non_tca_resolved_parked_fills(con, LANE)["adjudicated_unowned"] == 0


def test_dry_run_on_a_ledger_without_either_group_column_writes_nothing(tmp_path: Path) -> None:
    flat = _order("ord-flat", FLAT_CID, side="sell")
    manual = _order("ord-man", "manual-1", symbol="AMD", side="sell")
    broker = _OwnedExitBroker(
        {"ord-flat": flat, "ord-man": manual},
        [_fill("ex-flat", "ord-flat", side="sell"), _fill("ex-man", "ord-man", symbol="AMD")],
        by_cid={},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])  # no oto_group_id column
    _seed_parked(lane.duckdb_path, [("ex-flat", "ord-flat", NOW), ("ex-man", "ord-man", NOW)])
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("ALTER TABLE paper_parked_fills DROP COLUMN order_group_id")
    con.close()
    before = _db_fingerprint(lane.duckdb_path)

    dry = _adjudicate(lane, tmp_path, dry_run=True)
    assert [(o["outcome"], o["would_resolve"], o["resolved"]) for o in dry["outcomes"]] == [
        ("test_order_fill", True, False),
        ("adjudicated_unowned", True, False),
    ]
    assert _db_fingerprint(lane.duckdb_path) == before


def _as_live(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every lane of the test reads LIVE (the property derives it from the account)."""
    monkeypatch.setattr(paper_farm.AlpacaPaperLane, "environment", property(lambda _s: "LIVE"))


def test_live_lane_reconcile_skips_a_test_named_fill_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a real-money lane every candidate is still looked up (no side filter) and the test
    # name means nothing: the fill is a finished "not ours", no row, exactly as before.
    flat = _order("ord-flat", FLAT_CID)
    entry = _order(ROOT_UUID, ROOT_CID)
    entry.legs = []
    broker = _OwnedExitBroker(
        {"ord-flat": flat, ROOT_UUID: entry},
        [_fill("ex-flat", "ord-flat")],
        by_cid={ROOT_CID: entry},
    )
    lane = _lane(tmp_path, broker)
    _as_live(monkeypatch)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _parked_rows(lane.duckdb_path) == {}
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert _candidate_lookups(broker) == [ROOT_CID]


# ---------------------------------------------------------------------------
# The observe cycle's step on the last rotated lane
# ---------------------------------------------------------------------------

LANE_IDS = {
    acct: f"4c1f2a9e-0000-4000-8000-00000000066{n}"
    for n, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=1)
}
LAST_LANE = list(paper_farm.ALPACA_LANE_PROFILES)[-1]  # rotation starts at the first lane


def _account(acct_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=acct_id,
        equity="100000.00",
        last_equity="100000.00",
        buying_power="200000.00",
        regt_buying_power="200000.00",
        daytrading_buying_power="200000.00",
        effective_buying_power="200000.00",
        non_marginable_buying_power="100000.00",
        initial_margin="0.00",
        maintenance_margin="0.00",
        multiplier="2",
        account_blocked=False,
        trading_blocked=False,
        transfers_blocked=False,
        trade_suspended_by_user=False,
        status="ACTIVE",
    )


class _StepBroker(_OwnedExitBroker):
    """A lane's broker: reconcile finds no new activity; the re-fetch window finds the fill."""

    def __init__(self, *args: Any, account_id: str, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.account_id = account_id

    def get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("get", path))
        self.params.append(dict(params))
        if path in self.errors:
            raise self.errors[path]
        return [dict(f) for f in self.fills] if "until" in params else []

    def get_account(self) -> SimpleNamespace:
        self.calls.append(("get_account", ""))
        if "get_account" in self.errors:
            raise self.errors["get_account"]
        return _account(self.account_id)

    def get_all_positions(self) -> list[Any]:
        return []

    def get_orders(self, *_args: Any, **_kw: Any) -> list[Any]:
        return []


def _owned_capped_leg(n_decisions: int = 5) -> tuple[list[tuple[str, str, str]], dict, dict, Any]:
    """LONG decisions on NVDA, newest first; the stop leg of the oldest one fills (no group)."""
    rows = [(f"noesis-2a200407-g{n}", "NVDA", "LONG") for n in range(1, n_decisions + 1)]
    orders, by_cid = _entries_with_own_legs(rows)
    leg = _group_leg(_leg_uuid(1), "5d1e9a77-0000-4000-8000-0000000000c1", group=None, role=None)
    return rows, {**orders, leg.id: leg}, by_cid, leg


def _farm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    parked_lane: str = LAST_LANE,
    n_decisions: int = 5,
    use_exec_manifest: bool = True,
    now: datetime = NOW,
    step_secs: float = 10.0,
) -> tuple[paper_farm.PaperFarmCoordinator, dict[str, _StepBroker], Any]:
    """Three lanes with one decision set each; ``parked_lane`` holds one owned capped row.

    ``step_secs`` replaces the step's own 3 s bound (under the stage's and the scanner's), so a
    loaded test host does not turn a behaviour test into a timing one; the tests of the bounds
    keep the real 3 s.
    """
    monkeypatch.setattr(runner, "_OBSERVE_STEP_MAX_SECS", step_secs)
    rows, orders, by_cid, leg = _owned_capped_leg(n_decisions)
    brokers = {
        acct: _StepBroker(
            orders,
            [_fill("ex-cap", leg.id, side="sell", price="117.25")] if acct == parked_lane else [],
            by_cid=by_cid,
            account_id=LANE_IDS[acct],
        )
        for acct in paper_farm.ALPACA_LANE_PROFILES
    }
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)
    for acct, lane in farm.lanes.items():
        _seed_ledger_identity(lane.duckdb_path, LANE_IDS[acct])
        _seed_group_decisions(lane.duckdb_path, rows, {})
    con = duckdb.connect(str(farm.lanes[parked_lane].duckdb_path))
    try:
        paper_farm.ensure_parked_fills_table(con)
        con.execute(
            "INSERT INTO paper_parked_fills (lane, execution_id, order_id, symbol, side, qty, "
            "price, tx_time, reason, parked_at_utc, details_json) VALUES "
            "(?, 'ex-cap', ?, 'NVDA', 'sell', 1, 117.25, ?, 'candidate_parent_fanout_capped', ?, "
            "'{\"max_candidate_lookups\": 6}')",
            [parked_lane, leg.id, NOW.isoformat(), NOW.isoformat()],
        )
    finally:
        con.close()
    if use_exec_manifest:
        (tmp_path / "paper_farm_execution_status.json").write_text(
            json.dumps(
                {
                    "status": "SUPERVISING",
                    "generated_at_utc": (now - timedelta(seconds=5)).isoformat(),
                    "active_positions": [],
                    "account_equity_snapshots": {
                        acct: {
                            "equity": "100000.00",
                            "last_equity": "100000.00",
                            "synced_at_utc": (now - timedelta(seconds=5)).isoformat(),
                            "source": "execution_supervisor_broker_refresh",
                        }
                        for acct in paper_farm.ALPACA_LANE_PROFILES
                    },
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(runner, "refresh_markouts", lambda *_a, **_k: 0)
    monkeypatch.setattr(runner, "export_ui_snapshot", lambda *_a, **_k: None)
    return farm, brokers, leg


# The behaviour tests' account_refresh stage (production: 12 s). With the lanes' own reconcile
# deadline off (the step does not use it), a loaded host cannot turn a behaviour test into a
# timing one; the step stays bounded by ``io_deadline - R`` and its own clock, and the tests of
# the bounds keep the production values.
_STAGE_SECS = 30.0


def _refresh(
    farm: paper_farm.PaperFarmCoordinator,
    *,
    use_exec_manifest: bool = True,
    reconcile_timeout_secs: float | None = None,
    now: datetime = NOW,
) -> dict[str, Any]:
    return runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=_QuoteData(),
        prefer_execution_status=use_exec_manifest,
        reconcile_timeout_secs=reconcile_timeout_secs,
    )


def _status(farm: paper_farm.PaperFarmCoordinator, acct: str) -> dict[str, Any]:
    return json.loads(farm.lanes[acct].status_path.read_text(encoding="utf-8"))


class _StepSpy:
    """Every ledger open (runner's and paper_farm's binding), the step's calls, opens inside it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.opens: list[dict[str, Any]] = []
        self.in_step: list[dict[str, Any]] = []
        self.calls: list[float] = []  # monotonic time at each step entry
        self._active = False
        real_open = paper_farm.open_bounded_duckdb
        real_step = runner._observe_adjudicate_parked_fills

        def _open(path: Any, **kw: Any) -> Any:
            record = {"path": str(path), "at": time.monotonic(), **kw}
            self.opens.append(record)
            if self._active:
                self.in_step.append(record)
            return real_open(path, **kw)

        def _step(*args: Any, **kw: Any) -> Any:
            self.calls.append(time.monotonic())
            self._active = True
            try:
                return real_step(*args, **kw)
            finally:
                self._active = False

        monkeypatch.setattr(runner, "open_bounded_duckdb", _open)
        monkeypatch.setattr(paper_farm, "open_bounded_duckdb", _open)
        monkeypatch.setattr(runner, "_observe_adjudicate_parked_fills", _step)


def _fresh_cycle(now: datetime, *brokers: Any) -> ObserverCycle:
    """A real observer cycle whose sources are fresh (the full 32 s I/O window), mounted."""
    cycle = ObserverCycle(now, time.monotonic(), [now.isoformat()])
    for broker in brokers:
        _mount(broker, cycle)
    return cycle


def _mount(broker: Any, cycle: Any) -> None:
    broker._session = SimpleNamespace(adapters={"https://": SimpleNamespace(cycle=cycle)})


def _add_owned_synthetic_exit(
    farm: paper_farm.PaperFarmCoordinator, brokers: dict[str, _StepBroker]
) -> None:
    """A parked ``exit-<parent>`` fill on the last lane: owned, benchmarked from the ledger."""
    parent_id = "0a1b2c3d-0000-4000-8000-000000000210"  # the oldest decision's entry
    exit_order = _order("ord-exit", f"exit-{parent_id}", side="sell")
    exit_order.submitted_at = NOW  # its arrival quote (NOW - 1 s) must not be later
    brokers[LAST_LANE].orders["ord-exit"] = exit_order
    brokers[LAST_LANE].fills.append(_fill("ex-exit", "ord-exit", side="sell", price="117.50"))
    con = duckdb.connect(str(farm.lanes[LAST_LANE].duckdb_path))
    try:
        con.execute(
            "INSERT INTO paper_parked_fills (lane, execution_id, order_id, tx_time, reason, "
            "parked_at_utc) VALUES (?, 'ex-exit', 'ord-exit', ?, 'unattributed', ?)",
            [LAST_LANE, NOW.isoformat(), NOW.isoformat()],
        )
        con.execute(
            "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS active_stop DECIMAL(18,6)"
        )
        con.execute("UPDATE paper_entry_decisions SET active_stop = 118.5")
    finally:
        con.close()


def _add_engine_add_row(
    farm: paper_farm.PaperFarmCoordinator, brokers: dict[str, _StepBroker]
) -> None:
    """A parked pyramid add on the last lane, oldest of its rows: the engine's, cannot resolve."""
    brokers[LAST_LANE].orders["ord-pyr"] = _order("ord-pyr", "noesis-pyr-2a200407-1")
    brokers[LAST_LANE].fills.append(_fill("ex-pyr", "ord-pyr", tx=NOW - timedelta(minutes=1)))
    con = duckdb.connect(str(farm.lanes[LAST_LANE].duckdb_path))
    try:
        con.execute(
            "INSERT INTO paper_parked_fills (lane, execution_id, order_id, symbol, side, qty, "
            "price, tx_time, reason, parked_at_utc) VALUES (?, 'ex-pyr', 'ord-pyr', 'NVDA', "
            "'buy', 1, 120, ?, 'unattributed', ?)",
            [LAST_LANE, (NOW - timedelta(minutes=1)).isoformat(), NOW.isoformat()],
        )
    finally:
        con.close()


@pytest.mark.parametrize("use_exec_manifest", [True, False], ids=["exec_manifest", "broker"])
def test_step_records_owned_rows_and_stamps_the_one_it_cannot_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_exec_manifest: bool
) -> None:
    # Production runs the execution-manifest variant; the broker variant is the fallback. One
    # owned capped stop leg, one owned synthetic exit (its benchmark is a ledger read) and one
    # engine pyramid add that stays parked, so the attempt stamp's open is on the path too. Four
    # decisions keep the three rows inside the step's 16 lookups.
    now = datetime.now(UTC)  # the execution manifest's freshness is checked against now
    farm, brokers, leg = _farm(
        tmp_path, monkeypatch, n_decisions=4, use_exec_manifest=use_exec_manifest, now=now
    )
    _add_owned_synthetic_exit(farm, brokers)
    _add_engine_add_row(farm, brokers)
    db = farm.lanes[LAST_LANE].duckdb_path
    assert _attempts(db)["ex-pyr"] == (None, 0)
    cycle = _fresh_cycle(now, *brokers.values())
    spy = _StepSpy(monkeypatch)

    cycle.call(
        "account_refresh",
        _STAGE_SECS,
        lambda: _refresh(farm, use_exec_manifest=use_exec_manifest, now=now),
    )
    assert cycle.status["account_refresh"] == "ok" and len(spy.calls) == 1
    assert _tca_rows(db)["ex-cap"] == {"broker_order_id": leg.id, **_GROUP_LEG_ROW}
    assert set(_tca_exec_ids(db)) == {"ex-cap", "ex-exit"}
    con = duckdb.connect(str(db))
    try:
        stamped = con.execute(
            "SELECT execution_id, resolution_reason, resolution_audit_ref FROM paper_parked_fills "
            "WHERE resolved_at_utc IS NOT NULL ORDER BY execution_id"
        ).fetchall()
    finally:
        con.close()
    assert [(eid, reason) for eid, reason, _ref in stamped] == [
        ("ex-cap", "owned_recorded"),
        ("ex-exit", "owned_recorded"),
    ]
    assert all(str(ref).startswith("observe-auto:") for _eid, _reason, ref in stamped)
    assert _parked(db)["ex-pyr"] == (None, None, None)
    stamped_at, attempts = _attempts(db)["ex-pyr"]
    assert stamped_at is not None and attempts == 1
    status = _status(farm, LAST_LANE)
    assert status["reconcile_status"] == "FAILING"
    assert status["last_reconcile_error"] == "unresolved_parked_fills=1"
    assert status["unresolved_parked_fills_count"] == 1
    assert status["reconcile_parked_fills_count"] == 1
    # Every ledger open on the step's path: the row pick, the identity check, the adjudicator's
    # own opens, the synthetic exit's benchmark read, both TCA writes and the attempt stamp of
    # the add (a writable open). Each tries twice at most.
    assert len(spy.in_step) >= 10, spy.in_step
    assert sum(1 for o in spy.in_step if not o.get("read_only")) >= 5, spy.in_step
    assert all(o.get("lock_attempts") == 2 for o in spy.in_step), spy.in_step
    assert {o["path"] for o in spy.in_step} == {str(db)}
    assert any(o.get("read_only") is True for o in spy.in_step)
    assert brokers[LAST_LANE].calls.count(("get_account", "")) == 1 + int(not use_exec_manifest)
    for acct in list(paper_farm.ALPACA_LANE_PROFILES)[:-1]:
        assert _status(farm, acct)["reconcile_status"] == "OK"
        assert brokers[acct].calls.count(("get_account", "")) == int(not use_exec_manifest)


def _fake_reconcile(
    outcome: dict[str, Any],
    *,
    raises: BaseException | None = None,
    deadlines: list[float | None] | None = None,
) -> Any:
    def _reconcile(lane: Any, _data: Any = None, **kw: Any) -> int:
        if raises is not None and lane.account == LAST_LANE:
            raise raises
        if deadlines is not None and lane.account == LAST_LANE:
            # The last lane's reconcile uses up its whole slice, as it does at p50 in production.
            deadline = kw.get("deadline_mono")
            deadlines.append(deadline)
            while deadline is not None and time.monotonic() <= deadline + 0.01:
                time.sleep(0.01)
        parked = outcome["reconcile_parked_fills_count"] if lane.account == LAST_LANE else 0
        runner._set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": parked == 0,
                "backlog_remaining": False,
                "zero_progress_deferral": False,
                **(outcome if lane.account == LAST_LANE else {}),
                "reconcile_parked_fills_count": parked,
                "error": f"unresolved_parked_fills={parked}" if parked else None,
            },
        )
        return 0

    return _reconcile


@pytest.mark.parametrize("lane_deadline", ["passed", "missing"])
def test_step_runs_after_the_lanes_reconcile_deadline_when_the_cycle_has_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane_deadline: str
) -> None:
    now = datetime.now(UTC)
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, now=now)
    deadlines: list[float | None] = []
    monkeypatch.setattr(
        runner,
        "reconcile_fills",
        _fake_reconcile({"reconcile_parked_fills_count": 1}, deadlines=deadlines),
    )
    cycle = _fresh_cycle(now, *brokers.values())
    spy = _StepSpy(monkeypatch)

    cycle.call(
        "account_refresh",
        _STAGE_SECS,
        lambda: _refresh(
            farm, now=now, reconcile_timeout_secs=0.2 if lane_deadline == "passed" else None
        ),
    )
    (deadline,) = deadlines
    if lane_deadline == "passed":
        assert deadline is not None and spy.calls[0] > deadline
    else:
        assert deadline is None and len(spy.calls) == 1
    assert cycle.status["account_refresh"] == "ok"
    assert _parked(farm.lanes[LAST_LANE].duckdb_path)["ex-cap"][1] == "owned_recorded"
    assert _status(farm, LAST_LANE)["reconcile_status"] == "OK"


@pytest.mark.parametrize(
    "gate",
    [
        "not_last_lane",
        "backlog_remaining",
        "zero_progress_deferral",
        "handled_fault",
        "no_parked_rows",
        "live_lane",
    ],
)
def test_step_does_nothing_where_it_must_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gate: str
) -> None:
    now = datetime.now(UTC)
    first_lane = list(paper_farm.ALPACA_LANE_PROFILES)[0]
    farm, brokers, _leg = _farm(
        tmp_path,
        monkeypatch,
        parked_lane=first_lane if gate == "not_last_lane" else LAST_LANE,
        now=now,
    )
    outcome: dict[str, Any] = {"reconcile_parked_fills_count": 1}
    raises: BaseException | None = None
    if gate in {"backlog_remaining", "zero_progress_deferral"}:
        outcome[gate] = True
    elif gate == "no_parked_rows":
        outcome["reconcile_parked_fills_count"] = 0
    elif gate == "handled_fault":
        raises = APIError('{"message":"service unavailable"}', http_error=_http_error(503))
    elif gate == "live_lane":
        _as_live(monkeypatch)
    if gate != "not_last_lane":
        monkeypatch.setattr(runner, "reconcile_fills", _fake_reconcile(outcome, raises=raises))
    cycle = _fresh_cycle(now, *brokers.values())
    spy = _StepSpy(monkeypatch)

    cycle.call(
        "account_refresh",
        _STAGE_SECS,
        lambda: _refresh(farm, now=now),
    )
    assert spy.calls == [] and spy.in_step == []
    assert [o for o in spy.opens if o.get("lock_attempts") is not None] == []
    assert all(("get_account", "") not in b.calls for b in brokers.values())
    assert not any("until" in p for b in brokers.values() for p in b.params)  # no FILL re-fetch
    parked = [
        lane.account
        for lane in farm.lanes.values()
        if (_parked(lane.duckdb_path).get("ex-cap") or (1,))[0] is None
    ]
    assert parked == [first_lane if gate == "not_last_lane" else LAST_LANE]


class _IoCycle:
    """A mounted observer cycle as the step reads it: the fixed I/O cutoff and the stage's own."""

    def __init__(self, io_deadline: float, deadline: float) -> None:
        self.io_deadline = io_deadline
        self.deadline = deadline
        self.failure: BaseException | None = None
        self.request_timeout_cap: float | None = None


R = runner._OBSERVE_STEP_SCAN_RESERVE_SECS  # 10 s
H = runner._OBSERVER_RECONCILE_HEADROOM_SECS  # 2 s before the account_refresh stage ends


@pytest.mark.parametrize(
    ("io_in", "stage_in", "runs"),
    [
        (R + 0.70, 10.0, False),  # io_deadline - now < R + 0.75
        (R + 0.80, 10.0, True),
        (30.0, H + 0.70, False),  # the account_refresh stage ends too soon
        (30.0, H + 0.80, True),
    ],
)
def test_step_starts_nothing_with_less_than_the_minimum_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, io_in: float, stage_in: float, runs: bool
) -> None:
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, step_secs=3.0)
    lane = farm.lanes[LAST_LANE]
    now = time.monotonic()
    _mount(brokers[LAST_LANE], _IoCycle(now + io_in, now + stage_in))
    spy = _StepSpy(monkeypatch)

    result = runner._observe_adjudicate_parked_fills(lane, _QuoteData(), now=now)
    if runs:
        # It started (row pick, identity check); a loaded host may not finish the row in 0.8 s,
        # or may end the identity check at D (then no writable open starts: ``(None, None)``).
        assert result[1] is None and result[0] in {None, 0, 1}
        assert spy.opens and ("get_account", "") in brokers[LAST_LANE].calls
        return
    assert result == (None, None)
    assert spy.opens == [] and brokers[LAST_LANE].calls == []


@pytest.mark.parametrize(
    ("io_in", "stage_in"),
    [(None, None), (R + 3.0, H + 1.6), (R + 1.6, 9.0), (30.0, 9.0)],
    ids=["no_cycle", "stage_bound", "io_bound", "three_seconds"],
)
def test_step_deadline_is_never_later_than_any_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, io_in: float | None, stage_in: float | None
) -> None:
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, step_secs=3.0)
    lane = farm.lanes[LAST_LANE]
    now = time.monotonic()
    if io_in is not None and stage_in is not None:
        _mount(brokers[LAST_LANE], _IoCycle(now + io_in, now + stage_in))
    seen: list[dict[str, Any]] = []
    real_locked = runner._adjudicate_parked_fills_locked
    monkeypatch.setattr(
        runner,
        "_adjudicate_parked_fills_locked",
        lambda *a, **k: seen.append(k) or real_locked(*a, **k),
    )

    remaining, fault = runner._observe_adjudicate_parked_fills(lane, _QuoteData(), now=now)
    assert fault is None and remaining in {0, 1}
    (kw,) = seen
    bounds = [now + 3.0]
    if io_in is not None and stage_in is not None:
        bounds += [now + io_in - R, now + stage_in - H]
    assert kw["deadline_mono"] == pytest.approx(min(bounds))
    assert all(kw["deadline_mono"] <= bound for bound in bounds)
    assert (kw["max_rows"], kw["max_lookups"], kw["duckdb_lock_attempts"]) == (3, 16, 2)
    assert kw["execution_ids"] == ["ex-cap"] and kw["dry_run"] is False
    assert kw["writes_end_at_deadline"] is True
    assert kw["audit_ref"].startswith("observe-auto:")


def test_step_whose_identity_check_reaches_its_deadline_opens_nothing_writable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The broker answers the identity check after D: the step stops before the adjudicator's
    # writable open, so the row keeps its place and the lane keeps the reconcile's count.
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, step_secs=3.0)
    lane, broker = farm.lanes[LAST_LANE], brokers[LAST_LANE]
    now = time.monotonic()
    io_deadline = now + R + 0.9
    deadline = io_deadline - R
    _mount(broker, _IoCycle(io_deadline, now + 30.0))
    real_account = broker.get_account

    def _late_account() -> Any:
        while time.monotonic() < deadline + 0.05:
            time.sleep(0.02)
        return real_account()

    monkeypatch.setattr(broker, "get_account", _late_account)
    spy = _StepSpy(monkeypatch)
    before = _attempts(lane.duckdb_path)

    assert runner._observe_adjudicate_parked_fills(lane, _QuoteData(), now=now) == (None, None)
    assert spy.in_step and all(o.get("read_only") is True for o in spy.in_step), spy.in_step
    assert _attempts(lane.duckdb_path) == before
    assert not [c for c in broker.calls if c[0].startswith("get_order")]


def test_step_that_reaches_its_deadline_holds_every_get_and_write_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # D is the I/O cutoff less R, one second away; each order read takes 0.4 s, so the row in
    # flight runs into D. Every GET sees the cycle's deadline and request cap held to D; after D
    # only that row's attempt stamp and the read-only closing count open the ledger.
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, step_secs=3.0)
    lane, broker = farm.lanes[LAST_LANE], brokers[LAST_LANE]
    db = lane.duckdb_path
    now = time.monotonic()
    io_deadline = now + R + 1.0
    deadline = io_deadline - R  # as the step computes D
    cycle = _IoCycle(io_deadline, now + 30.0)
    _mount(broker, cycle)
    gets: list[tuple[str, float, float, float | None]] = []

    def _slow(name: str, real: Any) -> Any:
        def _get(*args: Any, **kw: Any) -> Any:
            gets.append((name, time.monotonic(), cycle.deadline, cycle.request_timeout_cap))
            time.sleep(0.4)
            return real(*args, **kw)

        return _get

    for name in ("get_order_by_id", "get_order_by_client_id"):
        monkeypatch.setattr(broker, name, _slow(name, getattr(broker, name)))
    spy = _StepSpy(monkeypatch)

    remaining, fault = runner._observe_adjudicate_parked_fills(lane, _QuoteData(), now=now)
    assert fault is None and remaining == 1
    assert time.monotonic() > deadline and gets, gets
    for _name, at, cycle_deadline, cap in gets:
        assert at < deadline  # no read starts after D
        assert cycle_deadline <= deadline
        # The cap is a per-request duration: never longer than the step's slice, and a read
        # started under it ends at or before D (the adapter takes the smaller of the two).
        assert cap is not None and 0 < cap <= deadline - now
        assert at + min(cycle_deadline - at, cap) <= deadline
    late = [
        (bool(o.get("read_only")), o["lock_attempts"]) for o in spy.opens if o["at"] >= deadline
    ]
    assert late == [(False, 2), (True, 2)], spy.opens  # the attempt stamp, the closing count
    assert _parked(db)["ex-cap"] == (None, None, None)
    assert _attempts(db)["ex-cap"][1] == 1
    assert _tca_exec_ids(db) == []
    assert cycle.deadline == now + 30.0 and cycle.request_timeout_cap is None  # restored


def test_step_leaves_a_row_needing_more_than_sixteen_lookups_parked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Eight candidates at two lookups each, plus the fill and its order: 18 > 16.
    now = datetime.now(UTC)
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, n_decisions=8, now=now)

    _refresh(farm, now=now)
    db = farm.lanes[LAST_LANE].duckdb_path
    assert _parked(db)["ex-cap"] == (None, None, None)
    assert _tca_exec_ids(db) == []
    status = _status(farm, LAST_LANE)
    assert status["reconcile_status"] == "FAILING"
    assert status["last_reconcile_error"] == "unresolved_parked_fills=1"
    lookups = [c for c in brokers[LAST_LANE].calls if c[0].startswith("get_order")]
    assert len(lookups) + 1 <= runner._OBSERVE_STEP_MAX_LOOKUPS  # + the FILL re-fetch


def test_step_identity_mismatch_writes_nothing_and_fails_the_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(UTC)
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, now=now)
    brokers[LAST_LANE].account_id = "4c1f2a9e-0000-4000-8000-0000000006ff"
    db = farm.lanes[LAST_LANE].duckdb_path
    before = _attempts(db)

    _refresh(farm, now=now)
    assert _attempts(db) == before and _parked(db)["ex-cap"] == (None, None, None)
    assert _tca_exec_ids(db) == []
    assert not [c for c in brokers[LAST_LANE].calls if c[0].startswith("get_order")]
    status = _status(farm, LAST_LANE)
    assert status["reconcile_status"] == "FAILING"
    assert status["last_reconcile_error"] == (
        "parked_fill_step PermissionError: ALPACA_PA3 broker identity changed"
    )
    assert farm.lanes[LAST_LANE].counters["parked_adjudication_step_faults"] == 1


def test_step_auth_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(UTC)
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, now=now)
    brokers[LAST_LANE].errors["get_account"] = _http_error(401)

    with pytest.raises(Exception) as raised:
        _refresh(farm, now=now)
    assert runner._is_fail_closed_auth_error(raised.value)
    assert _parked(farm.lanes[LAST_LANE].duckdb_path)["ex-cap"] == (None, None, None)


@pytest.mark.parametrize(
    "fault",
    [duckdb.IOException("Could not set lock on file"), TypeError("unexpected"), "latched_503"],
    ids=["duckdb_io", "type_error", "latched_503"],
)
def test_step_fault_is_a_lane_fault_and_account_refresh_stays_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: Any
) -> None:
    now = datetime.now(UTC)
    farm, brokers, _leg = _farm(tmp_path, monkeypatch, now=now)
    cycle = _fresh_cycle(now, *brokers.values())
    real_locked = runner._adjudicate_parked_fills_locked

    def _locked(*args: Any, **kw: Any) -> Any:
        if fault == "latched_503":
            # A broker read inside the step latched a 503 on the cycle (the row stays parked as
            # transient); the step clears that latch so the stage still ends ok.
            cycle.failure = _http_error(503)
            return real_locked(*args, **kw)
        raise fault

    monkeypatch.setattr(runner, "_adjudicate_parked_fills_locked", _locked)
    lane = farm.lanes[LAST_LANE]
    faults_before = lane.counters.get("reconcile_faults", 0)

    cycle.call(
        "account_refresh",
        _STAGE_SECS,
        lambda: _refresh(farm, now=now),
    )
    assert cycle.status["account_refresh"] == "ok" and cycle.failure is None
    status = _status(farm, LAST_LANE)
    if fault == "latched_503":
        assert status["reconcile_status"] == "OK" and "last_reconcile_error" not in status
        assert lane.counters.get("parked_adjudication_step_faults", 0) == 0
        return
    assert status["reconcile_status"] == "FAILING"
    assert status["last_reconcile_error"] == f"parked_fill_step {type(fault).__name__}: {fault}"
    assert lane.counters["parked_adjudication_step_faults"] == 1
    assert lane.counters["reconcile_faults"] == faults_before + 2  # reconcile's parked fault + 1
    assert _parked(lane.duckdb_path)["ex-cap"] == (None, None, None)


# ---------------------------------------------------------------------------
# The six real test rows of 2026-12-09 (1 + 3 + 2 fills): test brackets in replacement chains
# ---------------------------------------------------------------------------

GROUP_A = uuid.UUID("6f0e1d2c-0000-4000-8000-0000000000a9")  # a test entry's group on AMD
GROUP_B = uuid.UUID("6f0e1d2c-0000-4000-8000-0000000000b9")  # the test entry (b)'s group
S = NOW - timedelta(minutes=20)  # (b)'s root was submitted then


def _link(
    oid: str,
    cid: str,
    *,
    symbol: str,
    side: str,
    group: uuid.UUID,
    role: Any,
    submitted: datetime,
    replaces: str | None = None,
    replaced_by: str | None = None,
) -> SimpleNamespace:
    order = _order(oid, cid, symbol=symbol, side=side, replaces=replaces)
    order.replaced_by = replaced_by
    order.group_id, order.group_role = group, role
    order.submitted_at = submitted
    return order


def _real_rows() -> tuple[dict[str, SimpleNamespace], list[dict[str, Any]]]:
    """(a) a take-profit leg re-priced into a test name, (b) a test entry re-priced into another
    test name (three fills), (c) as (a) on (b)'s symbol (two fills), and the opposite of (c): its
    last link has a broker id (``ex-d1``)."""
    tp = OrderGroupRole.TAKE_PROFIT
    entry = OrderGroupRole.ENTRY
    a_root = "1b2c3d4e-0000-4000-8000-0000000000a0"  # broker-assigned: no prefix at all
    c_root = "1b2c3d4e-0000-4000-8000-0000000000c0"
    links = [
        _link(
            "ord-a0",
            a_root,
            symbol="AMD",
            side="sell",
            group=GROUP_A,
            role=tp,
            submitted=S - timedelta(minutes=10),
            replaced_by="ord-a1",
        ),
        _link(
            "ord-a1",
            "noesis-e2e-w2-a1a1a1a1",
            symbol="AMD",
            side="sell",
            group=GROUP_A,
            role=tp,
            submitted=S - timedelta(minutes=5),
            replaces="ord-a0",
        ),
        _link(
            "ord-b0",
            "noesis-e2e-w2-b0b0b0b0",
            symbol="NVDA",
            side="buy",
            group=GROUP_B,
            role=entry,
            submitted=S,
            replaced_by="ord-b1",
        ),
        _link(
            "ord-b1",
            "noesis-e2e-w2-b1b1b1b1",
            symbol="NVDA",
            side="buy",
            group=GROUP_B,
            role=entry,
            submitted=S + timedelta(seconds=3),
            replaces="ord-b0",
        ),
        _link(
            "ord-c0",
            c_root,
            symbol="NVDA",
            side="sell",
            group=GROUP_B,
            role=tp,
            submitted=S,
            replaced_by="ord-c1",
        ),
        _link(
            "ord-c1",
            "noesis-e2e-w2-c1c1c1c1",
            symbol="NVDA",
            side="sell",
            group=GROUP_B,
            role=tp,
            submitted=S + timedelta(seconds=4),
            replaces="ord-c0",
        ),
        _link(
            "ord-d0",
            "1b2c3d4e-0000-4000-8000-0000000000d0",
            symbol="NVDA",
            side="sell",
            group=GROUP_B,
            role=tp,
            submitted=S + timedelta(seconds=3),
            replaced_by="ord-d1",
        ),
        _link(
            "ord-d1",
            "1b2c3d4e-0000-4000-8000-0000000000d1",
            symbol="NVDA",
            side="sell",
            group=GROUP_B,
            role=tp,
            submitted=S + timedelta(seconds=4),
            replaces="ord-d0",
        ),
    ]
    fills = [
        _fill("ex-a1", "ord-a1", symbol="AMD", side="sell", tx=S - timedelta(minutes=4)),
        _fill("ex-b0", "ord-b0", tx=S + timedelta(seconds=1)),
        _fill("ex-b1a", "ord-b1", tx=S + timedelta(seconds=4)),
        _fill("ex-b1b", "ord-b1", tx=S + timedelta(seconds=5)),
        _fill("ex-c1", "ord-c1", side="sell", tx=S + timedelta(seconds=6)),
        _fill("ex-c1b", "ord-c1", side="sell", tx=S + timedelta(seconds=6, milliseconds=800)),
        _fill("ex-d1", "ord-d1", side="sell", tx=S + timedelta(seconds=6, milliseconds=500)),
    ]
    return {o.id: o for o in links}, fills


def _real_rows_lane(
    tmp_path: Path, *, parked: bool = True
) -> tuple[_OwnedExitBroker, paper_farm.AlpacaPaperLane]:
    """The real rows on a lane; ``parked``: as open parked rows, else only at the broker."""
    orders, fills = _real_rows()
    broker = _OwnedExitBroker(orders, fills, by_cid={})
    lane = _lane(tmp_path, broker)
    engine_amd = "noesis-2a200407-amd"
    _seed_decision_rows(
        lane.duckdb_path,
        [
            (engine_amd, "AMD", "LONG", "TREND_ALIGNED_LONG"),
            (ADOPTED_CID, "NVDA", "LONG", "ADOPTED"),
        ],
    )
    # AMD: the only engine decision that day closed hours before. NVDA: an adopted lifecycle
    # decided 2 s after (b)'s root was submitted and closed 5 s later; the engine replaced nothing.
    _set_decision(
        lane.duckdb_path,
        engine_amd,
        decided_at=S - timedelta(hours=5),
        closed_at=S - timedelta(hours=4),
    )
    _set_decision(
        lane.duckdb_path,
        ADOPTED_CID,
        decided_at=S + timedelta(seconds=2),
        closed_at=S + timedelta(seconds=7),
        close_cause="NATIVE_STOP_OR_EXTERNAL_CLOSE",
    )
    if not parked:
        return broker, lane
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        paper_farm.ensure_parked_fills_table(con)
        for f in fills:
            con.execute(
                "INSERT INTO paper_parked_fills (lane, execution_id, order_id, symbol, side, qty, "
                "price, tx_time, reason, parked_at_utc) VALUES (?, ?, ?, ?, ?, 1, 120, ?, "
                "'replaced_chain_unproven', ?)",
                [
                    LANE,
                    f["id"],
                    f["order_id"],
                    f["symbol"],
                    f["side"],
                    f["transaction_time"],
                    NOW.isoformat(),
                ],
            )
    finally:
        con.close()
    return broker, lane


_REAL_ROW_TEST_ROOTS = {
    "ex-a1": "1b2c3d4e-0000-4000-8000-0000000000a0",
    "ex-b0": "noesis-e2e-w2-b0b0b0b0",
    "ex-b1a": "noesis-e2e-w2-b0b0b0b0",
    "ex-b1b": "noesis-e2e-w2-b0b0b0b0",
    "ex-c1": "1b2c3d4e-0000-4000-8000-0000000000c0",
    "ex-c1b": "1b2c3d4e-0000-4000-8000-0000000000c0",
}


@pytest.mark.parametrize("path", ["adjudicator", "step"])
def test_the_real_test_bracket_rows_end_as_test_order_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    broker, lane = _real_rows_lane(tmp_path)

    if path == "adjudicator":
        out = _adjudicate(lane, tmp_path)
        by_eid = {o["execution_id"]: (o["outcome"], o["detail"]) for o in out["outcomes"]}
    else:
        monkeypatch.setattr(runner, "_OBSERVE_STEP_MAX_SECS", 10.0)  # see ``_farm``
        by_eid = {}
        for _cycle in range(3):  # seven rows, three per observe cycle
            seen: list[dict[str, Any]] = []
            real_locked = runner._adjudicate_parked_fills_locked
            monkeypatch.setattr(
                runner,
                "_adjudicate_parked_fills_locked",
                lambda *a, _s=seen, _r=real_locked, **k: _s.append(_r(*a, **k)) or _s[-1],
            )
            runner._observe_adjudicate_parked_fills(lane, _QuoteData(), now=time.monotonic())
            (summary,) = seen
            # (c)'s opposite stays parked and is picked again by the third run (no back-off yet).
            assert summary["rows_loaded"] == (3, 3, 2)[_cycle]
            for summary in seen:
                by_eid |= {
                    o["execution_id"]: (o["outcome"], o["detail"]) for o in summary["outcomes"]
                }
            monkeypatch.setattr(runner, "_adjudicate_parked_fills_locked", real_locked)
    assert by_eid == {
        **{
            eid: ("test_order_fill", f"root_cid={root}")
            for eid, root in _REAL_ROW_TEST_ROOTS.items()
        },
        "ex-d1": ("left_parked_engine_order", "root_cid=1b2c3d4e-0000-4000-8000-0000000000d0"),
    }
    parked = _parked(lane.duckdb_path)
    for eid in _REAL_ROW_TEST_ROOTS:
        assert parked[eid][1] == "test_order_fill"
        assert path == "adjudicator" or str(parked[eid][2]).startswith("observe-auto:")
    assert parked["ex-d1"] == (None, None, None)  # the opposite of (c): never a test row
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert _row_groups(lane.duckdb_path) == {
        "ex-a1": str(GROUP_A),
        **{eid: str(GROUP_B) for eid in ("ex-b0", "ex-b1a", "ex-b1b", "ex-c1", "ex-c1b")},
        "ex-d1": None,
    }
    assert _candidate_lookups(broker) == []
    status = lane.write_status(
        equity=100000.0, observation=True, reconcile_clean=True, reconcile_parked_fills_count=1
    )
    assert status["test_order_fills_count"] == 6 and status["reconcile_status"] == "FAILING"


def test_one_observe_pass_over_the_real_rows_then_the_step_closes_the_parked_test_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same fills as they first arrive, through one capped reconcile pass. A fill on a link
    # whose successor the pass does not read ((b)'s root) parks open: with the adopted NVDA
    # lifecycle overlapping, an unread link may be the engine's. The uncapped step that follows
    # reads that successor (a test name) and closes the row as a test row; (c)'s opposite stays.
    broker, lane = _real_rows_lane(tmp_path, parked=False)
    db = lane.duckdb_path

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    rows = _parked_rows(db)
    terminal = {
        eid
        for eid, row in rows.items()
        if row["resolved_at_utc"] is not None and row["resolution_reason"] == "test_order_fill"
    }
    open_rows = {eid: row["reason"] for eid, row in rows.items() if row["resolved_at_utc"] is None}
    assert terminal == {"ex-a1", "ex-b1a", "ex-b1b", "ex-c1", "ex-c1b"}
    assert open_rows == {"ex-b0": "replaced_chain_unproven", "ex-d1": "replaced_chain_unproven"}
    assert set(rows) == terminal | set(open_rows)
    assert _candidate_lookups(broker) == []

    monkeypatch.setattr(runner, "_OBSERVE_STEP_MAX_SECS", 10.0)  # see ``_farm``
    remaining, fault = runner._observe_adjudicate_parked_fills(
        lane, _QuoteData(), now=time.monotonic()
    )
    assert (remaining, fault) == (1, None)
    parked = _parked(db)
    assert parked["ex-b0"][1] == "test_order_fill"
    assert str(parked["ex-b0"][2]).startswith("observe-auto:")
    assert parked["ex-d1"] == (None, None, None)
    assert _tca_exec_ids(db) == []
    status = lane.write_status(
        equity=100000.0, observation=True, reconcile_clean=True, reconcile_parked_fills_count=1
    )
    assert status["test_order_fills_count"] == 6
