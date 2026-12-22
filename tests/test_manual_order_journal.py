"""Synthetic offline order history. Invented times and quantities only."""

from __future__ import annotations

import ast
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import permutations
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from alpaca.trading.models import Order, Position, TradeUpdate
from pydantic import ValidationError

from tier0_sota import manual_order_journal as journal
from tier0_sota.live import runner

NOW = datetime(2026, 9, 16, 15, tzinfo=UTC)
NIGHT = NOW + timedelta(hours=6)
PAPER = journal.AccountKey(venue="ALPACA", environment="PAPER", alias="sample")
LIVE = journal.AccountKey(venue="ALPACA", environment="LIVE", alias="sample")
IB = journal.AccountKey(venue="IBKR", environment="PAPER", alias="sample")
ENTRY, NEXT, CLOSE, STOP = (UUID(int=i) for i in range(1, 5))


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(journal.open_journal(tmp_path / "orders.db")) as connection:
        yield connection


def order(oid: UUID = ENTRY, **kwargs: Any) -> Order:
    base = dict(
        id=oid,
        client_order_id="",
        symbol="CASE_A",
        type="limit",
        side="buy",
        status="new",
        time_in_force="day",
        extended_hours=False,
        created_at=NOW,
        updated_at=NOW,
        submitted_at=NOW,
        qty="100",
        filled_qty="0",
        limit_price="84",
    )
    return Order.model_validate(base | kwargs)


def update(
    event: str = "new",
    ms: int = 0,
    oid: UUID = ENTRY,
    *,
    units: float | None = None,
    ref: int | None = None,
    **kwargs: Any,
) -> TradeUpdate:
    status = {
        "partial_fill": "partially_filled",
        "fill": "filled",
        "trade_correct": "filled",
        "trade_bust": "filled",
    }.get(event, event)
    return TradeUpdate(
        event=event,
        timestamp=NOW + timedelta(milliseconds=ms),
        execution_id=UUID(int=ref) if ref else None,
        qty=units,
        order=order(oid, status=status, **kwargs),
    )


def documents(db: sqlite3.Connection) -> list[dict[str, Any]]:
    return [json.loads(r) for (r,) in db.execute("SELECT record FROM manual_orders ORDER BY root")]


def stop(**kwargs: Any) -> Order:
    return order(
        STOP,
        **(dict(type="stop", stop_price="82", limit_price=None, side="sell", qty="10") | kwargs),
    )


def snapshot(
    *,
    key: journal.AccountKey = PAPER,
    at: datetime = NOW,
    qty: str = "10",
    orders: list[Order] | None = None,
    **kwargs: Any,
) -> journal.BrokerRead:
    held = Position.model_validate(
        dict(
            asset_id=UUID(int=9),
            exchange="NYSE",
            asset_class="us_equity",
            symbol="CASE_A",
            avg_entry_price="84",
            qty=qty,
            cost_basis="840",
            side="short" if qty.startswith("-") else "long",
        )
    )
    fields = dict(
        account=key,
        for_order=ENTRY,
        time=at,
        complete=True,
        unambiguous=True,
        expected_qty=qty,
        position=held if qty != "0" else "flat",
        source="ALPACA_OPEN_ORDERS" if key == PAPER else "IBKR_BROKER",
        open_orders=[stop()] if orders is None else orders,
        linked={STOP},
    )
    return journal.BrokerRead.model_validate(fields | kwargs)


def moment(
    db: sqlite3.Connection,
    evidence: journal.BrokerRead | None,
    key: journal.AccountKey = PAPER,
    at: datetime = NOW,
) -> dict[str, Any]:
    journal.record(db, key, update(), received=at, evidence=evidence)
    return documents(db)[0]["moments"][0]


def test_six_deliveries_flat_between_scans(db: sqlite3.Connection) -> None:
    part = update("partial_fill", 100, units=40, ref=11, filled_qty="40")
    rest = update("fill", 135, NEXT, units=60, ref=12, replaces=ENTRY, filled_qty="60")
    close = update("fill", 225, CLOSE, units=100, ref=13, side="sell", filled_qty="100")
    for received, event in [
        (95, update("new", 85)),
        (110, part),
        (115, part),
        (130, update("replaced", 120, replaced_by=NEXT)),
        (145, rest),
        (220, update("new", 215, CLOSE, side="sell")),
        (235, close),
    ]:
        journal.record(db, PAPER, event, received=NOW + timedelta(milliseconds=received))
    before = documents(db)
    assert [r["fill_count"] for r in before] == [2, 1]
    assert [Decimal(r["filled_delta"]) for r in before] == [100, -100]
    later = NOW + timedelta(seconds=2)
    journal.record(db, PAPER, order(), received=later, observation="gap")
    for event in [rest, close]:
        journal.record(db, PAPER, event, received=later)
    end = later + timedelta(seconds=1)
    journal.record(
        db,
        PAPER,
        order(),
        received=end,
        observation="reconcile",
        evidence=snapshot(at=end, qty="0", orders=[]),
    )
    entry, exit_doc = documents(db)
    assert entry["history_complete"] == "unknown"
    assert entry["moments"][-2]["reason"] == "event_gap"
    assert entry["moments"][-1]["reason"] == "flat_now"
    assert entry["moments"][-1]["reconciled_qty"] == "0"
    assert entry["moments"][:-2] == before[0]["moments"]
    assert all(m["protection"] == "unknown" for m in entry["moments"])
    assert exit_doc == before[1] and entry["fill_count"] == 2


def test_permutations_and_midstream_restart(tmp_path: Path) -> None:
    updates = [
        update(),
        update("partial_fill", 10, units=3, ref=11),
        update("replaced", 20, replaced_by=NEXT),
        update("fill", 30, NEXT, units=7, ref=12, replaces=ENTRY),
    ]
    expected = None
    for i, sequence in enumerate(permutations(updates)):
        path = tmp_path / f"case{i}.db"
        batches = [sequence[:2], sequence[2:]] if i else [sequence]
        for batch in batches:
            with closing(journal.open_journal(path)) as db:
                for event in batch:
                    journal.record(db, PAPER, event, received=event.timestamp)
                actual = documents(db)
        if expected is None:
            expected = actual
            (doc,) = expected
            assert doc["active"] == str(NEXT) and doc["status"] == "filled"
            assert Decimal(doc["filled_delta"]) == 10
        assert actual == expected


def test_accepted_successor_loses_to_original_fill(db: sqlite3.Connection) -> None:
    for event in [
        update(),
        update("pending_replace", 1, replaced_by=NEXT),
        update("accepted", 2, NEXT, replaces=ENTRY),
    ]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (pending,) = documents(db)
    assert pending["active"] == str(ENTRY) and pending["status"] == "pending_replace"
    for event in [update("fill", 3, units=10, ref=11), update("rejected", 4, NEXT, replaces=ENTRY)]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (final,) = documents(db)
    assert final["active"] == str(ENTRY) and final["status"] == "filled"
    assert final["moments"][-1]["event"] == "rejected"


@pytest.mark.parametrize("event", ["canceled", "expired", "rejected"])
def test_missing_reference_and_terminal_event(db: sqlite3.Connection, event: str) -> None:
    missing = dict(
        time=NOW,
        source="display",
        values={"reference": None},
        reasons={"reference": "no_reference", "receipt": "no_receipt_yet"},
    )
    journal.record(db, LIVE, update(symbol="UNLISTED"), received=NOW, context=missing)
    journal.record(
        db, LIVE, update(event, 5, symbol="UNLISTED"), received=NOW + timedelta(seconds=1)
    )
    (doc,) = documents(db)
    assert doc["status"] == event and doc["symbol"] == "UNLISTED"
    assert doc["moments"][0]["context"]["reasons"] == missing["reasons"]
    assert doc["moments"][1]["context"]["reasons"] == {"context": "absent"}


def test_context_frozen_through_replay_and_late_correction(db: sqlite3.Connection) -> None:
    values = {"opaque": {"change": "5%"}}
    ctx = dict(time=NOW, source="stored", values=values, reasons={})
    initial = update("fill", units=4, ref=10)
    journal.record(db, PAPER, initial, received=NOW, context=ctx)
    values["opaque"]["change"] = "3.75%"
    later = NOW + timedelta(seconds=1)
    journal.record(db, PAPER, initial, received=later, context=ctx)
    journal.record(
        db, PAPER, update("trade_correct", 500, units=3, ref=10), received=later, context=ctx
    )
    (doc,) = documents(db)
    assert doc["fill_count"] == 1 and Decimal(doc["filled_delta"]) == 3
    original, revision = doc["moments"]
    assert original["context"]["values"] == {"opaque": {"change": "5%"}}
    assert original["context"]["source"] == "stored"
    assert datetime.fromisoformat(original["context"]["time"]) == NOW
    assert revision["context"]["values"] == values
    journal.record(db, PAPER, update("trade_bust", 600, ref=10), received=later)
    assert documents(db)[0]["fill_count"] == 0


def test_conflict_rolls_back_and_unmatched_correction_stays_unknown(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update("fill", units=2, ref=10), received=NOW)
    with pytest.raises(ValueError, match="conflicting replay"):
        journal.record(db, PAPER, update("fill", units=3, ref=10), received=NOW)
    assert Decimal(documents(db)[0]["filled_delta"]) == 2
    journal.record(db, PAPER, update("trade_correct", units=3, ref=99), received=NOW)
    assert documents(db)[0]["filled_delta"] is None


def test_context_rejects_future_or_unexplained_null(db: sqlite3.Connection) -> None:
    for time in (NOW, NOW + timedelta(seconds=1)):
        ctx = dict(
            time=time,
            source="sample",
            values={"missing": None},
            reasons={} if time == NOW else {"missing": "no_source"},
        )
        with pytest.raises(ValueError):
            journal.record(db, PAPER, update(), received=NOW, context=ctx)
    assert not documents(db)


def test_no_child_or_owned_chain_is_an_entry(db: sqlite3.Connection) -> None:
    for i, prefix in enumerate(runner._ENGINE_CID_PREFIXES + runner._TEST_ORDER_CID_PREFIXES):
        journal.record(
            db, PAPER, update(oid=UUID(int=100 + i), client_order_id=prefix + "test"), received=NOW
        )
    journal.record(db, PAPER, update(oid=NEXT, replaces=ENTRY), received=NOW)
    journal.record(
        db, PAPER, update(client_order_id="local"), received=NOW, owned_ids=frozenset({"local"})
    )
    journal.record(db, PAPER, update(oid=STOP, group_role="stop_loss"), received=NOW)
    journal.record(db, PAPER, update(oid=CLOSE), received=NOW, parent_id=ENTRY)
    assert documents(db) == []
    leg = order(UUID(int=51))
    journal.record(db, PAPER, update(oid=leg.id), received=NOW)
    journal.record(db, PAPER, update(oid=UUID(int=50), legs=[leg]), received=NOW)
    assert [r["root"] for r in documents(db)] == [str(UUID(int=50))]


def test_account_keys_never_inferred(db: sqlite3.Connection) -> None:
    for key in (PAPER, LIVE, IB):
        journal.record(db, key, update(client_order_id="external"), received=NOW)
    rows = documents(db)
    assert all(r["display_and_record_only"] is True for r in rows)
    assert {journal.AccountKey.model_validate(r["account"]) for r in rows} == {PAPER, LIVE, IB}
    with pytest.raises(ValidationError):
        journal.AccountKey.model_validate(dict(venue="ALPACA", alias="sample"))


def test_no_production_importer() -> None:
    root = Path(__file__).resolve().parents[1]
    for directory in ("src", "scripts", "evals"):
        for path in (root / directory).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "manual_order_journal" not in source:
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call)):
                    assert "manual_order_journal" not in ast.unparse(node), path


@pytest.mark.parametrize(
    ("case", "read", "verdict", "uncovered"),
    [
        ("A", None, "unknown", None),
        ("B", snapshot(complete=False, orders=[stop(status="accepted")]), "unknown", None),
        ("C", snapshot(qty="100", orders=[stop(qty="100")]), "covered", "0"),
        (
            "D",
            snapshot(qty="60", orders=[stop(qty="60", filled_qty="20", status="partially_filled")]),
            "gap",
            "20",
        ),
        (
            "E",
            snapshot(
                qty="60",
                orders=[
                    order(NEXT, status="replaced", replaced_by=STOP),
                    stop(qty="60", replaces=NEXT),
                ],
                linked={NEXT, STOP},
            ),
            "covered",
            "0",
        ),
        ("F", snapshot(qty="60", orders=[stop(qty="60"), stop(qty="60")]), "covered", "0"),
        ("G", snapshot(at=NOW - timedelta(seconds=1)), "unknown", None),
        ("H", snapshot(qty="60", orders=[]), "gap", "60"),
        ("I", snapshot(qty="0", orders=[]), "unknown", "0"),
        ("J", snapshot(unambiguous=False), "unknown", None),
        ("K", snapshot(source="display"), "unknown", None),
    ],
    ids=list("ABCDEFGHIJK"),
)
def test_previous_protection(
    db: sqlite3.Connection,
    case: str,
    read: journal.BrokerRead | None,
    verdict: str,
    uncovered: str | None,
) -> None:
    result = moment(db, read)
    assert (result["protection"], result["uncovered"]) == (verdict, uncovered), case


@pytest.mark.parametrize(
    ("read", "verdict", "remaining"),
    [
        (snapshot(orders=[stop(type="trailing_stop", trail_percent="1")]), "covered", "0"),
        (snapshot(orders=[stop(status="accepted")]), "gap", "10"),
        (snapshot(orders=[stop(status="pending_new")]), "gap", "10"),
        (snapshot(orders=[stop(status="pending_replace")]), "unknown", None),
        (snapshot(orders=[stop(qty="7")]), "gap", "3"),
        (snapshot(qty="6"), "unknown", None),
        (snapshot(qty="6", orders=[stop(qty="6")]), "covered", "0"),
        (snapshot(qty="0"), "unknown", None),
        (snapshot(orders=[stop(side="buy")]), "gap", "10"),
        (snapshot(linked=set()), "gap", "10"),
        (snapshot(orders=[stop(), stop(qty="12")]), "unknown", None),
        (snapshot(expected_qty="9"), "unknown", None),
        (snapshot(orders=[stop(qty=None)]), "unknown", None),
        (snapshot(orders=[stop(status="canceled")]), "gap", "10"),
        (snapshot(orders=[stop(status="rejected")]), "gap", "10"),
        (snapshot(orders=[stop(status="suspended")]), "unknown", None),
        (snapshot(qty="4", orders=[stop(qty="4")]), "covered", "0"),
        (snapshot(orders=[stop(side=None)]), "unknown", None),
        (snapshot(linked=None), "unknown", None),
        (snapshot(complete=None), "unknown", None),
        (snapshot(unambiguous=None), "unknown", None),
        (snapshot(orders=[stop(qty="-1")]), "unknown", None),
        (snapshot(orders=[stop(qty="0")]), "gap", "10"),
        (snapshot(position=None), "unknown", None),
        (snapshot(expected_qty=None), "unknown", None),
        (snapshot(for_order=NEXT), "unknown", None),
        (snapshot(account=LIVE), "unknown", None),
        (snapshot(orders=[stop(symbol="OTHER")]), "unknown", None),
        (snapshot(orders=[stop(filled_qty=None)]), "unknown", None),
        (snapshot(orders=[stop(qty="NaN")]), "unknown", None),
        (snapshot(orders=[stop(filled_qty="11")]), "unknown", None),
        (snapshot(qty="-10", orders=[stop(side="buy")]), "covered", "0"),
        (snapshot(qty="-10"), "gap", "10"),
        (snapshot(qty="10.125", orders=[stop(), stop()]), "gap", "0.125"),
        (snapshot(qty="10.125", orders=[stop(qty="10.125", filled_qty="0.001")]), "gap", "0.001"),
        (
            snapshot(
                orders=[
                    stop(qty="4"),
                    order(NEXT, side="sell", type="stop", qty="6", stop_price="82"),
                ],
                linked={NEXT, STOP},
            ),
            "covered",
            "0",
        ),
        (
            snapshot(
                orders=[
                    stop(qty="4", group_id=CLOSE),
                    order(NEXT, side="sell", type="stop", group_id=CLOSE, qty="6"),
                ],
                linked={NEXT, STOP},
            ),
            "unknown",
            None,
        ),
        (
            snapshot(
                orders=[
                    stop(qty="4", replaces=NEXT),
                    order(NEXT, side="sell", type="stop", qty="6"),
                ],
                linked={NEXT, STOP},
            ),
            "unknown",
            None,
        ),
    ],
    ids=[
        "trail",
        "accepted",
        "pending",
        "replacing",
        "partial",
        "overhang",
        "residual",
        "orphan",
        "wrong-side",
        "unlinked",
        "conflict",
        "disagreement",
        "missing-leaves",
        "canceled",
        "rejected",
        "halt",
        "partial-entry",
        "missing-side",
        "missing-link",
        "missing-completeness",
        "missing-certainty",
        "negative",
        "zero",
        "unread-position",
        "missing-expected",
        "other-entry",
        "other-account",
        "other-symbol",
        "missing-filled",
        "nonfinite",
        "excess-fill",
        "short",
        "same-side-short",
        "duplicate-fraction",
        "fractional-fill",
        "split",
        "exclusive",
        "overlap",
    ],
)
def test_working_residual(
    db: sqlite3.Connection, read: journal.BrokerRead, verdict: str, remaining: str | None
) -> None:
    result = moment(db, read)
    assert (result["protection"], result["uncovered"]) == (verdict, remaining)


@pytest.mark.parametrize(
    ("source", "proof", "expected"),
    [
        ("IBKR_BROKER", True, "covered"),
        ("IBKR_BROKER", False, "unknown"),
        ("IBKR_BROKER", None, "unknown"),
        ("CACHE_OPEN_ORDERS", True, "unknown"),
        ("NAUTILUS_CACHE_ONLY", True, "unknown"),
        ("ALPACA_OPEN_ORDERS", True, "unknown"),
    ],
)
def test_ibkr_requires_broker_verification(
    db: sqlite3.Connection, source: str, proof: bool | None, expected: str
) -> None:
    read = snapshot(key=IB, source=source, broker_verified=proof)
    assert moment(db, read, IB)["protection"] == expected


@pytest.mark.parametrize(
    ("kind", "extended", "acting", "expected"),
    [
        ("stop", True, True, "gap"),
        ("trailing_stop", True, True, "gap"),
        ("stop_limit", True, True, "gap"),
        ("limit", False, True, "gap"),
        ("limit", True, False, "gap"),
        ("limit", True, None, "unknown"),
        ("limit", True, True, "covered"),
    ],
)
def test_after_hours(
    db: sqlite3.Connection, kind: str, extended: bool, acting: bool | None, expected: str
) -> None:
    child = stop(type=kind, extended_hours=extended, limit_price="82")
    ids = ({STOP} if acting else set()) if acting is not None else None
    read = snapshot(at=NIGHT, orders=[child], acting_limits=ids)
    assert moment(db, read, at=NIGHT)["protection"] == expected


def test_local_floor_does_not_cover_and_unread_is_not_empty(db: sqlite3.Connection) -> None:
    ctx = dict(time=NOW, source="local", values={"floor": "82"}, reasons={})
    journal.record(db, PAPER, update(), received=NOW, context=ctx, evidence=snapshot(orders=[]))
    data = snapshot().model_dump() | {"open_orders": None}
    later = NOW + timedelta(seconds=1)
    journal.record(
        db,
        PAPER,
        order(),
        observation="reconcile",
        received=later,
        evidence=journal.BrokerRead.model_validate(data | {"time": later}),
    )
    first, second = documents(db)[0]["moments"]
    assert first["protection"] == "gap" and second["protection"] == "unknown"


def test_snapshot_completeness_requires_a_boolean() -> None:
    with pytest.raises(ValidationError):
        snapshot(complete="true")


def test_tied_broker_timestamps_do_not_reopen_a_fill(db: sqlite3.Connection) -> None:
    for event in (update("fill", units=10, ref=10), update()):
        journal.record(db, PAPER, event, received=NOW)
    assert documents(db)[0]["status"] == "filled"


def test_missing_execution_id_uses_cumulative_quantity(db: sqlite3.Connection) -> None:
    for total in ("1", "2", "2"):
        event = update("partial_fill", units=1, filled_qty=total)
        journal.record(db, PAPER, event, received=NOW)
    (doc,) = documents(db)
    assert doc["fill_count"] == 2 and Decimal(doc["filled_delta"]) == 2


def test_unlabelled_child_from_group_cannot_be_an_entry(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update(group_id=CLOSE, group_role="entry"), received=NOW)
    journal.record(
        db, PAPER, update(oid=STOP, group_id=CLOSE, type="stop", side="sell"), received=NOW
    )
    assert [r["root"] for r in documents(db)] == [str(ENTRY)]


@pytest.mark.parametrize(
    "child",
    [
        stop(updated_at=NOW + timedelta(seconds=1)),
        stop(replaced_by=NEXT),
        stop(stop_price=None),
        stop(type="trailing_stop", stop_price=None),
        stop(type="stop_limit", limit_price=None),
        stop(group_role="entry"),
    ],
    ids=["future", "successor", "no-trigger", "no-trail", "no-limit", "entry"],
)
def test_unproven_working_terms(db: sqlite3.Connection, child: Order) -> None:
    assert moment(db, snapshot(orders=[child]))["protection"] == "unknown"


def test_position_update_disagreement(db: sqlite3.Connection) -> None:
    event = update("partial_fill", units=9, ref=11)
    event.position_qty = 9
    journal.record(db, PAPER, event, received=NOW, evidence=snapshot())
    assert documents(db)[0]["moments"][0]["reason"] == "position_disagrees"


def test_explicit_negative_broker_proof(db: sqlite3.Connection) -> None:
    assert moment(db, snapshot(broker_verified=False))["protection"] == "unknown"


def test_conflicting_or_cyclic_links_do_not_replace_the_record(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update("replaced", replaced_by=NEXT), received=NOW)
    previous = documents(db)
    for event in [update(oid=NEXT, replaces=CLOSE), update(oid=ENTRY, replaces=NEXT)]:
        with pytest.raises(ValueError, match="conflicting|cyclic"):
            journal.record(db, PAPER, event, received=NOW)
        assert documents(db) == previous


def test_reconciliation_does_not_change_previous_gap(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update(), received=NOW, evidence=snapshot(orders=[]))
    later = NOW + timedelta(seconds=3)
    journal.record(
        db, PAPER, order(), observation="reconcile", received=later, evidence=snapshot(at=later)
    )
    first, second = documents(db)[0]["moments"]
    assert first["protection"] == "gap" and first["uncovered"] == "10"
    assert second["protection"] == "covered" and second["uncovered"] == "0"
