"""Synthetic offline order history. Invented times and quantities only."""

from __future__ import annotations

import ast
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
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
        journal.record(
            db, PAPER, update(oid=ENTRY if time == NOW else NEXT), received=NOW, context=ctx
        )
    assert len(documents(db)) == 2
    for doc in documents(db):
        assert doc["moments"][0]["context"]["reasons"]["context"] == "invalid_or_future"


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
    journal.record(
        db, PAPER, update(oid=CLOSE, group_role="take_profit"), received=NOW, parent_id=ENTRY
    )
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


def consumers(root: Path) -> Iterator[Path]:
    for directory in ("src", "scripts", "evals", "ops", "docker"):
        for path in (root / directory).rglob("*"):
            if path.is_symlink() or not path.is_file() or path == Path(journal.__file__):
                continue
            if ".venv" in path.parts or path.name.startswith(".env"):
                continue
            if (
                path.suffix not in {".py", ".sh", ".sql", ".service", ".timer", ".yaml", ".yml"}
                and "systemd" not in path.parts
                and not path.name.startswith("Dockerfile")
            ):
                continue
            source = path.read_text(encoding="utf-8").casefold()
            if any(
                name in source
                for name in (
                    "manual_order_journal",
                    "manual_orders",
                    "unresolved_orders",
                )
            ) or re.search(r"\b(?:from|join)\s+[`'\"\[]?moments\b", source):
                yield path


def test_no_production_importer() -> None:
    assert not list(consumers(Path(__file__).resolve().parents[1]))


def test_boundary_catches_indirection_and_sql(tmp_path: Path) -> None:
    examples = {
        "src/decision.py": "name = 'tier0_sota.manual_order_journal'",
        "scripts/merit.py": "query = 'SELECT record FROM MANUAL_ORDERS'",
        "scripts/direct.py": "query = 'SELECT * FROM unresolved_orders'",
        "ops/projection.sql": "SELECT fact FROM moments",
        "ops/display/app.py": "from tier0_sota import manual_order_journal",
        "docker/systemd/run.service": "ExecStart=python -m tier0_sota.manual_order_journal",
    }
    for name, contents in examples.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    assert set(consumers(tmp_path)) == {tmp_path / name for name in examples}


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
        (snapshot(orders=[stop(status="accepted")]), "unknown", None),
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
                    order(NEXT, side="sell", type="stop", group_id=CLOSE, qty="6", stop_price="82"),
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
                    order(NEXT, side="sell", type="stop", qty="6", stop_price="82"),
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


@pytest.mark.parametrize("cycle", [False, True])
def test_conflicting_or_cyclic_links_do_not_replace_the_record(cycle: bool) -> None:
    events = [
        update(oid=ENTRY, replaces=NEXT) if cycle else update(oid=NEXT, replaces=CLOSE),
        update("new", 1, NEXT, replaces=ENTRY),
        update("fill", 2, NEXT, replaces=ENTRY, units=3, ref=10, filled_qty="3"),
    ]
    results = set()
    for sequence in permutations(events):
        with closing(journal.open_journal(Path(":memory:"))) as db:
            for event in sequence:
                journal.record(db, PAPER, event, received=event.timestamp)
            assert not documents(db)
            rows = db.execute("SELECT record FROM unresolved_orders ORDER BY root").fetchall()
            results.add(tuple(rows))
            docs = [json.loads(row) for (row,) in rows]
            assert sum(r["fill_count"] for r in docs) == 1
            assert all("invalid_lineage" in r["history_reasons"] for r in docs)
    assert len(results) == 1


def test_reconciliation_does_not_change_previous_gap(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update(), received=NOW, evidence=snapshot(orders=[]))
    later = NOW + timedelta(seconds=3)
    journal.record(
        db, PAPER, order(), observation="reconcile", received=later, evidence=snapshot(at=later)
    )
    first, second = documents(db)[0]["moments"]
    assert first["protection"] == "gap" and first["uncovered"] == "10"
    assert second["protection"] == "covered" and second["uncovered"] == "0"


@pytest.mark.parametrize(
    ("qty", "price", "limit", "plain", "expected", "gap"),
    [
        ("10", "40", "47.5", 0, "gap", "10"),
        ("10", "50", "200", 0, "gap", "10"),
        ("10", None, "47.5", 0, "unknown", None),
        ("-10", "60", "52.5", 0, "gap", "10"),
        ("10", "47", "47.5", 6, "gap", "4"),
        ("10", "47.8", "47.5", 0, "covered", "0"),
    ],
    ids=["through", "unmarketable", "no-price", "short", "split", "within"],
)
def test_native_stop_limit(
    db: sqlite3.Connection,
    qty: str,
    price: str | None,
    limit: str,
    plain: int,
    expected: str,
    gap: str | None,
) -> None:
    child = stop(
        type="stop_limit",
        qty=str(10 - plain),
        side="sell" if qty == "10" else "buy",
        stop_price="48" if qty == "10" else "52",
        limit_price=limit,
    )
    orders = [child]
    if plain:
        orders.append(order(CLOSE, side="sell", qty=str(plain), type="stop", stop_price="48"))
    read = snapshot(qty=qty, orders=orders, linked={o.id for o in orders})
    assert isinstance(read.position, Position)
    read.position.current_price = price
    result = moment(db, read)
    assert (result["protection"], result["uncovered"]) == (expected, gap)


@pytest.mark.parametrize("prefix", ["regt-trail-", "stop-"])
def test_manual_history_survives_takeover(db: sqlite3.Connection, prefix: str) -> None:
    original: dict[str, Any] = dict(type="stop", side="sell", stop_price="48")
    ours: dict[str, Any] = dict(client_order_id=prefix + "test", replaces=ENTRY)
    for event in [
        update(**original),
        update("partial_fill", 1, units=3, ref=10, filled_qty="3", **original),
        update("replaced", 2, replaced_by=NEXT, **original),
        update("new", 3, NEXT, **ours),
        update("replaced", 4, NEXT, **ours, replaced_by=CLOSE),
        update("fill", 5, CLOSE, units=7, ref=11, replaces=NEXT, client_order_id="stop-again"),
    ]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert doc["root"] == str(ENTRY) and doc["status"] == "taken_over"
    assert doc["fill_count"] == 1 and Decimal(doc["filled_delta"]) == -3
    assert doc["takeover"] == {
        "time": (NOW + timedelta(milliseconds=2)).isoformat(),
        "order": str(NEXT),
    }
    assert doc["taken_over"][-1]["id"] == str(CLOSE)


@pytest.mark.parametrize("role", ["ENTRY", "STOP", "LATE_STOP", "EXIT", "LATE_FLATTEN"])
def test_native_ibkr_ids(db: sqlite3.Connection, role: str) -> None:
    from tier0_sota.live.ibkr_submitter import _deterministic_ibkr_cid

    cid = _deterministic_ibkr_cid("CASE_A", "LONG", "RTH", role, "sample")
    journal.record(db, IB, update(client_order_id=cid), received=NOW)
    assert not documents(db)


def test_case_sensitive_and_oco_ids(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update(client_order_id=f"oco-{NEXT}"), received=NOW)
    assert not documents(db)
    journal.record(db, PAPER, update(oid=NEXT, client_order_id="Stop-by-hand"), received=NOW)
    assert [doc["root"] for doc in documents(db)] == [str(NEXT)]


@pytest.mark.parametrize("ours", [False, True])
def test_unseen_predecessor_is_not_manual(db: sqlite3.Connection, ours: bool) -> None:
    fill = update(
        "fill",
        10,
        NEXT,
        units=10,
        filled_qty="10",
        ref=11,
        replaces=ENTRY,
        client_order_id=str(UUID(int=99)),
    )
    journal.record(db, PAPER, fill, received=fill.timestamp)
    assert documents(db) == []
    (raw,) = db.execute("SELECT record FROM unresolved_orders").fetchone()
    doc = json.loads(raw)
    assert doc["origin"] == "unknown" and "unread_predecessor" in doc["history_reasons"]
    journal.record(db, PAPER, update(client_order_id="noesis-test" if ours else ""), received=NOW)
    assert len(documents(db)) == int(not ours)
    assert not db.execute("SELECT * FROM unresolved_orders").fetchall()
    if not ours:
        assert "missing_replaced" in documents(db)[0]["history_reasons"]


def test_id_producers(db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    from tier0_sota.live import execution, ibkr_submitter, paper_farm

    # Exercise the actual OCO request builder with in-memory reads and a recording mock.
    guard = MagicMock(
        symbol="CASE_A", side="LONG", stop=Decimal("80"), native_stop_waiting_for_price=False
    )
    guard.paper_oco_legacy_id, guard.paper_oco_confirmed_at = str(NEXT), NOW
    guard.lane.environment = "PAPER"
    guard.lane.broker_submit.return_value = order()
    reads = MagicMock()
    reads.get_order_by_id.return_value = order(NEXT, side="sell", qty="10", status="canceled")
    monkeypatch.setattr(execution, "_LadderReads", MagicMock(return_value=reads))
    books = [
        SimpleNamespace(settled=True, qty=10, free=10, current=Decimal("83"), verified=v)
        for v in (False, True)
    ]
    monkeypatch.setattr(execution, "_pyramid_book", MagicMock(side_effect=books))
    assert execution._paper_pair_legacy_limit(guard, str(NEXT), now_s=1) == "PAPER_OCO_ACCEPTED"
    paper_id = paper_farm.build_deterministic_paper_client_order_id
    ids = {
        execution.Guard._next_stop_client_id.__name__: execution.Guard._next_stop_client_id(guard),
        ibkr_submitter._deterministic_ibkr_cid.__name__: ibkr_submitter._deterministic_ibkr_cid(
            "CASE_A", "LONG", "RTH", "ENTRY", "sample"
        ),
        paper_id.__name__: paper_id("CASE_A", "1m", NOW.isoformat(), "LONG"),
    }
    for index, cid in enumerate(
        [*ids.values(), guard.lane.broker_submit.call_args.args[0].client_order_id]
    ):
        journal.record(
            db, PAPER, update(oid=UUID(int=100 + index), client_order_id=cid), received=NOW
        )
    assert not documents(db)

    # Discover dedicated generators and inline broker namespaces independently of runner.
    generators = set()
    # These only recognize or look up existing IDs. Any new ID function needs a fixture.
    lookups = {
        ("paper_farm.py", "get_order_by_client_id"),
        ("runner.py", "_is_legacy_unattributed_exit_cid"),
        ("runner.py", "_is_synthetic_exit_cid"),
        ("runner.py", "_is_test_order_cid"),
        ("runner.py", "_is_engine_named_cid"),
        ("runner.py", "root_cid"),
        ("runner.py", "_exit_parent_owner_cid"),
        ("runner.py", "_same_side_parent_owner_cid"),
        ("runner.py", "_resolve_pyramid_add_cid"),
        ("runner.py", "_resolve_harness_stop_cid"),
    }
    for path in Path(execution.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.endswith(("_cid", "client_id", "client_order_id"))
                and (path.name, node.name) not in lookups
            ):
                generators.add(node.name)
            if (
                isinstance(node, ast.Assign)
                and any(
                    ast.unparse(t).endswith(("cid", "client_id", "client_order_id"))
                    for t in node.targets
                )
            ) or (isinstance(node, ast.keyword) and node.arg == "client_order_id"):
                for expr in ast.walk(node.value):
                    if not isinstance(expr, ast.JoinedStr):
                        continue
                    first = expr.values[0]
                    if (
                        isinstance(first, ast.Constant)
                        and isinstance(first.value, str)
                        and "-" in first.value
                    ):
                        assert first.value.startswith(journal._OWN), (path, first.value)
                    if (
                        isinstance(first, ast.FormattedValue)
                        and isinstance(first.value, ast.Name)
                        and first.value.id.endswith("_PREFIX")
                    ):
                        assert getattr(execution, first.value.id).startswith(journal._OWN)
    assert generators == ids.keys()


@pytest.mark.parametrize("delay", [-1, 50, 2000, 2001])
def test_read_as_of(db: sqlite3.Connection, delay: int) -> None:
    at = NOW + timedelta(milliseconds=delay)
    result = moment(db, snapshot(at=at, orders=[stop(updated_at=at)]))
    assert datetime.fromisoformat(result["received"]) == NOW
    assert datetime.fromisoformat(result["as_of"]) == at
    if 0 <= delay <= 2000:
        assert result["protection"] == "covered"
    else:
        assert result["protection"] == "unknown" and result["reason"] == "read_outside_window"


def test_read_crosses_regular_close(db: sqlite3.Connection) -> None:
    close = NOW.replace(hour=20)
    result = moment(db, snapshot(at=close), at=close - timedelta(milliseconds=1))
    assert result["protection"] == "gap"


@pytest.mark.parametrize("field", ["sign", "symbol"])
def test_wrong_position(db: sqlite3.Connection, field: str) -> None:
    read = snapshot()
    assert isinstance(read.position, Position)
    if field == "symbol":
        read.position.symbol = "OTHER"
    else:
        read.position.qty = "-10"
        read.expected_qty = Decimal("-10")
        read.open_orders = [stop(side="buy")]
    assert moment(db, read)["protection"] == "unknown"


def test_closed_limit(db: sqlite3.Connection) -> None:
    saturday = NOW + timedelta(days=3)
    child = stop(type="limit", limit_price="82", extended_hours=True)
    result = moment(db, snapshot(at=saturday, orders=[child], acting_limits={STOP}), at=saturday)
    assert result["protection"] == "gap"


def test_future_event_and_bad_context_keep_fill(db: sqlite3.Connection) -> None:
    ctx = dict(time=NOW, source="stored", values={"opaque": float("nan")}, reasons={})
    journal.record(
        db,
        PAPER,
        update("fill", 5, ref=10, units=10),
        received=NOW,
        context=ctx,
        evidence=snapshot(),
    )
    (doc,) = documents(db)
    (event,) = doc["moments"]
    assert doc["fill_count"] == 1
    assert event["protection"] == "unknown" and event["reason"] == "future_event"
    assert event["context"]["reasons"]["context"] == "invalid_or_future"


@pytest.mark.parametrize("final", ["canceled", "expired", "rejected"])
def test_tied_final_status(final: str) -> None:
    for events in permutations(["pending_new", "new", "pending_cancel", final]):
        with closing(journal.open_journal(Path(":memory:"))) as db:
            for event in events:
                journal.record(db, PAPER, update(event), received=NOW)
            assert documents(db)[0]["status"] == final


def test_history_reasons(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update(), received=NOW)
    assert documents(db)[0]["history_reasons"] == ["no_independent_audit"]
    journal.record(
        db,
        PAPER,
        update("fill", 1, NEXT, replaces=ENTRY, units=4, ref=20, filled_qty="10"),
        received=NOW + timedelta(seconds=1),
    )
    (doc,) = documents(db)
    assert doc["history_reasons"] == ["missing_fills", "missing_replaced"]
    assert doc["status"] == "unknown" and doc["history_complete"] == "unknown"


@pytest.mark.parametrize("kind", ["stop", "stop_limit"])
def test_manual_protection_from_read(db: sqlite3.Connection, kind: str) -> None:
    child = stop(type=kind, limit_price="81")
    journal.record(db, PAPER, update(), received=NOW, evidence=snapshot(orders=[child]))
    journal.record(db, PAPER, TradeUpdate(event="new", order=child, timestamp=NOW), received=NOW)
    entry, protective = documents(db)
    assert entry["role"] == "order" and protective["role"] == "protection"


@pytest.mark.parametrize("leg", ["take_profit", "stop_loss"])
def test_manual_oco(db: sqlite3.Connection, leg: str) -> None:
    fields: dict[str, Any] = dict(order_class="oco", side="sell", group_id=CLOSE)
    journal.record(db, PAPER, update(), received=NOW)
    for role, oid in [("stop_loss", STOP), ("take_profit", NEXT)]:
        event = (
            update("fill", 1, oid, units=10, ref=10, group_role=role, **fields)
            if role == leg
            else update("canceled", 2, oid, group_role=role, **fields)
        )
        journal.record(db, PAPER, event, received=event.timestamp)
    _, exit_doc = documents(db)
    assert exit_doc["role"] == "exit" and Decimal(exit_doc["filled_delta"]) == -10
    assert exit_doc["status"] == "filled"


def test_parent_changed_on_repeat(db: sqlite3.Connection) -> None:
    event = update("fill", units=1, ref=20)
    for parent in (None, NEXT, NEXT):
        journal.record(db, PAPER, event, received=NOW, parent_id=parent)
    (doc,) = documents(db)
    assert doc["role"] == "protection" and doc["fill_count"] == 1
    assert "parent_changed" in doc["history_reasons"]
    assert [m["parent"] for m in doc["moments"]] == ["", str(NEXT)]


def test_private_journal(tmp_path: Path) -> None:
    for alias in ["1" * 8, "DU" + "2" * 7, "sample@example.invalid", "127.0.0.1"]:
        with pytest.raises(ValidationError):
            journal.AccountKey(venue="IBKR", environment="PAPER", alias=alias)
    path = tmp_path / "private.db"
    with closing(journal.open_journal(path)) as db:
        journal.record(db, PAPER, update(client_order_id="private-value"), received=NOW)
        assert "private-value" not in json.dumps(db.execute("SELECT * FROM moments").fetchall())
        assert "private-value" not in json.dumps(documents(db))
        for suffix in ("", "-wal", "-shm"):
            assert (tmp_path / ("private.db" + suffix)).stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("field", ["position_qty", "price"])
def test_bad_optional_wire_field_keeps_execution(db: sqlite3.Connection, field: str) -> None:
    event = update("fill", units=10, ref=11)
    setattr(event, field, float("nan"))
    journal.record(db, PAPER, event, received=NOW, evidence=snapshot())
    (doc,) = documents(db)
    assert Decimal(doc["filled_delta"]) == 10
    assert doc["moments"][0]["reason"] == f"invalid_{field}"


@pytest.mark.parametrize("ours", [False, True])
def test_equal_time_confirmation(ours: bool) -> None:
    events = [
        update(),
        update("replaced", 1, replaced_by=NEXT),
        update("new", 1, NEXT, replaces=ENTRY, client_order_id="stop-next" if ours else ""),
    ]
    for sequence in permutations(events):
        with closing(journal.open_journal(Path(":memory:"))) as db:
            for event in sequence:
                journal.record(db, PAPER, event, received=event.timestamp)
            (doc,) = documents(db)
            assert doc["active"] == str(NEXT)
            assert doc["status"] == ("taken_over" if ours else "new")
            assert len(doc["taken_over"]) == int(ours)
            assert doc["history_reasons"] == ["no_independent_audit"]


def test_our_failed_replacement_does_not_take_over(db: sqlite3.Connection) -> None:
    for event in [
        update(),
        update("pending_replace", 1, replaced_by=NEXT),
        update("fill", 2, units=10, ref=11),
        update("rejected", 3, NEXT, replaces=ENTRY, client_order_id="stop-rejected"),
    ]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert doc["status"] == "filled" and doc["takeover"] is None and doc["taken_over"] == []
    assert Decimal(doc["filled_delta"]) == 10


def unresolved(db: sqlite3.Connection) -> list[dict[str, Any]]:
    return [
        json.loads(r) for (r,) in db.execute("SELECT record FROM unresolved_orders ORDER BY root")
    ]


def group_leg(kind: str, event: str, ms: int, **kwargs: Any) -> TradeUpdate:
    return update(
        event,
        ms,
        STOP,
        type="stop",
        stop_price="48",
        side="sell",
        order_class=kind,
        group_role="stop_loss",
        group_id=CLOSE,
        client_order_id=str(UUID(int=700)),
        **kwargs,
    )


@pytest.mark.parametrize("kind", ["oco", "oto", "bracket"])
@pytest.mark.parametrize("held", [True, False], ids=["held-fill", "fill-only"])
@pytest.mark.parametrize("arrival", ["cancel", "reconcile", "lost"])
@pytest.mark.parametrize("ours", [True, False], ids=["ours", "hand"])
def test_unread_group_parent(
    db: sqlite3.Connection, kind: str, held: bool, arrival: str, ours: bool
) -> None:
    if held:
        journal.record(db, PAPER, group_leg(kind, "held", 0), received=NOW)
        assert not documents(db)
        assert unresolved(db)[0]["origin"] == "unknown"
    fill = group_leg(kind, "fill", 1, units=10, ref=31, filled_qty="10")
    journal.record(db, PAPER, fill, received=fill.timestamp)
    assert not documents(db)
    (pending,) = unresolved(db)
    assert pending["origin"] == "unknown" and "unread_parent" in pending["history_reasons"]
    assert pending["fill_count"] == 1
    parent = update(
        "canceled",
        2,
        order_class=kind,
        group_id=CLOSE,
        group_role="take_profit" if kind == "oco" else "entry",
        client_order_id=(("oco-" if kind == "oco" else "noesis-") + "example")
        if ours
        else str(UUID(int=701)),
    )
    if arrival == "lost":
        journal.record(db, PAPER, fill, received=parent.timestamp)
        assert not documents(db) and unresolved(db) == [pending]
        return
    if arrival == "reconcile":
        journal.record(db, PAPER, parent.order, received=parent.timestamp, observation="reconcile")
    else:
        journal.record(db, PAPER, parent, received=parent.timestamp)
    assert not unresolved(db)
    if ours:
        assert not documents(db)
    else:
        (doc,) = documents(db)
        assert doc["origin"] == "manual" and doc["root"] == str(ENTRY)
        assert doc["fill_count"] == 1 and Decimal(doc["filled_delta"]) == -10
        assert doc["moments"][int(held)]["execution"] == str(UUID(int=31))


@pytest.mark.parametrize("when", [8, 20], ids=["before", "after"])
@pytest.mark.parametrize(
    ("action", "expected"), [("trade_bust", 0), ("trade_correct", -1), ("sibling", -4)]
)
def test_per_order_takeover(action: str, expected: int, when: int) -> None:
    hand: dict[str, Any] = dict(type="stop", side="sell", stop_price="48")
    owned: dict[str, Any] = hand | dict(replaces=STOP, client_order_id="stop-by-program")
    if action == "sibling":
        hand.update(order_class="oco", group_id=CLOSE, group_role="stop_loss")
        owned.update(order_class="oco", group_id=CLOSE, group_role="stop_loss")
        target: dict[str, Any] = dict(
            order_class="oco", group_id=CLOSE, group_role="take_profit", side="sell"
        )
        events = [
            update(**target),
            update("held", 1, STOP, **hand),
            update("partial_fill", when, units=4, ref=31, filled_qty="4", **target),
        ]
    else:
        events = [
            update("new", 0, STOP, **hand),
            update("partial_fill", 5, STOP, units=3, ref=31, filled_qty="3", **hand),
            update(action, when, STOP, units=1 if expected else None, ref=31, **hand),
        ]
    events.extend(
        [update("replaced", 10, STOP, replaced_by=NEXT, **hand), update("new", 11, NEXT, **owned)]
    )
    baseline = None
    for sequence in permutations(events):
        with closing(journal.open_journal(Path(":memory:"))) as db:
            for event in sequence:
                journal.record(db, PAPER, event, received=event.timestamp)
            assert not unresolved(db)
            (doc,) = documents(db)
            assert doc["status"] == "taken_over"
            assert Decimal(doc["filled_delta"]) == expected and doc["fill_count"] == int(
                bool(expected)
            )
            assert [e["id"] for e in doc["taken_over"]] == [str(NEXT)]
            assert all(e["origin"] == "manual" for e in doc["moments"])
            assert all(e["origin"] == "ours" for e in doc["taken_over"])
            if baseline is None:
                baseline = doc
            assert doc == baseline


def test_missing_first_replacement_cannot_shift_takeover(db: sqlite3.Connection) -> None:
    ours: dict[str, Any] = dict(replaces=ENTRY, client_order_id="stop-first")
    for event in [
        update(),
        update("new", 2, NEXT, **ours),
        update("partial_fill", 3, NEXT, units=4, ref=10, filled_qty="4", **ours),
        update("replaced", 4, NEXT, replaced_by=STOP, **ours),
        update("fill", 5, STOP, replaces=NEXT, units=6, ref=11, client_order_id="stop-later"),
    ]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert doc["takeover"] is None and doc["active"] is None and doc["status"] == "unknown"
    assert doc["fill_count"] == 0 and "missing_replaced" in doc["history_reasons"]
    assert [m["id"] for m in doc["moments"]] == [str(ENTRY)]
    assert [m["id"] for m in doc["taken_over"]] == [str(NEXT)] * 3 + [str(STOP)]


@pytest.mark.parametrize("cid", ["", str(UUID(int=420))], ids=["blank", "broker-uuid"])
def test_unattributed_stop_replacement(db: sqlite3.Connection, cid: str) -> None:
    fields: dict[str, Any] = dict(type="stop", stop_price="48", side="sell")
    event = update("fill", 2, NEXT, units=7, ref=20, replaces=ENTRY, client_order_id=cid, **fields)
    for item in [update(**fields), update("replaced", 1, replaced_by=NEXT, **fields), event]:
        journal.record(db, PAPER, item, received=item.timestamp)
    (doc,) = documents(db)
    assert doc["takeover"] is None and doc["fill_count"] == 0
    assert "unknown_replacement_author" in doc["history_reasons"]
    (pending,) = unresolved(db)
    assert pending["origin"] == "unknown" and pending["root"] == str(NEXT)
    assert "unknown_replacement_author" in pending["history_reasons"]
    journal.record(
        db,
        PAPER,
        event.order,
        received=NOW + timedelta(seconds=1),
        observation="reconcile",
        owned_ids=frozenset({cid or str(NEXT)}),
    )
    assert not unresolved(db)
    (resolved,) = documents(db)
    assert resolved["takeover"]["order"] == str(NEXT)
    assert resolved["fill_count"] == 0 and resolved["taken_over"][0]["origin"] == "ours"


def test_owned_fill_alone_without_confirmation(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update(), received=NOW)
    event = update("fill", 3, NEXT, replaces=ENTRY, client_order_id="stop-mine", units=7, ref=20)
    journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert doc["fill_count"] == 0 and doc["takeover"] is None
    assert "missing_replaced" in doc["history_reasons"]
    assert [item["id"] for item in doc["taken_over"]] == [str(NEXT)]


def test_manual_link_after_ours_is_not_ours(db: sqlite3.Connection) -> None:
    for event in [
        update("replaced", 1, replaced_by=NEXT),
        update(
            "replaced", 2, NEXT, replaces=ENTRY, replaced_by=CLOSE, client_order_id="stop-program"
        ),
        update("fill", 3, CLOSE, replaces=NEXT, client_order_id="by-hand", units=4, ref=12),
    ]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert [item["id"] for item in doc["taken_over"]] == [str(NEXT)]
    assert doc["moments"][-1]["origin"] == "manual" and Decimal(doc["filled_delta"]) == 4


def test_invalid_cumulative_keeps_fill(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update("fill", units=5, ref=9, filled_qty="NaN"), received=NOW)
    (doc,) = documents(db)
    assert doc["fill_count"] == 1 and "invalid_cumulative" in doc["history_reasons"]


def test_oco_nested_legs_without_group_id(db: sqlite3.Connection) -> None:
    child = stop(order_class="oco", status="filled", filled_qty="10")
    fill = TradeUpdate(event="fill", timestamp=NOW, order=child, qty=10, execution_id=UUID(int=999))
    journal.record(db, PAPER, fill, received=NOW)
    assert not documents(db) and unresolved(db)[0]["origin"] == "unknown"
    journal.record(db, PAPER, update(order_class="oco", legs=[child], side="sell"), received=NOW)
    (doc,) = documents(db)
    assert doc["root"] == str(ENTRY) and doc["role"] == "exit"
    assert doc["fill_count"] == 1 and not unresolved(db)


def test_target_is_root_when_stop_seen_first(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, group_leg("oco", "held", 0), received=NOW)
    event = update(
        "new", 1, order_class="oco", group_id=CLOSE, group_role="take_profit", side="sell"
    )
    journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert doc["root"] == str(ENTRY) and len(doc["moments"]) == 2
    assert not unresolved(db)


def test_existing_journal_is_tightened(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    path.touch()
    path.chmod(0o644)
    with closing(journal.open_journal(path)):
        assert path.stat().st_mode & 0o777 == 0o600


def test_journal_refuses_symlink(tmp_path: Path) -> None:
    path = tmp_path / "link.db"
    target = tmp_path / "target.db"
    target.touch()
    path.symlink_to(target)
    with pytest.raises(OSError):
        journal.open_journal(path).close()
    assert not target.read_bytes()


@pytest.mark.parametrize(
    "read",
    [
        snapshot(at=NOW - timedelta(milliseconds=1)),
        snapshot(complete=False),
        snapshot(for_order=NEXT),
    ],
    ids=["old", "incomplete", "other"],
)
def test_inapplicable_read_has_no_links(db: sqlite3.Connection, read: journal.BrokerRead) -> None:
    assert moment(db, read)["linked"] == []
    journal.record(db, PAPER, TradeUpdate(event="new", order=stop(), timestamp=NOW), received=NOW)
    assert documents(db)[1]["role"] == "order"


@pytest.mark.parametrize("module", ["tier0_sota.live.execution", "tier0_sota.engine"])
@pytest.mark.parametrize(
    "failure", [ImportError, RuntimeError, OSError, AttributeError, ValueError]
)
def test_import_failure_keeps_event(
    db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch, module: str, failure: type[Exception]
) -> None:
    import builtins

    original = builtins.__import__

    def fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == module:
            raise failure("private exception details")
        return original(name, *args, **kwargs)

    read = (
        snapshot()
        if module.endswith("execution")
        else snapshot(
            at=NIGHT,
            orders=[stop(type="limit", limit_price="82", extended_hours=True)],
            acting_limits={STOP},
        )
    )
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", fail_import)
        journal.record(
            db, PAPER, update("fill", units=10, ref=31), received=read.time, evidence=read
        )
    (doc,) = documents(db)
    (event,) = doc["moments"]
    assert doc["fill_count"] == 1 and event["protection"] == "unknown"
    assert event["reason"] == f"import_failed:{failure.__name__}"


def test_sparse_fill_retains_earlier_leg_identity(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, group_leg("oco", "held", 0), received=NOW)
    event = update("fill", 1, STOP, side="sell", units=5, ref=30)
    journal.record(db, PAPER, event, received=event.timestamp)
    assert not documents(db)
    assert "unread_parent" in unresolved(db)[0]["history_reasons"]
    parent = update(
        "canceled",
        2,
        group_role="take_profit",
        group_id=CLOSE,
        order_class="oco",
        client_order_id="oco-parent",
    )
    journal.record(db, PAPER, parent, received=parent.timestamp)
    assert not documents(db) and not unresolved(db)


def test_named_hand_replacement_of_program_order(db: sqlite3.Connection) -> None:
    original = update(
        "replaced", replaced_by=NEXT, client_order_id="stop-program", type="stop", side="sell"
    )
    later = update(
        "fill",
        3,
        NEXT,
        replaces=ENTRY,
        client_order_id="hand-edited",
        units=4,
        ref=11,
        side="sell",
        type="stop",
    )
    for event in (later, original):
        journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert doc["origin"] == "manual" and doc["root"] == str(NEXT)
    assert Decimal(doc["filled_delta"]) == -4 and not doc["taken_over"]


def test_ownership_evidence_on_replay(db: sqlite3.Connection) -> None:
    original = update("replaced", replaced_by=NEXT, type="stop", side="sell")
    replacement = update("fill", 3, NEXT, replaces=ENTRY, units=6, ref=20, side="sell", type="stop")
    for event in (original, replacement):
        journal.record(db, PAPER, event, received=event.timestamp)
    assert unresolved(db)[0]["origin"] == "unknown"
    journal.record(
        db,
        PAPER,
        replacement,
        received=NOW + timedelta(seconds=1),
        owned_ids=frozenset({str(NEXT)}),
    )
    assert not unresolved(db)
    (doc,) = documents(db)
    assert doc["takeover"]["order"] == str(NEXT) and doc["fill_count"] == 0
    assert doc["taken_over"][0]["owned"] and doc["taken_over"][0]["origin"] == "ours"
    assert doc["taken_over"][0]["received"] == replacement.timestamp.isoformat()


def test_calendar_import_failure_is_unknown(
    db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed_calendar() -> None:
        raise ImportError("not available")

    monkeypatch.setattr(journal, "get_xnys_calendar", failed_calendar)
    result = moment(db, snapshot())
    assert result["protection"] == "unknown" and result["reason"] == "import_failed:ImportError"


def test_replacement_missing_middle_read(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update("replaced", replaced_by=NEXT), received=NOW)
    last = update("fill", 3, CLOSE, replaces=NEXT, units=2, ref=51)
    journal.record(db, PAPER, last, received=last.timestamp)
    (doc,) = documents(db)
    assert "missing_replaced" in doc["history_reasons"] and doc["active"] is None
    assert doc["fill_count"] == 1


def test_only_later_replaced_event_cannot_start_takeover(db: sqlite3.Connection) -> None:
    for event in [
        update(),
        update(
            "replaced", 2, NEXT, replaces=ENTRY, replaced_by=CLOSE, client_order_id="stop-first"
        ),
        update("new", 3, CLOSE, replaces=NEXT, client_order_id="stop-next"),
    ]:
        journal.record(db, PAPER, event, received=event.timestamp)
    (doc,) = documents(db)
    assert len(doc["taken_over"]) == 2 and doc["takeover"] is None
    assert "missing_replaced" in doc["history_reasons"] and doc["active"] is None


def test_explicit_parent_settles_unmatched_group_leg(db: sqlite3.Connection) -> None:
    leg = group_leg("oto", "fill", 1, units=7, ref=43)
    journal.record(db, PAPER, leg, received=leg.timestamp, parent_id=ENTRY)
    assert not documents(db) and "unread_parent" in unresolved(db)[0]["history_reasons"]
    journal.record(db, PAPER, update(client_order_id="noesis-ours"), received=NOW)
    assert not documents(db) and not unresolved(db)


def test_stop_origin_survives_missing_type_on_replacement(db: sqlite3.Connection) -> None:
    journal.record(db, PAPER, update("replaced", type="stop", replaced_by=NEXT), received=NOW)
    journal.record(db, PAPER, update(oid=NEXT, replaces=ENTRY, type=None), received=NOW)
    assert "unknown_replacement_author" in unresolved(db)[0]["history_reasons"]
