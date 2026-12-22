"""Offline manual order observations. Dedicated SQLite file, display and record only."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from alpaca.trading.models import Order, Position, TradeUpdate
from pydantic import AwareDatetime, BaseModel, Field, JsonValue, StrictBool, TypeAdapter

from tier0_sota.engine import classify_us_equity_session_et

# Kept in parity with runner without importing its scanner or loading any lane.
_OWN = ("noesis-", "exit-", "stop-", "regt-", "adopted-", "adr0040-")
_CLOCK = TypeAdapter(AwareDatetime)
_STOPS = {"stop", "stop_limit", "trailing_stop"}


class AccountKey(BaseModel, frozen=True, extra="forbid"):
    venue: Literal["ALPACA", "IBKR"]
    environment: Literal["PAPER", "LIVE"]
    alias: str = Field(pattern=r"^\S+$")


class Context(BaseModel, extra="forbid"):
    time: AwareDatetime
    source: str = Field(pattern=r"\S")
    values: dict[str, JsonValue]
    reasons: dict[str, str]


class BrokerRead(BaseModel, extra="forbid", allow_inf_nan=False):
    """Contemporaneous account read. Empty means read and absent, None means unread.

    linked contains exclusively matched protective IDs. acting_limits requires independent
    evidence that a protective exit is executable now, beyond a resting limit's presence.
    """

    account: AccountKey
    for_order: UUID
    time: AwareDatetime
    source: str
    complete: StrictBool | None = None
    unambiguous: StrictBool | None = None
    broker_verified: StrictBool | None = None
    position: Position | Literal["flat"] | None = None
    expected_qty: Decimal | None = None
    open_orders: list[Order] | None = None
    linked: set[UUID] | None = None
    acting_limits: set[UUID] | None = None


def _number(raw: object) -> Decimal:
    value = Decimal(str(raw))
    if not value.is_finite():
        raise ValueError("nonfinite quantity")
    return value


def _protection(
    key: AccountKey, entry: Order, at: datetime, read: BrokerRead | None, reported: float | None
) -> tuple[str, str, Decimal | None]:
    symbol = entry.symbol
    unknown = ("unknown", "incomplete_broker_read", None)
    if (
        read is None
        or read.account != key
        or read.for_order != entry.id
        or read.time != at
        or read.complete is not True
        or read.unambiguous is not True
        or read.position is None
        or read.open_orders is None
        or read.expected_qty is None
        or read.linked is None
    ):
        return unknown
    if key.venue == "IBKR":
        if read.broker_verified is not True or read.source != "IBKR_BROKER":
            return unknown
    elif read.source != "ALPACA_OPEN_ORDERS" or read.broker_verified is False:
        return unknown

    try:
        pos = read.position
        qty = Decimal(0) if pos == "flat" else _number(pos.qty)
        if pos != "flat" and (pos.symbol != symbol or (qty > 0) != (pos.side == "long")):
            return unknown
        if qty != read.expected_qty or (reported is not None and qty != _number(reported)):
            return "unknown", "position_disagrees", None
        session = classify_us_equity_session_et(int(at.timestamp() * 1_000_000_000))
        working: dict[UUID, Order] = {}
        covered = Decimal(0)
        groups = set()
        for order in read.open_orders:
            if order.id not in read.linked:
                continue
            if order.id in working:
                if working[order.id] != order:
                    return "unknown", "conflicting_replay", None
                continue
            working[order.id] = order
            if order.id == entry.id or order.symbol != symbol or not order.side or not order.type:
                return unknown
            if order.status in {"pending_replace", "pending_cancel", "suspended"}:
                return "unknown", "uncertain_lifecycle", None
            if order.status not in {"new", "partially_filled"}:
                continue
            if qty and order.side != ("sell" if qty > 0 else "buy"):
                continue
            updated = _CLOCK.validate_python(order.updated_at)
            if order.replaced_by or order.group_role == "entry" or updated > at:
                return unknown
            if order.type in _STOPS:
                if session != "RTH":
                    continue
                trail = order.trail_price or order.trail_percent
                trigger = trail if order.type == "trailing_stop" else order.stop_price
                if _number(trigger) <= 0:
                    return unknown
            elif order.type == "limit":
                if read.acting_limits is None:
                    return unknown
                if order.id not in read.acting_limits or session == "CLOSED":
                    continue
                if session != "RTH" and not order.extended_hours:
                    continue
            else:
                continue
            if order.type in {"stop_limit", "limit"} and _number(order.limit_price) <= 0:
                return unknown
            if order.group_id and order.group_id in groups:
                return "unknown", "exclusive_legs", None
            groups.add(order.group_id)
            total, filled = _number(order.qty), _number(order.filled_qty)
            if not 0 <= filled <= total:
                return unknown
            covered += total - filled
        active = {o.id for o in working.values() if o.status in {"new", "partially_filled"}}
        if any(o.replaces in active for o in working.values()):
            return "unknown", "overlapping_replacement", None
    except (InvalidOperation, ValueError):
        return unknown
    if covered > abs(qty):
        return "unknown", "overhang", None
    if not qty:
        return "unknown", "flat_now", Decimal(0)
    if covered < abs(qty):
        return "gap", "uncovered", abs(qty) - covered
    return "covered", "working_quantity", Decimal(0)


def open_journal(path: Path) -> sqlite3.Connection:
    """The caller owns and closes this dedicated connection."""
    db = sqlite3.connect(path)
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS moments (
            account TEXT, symbol TEXT, identity TEXT, fact TEXT, observation TEXT,
            PRIMARY KEY(account,identity));
        CREATE INDEX IF NOT EXISTS by_symbol ON moments(account,symbol);
        CREATE TABLE IF NOT EXISTS manual_orders (
            account TEXT, symbol TEXT, root TEXT, record TEXT, PRIMARY KEY(account,root));
    """)
    return db


def record(
    db: sqlite3.Connection,
    key: AccountKey,
    update: TradeUpdate | Order,
    *,
    received: datetime,
    context: Mapping[str, Any] | None = None,
    evidence: BrokerRead | None = None,
    observation: Literal["gap", "reconcile"] | None = None,
    parent_id: UUID | None = None,
    owned_ids: frozenset[str] = frozenset(),
) -> None:
    """Append a broker fact or an explicit gap/reconciliation against a known Order.

    Replays retain first receipt. A trade_correct supplies the corrected quantity and
    original execution ID. Broker legs, role tags or explicit parent IDs identify children.
    """
    at = _CLOCK.validate_python(received).astimezone(UTC)
    if isinstance(update, TradeUpdate):
        if observation:
            raise ValueError("observation requires Order")
        order, event = update.order, update.event.lower()
        ts = _CLOCK.validate_python(update.timestamp).astimezone(UTC)
        execution, qty, reported = update.execution_id, update.qty, update.position_qty
    else:
        if observation not in {"gap", "reconcile"}:
            raise ValueError("missing observation")
        order, event, ts = update, observation, at
        execution = qty = reported = None
    if not order.symbol or not order.symbol.strip() or ts > at:
        raise ValueError("missing symbol or future event")
    ctx = Context.model_validate(context) if context is not None else None
    if ctx and (
        ctx.time > at
        or any(not v.strip() for v in ctx.reasons.values())
        or (not ctx.values and not ctx.reasons)
        or any(v is None and k not in ctx.reasons for k, v in ctx.values.items())
    ):
        raise ValueError("future context or missing reason")
    verdict, reason, uncovered = _protection(key, order, at, evidence, reported)
    if event == "gap":
        verdict, reason, uncovered = "unknown", "event_gap", None
    cid = order.client_order_id.strip()
    oid = str(order.id)
    fill = event in {"partial_fill", "fill", "trade_correct", "trade_bust"}
    identity = f"{oid}/{event}/{ts.isoformat()}/{execution or ''}"
    if event in {"partial_fill", "fill"}:
        identity = str(execution) if execution else f"{oid}/fill/{order.filled_qty or ts}"
    signed = None
    if fill and qty is not None and order.side and _number(qty) > 0:
        signed = str(_number(qty) * (1 if order.side == "buy" else -1))
    fact = order.model_dump(mode="json", exclude={"legs"}) | dict(
        event=event,
        time=ts.isoformat(),
        execution=str(execution or ""),
        signed=signed,
        position_qty=reported,
        price=update.price if isinstance(update, TradeUpdate) else None,
    )
    moment = dict(
        received=at.isoformat(),
        parent=str(parent_id or ""),
        owned=cid.lower().startswith(_OWN) or cid in owned_ids,
        legs=[str(o.id) for o in order.legs or []],
        context=ctx.model_dump(mode="json") if ctx else {"reasons": {"context": "absent"}},
        protection=verdict,
        reason=reason,
        uncovered=str(uncovered) if uncovered is not None else None,
        source=evidence.source if evidence else None,
        read_time=evidence.time.isoformat() if evidence else None,
        broker_verified=evidence.broker_verified if evidence else None,
        reconciled_qty=str(evidence.expected_qty)
        if evidence and reason in {"flat_now", "uncovered", "working_quantity", "overhang"}
        else None,
    )
    account = key.model_dump_json()
    raw = json.dumps(fact, allow_nan=False)
    with db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute(
            "SELECT symbol,fact FROM moments WHERE account=? AND identity=?", (account, identity)
        ).fetchone()
        if previous:
            if previous != (order.symbol, raw):
                raise ValueError("conflicting replay")
            return
        db.execute(
            "INSERT INTO moments VALUES (?,?,?,?,?)",
            (account, order.symbol, identity, raw, json.dumps(moment, allow_nan=False)),
        )
        _project(db, account, order.symbol)


def _project(db: sqlite3.Connection, account: str, symbol: str) -> None:
    """Resolve out-of-order links without rereading or reclassifying past evidence."""
    rows = db.execute(
        "SELECT fact,observation FROM moments WHERE account=? AND symbol=? "
        "ORDER BY json_extract(fact,'$.time'),CASE json_extract(fact,'$.event') "
        "WHEN 'new' THEN 1 WHEN 'partial_fill' THEN 2 WHEN 'trade_correct' THEN 4 "
        "WHEN 'trade_bust' THEN 5 WHEN 'accepted' THEN 0 ELSE 3 END,identity",
        (account, symbol),
    )
    events = [json.loads(f) | json.loads(m) for f, m in rows]
    parents: dict[str, str] = {}
    excluded = set()
    entries = {
        e["group_id"]: e["id"] for e in events if e["group_role"] == "entry" and e["group_id"]
    }
    for e in events:
        oid = e["id"]
        entry = entries.get(e["group_id"])
        child = entry and oid != entry and not e["group_role"] and not e["replaces"]
        if e["owned"] or e["parent"] or child or e["group_role"] in {"take_profit", "stop_loss"}:
            excluded.add(oid)
        excluded.update(e["legs"])
        if e["replaces"] and parents.setdefault(oid, e["replaces"]) != e["replaces"]:
            raise ValueError("conflicting predecessor")
        successor = e["replaced_by"]
        if successor and e["status"] == "replaced" and parents.setdefault(successor, oid) != oid:
            raise ValueError("conflicting successor")
    chains = defaultdict(list)
    for e in events:
        root = e["id"]
        seen = set()
        while root in parents:
            if root in seen:
                raise ValueError("cyclic replacement")
            seen.add(root)
            root = parents[root]
        chains[root].append(e)
    db.execute("DELETE FROM manual_orders WHERE account=? AND symbol=?", (account, symbol))
    for root, history in chains.items():
        if excluded.intersection(e["id"] for e in history) or root in excluded:
            continue
        active = root
        states = {}
        fills = {}
        missing = False
        for e in history:
            event = e["event"]
            if event in {"partial_fill", "fill", "trade_correct", "trade_bust"}:
                ref = e["execution"]
                if event in {"trade_correct", "trade_bust"} and ref not in fills:
                    missing = True
                elif event == "trade_bust":
                    del fills[ref]
                elif e["signed"] is None:
                    missing = True
                else:
                    fills[ref or (e["id"], e["filled_qty"] or e["time"])] = Decimal(e["signed"])
            if event not in {"gap", "reconcile", "trade_correct", "trade_bust"}:
                states[e["id"]] = e["status"]
                if event == "replaced" and e["status"] == "replaced" and e["replaced_by"]:
                    active = e["replaced_by"]
        doc = dict(
            account=json.loads(account),
            symbol=symbol,
            root=root,
            active=active,
            status=states.get(active, "unknown"),
            display_and_record_only=True,
            moments=history,
            fill_count=len(fills),
            filled_delta=None if missing else str(sum(fills.values())),
            history_complete="unknown"
            if missing or any(e["event"] == "gap" for e in history)
            else "unverified",
        )
        db.execute(
            "INSERT INTO manual_orders VALUES (?,?,?,?)", (account, symbol, root, json.dumps(doc))
        )
