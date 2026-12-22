"""Offline manual order observations. Dedicated SQLite file, display and record only."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from alpaca.trading.models import Order, Position, TradeUpdate
from pydantic import AwareDatetime, BaseModel, Field, JsonValue, StrictBool, TypeAdapter

from tier0_sota.discovery import get_xnys_calendar

# Producer parity is checked without loading any execution lane at import.
_OWN = ("noesis-", "exit-", "stop-", "regt-", "adopted-", "adr0040-", "ibkr-", "oco-")
_CLOCK = TypeAdapter(AwareDatetime)
_number = TypeAdapter(Decimal).validate_python
_FILLS = {"partial_fill", "fill", "trade_correct", "trade_bust"}
_STOPS = {"stop", "stop_limit", "trailing_stop"}


class AccountKey(BaseModel, frozen=True, extra="forbid"):
    venue: Literal["ALPACA", "IBKR"]
    environment: Literal["PAPER", "LIVE"]
    alias: str = Field(pattern=r"^[A-Za-z][A-Za-z_-]{0,31}$")


class Context(BaseModel, extra="forbid", allow_inf_nan=False):
    time: AwareDatetime
    source: str = Field(pattern=r"\S")
    values: dict[str, JsonValue]
    reasons: dict[str, str]


class BrokerRead(BaseModel, extra="forbid", allow_inf_nan=False):
    """Unread fields are None. Linked IDs are exclusive, acting limits independently proven."""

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

    def matches(self, key: AccountKey, oid: UUID) -> bool:
        if self.account != key or self.for_order != oid or self.unambiguous is not True:
            return False
        if key.venue == "IBKR":
            return self.broker_verified is True and self.source == "IBKR_BROKER"
        return self.broker_verified is not False and self.source == "ALPACA_OPEN_ORDERS"


def _protection(
    entry: Order, at: datetime, read: BrokerRead | None, reported: float | None
) -> tuple[str, str, Decimal | None]:
    unknown = ("unknown", "incomplete_broker_read", None)
    if read is None or read.complete is not True:
        return unknown
    if read.position is None or read.open_orders is None or read.linked is None:
        return unknown
    if not at <= read.time <= at + timedelta(seconds=2):
        return "unknown", "read_outside_window", None
    try:
        pos = read.position
        qty = Decimal(0) if pos == "flat" else _number(pos.qty)
        if pos != "flat" and (pos.symbol != entry.symbol or (qty > 0) != (pos.side == "long")):
            return unknown
        if qty != read.expected_qty or (reported is not None and qty != _number(reported)):
            return "unknown", "position_disagrees", None
        minute = read.time.astimezone(UTC).replace(second=0, microsecond=0)
        rth = get_xnys_calendar().is_open_on_minute(minute)
        price = None if pos == "flat" or pos.current_price is None else _number(pos.current_price)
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
            if order.id == entry.id or order.symbol != entry.symbol:
                return unknown
            updated = _CLOCK.validate_python(order.updated_at)
            if not order.side or not order.type or updated > read.time:
                return unknown
            total, filled = _number(order.qty), _number(order.filled_qty)
            if not 0 <= filled <= total:
                return unknown
            if order.type in _STOPS:
                from tier0_sota.live.execution import classify_stop_order_protection

                result = classify_stop_order_protection(
                    order,
                    side="LONG" if qty >= 0 else "SHORT",
                    session="RTH" if rth else "CLOSED",
                    market_price=price,
                )
                if result.state == "UNKNOWN":
                    return "unknown", result.reason, None
                if not result.counts_as_executable_cover:
                    continue
                trail = order.trail_price or order.trail_percent
                if order.type == "trailing_stop" and _number(trail) <= 0:
                    return unknown
            elif order.type == "limit":
                from tier0_sota.engine import classify_us_equity_session_et

                if order.status in {"pending_replace", "pending_cancel", "suspended"}:
                    return unknown
                exit_side = "sell" if qty >= 0 else "buy"
                if order.status not in {"new", "partially_filled"} or order.side != exit_side:
                    continue
                if read.acting_limits is None or _number(order.limit_price) <= 0:
                    return unknown
                if order.id not in read.acting_limits:
                    continue
                if not rth and (
                    not order.extended_hours
                    or classify_us_equity_session_et(int(minute.timestamp()) * 10**9) == "CLOSED"
                ):
                    continue
            else:
                continue
            if order.replaced_by or order.group_role == "entry":
                return unknown
            if order.group_id and order.group_id in groups:
                return "unknown", "exclusive_legs", None
            groups.add(order.group_id)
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
    if path != Path(":memory:"):
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "rb") as file:
            os.fchmod(file.fileno(), 0o600)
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
        CREATE TABLE IF NOT EXISTS unresolved_orders (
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
    """Keep first receipt. Corrections cite the original execution ID."""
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
    if not order.symbol or not order.symbol.strip():
        raise ValueError("missing symbol")
    try:
        ctx = Context.model_validate(context) if context is not None else None
        if ctx and (
            ctx.time > at
            or any(not v.strip() for v in ctx.reasons.values())
            or (not ctx.values and not ctx.reasons)
            or any(v is None and k not in ctx.reasons for k, v in ctx.values.items())
        ):
            raise ValueError
        captured = ctx.model_dump(mode="json") if ctx else {"reasons": {"context": "absent"}}
    except ValueError:
        captured = {"reasons": {"context": "invalid_or_future"}}
    matched = evidence if evidence and evidence.matches(key, order.id) else None
    verdict, reason, uncovered = _protection(order, at, matched, reported)
    if reason in {"read_outside_window", "incomplete_broker_read"}:
        matched = None
    if event == "gap" or ts > at:
        reason = "event_gap" if event == "gap" else "future_event"
        verdict, uncovered = "unknown", None
    cid = order.client_order_id
    oid = str(order.id)
    identity = f"{oid}/{event}/{ts.isoformat()}/{execution or ''}"
    if event in {"partial_fill", "fill"}:
        identity = str(execution) if execution else f"{oid}/fill/{order.filled_qty or ts}"
    signed = None
    if event in _FILLS and qty and order.side and math.isfinite(qty) and qty > 0:
        signed = str(_number(qty) * (1 if order.side == "buy" else -1))
    fact = order.model_dump(mode="json", exclude={"legs", "client_order_id"}) | dict(
        event=event,
        time=ts.isoformat(),
        execution=str(execution or ""),
        signed=signed,
        position_qty=reported,
        price=update.price if isinstance(update, TradeUpdate) else None,
    )
    for field in ("position_qty", "price"):
        if isinstance(value := fact[field], float) and not math.isfinite(value):
            fact[field] = None
            verdict, reason, uncovered = "unknown", f"invalid_{field}", None
    moment = dict(
        received=at.isoformat(),
        parent=str(parent_id or ""),
        owned=cid.startswith(_OWN) or cid in owned_ids,
        legs=[str(o.id) for o in order.legs or []],
        context=captured,
        linked=sorted(map(str, matched.linked or ())) if matched else [],
        protection=verdict,
        reason=reason,
        uncovered=str(uncovered) if uncovered is not None else None,
        source=evidence.source if evidence else None,
        as_of=evidence.time.isoformat() if evidence else None,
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
            "SELECT fact,observation FROM moments WHERE account=? AND identity=?",
            (account, identity),
        ).fetchone()
        if previous:
            if previous[0] != raw:
                raise ValueError("conflicting replay")
            if json.loads(previous[1])["parent"] == moment["parent"]:
                return
            identity += f"/parent/{parent_id}"
            raw = json.dumps(
                fact | {"event": "parent_changed", "time": at.isoformat(), "signed": None}
            )
        db.execute(
            "INSERT INTO moments VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
            (account, order.symbol, identity, raw, json.dumps(moment, allow_nan=False)),
        )
        _project(db, account, order.symbol)


def _project(db: sqlite3.Connection, account: str, symbol: str) -> None:
    """Resolve out-of-order links without rereading or reclassifying past evidence."""
    rows = db.execute(
        "SELECT fact,observation FROM moments WHERE account=? AND symbol=? "
        "ORDER BY json_extract(fact,'$.time'),CASE json_extract(fact,'$.event') "
        "WHEN 'pending_new' THEN 0 WHEN 'accepted' THEN 1 WHEN 'new' THEN 2 "
        "WHEN 'partial_fill' THEN 3 WHEN 'trade_correct' THEN 6 WHEN 'trade_bust' THEN 7 "
        "ELSE 4 + (json_extract(fact,'$.status') IN "
        "('filled','replaced','canceled','expired','rejected')) END,identity",
        (account, symbol),
    )
    events = [json.loads(f) | json.loads(m) for f, m in rows]
    parents = defaultdict(set)
    children = set()
    owned = {e["id"] for e in events if e["owned"]}
    ids = {e["id"] for e in events}
    protections = {oid for e in events for oid in e["linked"]}
    entries = {e["group_id"] for e in events if e["group_id"] and e["group_role"] == "entry"}
    oco = {}
    confirmed = set()
    for e in events:
        oid, group = e["id"], e["group_id"]
        if e["order_class"] == "oco":
            if group and not e["replaces"]:
                oco.setdefault(group, oid)
                if e["group_role"] == "take_profit":
                    oco[group] = oid
            oco.update(dict.fromkeys(e["legs"], oid))
        else:
            children.update(e["legs"])
            if e["group_role"] in {"stop_loss", "take_profit"} or (
                group in entries and not e["group_role"] and not e["replaces"]
            ):
                children.add(oid)
        if e["replaces"]:
            parents[oid].add(e["replaces"])
        if e["event"] == e["status"] == "replaced" and e["replaced_by"]:
            parents[e["replaced_by"]].add(oid)
            confirmed.add(e["replaced_by"])
    chains = defaultdict(list)
    unresolved = {}
    for e in events:
        root = e["id"]
        seen = set()
        while root in parents:
            if root in seen or len(parents[root]) != 1:
                unresolved[root] = "invalid_lineage"
                break
            seen.add(root)
            root = next(iter(parents[root]))
        if root not in ids:
            unresolved[root] = "unread_predecessor"
        if root not in unresolved:
            root = oco.get(e["group_id"], oco.get(root, root))
        chains[root].append(e)
    db.execute("DELETE FROM manual_orders WHERE account=? AND symbol=?", (account, symbol))
    db.execute("DELETE FROM unresolved_orders WHERE account=? AND symbol=?", (account, symbol))
    for root, history in chains.items():
        if root in owned or root in children:
            continue
        active = root
        states = {}
        fills = {}
        reasons = set()
        takeover = None
        manual, taken = [], []
        for e in history:
            event, oid = e["event"], e["id"]
            if e["replaces"] and oid not in confirmed and event in {"new", "fill", "partial_fill"}:
                reasons.add("missing_replaced")
            if takeover or (oid in owned and (oid in confirmed or event in _FILLS)):
                taken.append(e)
                continue
            manual.append(e)
            if event in {"gap", "parent_changed"}:
                reasons.add(event)
                continue
            if event in _FILLS:
                ref = e["execution"]
                if event in {"trade_correct", "trade_bust"} and ref not in fills:
                    reasons.add("unmatched_fill")
                elif event == "trade_bust":
                    del fills[ref]
                elif e["signed"] is None:
                    reasons.add("unmatched_fill")
                else:
                    fills[ref or (oid, e["filled_qty"] or e["time"])] = Decimal(e["signed"])
            if event not in {"reconcile", "trade_correct", "trade_bust"}:
                states[oid] = e["status"]
            if event == e["status"] == "replaced" and e["replaced_by"]:
                active = e["replaced_by"]
                if active in owned:
                    takeover = {"time": e["time"], "order": active}
            if e["order_class"] == "oco" and event == "fill":
                active = oid
            try:
                if _number(e["filled_qty"] or 0) > sum(map(abs, fills.values())):
                    reasons.add("missing_fills")
            except ValueError:
                reasons.add("invalid_cumulative")
        if root in unresolved:
            reasons.add(unresolved[root])
        if root in unresolved or "missing_replaced" in reasons:
            active = None
        role = "exit" if any(e["order_class"] == "oco" for e in history) else "order"
        if any(e["id"] in protections or e["parent"] for e in history):
            role = "protection"
        doc = dict(
            account=json.loads(account),
            symbol=symbol,
            root=root,
            active=active,
            origin="unknown" if root in unresolved else "manual",
            role=role,
            status="taken_over" if takeover else states.get(active, "unknown"),
            takeover=takeover,
            taken_over=taken,
            display_and_record_only=True,
            moments=manual,
            fill_count=len(fills),
            filled_delta=None if "unmatched_fill" in reasons else str(sum(fills.values())),
            history_reasons=sorted(reasons or {"no_independent_audit"}),
            history_complete="unknown" if reasons else "unverified",
        )
        row = (account, symbol, root, json.dumps(doc))
        if root in unresolved:
            db.execute("INSERT INTO unresolved_orders VALUES (?,?,?,?)", row)
        else:
            db.execute("INSERT INTO manual_orders VALUES (?,?,?,?)", row)
