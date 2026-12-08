"""Read-only Alpaca paper reconciliation. No orders, live endpoints, or credential discovery.

Run without flags to refresh the receipt; exit 2 means DELTA or unverifiable.
--summary reads existing evidence without contacting a broker or publishing anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import duckdb
from alpaca.trading.client import TradingClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tier0_sota.live import merit  # noqa: E402
from tier0_sota.research import paper_lane_duckdb_config  # noqa: E402

DELTA = "RECONCILIATION_DELTA"
SYMBOL = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")


def _paper_client(lane):
    key = os.environ.get(f"{lane}_API_KEY")
    secret = os.environ.get(f"{lane}_SECRET" if lane == "ALPACA_PA1" else f"{lane}_SECRET_KEY")
    if not (key and secret):
        return None
    return TradingClient(key, secret, paper=True)


def _amount(symbol, side, qty, *, broker):
    side = str(getattr(side, "value", side)).upper()
    if not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol) or side not in merit.LEGS:
        raise ValueError("malformed open position")
    n = Decimal(str(qty))
    if not n.is_finite() or n == 0 or n < 0 and not (broker and side == "SHORT"):
        raise ValueError("malformed position quantity")
    return (symbol, side), abs(n)


def _to_utc_dt(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _snapshot(path):
    with duckdb.connect(str(path), read_only=True, config=dict(paper_lane_duckdb_config())) as db:
        db.execute("BEGIN TRANSACTION")
        ids = db.execute(
            "SELECT DISTINCT sha256(CAST(account_id AS VARCHAR)) FROM paper_daily_fuse"
        ).fetchall()
        tables = {r[0] for r in db.execute("SHOW TABLES").fetchall()}
        cols = {r[0] for r in db.execute("DESCRIBE paper_entry_decisions").fetchall()}
        if "decided_at" in cols and "adopted_external" in cols:
            query = (
                "SELECT symbol, side, entry_qty, decided_at, adopted_external "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            )
        elif "decided_at" in cols:
            query = (
                "SELECT symbol, side, entry_qty, decided_at, FALSE "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            )
        elif "adopted_external" in cols:
            query = (
                "SELECT symbol, side, entry_qty, NULL, adopted_external "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            )
        else:
            query = (
                "SELECT symbol, side, entry_qty, NULL, FALSE "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            )
        rows = db.execute(query).fetchall()
        qty: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
        ledger_problems = []
        if rows:
            if "paper_tca_fills" not in tables:
                ledger_problems.append({"kind": "FILL_EVIDENCE_MISSING"})
            requested: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
            min_decided = {}
            for sym, side, n, decided_at, adopted in rows:
                if bool(adopted):
                    ledger_problems.append({"kind": "OPEN_ADOPTED_FILL_EVIDENCE_MISSING"})
                    continue
                key, amount = _amount(sym, side, n, broker=False)
                decided_dt = _to_utc_dt(decided_at)
                if decided_dt is None:
                    ledger_problems.append({"kind": "OPEN_DECISION_TIMESTAMP_MISSING"})
                    continue
                requested[key] += amount
                if key not in min_decided or decided_dt < min_decided[key]:
                    min_decided[key] = decided_dt
            if not ledger_problems:
                for (sym, side), req_amount in sorted(requested.items()):
                    entry_side = "BUY" if side == "LONG" else "SELL"
                    exit_side = "SELL" if side == "LONG" else "BUY"
                    since = min_decided[(sym, side)] - timedelta(seconds=5)
                    fills = db.execute(
                        "SELECT UPPER(CAST(side AS VARCHAR)), filled_qty FROM paper_tca_fills "
                        "WHERE symbol = ? AND TRY_CAST(ts_utc AS TIMESTAMPTZ) >= ?",
                        [sym, since],
                    ).fetchall()
                    entry_filled = Decimal("0")
                    exit_filled = Decimal("0")
                    for fill_side, filled_qty in fills:
                        if filled_qty is None:
                            ledger_problems.append({"kind": "FILL_LEDGER_INCONSISTENT"})
                            break
                        amt = Decimal(str(filled_qty))
                        if not amt.is_finite() or amt < 0:
                            ledger_problems.append({"kind": "FILL_LEDGER_INCONSISTENT"})
                            break
                        if fill_side == entry_side:
                            entry_filled += amt
                        elif fill_side == exit_side:
                            exit_filled += amt
                    else:
                        net_filled = entry_filled - exit_filled
                        if net_filled < 0 or net_filled > req_amount:
                            ledger_problems.append(
                                {"kind": "FILL_LEDGER_INCONSISTENT", "symbol": sym, "side": side}
                            )
                        elif net_filled > 0:
                            qty[(sym, side)] += net_filled
    return (
        ids[0][0] if len(ids) == 1 else None,
        qty,
        len(rows),
        ledger_problems,
    )


def _validated_snapshot(path):
    try:
        path.stat()
    except FileNotFoundError:
        return None
    try:
        return _snapshot(path)
    except (duckdb.IOException, duckdb.ConnectionException, duckdb.ParserException):
        raise
    except (duckdb.Error, ValueError, ArithmeticError):
        return None


def _reconcile_lane(lane, path, clients):
    problems = []
    digest = None
    completed = False
    ledger_count = broker_count = None
    local = _validated_snapshot(path)
    if local is None:
        problems.append({"kind": "LEDGER_UNREADABLE_OR_POSITION_INVALID"})
        ledger_id, expected, ledger_problems = None, defaultdict(Decimal), []
    else:
        ledger_id, expected, ledger_count, ledger_problems = local
        problems.extend(ledger_problems)
    if not ledger_id and local is not None:
        problems.append({"kind": "LEDGER_IDENTITY_NOT_SINGLE_VALUED"})
    try:
        client = clients.get(lane) if clients is not None else _paper_client(lane)
        if client is None:
            problems.append({"kind": "BROKER_CLIENT_UNAVAILABLE"})
        else:
            account_id = str(client.get_account().id)
            UUID(account_id)  # Validate upstream UUID; hash exactly its text, not a rewritten id.
            digest = hashlib.sha256(account_id.encode()).hexdigest()
            if ledger_id is not None and digest != ledger_id:
                problems.append({"kind": "ACCOUNT_SHA256_MISMATCH"})
            positions = client.get_all_positions()
            if not isinstance(positions, list):
                raise ValueError("not a position list")
            actual: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
            for p in positions:
                key, amount = _amount(p.symbol, p.side, p.qty, broker=True)
                if key in actual:
                    raise ValueError("duplicate broker position")
                actual[key] = amount
            broker_count = len(positions)
    except Exception:  # SDK/transport exceptions can contain account ids or signed request details.
        problems.append({"kind": "BROKER_OR_COMPARISON_UNVERIFIABLE"})
    else:
        if client is not None and local is not None and not ledger_problems:
            second = _validated_snapshot(path)
            if second is None:
                problems.append({"kind": "LEDGER_UNREADABLE_OR_POSITION_INVALID"})
            elif local != second:
                problems.append({"kind": "LEDGER_CHANGED_DURING_OBSERVATION"})
            else:
                completed = True
                for sym, side in sorted(expected.keys() | actual.keys()):
                    if expected[sym, side] != actual[sym, side]:
                        problems.append(
                            {
                                "kind": "POSITION_DELTA",
                                "symbol": sym,
                                "side": side,
                                "ledger_qty": str(expected[sym, side]),
                                "broker_qty": str(actual[sym, side]),
                            }
                        )
    return {
        "account_sha256": digest,
        "ledger_account_sha256": ledger_id,
        "open_ledger_rows": ledger_count,
        "broker_positions": broker_count,
        "positions_compared": completed,
        "deltas": problems,
        "unreconciled_delta_count": len(problems),
        "status": merit.RECONCILED_STATUS
        if completed and digest and digest == ledger_id and not problems
        else DELTA,
    }


def generate_ledger_broker_reconciliation(
    manifests_dir: Path, broker_clients: Mapping | None = None
) -> dict:
    """Publish signed-quantity evidence without synthesizing broker observations."""
    start = datetime.now(UTC)
    accounts = {
        lane: _reconcile_lane(lane, manifests_dir / name, broker_clients)
        for lane, name in merit.PAPER_LEDGERS.items()
    }
    seen = Counter(a["account_sha256"] for a in accounts.values() if a["account_sha256"])
    for a in accounts.values():
        if seen[a["account_sha256"]] > 1:
            a["deltas"].append({"kind": "DUPLICATE_BROKER_ACCOUNT"})
            a["status"], a["unreconciled_delta_count"] = DELTA, len(a["deltas"])
    result = {
        "schema_version": merit.RECONCILIATION_SCHEMA,
        "generated_at_utc": start.isoformat(),
        "accounts": accounts,
        "all_reconciled": all(
            a["status"] == merit.RECONCILED_STATUS and a["unreconciled_delta_count"] == 0
            for a in accounts.values()
        ),
    }
    with tempfile.NamedTemporaryFile(dir=manifests_dir, delete=False) as f:
        staging = Path(f.name)
        try:
            f.write((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(staging, manifests_dir / merit.RECONCILIATION_FILE)
        finally:
            staging.unlink(missing_ok=True)
    return result


def _counts(rows, leg, hypothesis):
    view = merit._LedgerView((), None, entries=tuple(rows))
    eligible, trips = merit._leg_rows(
        view, leg, authority=merit.PAPER_ENTRY_AUTHORITY, bound_to=hypothesis, floor=None
    )
    sessions = {
        merit._trade_date(d)
        for r in trips
        if (d := merit._from_epoch_us(r["decided_at_us"])) is not None
    }
    regimes = [r.get("macro_regime") for r in trips if r.get("macro_regime") in merit.MACRO_REGIMES]
    return {
        "attributable_rows": len(eligible),
        "round_trips": len(trips),
        "sessions": len(sessions),
        "regimes": len(set(regimes)),
        "round_trips_without_regime": len(trips) - len(regimes),
        "supervised_exits": sum(
            r.get("close_cause") == merit.SUPERVISED_EXIT_CLOSE_CAUSE for r in trips
        ),
    }


def summarize_merit_blockers(manifests_dir: Path) -> dict:
    """Distinguish all historical qualifying paper trips from rows actually bound to the dossier.

    Descriptive counts span all dates (no demotion floor). Use merit itself to judge
    receipt age, schema and account binding; never equate raw closed rows with merit.
    """
    now = datetime.now(UTC)
    limits = merit.LivePromotionThresholds()
    age = timedelta(hours=limits.evidence_max_age_hours)
    dossier = merit._load_dossier_source(manifests_dir)
    hypothesis = (dossier.doc or {}).get("hypothesis_id")
    lanes = {}
    all_rows = []
    sources = []
    for lane, name in merit.PAPER_LEDGERS.items():
        src = merit._load_source(manifests_dir, name, ledger=True)
        sources.append(src)
        entries = (src.tables or {}).get("paper_entry_decisions")
        if entries is None:
            lanes[lane] = {
                "status": "LEDGER_UNREADABLE",
                "dossier_hypothesis_id_present": None,
                "entry_rows": None,
                "bound_rows": None,
            }
            continue
        rows = entries.rows
        all_rows.extend(rows)
        lanes[lane] = {
            "status": "READ",
            "entry_rows": len(rows),
            "closed_rows_all_causes": sum(r["closed_at_us"] is not None for r in rows),
            "dossier_hypothesis_id_present": "dossier_hypothesis_id" in entries.columns,
            "rows_with_any_binding": sum(bool(r.get("dossier_hypothesis_id")) for r in rows),
            "bound_rows": sum(
                bool(hypothesis) and r.get("dossier_hypothesis_id") == hypothesis for r in rows
            ),
            "all_attributable": {b: _counts(rows, b, None) for b in merit.LEGS},
        }
    live_source = merit._load_source(manifests_dir.parent, merit.LIVE_LEDGER, ledger=True)
    identities = {
        s.name: i for s in (*sources, live_source) if (i := merit._ledger_identity(s)) is not None
    }
    view = merit._ledger_view(
        [merit._check_ledger(s, "PAPER_LEDGER_MISSING", now, age) for s in sources],
        kind="PAPER",
        identities=identities,
        shared=merit._shared_identities(list(identities.values())),
    )
    receipt = merit._check_json(
        merit._load_source(manifests_dir, merit.RECONCILIATION_FILE, ledger=False),
        merit.RECONCILIATION_SCHEMA,
        "RECONCILIATION_RECEIPT_MISSING",
        now,
        age,
    )
    criterion = merit._reconciliation_criterion(receipt, view, limits)
    # Do not echo arbitrary values from the receipt. Missing/malformed is not a clean lane.
    accounts = (receipt.source.doc or {}).get("accounts")
    for lane, v in lanes.items():
        a = accounts.get(lane) if isinstance(accounts, dict) else None
        status = a.get("status") if isinstance(a, dict) else None
        v["reconciliation_status"] = (
            status if status in (merit.RECONCILED_STATUS, DELTA) else "MISSING"
        )
    complete = all(v["status"] == "READ" for v in lanes.values())
    return {
        "lanes": lanes,
        "ledgers_with_dossier_hypothesis_id": sum(
            v["dossier_hypothesis_id_present"] is True for v in lanes.values()
        ),
        "bound_rows": sum(
            r.get("dossier_hypothesis_id") == hypothesis for r in all_rows if hypothesis
        )
        if complete
        else None,
        "all_attributable": {b: _counts(all_rows, b, None) for b in merit.LEGS}
        if complete
        else None,
        "dossier_bound": {
            b: _counts(
                [
                    r
                    for r in all_rows
                    if hypothesis and r.get("dossier_hypothesis_id") == hypothesis
                ],
                b,
                None,
            )
            for b in merit.LEGS
        }
        if complete
        else None,
        "reconciliation": criterion,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path(
            os.getenv("TIER0_DATA_ROOT", "").strip()
            or (r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data"))
        )
        / "manifests",
    )
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    result = (
        summarize_merit_blockers(args.manifests_dir)
        if args.summary
        else generate_ledger_broker_reconciliation(args.manifests_dir)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if args.summary or result["all_reconciled"] else 2)
