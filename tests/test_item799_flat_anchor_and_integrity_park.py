"""Audit 799: per-lane flat accounting anchor, per-fill integrity parking, inventory parity.

Realized PAPER P&L is provable from the instant every Alpaca paper lane was flat. These tests
hold that the anchored figures ignore what came before it without touching those rows, that one
fill the ledger refuses is parked alone while the fills around it are recorded and the cursor
moves, that an owned exit the broker never quoted is recorded with an honest NULL arrival once a
bounded wait is over, and that the completeness verdict is True only on proof: a readable
ledger, broker positions equal to the ledger position, no reconcile fault and no open parked fill.

Offline broker stubs and temporary DuckDB files only: no broker call, no live ledger.
"""

from __future__ import annotations

import hashlib
import io
import json
import socket
import ssl
import threading
import time
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import duckdb
import pytest
import requests
import urllib3
from alpaca.data.historical import StockHistoricalDataClient
from urllib3.connection import HTTPConnection

from tier0_sota.live import paper_farm, performance, runner
from tier0_sota.live.scanner import ObserverCycle, ObserverDeadlineHTTPAdapter

PA1, PA2, PA3 = "ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"
ANCHOR = datetime(2026, 12, 8, 17, 38, 2, tzinfo=UTC)
T0 = ANCHOR + timedelta(hours=1)  # the first post-anchor instant the fixtures trade at
ACCOUNT_ID = "4c1f2a9e-0000-4000-8000-000000000799"
ENTRY_UUID = "0a1b2c3d-0000-4000-8000-000000000799"
CSCO_ORDER_ID = "6255b679-c56c-412b-942c-c234e32b8870"
CSCO_EXECUTION_ID = "20261209120255408::f22eeec5-fc83-4c56-b6e8-c2e546f0b2d9"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Ledger and status fixtures (the real writers; raw SQL only to damage a row)
# ---------------------------------------------------------------------------


def _db(tmp_path: Path, account: str) -> Path:
    return tmp_path / paper_farm._duckdb_filename(account)


def _record(
    db: Path,
    account: str,
    execution_id: str,
    order_id: str,
    symbol: str,
    side: str,
    qty: int | str,
    price: str,
    ts: datetime,
) -> None:
    """One fill through ``compute_tca_record`` and ``persist_tca_record_duckdb``."""
    record = paper_farm.compute_tca_record(
        account=account,
        lane_id=paper_farm.ALPACA_LANE_PROFILES[account]["lane_id"],
        broker_order_id=order_id,
        symbol=symbol,
        side=side,
        order_qty=Decimal(str(qty)),
        arrival_price=Decimal(price),
        fill_price=Decimal(price),
        ts_utc=ts.isoformat(),
        execution_id=execution_id,
    )
    assert paper_farm.persist_tca_record_duckdb(db, record) is True


def _seed_roundtrips(db: Path, account: str, *, tag: str = "s") -> None:
    """Two post-anchor strategy round trips: NVDA +30.00 and AMD -10.00 (PF 3.0, flat after)."""
    _record(db, account, f"{tag}-1", f"{tag}-o1", "NVDA", "BUY", 10, "100.00", T0)
    _record(db, account, f"{tag}-2", f"{tag}-o2", "NVDA", "SELL", 10, "103.00", T0 + _m(5))
    _record(db, account, f"{tag}-3", f"{tag}-o3", "AMD", "BUY", 5, "50.00", T0 + _m(10))
    _record(db, account, f"{tag}-4", f"{tag}-o4", "AMD", "SELL", 5, "48.00", T0 + _m(15))


def _m(minutes: float) -> timedelta:
    return timedelta(minutes=minutes)


def _park_test_fill(db: Path, account: str, execution_id: str, order_id: str, cid: str) -> None:
    """A terminal ``test_order_fill`` row, as ``reconcile_fills`` writes for a test script."""
    con = duckdb.connect(str(db))
    try:
        paper_farm.ensure_parked_fills_table(con)
        con.execute(
            "INSERT INTO paper_parked_fills (lane, execution_id, order_id, reason, parked_at_utc, "
            "resolved_at_utc, resolution_reason, details_json) "
            "VALUES (?, ?, ?, 'test_order_fill', ?, ?, 'test_order_fill', ?)",
            [
                account,
                execution_id,
                order_id,
                T0.isoformat(),
                T0.isoformat(),
                json.dumps({"client_order_id": cid, "root_cid": cid}),
            ],
        )
    finally:
        con.close()


def _sql(db: Path, statement: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
    con = duckdb.connect(str(db))
    try:
        cursor = con.execute(statement, params or [])
        return cursor.fetchall() if cursor.description else []
    finally:
        con.close()


def _write_status(tmp_path: Path, account: str, **overrides: Any) -> None:
    """A clean, caught-up lane status as an observe cycle leaves it."""
    doc = {
        "account_alias": account,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reconcile_status": "OK",
        "reconcile_faults": 0,
        "reconcile_parked_fills_count": 0,
        "reconcile_caught_up": True,
        "reconcile_cycle_backlog_remaining": False,
        **overrides,
    }
    path = tmp_path / f"{account.lower()}_live_automation_status.json"
    path.write_text(json.dumps(doc), "utf-8")


def _aggregate(tmp_path: Path, accounts: tuple[str, ...], **kw: Any) -> dict[str, Any]:
    return performance.PaperPerformanceAggregator(tmp_path).aggregate(
        accounts=accounts,
        output_path=tmp_path / "perf.json",
        finos_output_path=tmp_path / "finos.json",
        **kw,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. The anchor itself
# ---------------------------------------------------------------------------


def test_canonical_anchor_covers_pa1_pa2_pa3_and_is_overridable() -> None:
    assert dict(performance.PAPER_LANE_FLAT_ANCHORS_UTC) == dict.fromkeys(
        (PA1, PA2, PA3), "2026-12-08T17:38:02+00:00"
    )
    for account in (PA1, PA2, PA3):
        assert performance.resolve_flat_anchor_utc(account) == ANCHOR
    assert performance.resolve_flat_anchor_utc(paper_farm.IBKR_PAPER_ACCOUNT) is None
    # An explicit override wins per account: a later anchor, a future lane, no anchor at all.
    later = ANCHOR + timedelta(days=3)
    overrides = {PA1: later.isoformat(), "ALPACA_PA9": "2027-01-04T14:30:00Z", PA2: None}
    assert performance.resolve_flat_anchor_utc(PA1, overrides) == later
    assert performance.resolve_flat_anchor_utc("ALPACA_PA9", overrides) == datetime(
        2027, 1, 4, 14, 30, tzinfo=UTC
    )
    assert performance.resolve_flat_anchor_utc(PA2, overrides) is None
    assert performance.resolve_flat_anchor_utc(PA3, overrides) == ANCHOR  # not overridden
    with pytest.raises(ValueError, match="timezone-aware"):
        performance.resolve_flat_anchor_utc(PA1, {PA1: "2026-12-08T17:38:02"})


def test_pre_anchor_orphan_lots_do_not_corrupt_anchored_accounting_and_stay_untouched(
    tmp_path: Path,
) -> None:
    db = _db(tmp_path, PA1)
    # Before the anchor: a buy nothing ever sold and a sell nothing ever bought (orphan lots),
    # the second one second before the anchor. Neither is deleted, neither is backfilled.
    _record(db, PA1, "pre-1", "pre-o1", "NVDA", "BUY", 7, "90.00", ANCHOR - timedelta(days=2))
    _record(db, PA1, "pre-2", "pre-o2", "AMD", "SELL", 4, "70.00", ANCHOR - timedelta(seconds=1))
    _seed_roundtrips(db, PA1)
    _write_status(tmp_path, PA1)
    pre_rows_before = _sql(db, "SELECT * FROM paper_tca_fills WHERE execution_id LIKE 'pre-%'")
    file_before = _sha256(db)

    manifest = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}})
    lane = manifest["per_lane"][PA1]

    assert lane["flat_anchor_utc"] == "2026-12-08T17:38:02+00:00"
    assert lane["anchored_realized_pnl_usd"] == 20.0  # +30.00 NVDA, -10.00 AMD
    assert lane["anchored_profit_factor"] == 3.0
    assert (lane["anchored_roundtrips_count"], lane["anchored_wins_count"]) == (2, 1)
    assert (lane["anchored_losses_count"], lane["anchored_open_lots_count"]) == (1, 0)
    assert (lane["anchored_fills_count"], lane["pre_anchor_fills_count"]) == (4, 2)
    assert lane["pre_anchor_completeness_status"] == "INCOMPLETE_PRE_ANCHOR"
    assert lane["anchored_ledger_net_qty_by_symbol"] == {}
    assert lane["inventory_parity_ok"] is True
    assert lane["realized_pnl_completeness_verified"] is True
    assert lane["realized_pnl_completeness_blockers"] == []
    # The whole-ledger figures stay what they were (the orphans are still in them): the
    # pre-anchor NVDA buy pairs with the post-anchor sell there, so they differ from the
    # anchored ones, which is exactly why the anchored ones exist.
    assert lane["tca_fills_count"] == 6
    assert lane["realized_pnl_usd"] != lane["anchored_realized_pnl_usd"]
    # Reading changed nothing: the same rows, the same bytes.
    assert _sql(db, "SELECT * FROM paper_tca_fills WHERE execution_id LIKE 'pre-%'") == (
        pre_rows_before
    )
    assert _sha256(db) == file_before
    assert _sql(db, "SELECT COUNT(*) FROM paper_tca_fills") == [(6,)]


# ---------------------------------------------------------------------------
# 2. Explicit exclusion: test fills and the one documented residual
# ---------------------------------------------------------------------------


def test_test_fills_and_the_documented_csco_exit_are_excluded_strategy_fills_never_are(
    tmp_path: Path,
) -> None:
    db = _db(tmp_path, PA2)
    _seed_roundtrips(db, PA2)
    # Test scripts' fills that reached the ledger: one known by its execution id, one by its
    # order id (a second execution of an ``adr0040-`` order).
    _record(db, PA2, "ex-e2e", "ord-e2e", "SPY", "BUY", 3, "600.00", T0 + _m(20))
    _record(db, PA2, "ex-adr-2", "ord-adr", "SPY", "SELL", 3, "601.00", T0 + _m(21))
    _park_test_fill(db, PA2, "ex-e2e", "ord-e2e", "noesis-e2e-ctick-5f1c0ffee0a1")
    _park_test_fill(db, PA2, "ex-adr-1", "ord-adr", "adr0040-flat-0a1b2c3d4e5f")
    # The daemon-adopted exit of the ``noesis-e2e-ctick-`` position: 18 CSCO sold, no opening
    # strategy fill. Left in, the ledger would read 18 shares short against a flat broker.
    _record(
        db,
        PA2,
        CSCO_EXECUTION_ID,
        CSCO_ORDER_ID,
        "CSCO",
        "SELL",
        18,
        "61.25",
        datetime(2026, 12, 9, 12, 2, 55, 408000, tzinfo=UTC),
    )
    _write_status(tmp_path, PA2)

    lane = _aggregate(tmp_path, (PA2,), live_positions={PA2: []})["per_lane"][PA2]

    assert lane["anchored_excluded_fills_by_classification"] == {
        "adopted_test_exit_residual": 1,
        "classified_test_fill": 2,
    }
    assert lane["anchored_excluded_fills_count"] == 3
    residual = next(
        row for row in lane["anchored_excluded_fills"] if row["execution_id"] == CSCO_EXECUTION_ID
    )
    assert residual == {
        "execution_id": CSCO_EXECUTION_ID,
        "broker_order_id": CSCO_ORDER_ID,
        "symbol": "CSCO",
        "signed_qty": -18.0,
        "classification": "adopted_test_exit_residual",
        "audit_ref": "AUDIT-799",
    }
    # The strategy fills are all there, exactly: nothing legitimate went with the exclusions.
    assert (lane["anchored_fills_count"], lane["anchored_realized_pnl_usd"]) == (4, 20.0)
    assert (lane["anchored_profit_factor"], lane["anchored_open_lots_count"]) == (3.0, 0)
    assert lane["anchored_unusable_fills_count"] == 0
    assert lane["inventory_parity_ok"] is True
    assert lane["realized_pnl_completeness_verified"] is True


def test_an_exclusion_entry_matches_only_its_own_fill(tmp_path: Path) -> None:
    db = _db(tmp_path, PA2)
    csco_ts = datetime(2026, 12, 9, 12, 2, 55, 408000, tzinfo=UTC)
    # A legitimate strategy exit that only looks like the residual (same symbol, side, shares
    # and order, another execution): it stays in, so the ledger reads 18 short.
    _record(db, PA2, "another-execution", CSCO_ORDER_ID, "CSCO", "SELL", 18, "61.25", csco_ts)
    _write_status(tmp_path, PA2)
    lane = _aggregate(tmp_path, (PA2,), live_positions={PA2: {}})["per_lane"][PA2]
    assert lane["anchored_excluded_fills_count"] == 0
    assert lane["anchored_ledger_net_qty_by_symbol"] == {"CSCO": -18.0}
    assert lane["inventory_parity_ok"] is False
    assert lane["inventory_mismatch_symbols"] == [
        {"symbol": "CSCO", "ledger_qty": -18.0, "broker_qty": 0.0, "delta_qty": -18.0}
    ]
    assert lane["realized_pnl_completeness_verified"] is False

    # The registered ids on another lane are no match either.
    db3 = _db(tmp_path, PA3)
    _record(db3, PA3, CSCO_EXECUTION_ID, CSCO_ORDER_ID, "CSCO", "SELL", 18, "61.25", csco_ts)
    _write_status(tmp_path, PA3)
    lane3 = _aggregate(tmp_path, (PA3,), live_positions={PA3: {}})["per_lane"][PA3]
    assert lane3["anchored_excluded_fills_count"] == 0
    assert lane3["anchored_ledger_net_qty_by_symbol"] == {"CSCO": -18.0}

    # The registered ids with other shares are not the documented fill: neither excluded nor
    # accounted, and the verdict says the ledger cannot be vouched for.
    rows = [
        {
            "ts_utc": csco_ts.isoformat(),
            "account": PA2,
            "broker_order_id": CSCO_ORDER_ID,
            "execution_id": CSCO_EXECUTION_ID,
            "symbol": "CSCO",
            "side": "SELL",
            "filled_qty": Decimal("17"),
            "fill_price": Decimal("61.25"),
        }
    ]
    block = performance.compute_anchored_lane_accounting(rows, account=PA2, flat_anchor_utc=ANCHOR)
    assert block["anchored_excluded_fills_count"] == 0
    assert block["anchored_fills_count"] == 0
    assert block["anchored_unusable_fills_by_reason"] == {"exclusion_identity_mismatch": 1}


# ---------------------------------------------------------------------------
# 3. Nothing is dropped silently
# ---------------------------------------------------------------------------


def test_rows_that_cannot_be_placed_or_priced_are_counted_and_fail_the_verdict(
    tmp_path: Path,
) -> None:
    db = _db(tmp_path, PA1)
    _seed_roundtrips(db, PA1)
    _record(db, PA1, "bad-ts", "o-bad-ts", "NVDA", "BUY", 1, "100.00", T0 + _m(30))
    _record(db, PA1, "naive-near", "o-naive", "NVDA", "BUY", 1, "100.00", T0 + _m(31))
    _record(db, PA1, "naive-old", "o-naive-old", "NVDA", "BUY", 1, "100.00", T0 + _m(32))
    _record(db, PA1, "no-qty", "o-no-qty", "NVDA", "BUY", 1, "100.00", T0 + _m(33))
    _record(db, PA1, "no-px", "o-no-px", "NVDA", "BUY", 1, "100.00", T0 + _m(34))
    _record(db, PA1, "odd-side", "o-odd-side", "NVDA", "BUY", 1, "100.00", T0 + _m(35))
    for statement in (
        "UPDATE paper_tca_fills SET ts_utc = 'not-a-time' WHERE execution_id = 'bad-ts'",
        # No offset, within a day of the anchor: it cannot be proven to be before it.
        "UPDATE paper_tca_fills SET ts_utc = '2026-12-08T09:00:00' "
        "WHERE execution_id = 'naive-near'",
        # No offset, weeks before the anchor: before it in every time zone.
        "UPDATE paper_tca_fills SET ts_utc = '2026-11-20T15:00:00' "
        "WHERE execution_id = 'naive-old'",
        "UPDATE paper_tca_fills SET filled_qty = NULL WHERE execution_id = 'no-qty'",
        "UPDATE paper_tca_fills SET fill_price = NULL WHERE execution_id = 'no-px'",
        "UPDATE paper_tca_fills SET side = 'HOLD' WHERE execution_id = 'odd-side'",
    ):
        _sql(db, statement)
    _write_status(tmp_path, PA1)

    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}})["per_lane"][PA1]

    assert lane["anchored_unusable_fills_by_reason"] == {
        "naive_ts_not_provably_pre_anchor": 1,
        "no_positive_price": 1,
        "no_positive_quantity": 1,
        "unknown_side": 1,
        "unparseable_ts": 1,
    }
    assert lane["anchored_unusable_fills_count"] == 5
    assert lane["pre_anchor_fills_count"] == 1  # the provably old naive row
    # The usable fills are still accounted, but a flat broker proves nothing here: the ledger
    # position is unknown, so parity and the verdict are False.
    assert (lane["anchored_fills_count"], lane["anchored_realized_pnl_usd"]) == (4, 20.0)
    assert lane["inventory_parity_ok"] is False
    assert lane["inventory_parity_reason"] == "ledger_position_unknown"
    assert lane["realized_pnl_completeness_verified"] is False
    assert "anchored_unusable_fills=5" in lane["realized_pnl_completeness_blockers"]


def test_an_unreadable_or_missing_ledger_never_reads_as_flat_and_verified(tmp_path: Path) -> None:
    _write_status(tmp_path, PA1)
    _write_status(tmp_path, PA2)
    _db(tmp_path, PA1).write_bytes(b"this is not a duckdb file")  # PA2 has no ledger file
    manifest = _aggregate(tmp_path, (PA1, PA2), live_positions={PA1: {}, PA2: {}})
    for account in (PA1, PA2):
        lane = manifest["per_lane"][account]
        assert lane["ledger_read_ok"] is False
        assert lane["inventory_parity_ok"] is False
        assert lane["inventory_parity_reason"] == "ledger_unreadable"
        assert lane["realized_pnl_completeness_verified"] is False
        assert "ledger_unreadable" in lane["realized_pnl_completeness_blockers"]
    assert manifest["summary"]["realized_pnl_completeness_verified"] is False


# ---------------------------------------------------------------------------
# 4. Broker-vs-ledger inventory parity
# ---------------------------------------------------------------------------


def _open_position_ledger(tmp_path: Path, account: str) -> Path:
    """Flat round trips plus an open 6-share NVDA long and an open 2-share AMD short."""
    db = _db(tmp_path, account)
    _seed_roundtrips(db, account)
    _record(db, account, "open-1", "open-o1", "NVDA", "BUY", 6, "101.00", T0 + _m(40))
    _record(db, account, "open-2", "open-o2", "AMD", "SELL", 2, "49.00", T0 + _m(41))
    _write_status(tmp_path, account)
    return db


def test_exact_inventory_match_verifies_and_a_one_share_mismatch_does_not(tmp_path: Path) -> None:
    _open_position_ledger(tmp_path, PA1)
    checked = T0 + _m(60)
    # The broker's own shape: a long and a short position, the short stated by ``side``.
    broker = [
        SimpleNamespace(symbol="NVDA", qty="6", side=SimpleNamespace(value="long")),
        SimpleNamespace(symbol="AMD", qty="2", side=SimpleNamespace(value="short")),
    ]
    manifest = _aggregate(
        tmp_path, (PA1,), live_positions={PA1: broker}, live_positions_checked_at_utc={PA1: checked}
    )
    lane = manifest["per_lane"][PA1]
    assert lane["anchored_ledger_net_qty_by_symbol"] == {"AMD": -2.0, "NVDA": 6.0}
    assert lane["anchored_open_lots_count"] == 2
    assert lane["inventory_parity_ok"] is True
    assert lane["inventory_mismatch_symbols"] == []
    assert lane["inventory_abs_share_delta"] == 0.0
    assert lane["inventory_checked_at_utc"] == checked.isoformat()
    assert lane["inventory_parity_reason"] == "ok"
    assert lane["realized_pnl_completeness_verified"] is True
    assert manifest["summary"]["inventory_parity_ok"] is True
    # One lane aggregated is not the farm: the lanes left out are named, never assumed verified.
    assert manifest["summary"]["realized_pnl_completeness_verified"] is False
    assert manifest["summary"]["realized_pnl_completeness_blockers"] == [
        f"{PA2}:lane_not_aggregated",
        f"{PA3}:lane_not_aggregated",
    ]

    # One share more at the broker than the ledger knows of.
    manifest = _aggregate(tmp_path, (PA1,), live_positions={PA1: {"NVDA": 7, "AMD": -2}})
    lane = manifest["per_lane"][PA1]
    assert lane["inventory_parity_ok"] is False
    assert lane["inventory_mismatch_symbols"] == [
        {"symbol": "NVDA", "ledger_qty": 6.0, "broker_qty": 7.0, "delta_qty": -1.0}
    ]
    assert lane["inventory_abs_share_delta"] == 1.0
    assert lane["inventory_parity_reason"] == "share_mismatch"
    assert lane["realized_pnl_completeness_verified"] is False
    assert lane["realized_pnl_completeness_blockers"] == ["inventory_parity:share_mismatch"]
    summary = manifest["summary"]
    assert summary["inventory_parity_ok"] is False
    assert summary["inventory_mismatch_symbols"] == [
        {"account": PA1, "symbol": "NVDA", "ledger_qty": 6.0, "broker_qty": 7.0, "delta_qty": -1.0}
    ]
    assert summary["realized_pnl_completeness_verified"] is False
    assert summary["realized_pnl_completeness_blockers"] == [
        f"{PA1}:inventory_parity:share_mismatch",
        f"{PA2}:lane_not_aggregated",
        f"{PA3}:lane_not_aggregated",
    ]

    # A position the ledger does not know at all, and one it knows that the broker lacks.
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {"NVDA": 6, "TSLA": 1}})["per_lane"][
        PA1
    ]
    assert [row["symbol"] for row in lane["inventory_mismatch_symbols"]] == ["AMD", "TSLA"]
    assert lane["inventory_abs_share_delta"] == 3.0


@pytest.mark.parametrize(
    "live_positions",
    [
        None,  # nothing handed over at all
        {},  # this lane was not read
        {PA1: None},  # the read failed
        {PA1: [SimpleNamespace(symbol="NVDA", qty="six", side="long")]},  # no readable quantity
        {PA1: [SimpleNamespace(symbol="", qty="6", side="long")]},  # no symbol
        {PA1: [SimpleNamespace(symbol="NVDA", qty="-6", side="long")]},  # sign against side
        {PA1: "NVDA:6"},  # not positions
    ],
)
def test_unreadable_broker_positions_fail_closed(tmp_path: Path, live_positions: Any) -> None:
    _open_position_ledger(tmp_path, PA1)
    lane = _aggregate(tmp_path, (PA1,), live_positions=live_positions)["per_lane"][PA1]
    assert lane["inventory_parity_ok"] is False
    assert lane["inventory_parity_reason"] == "live_positions_unreadable"
    assert lane["inventory_mismatch_symbols"] == []
    assert lane["inventory_abs_share_delta"] is None  # unknown, never 0.0
    # As published: JSON null in both manifests, per lane and combined, never 0.
    for name in ("perf.json", "finos.json"):
        text = (tmp_path / name).read_text("utf-8")
        doc = json.loads(text)
        lane_rows = list(doc["per_lane"].values()) if "per_lane" in doc else doc["openbb_rows"]
        assert [row["inventory_abs_share_delta"] for row in lane_rows] == [None], name
        assert doc["summary"]["inventory_abs_share_delta"] is None, name
        assert '"inventory_abs_share_delta": 0' not in text, name
    assert lane["realized_pnl_completeness_verified"] is False
    assert lane["realized_pnl_completeness_blockers"] == [
        "inventory_parity:live_positions_unreadable"
    ]


def test_share_dust_is_not_a_divergence_and_one_step_above_it_is() -> None:
    ledger = {"NVDA": Decimal("6")}
    at_dust = performance.compute_inventory_parity(ledger, {"NVDA": Decimal("6.000001")})
    assert at_dust["inventory_parity_ok"] is True and at_dust["inventory_mismatch_symbols"] == []
    above = performance.compute_inventory_parity(ledger, {"NVDA": Decimal("6.000002")})
    assert above["inventory_parity_ok"] is False
    assert [row["symbol"] for row in above["inventory_mismatch_symbols"]] == ["NVDA"]
    # A ledger position that is not known is never compared as if it were flat.
    unknown = performance.compute_inventory_parity(None, {})
    assert unknown["inventory_parity_ok"] is False
    assert unknown["inventory_parity_reason"] == "ledger_position_unknown"
    assert performance.normalize_live_positions({"nvda": "0", "AMD": -2}) == {"AMD": Decimal("-2")}


@pytest.mark.parametrize(
    ("status_overrides", "blocker"),
    [
        ({"reconcile_status": "FAILING", "reconcile_faults": 1}, "reconcile_faults=1"),
        ({"reconcile_caught_up": False}, "reconcile_not_caught_up"),
        ({"reconcile_cycle_backlog_remaining": True}, "reconcile_not_caught_up"),
    ],
)
def test_parity_alone_is_not_enough_a_reconcile_fault_or_backlog_blocks_the_verdict(
    tmp_path: Path, status_overrides: dict[str, Any], blocker: str
) -> None:
    _open_position_ledger(tmp_path, PA1)
    _write_status(tmp_path, PA1, **status_overrides)
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {"NVDA": 6, "AMD": -2}})["per_lane"][
        PA1
    ]
    assert lane["inventory_parity_ok"] is True
    assert lane["realized_pnl_completeness_verified"] is False
    assert lane["realized_pnl_completeness_blockers"] == [blocker]


def test_an_unresolved_parked_fill_blocks_the_verdict(tmp_path: Path) -> None:
    db = _open_position_ledger(tmp_path, PA1)
    con = duckdb.connect(str(db))
    try:
        paper_farm.ensure_parked_fills_table(con)
        con.execute(
            "INSERT INTO paper_parked_fills (lane, execution_id, order_id, reason, parked_at_utc) "
            "VALUES (?, 'ex-parked', 'ord-parked', ?, ?)",
            [PA1, paper_farm.INTEGRITY_ERROR_PARK_REASON, T0.isoformat()],
        )
    finally:
        con.close()
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {"NVDA": 6, "AMD": -2}})["per_lane"][
        PA1
    ]
    assert lane["inventory_parity_ok"] is True
    assert lane["unresolved_parked_fills_count"] == 1
    assert lane["integrity_error_parked_fills_count"] == 1
    assert lane["integrity_error_parked_unresolved_count"] == 1
    assert lane["realized_pnl_completeness_verified"] is False
    assert lane["realized_pnl_completeness_blockers"] == [
        "reconcile_faults=1",
        "unresolved_parked_fills=1",
    ]


def test_three_lanes_combine_and_one_diverging_lane_fails_the_farm(tmp_path: Path) -> None:
    for account in (PA1, PA2, PA3):
        _seed_roundtrips(_db(tmp_path, account), account)
        _write_status(tmp_path, account)
    _record(_db(tmp_path, PA3), PA3, "pre-1", "pre-o1", "NVDA", "BUY", 9, "80.00", ANCHOR - _m(1))
    accounts = (PA1, PA2, PA3, paper_farm.IBKR_PAPER_ACCOUNT)
    flat = {PA1: {}, PA2: {}, PA3: {}}

    manifest = performance.PaperPerformanceAggregator(tmp_path).aggregate(
        accounts=accounts, live_positions=flat
    )
    summary = manifest["summary"]
    assert summary["flat_anchor_utc"] == "2026-12-08T17:38:02+00:00"
    assert summary["anchored_lanes"] == [PA1, PA2, PA3]
    assert summary["unanchored_lanes"] == [paper_farm.IBKR_PAPER_ACCOUNT]
    assert summary["anchored_realized_pnl_usd"] == 60.0
    assert summary["anchored_profit_factor"] == 3.0
    assert (summary["anchored_roundtrips_count"], summary["anchored_wins_count"]) == (6, 3)
    assert (summary["anchored_losses_count"], summary["anchored_open_lots_count"]) == (3, 0)
    assert summary["pre_anchor_completeness_status"] == "INCOMPLETE_PRE_ANCHOR"  # PA3's row
    assert summary["inventory_parity_ok"] is True
    assert summary["inventory_abs_share_delta"] == 0.0
    assert summary["inventory_checked_at_utc"] is not None
    assert summary["realized_pnl_completeness_verified"] is True
    assert summary["realized_pnl_completeness_blockers"] == []
    ibkr = manifest["per_lane"][paper_farm.IBKR_PAPER_ACCOUNT]
    assert ibkr["flat_anchor_utc"] is None
    assert ibkr["pre_anchor_completeness_status"] == "NO_FLAT_ANCHOR"
    assert ibkr["realized_pnl_completeness_verified"] is False
    assert manifest["per_lane"][PA1]["pre_anchor_completeness_status"] == "NO_PRE_ANCHOR_FILLS"

    # Both published files carry the fields, per lane and combined, and the digest still holds.
    perf_doc = json.loads((tmp_path / "paper_farm_live_performance_manifest.json").read_text())
    finos_doc = json.loads((tmp_path / "finos_paper_farm_performance.json").read_text())
    assert perf_doc["payload_sha256"] == (
        performance.compute_paper_farm_performance_payload_sha256(perf_doc)
    )
    lane_keys = {
        "flat_anchor_utc",
        "anchored_realized_pnl_usd",
        "anchored_profit_factor",
        "anchored_roundtrips_count",
        "anchored_wins_count",
        "anchored_losses_count",
        "anchored_open_lots_count",
        "pre_anchor_completeness_status",
        "realized_pnl_completeness_verified",
        "inventory_parity_ok",
        "inventory_mismatch_symbols",
        "inventory_abs_share_delta",
        "inventory_checked_at_utc",
    }
    assert lane_keys <= set(perf_doc["per_lane"][PA1])
    assert lane_keys <= set(perf_doc["summary"])
    assert lane_keys <= set(finos_doc["summary"])
    finos_rows = {row["account"]: row for row in finos_doc["openbb_rows"]}
    assert lane_keys <= set(finos_rows[PA2])
    assert finos_rows[PA2]["realized_pnl_completeness_verified"] is True
    assert not any(key.startswith("_") for key in perf_doc["per_lane"][PA1])
    # The fields every consumer already reads are all still there.
    for legacy in ("realized_pnl_usd", "profit_factor", "roundtrips", "win_count", "loss_count"):
        assert legacy in perf_doc["per_lane"][PA1] and legacy in perf_doc["summary"]

    # One share on one lane that its ledger does not know: that lane and the farm go False.
    manifest = _aggregate(tmp_path, accounts, live_positions={**flat, PA2: {"NVDA": 1}})
    assert manifest["per_lane"][PA1]["realized_pnl_completeness_verified"] is True
    assert manifest["per_lane"][PA2]["realized_pnl_completeness_verified"] is False
    assert manifest["summary"]["inventory_parity_ok"] is False
    assert manifest["summary"]["inventory_abs_share_delta"] == 1.0
    assert manifest["summary"]["realized_pnl_completeness_verified"] is False
    # And a lane that was not read at all cannot be vouched for by the two that were.
    manifest = _aggregate(tmp_path, accounts, live_positions={PA1: {}, PA2: {}})
    assert manifest["summary"]["inventory_parity_ok"] is False
    assert manifest["summary"]["inventory_abs_share_delta"] is None
    assert manifest["summary"]["inventory_checked_at_utc"] is None
    assert manifest["summary"]["realized_pnl_completeness_blockers"] == [
        f"{PA3}:inventory_parity:live_positions_unreadable"
    ]


# ---------------------------------------------------------------------------
# Offline broker stub for the reconcile loop
# ---------------------------------------------------------------------------


def _http_404() -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = 404
    response.url = "https://paper-api.alpaca.markets/v2/orders"
    response._content = json.dumps({"code": 40410000, "message": "order not found"}).encode()
    response.headers["Content-Type"] = "application/json"
    return requests.exceptions.HTTPError("404 Error", response=response)


class _Broker:
    """Serves FILL activities after ``page_token`` and orders by id or client order id."""

    def __init__(
        self,
        orders: dict[str, SimpleNamespace],
        fills: list[dict[str, Any]],
        positions: Any = (),
    ) -> None:
        self.orders = orders
        self.fills = fills
        self.positions = positions
        self.calls: list[tuple[str, str]] = []

    def get_account(self) -> SimpleNamespace:
        self.calls.append(("get_account", ""))
        return SimpleNamespace(id=ACCOUNT_ID)

    def get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("get", path))
        ids = [fill["id"] for fill in self.fills]
        token = params.get("page_token")
        start = ids.index(token) + 1 if token in ids else 0
        return [dict(fill) for fill in self.fills[start:]]

    def get_order_by_id(self, order_id: str, _request: Any = None) -> SimpleNamespace:
        self.calls.append(("get_order_by_id", order_id))
        if order_id not in self.orders:
            raise _http_404()
        return self.orders[order_id]

    def get_order_by_client_id(self, client_order_id: str) -> SimpleNamespace:
        self.calls.append(("get_order_by_client_id", client_order_id))
        for order in self.orders.values():
            if order.client_order_id == client_order_id:
                return order
        raise _http_404()

    def get_all_positions(self) -> list[Any]:
        self.calls.append(("get_all_positions", ""))
        if isinstance(self.positions, BaseException):
            raise self.positions
        return list(self.positions)


class _Quotes:
    """A data client with one causal quote per request, or with none at all."""

    def __init__(self, *, empty: bool = False) -> None:
        self.empty = empty
        self.requests = 0

    def get_stock_quotes(self, request: Any) -> SimpleNamespace:
        self.requests += 1
        if self.empty:
            return SimpleNamespace(data={})
        # alpaca-py hands the request's bounds back without an offset; they are UTC.
        end = request.end if request.end.tzinfo is not None else request.end.replace(tzinfo=UTC)
        quote = SimpleNamespace(bid_price=99.9, ask_price=100.1, timestamp=end)
        return SimpleNamespace(data={str(request.symbol_or_symbols): [quote]})

    def get_stock_trades(self, _request: Any) -> SimpleNamespace:
        return SimpleNamespace(data={})


def _order(order_id: str, cid: str, *, symbol: str, side: str, at: datetime) -> SimpleNamespace:
    return SimpleNamespace(
        id=order_id,
        client_order_id=cid,
        symbol=symbol,
        side=SimpleNamespace(value=side),
        replaces=None,
        replaced_by=None,
        stop_price=None,
        legs=None,
        submitted_at=at - timedelta(seconds=1),
        filled_at=at,
    )


def _fill(
    execution_id: str,
    order_id: str,
    *,
    symbol: str,
    side: str,
    at: datetime,
    qty: str = "1",
    cum_qty: str | None = None,
    price: str = "100.00",
) -> dict[str, Any]:
    return {
        "id": execution_id,
        "order_id": order_id,
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "cum_qty": cum_qty or qty,
        "price": price,
        "transaction_time": at.isoformat(),
    }


def _lane(tmp_path: Path, broker: _Broker, account: str = PA1) -> paper_farm.AlpacaPaperLane:
    lane = paper_farm.AlpacaPaperLane(
        account=account,
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS paper_daily_fuse "
            "(day DATE PRIMARY KEY, account_id UUID, tripped BOOLEAN)"
        )
        con.execute(
            "INSERT OR REPLACE INTO paper_daily_fuse VALUES (?, ?, FALSE)", [T0.date(), ACCOUNT_ID]
        )
    finally:
        con.close()
    return lane


def _seed_decisions(db: Path, rows: list[tuple[str, str, str]], *, stop: str = "98.50") -> None:
    """``paper_entry_decisions`` rows ``(client_order_id, symbol, side)`` decided before T0."""
    con = duckdb.connect(str(db))
    try:
        paper_farm.ensure_tca_table(con)
        con.execute(
            "CREATE TABLE IF NOT EXISTS paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ, active_stop DECIMAL(18,6))"
        )
        for cid, symbol, side in rows:
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, 100, 100, 'RTH', "
                "'TREND_ALIGNED_LONG', 0, 99, ?, ?)",
                [cid, symbol, side, T0 - _m(30), Decimal(stop)],
            )
    finally:
        con.close()


def _tca(db: Path) -> dict[str, dict[str, Any]]:
    columns = (
        "broker_order_id",
        "symbol",
        "side",
        "filled_qty",
        "fill_price",
        "decision_price",
        "arrival_price",
        "delay_bps",
        "execution_bps",
        "implementation_shortfall_bps",
        "total_net_cost_bps",
        "total_is_usd",
        "causal_quote_status",
    )
    rows = _sql(
        db,
        "SELECT execution_id, broker_order_id, symbol, side, filled_qty, fill_price, "
        "decision_price, arrival_price, delay_bps, execution_bps, implementation_shortfall_bps, "
        "total_net_cost_bps, total_is_usd, causal_quote_status FROM paper_tca_fills "
        "ORDER BY execution_id",
    )
    return {str(row[0]): dict(zip(columns, row[1:], strict=True)) for row in rows}


def _tca_ids(db: Path) -> list[str]:
    """Every ``paper_tca_fills`` execution id, one entry per row: a duplicate row shows twice."""
    return [
        str(row[0])
        for row in _sql(db, "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id")
    ]


def _parked(db: Path) -> dict[str, dict[str, Any]]:
    rows = _sql(
        db,
        "SELECT execution_id, order_id, symbol, side, qty, price, tx_time, reason, "
        "resolved_at_utc, resolution_reason, details_json FROM paper_parked_fills "
        "ORDER BY execution_id",
    )
    columns = (
        "order_id",
        "symbol",
        "side",
        "qty",
        "price",
        "tx_time",
        "reason",
        "resolved_at_utc",
        "resolution_reason",
    )
    return {
        str(row[0]): {
            **dict(zip(columns, row[1:10], strict=True)),
            "details": json.loads(row[10]) if row[10] else None,
        }
        for row in rows
    }


def _cursor(db: Path, account: str = PA1) -> tuple[Any, ...] | None:
    rows = _sql(
        db,
        "SELECT page_token, last_reconcile_ok_utc FROM paper_activity_cursor WHERE account = ?",
        [account],
    )
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# 5. Main loop: one fill the ledger refuses is parked alone
# ---------------------------------------------------------------------------


def _three_entry_fills() -> tuple[dict[str, SimpleNamespace], list[dict[str, Any]]]:
    """Three owned entry fills on one page; the middle one is a second execution of order A."""
    orders = {
        "ord-a": _order("ord-a", "noesis-799-nvda", symbol="NVDA", side="buy", at=T0),
        "ord-b": _order("ord-b", "noesis-799-amd", symbol="AMD", side="buy", at=T0 + _m(2)),
    }
    fills = [
        _fill("ex-1", "ord-a", symbol="NVDA", side="buy", at=T0, cum_qty="2"),
        _fill("ex-2", "ord-a", symbol="NVDA", side="buy", at=T0 + _m(1), cum_qty="2"),
        _fill("ex-3", "ord-b", symbol="AMD", side="buy", at=T0 + _m(2)),
    ]
    return orders, fills


def _one_row_per_order_constraint(db: Path) -> None:
    """A constraint the real ledger does not have: the second execution of an order violates it."""
    _sql(db, "CREATE UNIQUE INDEX one_row_per_order ON paper_tca_fills(account, broker_order_id)")


def test_constraint_violating_fill_mid_batch_is_parked_alone_and_the_cursor_advances(
    tmp_path: Path,
) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    _one_row_per_order_constraint(db)

    assert runner.reconcile_fills(lane, _Quotes()) == 2  # the two healthy fills

    assert _tca_ids(db) == ["ex-1", "ex-3"]
    parked = _parked(db)
    assert set(parked) == {"ex-2"}
    row = parked["ex-2"]
    assert row["reason"] == "integrity_error_parked" == paper_farm.INTEGRITY_ERROR_PARK_REASON
    assert (row["resolved_at_utc"], row["resolution_reason"]) == (None, None)  # an open fault
    assert (row["order_id"], row["symbol"], row["side"]) == ("ord-a", "NVDA", "buy")
    assert (row["qty"], row["price"], row["tx_time"]) == (1.0, 100.0, (T0 + _m(1)).isoformat())
    assert row["details"]["error_type"] == "ConstraintException"
    assert (
        "one_row_per_order" in row["details"]["error"] or "Duplicate key" in row["details"]["error"]
    )
    assert row["details"]["client_order_id"] == "noesis-799-nvda"
    assert (row["details"]["decision_symbol"], row["details"]["decision_side"]) == ("NVDA", "LONG")
    # The cursor is past all three fills, the bad one included: nothing stalls behind it.
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-3"
    assert cursor[1] is None  # an open fault is on the lane, so no clean-reconcile stamp
    assert lane.counters["reconcile_integrity_error_parked"] == 1
    assert lane.counters["fills"] == 2
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1 and outcome["reconcile_caught_up"] is True
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=False)
    assert status["integrity_error_parked_fills_count"] == 1
    assert status["integrity_error_parked_unresolved_count"] == 1
    assert status["reconcile_status"] == "FAILING"

    # Replay of the whole page (the cursor rewound): the recorded executions are duplicates,
    # not faults; the parked one is neither parked nor counted a second time.
    _sql(db, "DELETE FROM paper_activity_cursor")
    assert runner.reconcile_fills(lane, _Quotes()) == 0
    assert _tca_ids(db) == ["ex-1", "ex-3"]
    assert _parked(db) == parked
    assert lane.counters["reconcile_integrity_error_parked"] == 1
    replay_cursor = _cursor(db)
    assert replay_cursor is not None and replay_cursor[0] == "ex-3"


def test_a_value_the_ledger_cannot_hold_is_parked_as_a_data_error(tmp_path: Path) -> None:
    orders, fills = _three_entry_fills()
    # A price no DECIMAL(18,6) column can hold: DuckDB itself refuses the row (a DataError).
    fills[1] = _fill(
        "ex-2", "ord-a", symbol="NVDA", side="buy", at=T0 + _m(1), cum_qty="2", price="1e15"
    )
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])

    assert runner.reconcile_fills(lane, _Quotes()) == 2
    assert _tca_ids(db) == ["ex-1", "ex-3"]
    row = _parked(db)["ex-2"]
    assert row["reason"] == "integrity_error_parked"
    assert row["details"]["error_type"] in {"ConversionException", "OutOfRangeException"}
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-3"


def test_an_integrity_error_on_an_already_recorded_execution_is_a_duplicate_not_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    assert runner.reconcile_fills(lane, _Quotes()) == 3
    assert _tca_ids(db) == ["ex-1", "ex-2", "ex-3"]

    # A replay on which the ledger raises for every insert (as a stricter engine or an index
    # that fires before the conflict clause would): each execution is there, so none is parked.
    real_record = lane.record_broker_fill

    def _raising(**kwargs: Any) -> Any:
        raise duckdb.ConstraintException(f"Duplicate key {kwargs['execution_id']}")

    monkeypatch.setattr(lane, "record_broker_fill", _raising)
    _sql(db, "DELETE FROM paper_activity_cursor")
    assert runner.reconcile_fills(lane, _Quotes()) == 0
    assert _parked(db) == {}
    assert lane.counters["reconcile_duplicate_execution_replays"] == 3
    assert "reconcile_integrity_error_parked" not in lane.counters
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-3" and cursor[1] is not None  # clean
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    monkeypatch.setattr(lane, "record_broker_fill", real_record)


@pytest.mark.parametrize(
    "error",
    [
        duckdb.IOException("Could not set lock on file"),
        duckdb.TransactionException("write-write conflict"),
        ValueError("Short borrow evidence missing"),
    ],
)
def test_lock_transaction_and_sanity_errors_are_not_parked_and_still_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    real_record = lane.record_broker_fill

    def _fail_second(**kwargs: Any) -> Any:
        if kwargs["execution_id"] == "ex-2":
            raise error
        return real_record(**kwargs)

    monkeypatch.setattr(lane, "record_broker_fill", _fail_second)
    with pytest.raises(type(error), match=str(error)):
        runner.reconcile_fills(lane, _Quotes())
    # Not a fault of the fill: nothing is parked, and the cursor waits right before it, so the
    # next pass tries it again.
    assert _parked(db) == {}
    assert _tca_ids(db) == ["ex-1"]
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-1"


def test_adjudicator_leaves_an_integrity_parked_fill_parked_then_records_it_once_it_fits(
    tmp_path: Path,
) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    _one_row_per_order_constraint(db)
    assert runner.reconcile_fills(lane, _Quotes()) == 2

    def _adjudicate() -> dict[str, Any]:
        return runner.adjudicate_parked_fills(
            lane,
            _Quotes(),
            manifest_dir=tmp_path,
            audit_ref="AUDIT-799",
            lock_attempts=1,
            now_utc=T0 + _m(90),
        )

    # While the ledger still refuses the row, the run goes on and the row stays an open fault.
    out = _adjudicate()
    assert out["left_parked_integrity_error"] == 1 and out["owned_recorded"] == 0
    assert out["outcomes"][0]["detail"].startswith("ConstraintException: ")
    assert _parked(db)["ex-2"]["resolved_at_utc"] is None
    assert _tca_ids(db) == ["ex-1", "ex-3"]

    # Once the cause is gone, the same run records the fill and resolves the row.
    _sql(db, "DROP INDEX one_row_per_order")
    out = _adjudicate()
    assert out["owned_recorded"] == 1 and out["left_parked_integrity_error"] == 0
    assert _tca_ids(db) == ["ex-1", "ex-2", "ex-3"]
    row = _parked(db)["ex-2"]
    assert row["resolved_at_utc"] is not None and row["resolution_reason"] == "owned_recorded"
    assert row["reason"] == "integrity_error_parked"  # what it was parked for stays on record


# ---------------------------------------------------------------------------
# 6. An owned exit the broker never quoted (BIRK, 20:00:02.60 ET, synthetic exit)
# ---------------------------------------------------------------------------

BIRK_REF_TS = datetime(2026, 12, 11, 1, 0, 2, 601238, tzinfo=UTC)  # 2.6 s into OVERNIGHT


def _birk_lane(tmp_path: Path) -> tuple[paper_farm.AlpacaPaperLane, _Broker]:
    """An owned BIRK long (entry recorded with a quote) and its engine exit at the boundary."""
    entry_at = BIRK_REF_TS - _m(40)
    entry = _order(ENTRY_UUID, "noesis-799-birk", symbol="BIRK", side="buy", at=entry_at)
    exit_order = _order(
        "ord-birk-exit", f"exit-{ENTRY_UUID}", symbol="BIRK", side="sell", at=BIRK_REF_TS
    )
    exit_order.submitted_at = BIRK_REF_TS
    exit_order.filled_at = BIRK_REF_TS + timedelta(milliseconds=400)
    fills = [
        _fill("ex-birk-in", ENTRY_UUID, symbol="BIRK", side="buy", at=entry_at, price="50.00"),
        _fill(
            "ex-birk-out",
            "ord-birk-exit",
            symbol="BIRK",
            side="sell",
            at=exit_order.filled_at,
            price="49.20",
        ),
        # A later fill of the same lane, behind the exit in the activity feed.
        _fill("ex-later", "ord-later", symbol="NVDA", side="buy", at=BIRK_REF_TS + _m(3)),
    ]
    orders = {
        ENTRY_UUID: entry,
        "ord-birk-exit": exit_order,
        "ord-later": _order(
            "ord-later", "noesis-799-nvda", symbol="NVDA", side="buy", at=BIRK_REF_TS + _m(3)
        ),
    }
    broker = _Broker(orders, fills)
    lane = _lane(tmp_path, broker)
    _seed_decisions(
        lane.duckdb_path,
        [("noesis-799-birk", "BIRK", "LONG"), ("noesis-799-nvda", "NVDA", "LONG")],
        stop="49.25",
    )
    return lane, broker


def test_inside_the_grace_window_a_missing_causal_quote_waits_and_fabricates_nothing(
    tmp_path: Path,
) -> None:
    lane, _broker = _birk_lane(tmp_path)
    db = lane.duckdb_path
    quotes = _Quotes(empty=True)
    assert runner._OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS == 300.0
    for waited in (2.0, 150.0, 300.0):  # the window is closed on its far end
        with pytest.raises(ValueError, match="Owned exit awaits a causal quote") as excinfo:
            runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + timedelta(seconds=waited))
        # The deferral every caller already waits on, unchanged in kind and in text.
        assert runner._is_deferrable_reconcile_error(excinfo.value) is True
        assert "order_id=ord-birk-exit, symbol=BIRK" in str(excinfo.value)
        assert "synthetic=True" in str(excinfo.value)
        # The entry before it is recorded and the cursor holds right behind it; the exit is
        # neither recorded with some other quote nor parked nor skipped.
        assert _tca_ids(db) == ["ex-birk-in"]
        assert _parked(db) == {}
        cursor = _cursor(db)
        assert cursor is not None and cursor[0] == "ex-birk-in"

    # The quote was only late: once the broker has it, the exit is a normal recorded fill.
    assert runner.reconcile_fills(lane, _Quotes(), now_utc=BIRK_REF_TS + _m(4)) == 2
    exit_row = _tca(db)["ex-birk-out"]
    assert exit_row["arrival_price"] == Decimal("100.000000")
    assert exit_row["implementation_shortfall_bps"] is not None
    assert exit_row["causal_quote_status"] is None


def test_past_the_grace_window_the_exit_is_recorded_with_a_null_arrival_and_nothing_stalls(
    tmp_path: Path,
) -> None:
    lane, _broker = _birk_lane(tmp_path)
    db = lane.duckdb_path
    quotes = _Quotes(empty=True)

    # 36 minutes after the reference time, as found live: the broker holds no quote for it.
    recorded = runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + _m(36))

    assert recorded == 3
    rows = _tca(db)
    assert set(rows) == {"ex-birk-in", "ex-birk-out", "ex-later"}
    exit_row = rows["ex-birk-out"]
    # Honest NULLs for everything an arrival quote would have given; no later quote in its place.
    for column in (
        "arrival_price",
        "delay_bps",
        "execution_bps",
        "implementation_shortfall_bps",
        "total_net_cost_bps",
        "total_is_usd",
    ):
        assert exit_row[column] is None, column
    assert exit_row["causal_quote_status"] == "MISSING_CAUSAL_QUOTE_AFTER_GRACE"
    assert exit_row["causal_quote_status"] == paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE
    # The facts of the fill are exact: shares, side, price, and the stop it was decided at.
    assert (exit_row["symbol"], exit_row["side"]) == ("BIRK", "SELL")
    assert (exit_row["filled_qty"], exit_row["fill_price"]) == (Decimal("1"), Decimal("49.2"))
    assert exit_row["decision_price"] == Decimal("49.25")
    assert rows["ex-birk-in"]["causal_quote_status"] is None
    # The cursor is at the newest fill, the pass is clean, and no fault was counted.
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-later" and cursor[1] is not None
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_caught_up"] is True
    assert lane.counters.get("reconcile_faults", 0) == 0
    assert lane.counters["reconcile_missing_causal_quote_fills"] == 1
    assert _parked(db) == {}

    # Realized P&L and broker-vs-ledger parity are exact with the NULL-arrival fill in the ledger.
    status = lane.write_status(
        equity=100000.0,
        observation=True,
        reconcile_clean=True,
        reconcile_cycle=outcome,
    )
    assert status["reconcile_status"] == "OK" and status["reconcile_faults"] == 0
    manifest = _aggregate(tmp_path, (PA1,), live_positions={PA1: {"NVDA": 1}})
    lane_doc = manifest["per_lane"][PA1]
    assert lane_doc["anchored_realized_pnl_usd"] == -0.8  # 50.00 -> 49.20, one share
    assert (lane_doc["anchored_roundtrips_count"], lane_doc["anchored_losses_count"]) == (1, 1)
    assert lane_doc["anchored_ledger_net_qty_by_symbol"] == {"NVDA": 1.0}
    assert lane_doc["inventory_parity_ok"] is True
    assert lane_doc["realized_pnl_completeness_verified"] is True
    assert lane_doc["reconcile_faults"] == 0
    # The fill counts as a fill, and its missing IS is no sample (not a zero) of the IS figures.
    assert lane_doc["tca_fills_count"] == 3
    assert lane_doc["tca_missing_causal_quote_fills_count"] == 1
    assert lane_doc["tca_null_is_fills_count"] == 1
    assert manifest["tca_summary"]["tca_fills_count"] == 3
    with_is = [row["implementation_shortfall_bps"] for row in rows.values()]
    expected_mean = sum(v for v in with_is if v is not None) / 2
    assert lane_doc["mean_is_bps"] == pytest.approx(float(expected_mean), abs=1e-6)

    # A second pass has nothing left to do and stays clean.
    assert runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + _m(37)) == 0
    assert _tca_ids(db) == sorted(rows)


_QUOTE_DEPENDENT_COLUMNS = frozenset(
    {
        "arrival_price",
        "delay_bps",
        "execution_bps",
        "implementation_shortfall_bps",
        "total_net_cost_bps",
        "total_is_usd",
        "causal_quote_status",
    }
)
_WHOLE_TABLE_SQL = {
    "paper_tca_fills": "SELECT * FROM paper_tca_fills ORDER BY execution_id",
    "paper_entry_decisions": "SELECT * FROM paper_entry_decisions ORDER BY client_order_id",
}


def _whole_table(db: Path, table: str) -> list[dict[str, Any]]:
    """Every column of every row, so a difference in a column no test names still shows."""
    con = duckdb.connect(str(db), read_only=True)
    try:
        cursor = con.execute(_WHOLE_TABLE_SQL[table])
        columns = [str(desc[0]) for desc in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
    finally:
        con.close()


def test_a_past_grace_record_differs_from_a_quoted_one_only_in_what_the_quote_gives(
    tmp_path: Path,
) -> None:
    """The same exit recorded with its quote and without it: identity and money are the same."""
    ledgers: dict[str, Path] = {}
    for name, quotes in (("quoted", _Quotes()), ("unquoted", _Quotes(empty=True))):
        root = tmp_path / name
        root.mkdir()
        lane, _broker = _birk_lane(root)
        assert runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + _m(36)) == 3
        assert lane.counters.get("reconcile_faults", 0) == 0
        ledgers[name] = lane.duckdb_path
    quoted = {
        row["execution_id"]: row for row in _whole_table(ledgers["quoted"], "paper_tca_fills")
    }
    unquoted = {
        row["execution_id"]: row for row in _whole_table(ledgers["unquoted"], "paper_tca_fills")
    }
    assert set(quoted) == set(unquoted) == {"ex-birk-in", "ex-birk-out", "ex-later"}
    for execution_id, with_quote in quoted.items():
        without_quote = unquoted[execution_id]
        differing = {col for col, value in with_quote.items() if without_quote[col] != value}
        # Only the exit differs, and only in the columns an arrival quote produces: account,
        # order, symbol, side, shares, prices, session, route, fees and timestamps are equal.
        expected = _QUOTE_DEPENDENT_COLUMNS if execution_id == "ex-birk-out" else frozenset()
        assert differing == expected, execution_id
    assert quoted["ex-birk-out"]["arrival_price"] is not None
    assert quoted["ex-birk-out"]["causal_quote_status"] is None
    assert all(
        unquoted["ex-birk-out"][col] is None
        for col in _QUOTE_DEPENDENT_COLUMNS - {"causal_quote_status"}
    )
    # The entry decisions the fills belong to end in the same state either way, and so does
    # the cursor and the (empty) parked table.
    assert _whole_table(ledgers["quoted"], "paper_entry_decisions") == _whole_table(
        ledgers["unquoted"], "paper_entry_decisions"
    )
    for db in ledgers.values():
        cursor = _cursor(db)
        assert cursor is not None and cursor[0] == "ex-later"
        assert _parked(db) == {}


def test_adjudicator_waits_inside_the_grace_window_and_records_a_null_arrival_past_it(
    tmp_path: Path,
) -> None:
    """A parked owned exit the broker never quoted: the adjudicator applies the same window."""
    lane, broker = _birk_lane(tmp_path)
    db = lane.duckdb_path
    quotes = _Quotes(empty=True)
    # The main loop records the entry and waits on the exit (inside the window).
    with pytest.raises(ValueError, match="Owned exit awaits a causal quote"):
        runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + timedelta(seconds=2))
    # The exit is an open parked fault, as an earlier pass could have left it.
    exit_fill = next(fill for fill in broker.fills if fill["id"] == "ex-birk-out")
    con = duckdb.connect(str(db))
    try:
        assert runner._park_reconcile_fill(
            con,
            lane_account=PA1,
            fill=exit_fill,
            order=broker.orders["ord-birk-exit"],
            reason=paper_farm.INTEGRITY_ERROR_PARK_REASON,
        )
    finally:
        con.close()

    def _adjudicate(now: datetime) -> dict[str, Any]:
        return runner.adjudicate_parked_fills(
            lane,
            quotes,
            manifest_dir=tmp_path,
            audit_ref="AUDIT-799",
            lock_attempts=1,
            now_utc=now,
        )

    # Inside the window it keeps waiting, exactly as before: the row stays an open fault.
    for waited in (150.0, 300.0):
        out = _adjudicate(BIRK_REF_TS + timedelta(seconds=waited))
        assert out["left_parked_value_error"] == 1 and out["owned_recorded"] == 0, waited
        assert "Owned exit awaits a causal quote" in out["outcomes"][0]["detail"]
        assert "ex-birk-out" not in _tca(db)
        assert _parked(db)["ex-birk-out"]["resolved_at_utc"] is None

    # Past it the fill is recorded with a NULL arrival and the row is resolved as owned.
    out = _adjudicate(BIRK_REF_TS + _m(36))
    assert out["owned_recorded"] == 1 and out["left_parked_value_error"] == 0
    # An exit names its owner through its own order: no separate owner detail, as when quoted.
    assert out["outcomes"][0]["detail"] is None
    exit_row = _tca(db)["ex-birk-out"]
    assert exit_row["arrival_price"] is None
    assert exit_row["implementation_shortfall_bps"] is None
    assert exit_row["causal_quote_status"] == paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE
    assert (exit_row["symbol"], exit_row["side"]) == ("BIRK", "SELL")
    assert (exit_row["filled_qty"], exit_row["fill_price"]) == (Decimal("1"), Decimal("49.2"))
    assert exit_row["decision_price"] == Decimal("49.25")
    parked = _parked(db)["ex-birk-out"]
    assert parked["resolved_at_utc"] is not None
    assert parked["resolution_reason"] == "owned_recorded"
    # Recorded once: a second run has nothing left to adjudicate.
    out = _adjudicate(BIRK_REF_TS + _m(37))
    assert out["owned_recorded"] == 0
    assert _tca_ids(db).count("ex-birk-out") == 1  # a SQL row count: a duplicate would show


def test_a_fill_without_an_arrival_quote_needs_explicit_provenance() -> None:
    kwargs: dict[str, Any] = dict(
        account=PA1,
        lane_id="lane",
        broker_order_id="ord",
        symbol="BIRK",
        side="SELL",
        order_qty=Decimal("1"),
        fill_price=Decimal("49.20"),
    )
    with pytest.raises(ValueError, match="needs a decision price and a causal_quote_status"):
        paper_farm.compute_tca_record(arrival_price=None, **kwargs)
    with pytest.raises(ValueError, match="needs a decision price and a causal_quote_status"):
        paper_farm.compute_tca_record(
            arrival_price=None, causal_quote_status="MISSING_CAUSAL_QUOTE_AFTER_GRACE", **kwargs
        )
    # A status may not relabel a fill that does have its quote.
    with pytest.raises(ValueError, match="only for a fill without an arrival quote"):
        paper_farm.compute_tca_record(
            arrival_price=Decimal("49.30"),
            causal_quote_status="MISSING_CAUSAL_QUOTE_AFTER_GRACE",
            **kwargs,
        )
    record = paper_farm.compute_tca_record(
        arrival_price=None,
        decision_price=Decimal("49.25"),
        causal_quote_status="MISSING_CAUSAL_QUOTE_AFTER_GRACE",
        commission_usd=Decimal("0.01"),
        **kwargs,
    )
    assert record.arrival_price is None and record.implementation_shortfall_bps is None
    assert record.total_net_cost_bps is None and record.total_is_usd is None
    assert record.commission_usd == Decimal("0.010000")  # what is known stays exact
    assert record.fill_price == Decimal("49.200000") and record.filled_qty == Decimal("1.000000")


# ---------------------------------------------------------------------------
# 7. The observe cycle's own broker-vs-ledger check
# ---------------------------------------------------------------------------


def _observe_farm(tmp_path: Path, positions: dict[str, Any]) -> paper_farm.PaperFarmCoordinator:
    """A three-lane farm whose lanes have no decisions (reconcile is a no-op) and flat ledgers."""
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    clients = {}
    for account in (PA1, PA2, PA3):
        sim = FaultInjectingAlpacaSim(session="RTH")
        held = positions.get(account, [])
        if isinstance(held, BaseException):

            def _raise(_exc: BaseException = held) -> list[Any]:
                raise _exc

            sim.get_all_positions = _raise  # type: ignore[method-assign]
        else:
            sim.get_all_positions = lambda _held=held: list(_held)  # type: ignore[method-assign]
        clients[account] = sim
    return paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)


def test_item1027_unclaimed_fill_advances_cursor_but_fails_inventory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Updated for Item 1027 (B-1027w): unrecognized fills park as open faults before cursor move.

    Previously this test encoded the old skip behavior (reconcile_clean=True, no parked row).
    Under Item 1027 an unrecognized fill still logs ``unclaimed_fill`` and never writes to
    ``paper_tca_fills``, but is parked as an open ``unrecognized_fill`` fault atomically with
    the cursor advance so ``reconcile_clean`` is False and ``reconcile_status`` is FAILING.
    """
    order = _order("external", "unclaimed", symbol="SYN", side="buy", at=T0)
    fill = _fill("event", order.id, symbol="SYN", side="buy", at=T0)
    lane = _lane(tmp_path, _Broker({order.id: order}, [fill]), PA3)
    _seed_decisions(lane.duckdb_path, [("unrelated", "OTHER", "LONG")])
    assert runner.reconcile_fills(lane, _Quotes()) == 0
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome and not outcome["reconcile_clean"] and outcome["reconcile_caught_up"]
    assert outcome["reconcile_parked_fills_count"] == 1
    cursor = _cursor(lane.duckdb_path, PA3)
    assert cursor and cursor[0] == fill["id"]
    parked = _parked(lane.duckdb_path)
    assert set(parked) == {fill["id"]}
    assert parked[fill["id"]]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert parked[fill["id"]]["resolved_at_utc"] is None
    assert not _tca_ids(lane.duckdb_path)
    parity = runner._observe_lane_inventory_parity(
        lane, {"SYN": Decimal(1)}, checked_at=T0, inventory_checks={}
    )
    status = lane.write_status(
        observation=True,
        reconcile_clean=outcome["reconcile_clean"],
        reconcile_parked_fills_count=outcome["reconcile_parked_fills_count"],
        reconcile_cycle=outcome,
        inventory_parity=parity,
    )
    assert status["reconcile_status"] == "FAILING" and status["reconcile_faults"] >= 1
    assert (
        not status["inventory_parity_ok"] and status["inventory_parity_reason"] == "share_mismatch"
    )
    assert "ALPACA_PA3 unclaimed_fill" in caplog.text


def test_item1027_partial_progress_cannot_inherit_clean_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orders, fills = _three_entry_fills()
    broker = _Broker(orders, fills)
    lane = _lane(tmp_path, broker, PA3)
    _seed_decisions(
        lane.duckdb_path, [(o.client_order_id, o.symbol, "LONG") for o in orders.values()]
    )
    clean = lane.write_status(
        observation=True, reconcile_clean=True, reconcile_cycle={"reconcile_caught_up": True}
    )
    assert clean["reconcile_status"] == "OK"

    def timeout_on_last(order_id: str) -> SimpleNamespace:
        if order_id == fills[-1]["order_id"]:
            raise requests.exceptions.Timeout("Observer response body timed out")
        return orders[order_id]

    with monkeypatch.context() as mp:
        mp.setattr(broker, "get_order_by_id", timeout_on_last)
        assert runner.reconcile_fills(lane, _Quotes()) == 2
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome and outcome["backlog_remaining"] and outcome["reconcile_deferred_by_deadline"]
    assert not outcome["reconcile_parked_fills_count"]
    positions = {"NVDA": Decimal(2), "AMD": Decimal(1)}
    partial = lane.write_status(
        observation=True,
        reconcile_clean=None,
        reconcile_cycle=outcome,
        inventory_parity=runner._observe_lane_inventory_parity(
            lane, positions, checked_at=T0 + _m(3), inventory_checks={}
        ),
    )
    assert partial["inventory_parity_reason"] == "share_mismatch"
    assert partial["reconcile_status"] == "UNVERIFIED"
    assert partial["reconcile_caught_up"] is False

    assert runner.reconcile_fills(lane, _Quotes()) == 1
    caught_up = runner.last_reconcile_outcome(lane)
    assert caught_up and caught_up["reconcile_clean"] and caught_up["reconcile_caught_up"]
    recovered = lane.write_status(
        observation=True,
        reconcile_clean=True,
        reconcile_cycle=caught_up,
        inventory_parity=runner._observe_lane_inventory_parity(
            lane, positions, checked_at=T0 + _m(4), inventory_checks={}
        ),
    )
    assert recovered["reconcile_status"] == "OK" and recovered["inventory_parity_ok"]
    failed = lane.write_status(observation=True, reconcile_clean=False)
    assert failed["reconcile_status"] == "FAILING"
    assert failed["reconcile_caught_up"] is False
    assert (
        lane.write_status(observation=True, reconcile_clean=None)["reconcile_status"] == "FAILING"
    )


def test_item1027_delayed_parity_stamp_cannot_replace_another_observation(tmp_path: Path) -> None:
    lane = _lane(tmp_path, _Broker({}, []), PA3)
    first = lane.write_status(observation=True, reconcile_clean=True)
    mismatch = performance.compute_inventory_parity({"SYN": Decimal(1)}, {}, checked_at_utc=T0)
    second = lane.write_status(observation=True, reconcile_clean=True, inventory_parity=mismatch)
    assert second["last_observer_utc"] != first["last_observer_utc"]
    before = lane.status_path.read_bytes()
    late = performance.compute_inventory_parity({}, {}, checked_at_utc=T0)
    assert lane.stamp_inventory_parity(late, expected_observer_utc=first["last_observer_utc"]) == {}
    assert (
        lane.stamp_inventory_parity(late, expected_observer_utc=second["last_observer_utc"]) == {}
    )
    assert lane.status_path.read_bytes() == before


def test_item1027_markout_slice_stops_before_tiny_read_and_keeps_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane = _lane(tmp_path, _Broker({}, []), PA2)
    eligible = datetime.now(UTC) - timedelta(minutes=2)
    for event in ("first", "second"):
        _record(lane.duckdb_path, PA2, event, event, "SYN", "BUY", 1, "100", eligible)
    cycle = ObserverCycle(T0, time.monotonic(), [])
    data = SimpleNamespace(_session=requests.Session())
    cycle.mount(data)
    calls = []

    def quote(*_args: Any) -> Decimal:
        calls.append(True)
        cycle.deadline = time.monotonic() + 0.01
        return Decimal(100)

    monkeypatch.setattr(runner, "midpoint_asof", quote)
    runner._refresh_markouts_best_effort(lane, data, time.monotonic() + 1)
    assert len(calls) == 1
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_markout_attempts") == [(1,)]
    assert lane.counters["markout_refresh_deferrals"] == 1
    assert cycle.failure is None
    runner._refresh_markouts_best_effort(lane, data, time.monotonic() + 1)
    assert len(calls) == 2
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_markout_attempts") == [(2,)]


def test_refresh_accounts_checks_each_lane_and_hands_the_positions_to_the_aggregator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = SimpleNamespace(symbol="NVDA", qty="1", side=SimpleNamespace(value="long"))
    farm = _observe_farm(tmp_path, {PA2: [held]})
    monkeypatch.setattr(runner, "reconcile_fills", lambda _lane, _data, **_kw: 0)
    monkeypatch.setattr(runner, "refresh_markouts", lambda _lane, _data: None)
    # PA2's ledger knows the share the broker holds; PA3's ledger knows one the broker lacks.
    _record(_db(tmp_path, PA2), PA2, "p2-1", "p2-o1", "NVDA", "BUY", 1, "100.00", T0)
    _record(_db(tmp_path, PA3), PA3, "p3-1", "p3-o1", "AMD", "BUY", 1, "50.00", T0)
    checks: dict[str, dict[str, Any]] = {"stale": {"positions": {}, "checked_at_utc": None}}

    runner.refresh_accounts(
        farm,
        datetime.now(UTC),
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        inventory_checks=checks,
    )

    assert set(checks) == {PA1, PA2, PA3}  # cleared first, then one entry per checked lane
    assert checks[PA2]["positions"] == {"NVDA": Decimal("1")}
    assert all(check["checked_at_utc"] is not None for check in checks.values())
    statuses = {
        account: json.loads(farm.lanes[account].status_path.read_text("utf-8"))
        for account in (PA1, PA2, PA3)
    }
    for account in (PA1, PA2):
        assert statuses[account]["inventory_parity_ok"] is True, account
        assert statuses[account]["inventory_mismatch_symbols"] == []
        assert statuses[account]["inventory_abs_share_delta"] == 0.0
        assert statuses[account]["inventory_checked_at_utc"] == checks[account]["checked_at_utc"]
        assert statuses[account]["flat_anchor_utc"] == "2026-12-08T17:38:02+00:00"
    assert statuses[PA3]["inventory_parity_ok"] is False
    assert statuses[PA3]["inventory_parity_reason"] == "share_mismatch"
    assert statuses[PA3]["inventory_mismatch_symbols"] == [
        {"symbol": "AMD", "ledger_qty": 1.0, "broker_qty": 0.0, "delta_qty": 1.0}
    ]

    # The aggregator repeats the comparison against the very positions the cycle read, handed
    # over by the same helper ``run_cycle`` uses.
    live_positions, checked_at = runner._aggregator_inventory_inputs(checks)
    assert live_positions == {acct: check["positions"] for acct, check in checks.items()}
    assert set(checked_at) == {PA1, PA2, PA3}
    manifest = _aggregate(
        tmp_path,
        (PA1, PA2, PA3),
        live_positions=live_positions,
        live_positions_checked_at_utc=checked_at,
    )
    assert manifest["per_lane"][PA2]["inventory_parity_ok"] is True
    assert manifest["per_lane"][PA3]["inventory_parity_ok"] is False
    assert manifest["summary"]["inventory_parity_ok"] is False
    assert manifest["summary"]["realized_pnl_completeness_verified"] is False
    assert manifest["per_lane"][PA2]["inventory_checked_at_utc"] == checks[PA2]["checked_at_utc"]


def test_supervisor_snapshot_path_reads_positions_after_every_reconcile_and_isolates_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The observe cycle's normal path: it hydrates from the supervisor and reads no positions."""
    held = SimpleNamespace(symbol="NVDA", qty="1", side=SimpleNamespace(value="long"))
    brokers = {
        PA1: _Broker({}, [], positions=[]),
        PA2: _Broker({}, [], positions=[held]),
        PA3: _Broker({}, [], positions=requests.exceptions.ConnectionError("broker unreachable")),
    }
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(
        runner,
        "reconcile_fills",
        lambda lane, _data, **_kw: events.append(("reconcile", lane.account)) or 0,
    )
    monkeypatch.setattr(runner, "refresh_markouts", lambda _lane, _data: None)
    for account, broker in brokers.items():
        read = broker.get_all_positions

        def _logged(_account: str = account, _read: Any = read) -> list[Any]:
            events.append(("positions", _account))
            return _read()

        broker.get_all_positions = _logged  # type: ignore[method-assign]
    _record(_db(tmp_path, PA2), PA2, "p2-1", "p2-o1", "NVDA", "BUY", 1, "100.00", T0)
    now = datetime.now(UTC)
    snapshot = {
        "source": "execution_supervisor_broker_refresh",
        "synced_at_utc": now.isoformat(),
        "equity": "100000",
        "last_equity": "100000",
    }
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": now.isoformat(),
                "account_equity_snapshots": dict.fromkeys((PA1, PA2, PA3), snapshot),
                "active_positions": [],
            }
        ),
        "utf-8",
    )
    checks: dict[str, dict[str, Any]] = {}

    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        prefer_execution_status=True,
        inventory_checks=checks,
    )

    # One position read per lane, and none before the last lane's reconcile: the check never
    # takes from a lane's reconcile time. No account or order read was made (the snapshot path).
    assert sorted(events[:3]) == [("reconcile", PA1), ("reconcile", PA2), ("reconcile", PA3)]
    assert sorted(events[3:]) == [("positions", PA1), ("positions", PA2), ("positions", PA3)]
    assert all(("get_account", "") not in broker.calls for broker in brokers.values())
    assert checks[PA1]["positions"] == {} and checks[PA2]["positions"] == {"NVDA": Decimal("1")}
    assert checks[PA3]["positions"] is None
    statuses = {
        account: json.loads(farm.lanes[account].status_path.read_text("utf-8"))
        for account in (PA1, PA2, PA3)
    }
    assert statuses[PA1]["inventory_parity_ok"] is True
    assert statuses[PA2]["inventory_parity_ok"] is True
    assert statuses[PA2]["inventory_abs_share_delta"] == 0.0
    # The lane whose read failed is False on its own; the cycle went on and the others stand.
    assert statuses[PA3]["inventory_parity_ok"] is False
    assert statuses[PA3]["inventory_parity_reason"] == "live_positions_unreadable"
    assert farm.lanes[PA3].counters["inventory_parity_read_faults"] == 1
    for account in (PA1, PA2, PA3):
        # The stamp changes the inventory keys only: the reconcile verdict of the cycle stays.
        assert statuses[account]["reconcile_status"] == "OK", account
        assert statuses[account]["flat_anchor_utc"] == "2026-12-08T17:38:02+00:00"

    # A lane status that is missing is never created by the check.
    farm.lanes[PA1].status_path.unlink()
    assert farm.lanes[PA1].stamp_inventory_parity({"inventory_parity_ok": True}) == {}
    assert not farm.lanes[PA1].status_path.exists()


def test_a_failed_position_read_is_parity_false_for_that_lane_and_never_fails_the_cycle(
    tmp_path: Path,
) -> None:
    broker = _Broker({}, [], positions=requests.exceptions.ConnectionError("broker unreachable"))
    lane = _lane(tmp_path, broker)
    assert runner._read_live_positions_for_parity(lane, SimpleNamespace()) is None
    assert lane.counters["inventory_parity_read_faults"] == 1
    checks: dict[str, dict[str, Any]] = {}
    parity = runner._observe_lane_inventory_parity(
        lane, None, checked_at=T0, inventory_checks=checks
    )
    assert parity is not None and parity["inventory_parity_ok"] is False
    assert parity["inventory_parity_reason"] == "live_positions_unreadable"
    assert checks == {PA1: {"positions": None, "checked_at_utc": T0.isoformat()}}
    status = lane.write_status(
        equity=100000.0, observation=True, reconcile_clean=True, inventory_parity=parity
    )
    assert status["inventory_parity_ok"] is False
    assert status["inventory_abs_share_delta"] is None
    # An observation write without a check never leaves the last cycle's result standing.
    _sql(lane.duckdb_path, "SELECT 1")
    lane.write_status(
        equity=100000.0,
        observation=True,
        reconcile_clean=True,
        inventory_parity={**parity, "inventory_parity_ok": True, "inventory_parity_reason": "ok"},
    )
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["inventory_parity_ok"] is False
    assert status["inventory_parity_reason"] == "not_checked"
    assert status["inventory_checked_at_utc"] is None

    # A good read is the broker's positions, signed.
    broker.positions = [SimpleNamespace(symbol="amd", qty="2", side=SimpleNamespace(value="short"))]
    assert runner._read_live_positions_for_parity(lane, SimpleNamespace()) == {"AMD": Decimal("-2")}
    # An authentication failure is never swallowed.
    auth = requests.Response()
    auth.status_code = 401
    broker.positions = requests.exceptions.HTTPError("401 Error", response=auth)
    with pytest.raises(requests.exceptions.HTTPError):
        runner._read_live_positions_for_parity(lane, SimpleNamespace())


def _mount_observer_cycle(client: Any) -> ObserverCycle:
    """Attach a real observer cycle to ``client`` the way the mounted HTTP adapter exposes it."""
    cycle = ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    client._session = SimpleNamespace(adapters={"https://": SimpleNamespace(cycle=cycle)})
    return cycle


def _http_error(status: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.exceptions.HTTPError(f"{status} Error", response=response)


@pytest.mark.parametrize(
    "fault",
    [
        requests.exceptions.ReadTimeout("observer deadline"),
        requests.exceptions.ConnectionError("broker unreachable"),
        _http_error(503),
    ],
    ids=["timeout", "connection", "http_503"],
)
def test_a_position_read_that_fails_under_the_observer_deadline_never_fails_the_stage(
    tmp_path: Path, fault: requests.exceptions.RequestException
) -> None:
    """The cycle's HTTP adapter latches a failure; left set it would end ``account_refresh``."""
    broker = _Broker({}, [])
    lane = _lane(tmp_path, broker)
    lane_cycle = _mount_observer_cycle(broker)
    data = SimpleNamespace()
    data_cycle = _mount_observer_cycle(data)
    data_cycle.failure = prior = requests.exceptions.ConnectionError("pre-existing failure")
    stage_deadline, seen = lane_cycle.deadline, {}

    def _read() -> list[Any]:
        seen["deadline"], seen["cap"] = lane_cycle.deadline, lane_cycle.request_timeout_cap
        lane_cycle.failure = fault  # what the mounted adapter does before it raises
        raise fault

    broker.get_all_positions = _read  # type: ignore[method-assign]
    assert runner._read_live_positions_for_parity(lane, data) is None
    returned = time.monotonic()

    assert lane_cycle.failure is None  # the latch this read set is cleared
    assert data_cycle.failure is prior  # a failure latched before the read is never cleared
    lane_cycle.remaining()  # the stage goes on: no latched failure, deadline not expired
    # The read ran under its own short bound, and the stage's own bound is back afterwards.
    assert seen["deadline"] <= returned + runner._INVENTORY_PARITY_READ_MAX_SECS
    assert seen["deadline"] < stage_deadline
    assert 0.0 < seen["cap"] <= runner._INVENTORY_PARITY_READ_MAX_SECS
    assert lane_cycle.deadline == stage_deadline
    assert lane_cycle.request_timeout_cap is None
    assert lane.counters["inventory_parity_read_faults"] == 1
    parity = runner._observe_lane_inventory_parity(lane, None, checked_at=T0, inventory_checks={})
    assert parity is not None and parity["inventory_parity_ok"] is False
    assert parity["inventory_parity_reason"] == "live_positions_unreadable"


def test_the_position_read_is_skipped_when_the_stage_has_no_time_left_for_it(
    tmp_path: Path,
) -> None:
    broker = _Broker({}, [], positions=[])
    lane = _lane(tmp_path, broker)
    cycle = _mount_observer_cycle(broker)
    short = runner._INVENTORY_PARITY_READ_HEADROOM_SECS + runner._INVENTORY_PARITY_READ_MIN_SECS
    cycle.deadline = time.monotonic() + short - 0.05

    assert runner._read_live_positions_for_parity(lane, SimpleNamespace()) is None

    assert ("get_all_positions", "") not in broker.calls  # no broker call at all
    assert cycle.failure is None
    assert lane.counters["inventory_parity_read_faults"] == 1
    # With the time for it, the same lane reads its (flat) positions.
    cycle.deadline = time.monotonic() + 10.0
    assert runner._read_live_positions_for_parity(lane, SimpleNamespace()) == {}
    assert broker.calls.count(("get_all_positions", "")) == 1
    assert lane.counters["inventory_parity_read_faults"] == 1


@pytest.mark.parametrize("status", [401, 403])
def test_an_authentication_failure_on_the_position_read_keeps_its_latch_and_raises(
    tmp_path: Path, status: int
) -> None:
    broker = _Broker({}, [])
    lane = _lane(tmp_path, broker)
    cycle = _mount_observer_cycle(broker)
    denied = _http_error(status)

    def _read() -> list[Any]:
        cycle.failure = denied
        raise denied

    broker.get_all_positions = _read  # type: ignore[method-assign]
    with pytest.raises(requests.exceptions.HTTPError):
        runner._read_live_positions_for_parity(lane, SimpleNamespace())
    assert cycle.failure is denied  # fail-closed: never cleared
    assert lane.counters.get("inventory_parity_read_faults", 0) == 0


# ---------------------------------------------------------------------------
# 8. Boundaries this change must not move
# ---------------------------------------------------------------------------


def test_risk_module_is_byte_identical_and_live_execution_stays_disabled(tmp_path: Path) -> None:
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
    assert paper_farm.EXPECTED_RISK_SHA256 == EXPECTED_RISK_SHA256
    lane = _lane(tmp_path, _Broker({}, []))
    assert lane.paper_only is True and lane.live_execution_enabled is False
    assert lane.environment == "PAPER"
    status = lane.write_status(equity=100000.0, observation=True)
    assert status["paper_only"] is True and status["live_execution_enabled"] is False
    _write_status(tmp_path, PA1)
    manifest = _aggregate(tmp_path, (PA1,))
    assert manifest["paper_only"] is True and manifest["live_execution_enabled"] is False
    assert manifest["per_lane"][PA1]["live_execution_enabled"] is False
    with pytest.raises(PermissionError):
        paper_farm.AlpacaPaperLane(
            account=PA1,
            trading_client=_Broker({}, []),
            symbol_lock=paper_farm.CrossLaneSymbolLock(),
            manifest_dir=tmp_path,
            paper_only=True,
            live_execution_enabled=True,
        )


# ---------------------------------------------------------------------------
# 9. TCA calibration never reads a fill without an arrival quote as a zero cost
# ---------------------------------------------------------------------------


def _record_quoted(
    db: Path, execution_id: str, symbol: str, side: str, arrival: str, fill: str, ts: datetime
) -> None:
    """One measured fill through the production writers (arrival quote known)."""
    record = paper_farm.compute_tca_record(
        account=PA1,
        lane_id=paper_farm.ALPACA_LANE_PROFILES[PA1]["lane_id"],
        broker_order_id=f"o-{execution_id}",
        symbol=symbol,
        side=side,
        order_qty=Decimal("10"),
        arrival_price=Decimal(arrival),
        fill_price=Decimal(fill),
        ts_utc=ts.isoformat(),
        execution_id=execution_id,
    )
    assert paper_farm.persist_tca_record_duckdb(db, record) is True


def _record_past_grace_exit(db: Path, execution_id: str, ts: datetime) -> None:
    """An owned exit recorded past the grace window: NULL arrival and IS, status set."""
    record = paper_farm.compute_tca_record(
        account=PA1,
        lane_id=paper_farm.ALPACA_LANE_PROFILES[PA1]["lane_id"],
        broker_order_id=f"o-{execution_id}",
        symbol="BIRK",
        side="SELL",
        order_qty=Decimal("10"),
        arrival_price=None,
        decision_price=Decimal("50.00"),
        fill_price=Decimal("50.00"),
        ts_utc=ts.isoformat(),
        execution_id=execution_id,
        causal_quote_status=paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE,
    )
    assert paper_farm.persist_tca_record_duckdb(db, record) is True


def _null_is_rows(db: Path) -> int:
    rows = _sql(
        db, "SELECT COUNT(*) FROM paper_tca_fills WHERE implementation_shortfall_bps IS NULL"
    )
    return int(rows[0][0])


def _calibration(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "tca_calibration_manifest.json").read_text("utf-8"))


def _run_parity(tmp_path: Path, **kw: Any) -> dict[str, Any]:
    from tier0_sota.live import tca_parity

    return tca_parity.run_tca_parity_reconciliation(
        tmp_path, enable_default_sim_modules=False, compounding_run_id="audit-799-null-is", **kw
    )


def _ledger_rows(db: Path) -> list[dict[str, Any]]:
    con = duckdb.connect(str(db), read_only=True)
    try:
        cursor = con.execute("SELECT * FROM paper_tca_fills ORDER BY execution_id")
        cols = [str(d[0]) for d in cursor.description or ()]
        return [{**dict(zip(cols, row, strict=True)), "account": PA1} for row in cursor.fetchall()]
    finally:
        con.close()


def test_a_ledger_of_only_past_grace_exits_has_no_measured_fill_on_any_calibration_path(
    tmp_path: Path,
) -> None:
    """Round-1 reproduction (a): one NULL-IS exit alone never reads as within parity."""
    from tier0_sota.live import execution

    db = _db(tmp_path, PA1)
    _record_past_grace_exit(db, "ex-null-1", T0)
    assert _null_is_rows(db) == 1

    # The path the runner calls after new PAPER fills: nothing measured, nothing published.
    assert execution.refresh_paper_tca_calibration_manifest(tmp_path) is None
    assert not (tmp_path / "tca_calibration_manifest.json").exists()
    assert execution.evaluate_cost_calibration_detail(tmp_path, environment="LIVE") == (
        False,
        "TCA_MANIFEST_MISSING_LIVE_HOLD",
    )
    assert execution.evaluate_cost_calibration_detail(tmp_path, environment="PAPER")[0] is False

    # The full reconciliation, from the ledger and from an override of the same rows.
    for kw in ({}, {"fills_override": _ledger_rows(db)}):
        report = _run_parity(tmp_path, **kw)
        assert report["total_paper_fills"] == 0
        assert report["unmeasured_paper_fills_excluded"] == 1
        assert report["parity_within_2x_envelope"] is False
        cal = _calibration(tmp_path)
        assert cal["duckdb_tca_rows"] == 0
        assert cal["unmeasured_tca_rows_excluded"] == 1
        assert cal["realized_mean_is_bps"] is None
        assert cal["parity_within_2x_envelope"] is False
        live = execution.evaluate_cost_calibration_detail(tmp_path, environment="LIVE")
        assert live == (False, "TCA_LIVE_NO_MEASURED_FILLS")
        paper = execution.evaluate_cost_calibration_detail(tmp_path, environment="PAPER")
        assert paper[0] is False


def test_a_past_grace_exit_neither_dilutes_the_mean_nor_flips_the_live_verdict(
    tmp_path: Path,
) -> None:
    """Round-1 reproduction (b): one 20 bps adverse fill plus one NULL-IS exit stays adverse."""
    from tier0_sota.live import execution

    db = _db(tmp_path, PA1)
    _record_quoted(db, "ex-adverse", "NVDA", "BUY", "100.00", "100.20", T0)
    _record_past_grace_exit(db, "ex-null-1", T0 + _m(5))
    assert _null_is_rows(db) == 1

    refreshed = execution.refresh_paper_tca_calibration_manifest(tmp_path)
    assert refreshed is not None
    cal = _calibration(tmp_path)
    assert cal["duckdb_tca_rows"] == 1
    assert cal["unmeasured_tca_rows_excluded"] == 1
    assert cal["realized_mean_is_bps"] == pytest.approx(20.0)
    assert cal["liquid_ge10_tca_rows"] == 1
    assert cal["liquid_ge10_within_2x_envelope"] is False
    assert cal["parity_within_2x_envelope"] is False
    assert execution.evaluate_cost_calibration_detail(tmp_path, environment="LIVE") == (
        False,
        "TCA_LIQUID_GE10_ADVERSE",
    )

    for kw in ({}, {"fills_override": _ledger_rows(db)}):
        report = _run_parity(tmp_path, **kw)
        assert report["total_paper_fills"] == 1
        assert report["unmeasured_paper_fills_excluded"] == 1
        assert report["realized_mean_execution_bps"] == pytest.approx(20.0)
        assert report["realized_mean_delay_bps"] == pytest.approx(0.0)
        assert report["parity_within_2x_envelope"] is False
        cal = _calibration(tmp_path)
        assert cal["duckdb_tca_rows"] == 1
        assert cal["unmeasured_tca_rows_excluded"] == 1
        assert cal["realized_mean_is_bps"] == pytest.approx(20.0)
        assert execution.evaluate_cost_calibration_detail(tmp_path, environment="LIVE") == (
            False,
            "TCA_LIQUID_GE10_ADVERSE",
        )


def test_an_unmeasured_override_row_is_recognised_by_any_of_its_three_marks() -> None:
    """NULL or non-finite shortfall, a NULL arrival, or a quote status: each excludes the row."""
    from tier0_sota.live import tca_parity

    base = {"implementation_shortfall_bps": 4.0, "arrival_price": 100.0, "fill_price": 100.04}
    assert tca_parity._is_unmeasured_tca_row(base) is False
    # Legacy rows without the newer cost columns keep their existing fallbacks.
    assert tca_parity._is_unmeasured_tca_row({"implementation_shortfall_bps": 4.0}) is False
    for marks in (
        {"implementation_shortfall_bps": None},
        {"implementation_shortfall_bps": float("nan")},
        {"implementation_shortfall_bps": "not-a-number"},
        {"arrival_price": None},
        {"causal_quote_status": paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE},
    ):
        assert tca_parity._is_unmeasured_tca_row({**base, **marks}) is True, marks
    no_is = dict(base)
    del no_is["implementation_shortfall_bps"]
    assert tca_parity._is_unmeasured_tca_row(no_is) is True
    assert tca_parity._is_unmeasured_tca_row({**base, "causal_quote_status": "  "}) is False


# ---------------------------------------------------------------------------
# 10. Round-1 review: time zones, ids, LIVE lanes, re-opened faults, written-off fills
# ---------------------------------------------------------------------------


class _NoOffset(tzinfo):
    """A ``tzinfo`` that states no offset: such a datetime is naive in all but name."""

    def utcoffset(self, _dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, _dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, _dt: datetime | None) -> str | None:
        return None


def _awaits(ref_ts: Any) -> runner._OwnedExitAwaitsCausalQuote:
    return runner._OwnedExitAwaitsCausalQuote(
        "awaits", ref_ts=ref_ts, context_without_arrival=("BIRK", "LONG")
    )


def test_the_grace_window_never_reads_a_naive_time_on_the_host_clock() -> None:
    grace = runner._OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS
    now = BIRK_REF_TS + timedelta(seconds=60)
    # Aware times: 60 s elapsed is inside the window, 300.001 s is past it.
    assert (
        runner._missing_causal_quote_context(_awaits(BIRK_REF_TS), now_utc=now, grace_secs=grace)
        is None
    )
    past = runner._missing_causal_quote_context(
        _awaits(BIRK_REF_TS), now_utc=BIRK_REF_TS + timedelta(seconds=300.001), grace_secs=grace
    )
    assert past is not None and past.causal_quote_status == "MISSING_CAUSAL_QUOTE_AFTER_GRACE"
    # A reference time with no offset never ends the wait, however long ago it reads.
    naive_ref = BIRK_REF_TS.replace(tzinfo=None)
    no_offset_ref = BIRK_REF_TS.replace(tzinfo=_NoOffset())
    for ref in (naive_ref, no_offset_ref, naive_ref.isoformat(), "not-a-time", None):
        assert (
            runner._missing_causal_quote_context(
                _awaits(ref), now_utc=BIRK_REF_TS + timedelta(days=3), grace_secs=grace
            )
            is None
        ), ref
    # An aware text reference is read as the instant it states.
    assert (
        runner._missing_causal_quote_context(
            _awaits(BIRK_REF_TS.isoformat()), now_utc=now, grace_secs=grace
        )
        is None
    )
    # A naive clock is a caller error, never a silent shift by the host's UTC offset.
    for bad_now in (now.replace(tzinfo=None), now.replace(tzinfo=_NoOffset())):
        with pytest.raises(ValueError, match="timezone-aware"):
            runner._missing_causal_quote_context(
                _awaits(BIRK_REF_TS), now_utc=bad_now, grace_secs=grace
            )
    # A reference time later than now (a broker clock ahead) keeps waiting.
    assert (
        runner._missing_causal_quote_context(
            _awaits(BIRK_REF_TS + timedelta(seconds=30)), now_utc=BIRK_REF_TS, grace_secs=grace
        )
        is None
    )


def _birk_lane_filled_late(tmp_path: Path) -> tuple[paper_farm.AlpacaPaperLane, _Broker]:
    """The BIRK exit filled 5 s after its submission: the window runs from the submission."""
    lane, broker = _birk_lane(tmp_path)
    exit_order = broker.orders["ord-birk-exit"]
    exit_order.filled_at = BIRK_REF_TS + timedelta(seconds=5)
    for fill in broker.fills:
        if fill["id"] == "ex-birk-out":
            fill["transaction_time"] = exit_order.filled_at.isoformat()
    return lane, broker


def test_reconcile_waits_at_300_s_and_records_at_300_001_s_from_the_submission(
    tmp_path: Path,
) -> None:
    lane, _broker = _birk_lane_filled_late(tmp_path)
    db = lane.duckdb_path
    quotes = _Quotes(empty=True)
    # A reference time ahead of the clock, then the window's closed far end: both wait.
    for at in (BIRK_REF_TS - timedelta(seconds=10), BIRK_REF_TS + timedelta(seconds=300)):
        with pytest.raises(ValueError, match="Owned exit awaits a causal quote"):
            runner.reconcile_fills(lane, quotes, now_utc=at)
        assert _tca_ids(db) == ["ex-birk-in"]
    # 300.001 s after the submission (295.001 s after the fill): recorded without an arrival.
    assert (
        runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + timedelta(seconds=300.001)) == 2
    )
    assert _tca_ids(db) == ["ex-birk-in", "ex-birk-out", "ex-later"]
    assert _tca(db)["ex-birk-out"]["causal_quote_status"] == "MISSING_CAUSAL_QUOTE_AFTER_GRACE"


def test_the_adjudicator_waits_at_300_s_and_records_at_300_001_s_from_the_submission(
    tmp_path: Path,
) -> None:
    lane, broker = _birk_lane_filled_late(tmp_path)
    db = lane.duckdb_path
    quotes = _Quotes(empty=True)
    with pytest.raises(ValueError, match="Owned exit awaits a causal quote"):
        runner.reconcile_fills(lane, quotes, now_utc=BIRK_REF_TS + timedelta(seconds=2))
    exit_fill = next(fill for fill in broker.fills if fill["id"] == "ex-birk-out")
    con = duckdb.connect(str(db))
    try:
        assert runner._park_reconcile_fill(
            con,
            lane_account=PA1,
            fill=exit_fill,
            order=broker.orders["ord-birk-exit"],
            reason=paper_farm.INTEGRITY_ERROR_PARK_REASON,
        )
    finally:
        con.close()

    def _adjudicate(now: datetime) -> dict[str, Any]:
        return runner.adjudicate_parked_fills(
            lane, quotes, manifest_dir=tmp_path, audit_ref="AUDIT-799", lock_attempts=1, now_utc=now
        )

    for at in (BIRK_REF_TS - timedelta(seconds=10), BIRK_REF_TS + timedelta(seconds=300)):
        out = _adjudicate(at)
        assert out["left_parked_value_error"] == 1 and out["owned_recorded"] == 0, at
        assert _parked(db)["ex-birk-out"]["resolved_at_utc"] is None
    out = _adjudicate(BIRK_REF_TS + timedelta(seconds=300.001))
    assert out["owned_recorded"] == 1
    assert _tca_ids(db) == ["ex-birk-in", "ex-birk-out"]
    assert _tca(db)["ex-birk-out"]["arrival_price"] is None


def _as_live_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper_farm.AlpacaPaperLane, "environment", property(lambda _self: "LIVE"))


def test_a_live_lane_never_records_a_null_arrival_and_keeps_its_fail_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane(tmp_path)
    _as_live_lane(monkeypatch)
    assert lane.environment == "LIVE"
    with pytest.raises(ValueError, match="Owned exit awaits a causal quote"):
        runner.reconcile_fills(lane, _Quotes(empty=True), now_utc=BIRK_REF_TS + _m(36))
    assert "ex-birk-out" not in _tca_ids(lane.duckdb_path)
    assert lane.counters.get("reconcile_missing_causal_quote_fills", 0) == 0


def test_a_live_lane_never_parks_a_refused_fill_and_keeps_its_fail_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    _one_row_per_order_constraint(db)
    _as_live_lane(monkeypatch)
    with pytest.raises(duckdb.IntegrityError):
        runner.reconcile_fills(lane, _Quotes())
    assert _tca_ids(db) == ["ex-1"]
    assert "paper_parked_fills" not in {r[0] for r in _sql(db, "SHOW TABLES")} or not _parked(db)
    assert lane.counters.get("reconcile_integrity_error_parked", 0) == 0
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-1"  # the refused fill was not skipped


def test_a_refused_fill_reopens_an_earlier_terminal_row_as_an_open_fault(tmp_path: Path) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    _one_row_per_order_constraint(db)
    # An earlier run had written the middle execution off as a terminal row.
    con = duckdb.connect(str(db))
    try:
        assert runner._park_reconcile_fill(
            con,
            lane_account=PA1,
            fill=fills[1],
            order=orders["ord-a"],
            reason="unattributable_order_404",
            details={"missing_order_id": "ord-a"},
            resolution_reason="unattributable_order_404",
        )
    finally:
        con.close()
    assert _parked(db)["ex-2"]["resolved_at_utc"] is not None

    assert runner.reconcile_fills(lane, _Quotes()) == 2
    row = _parked(db)["ex-2"]
    assert row["reason"] == paper_farm.INTEGRITY_ERROR_PARK_REASON
    assert (row["resolved_at_utc"], row["resolution_reason"]) == (None, None)  # open again
    assert row["details"]["error_type"] == "ConstraintException"
    assert row["details"]["reopened_from"]["resolution_reason"] == "unattributable_order_404"
    assert row["details"]["reopened_from"]["reason"] == "unattributable_order_404"
    assert lane.counters["reconcile_integrity_error_parked"] == 1
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1
    assert "integrity_error_parked=1" in outcome["error"]
    assert _sql(db, "SELECT COUNT(*) FROM paper_parked_fills WHERE execution_id = 'ex-2'") == [(1,)]
    # An open fault is never re-opened or counted twice on a replay.
    _sql(db, "DELETE FROM paper_activity_cursor")
    assert runner.reconcile_fills(lane, _Quotes()) == 0
    assert lane.counters["reconcile_integrity_error_parked"] == 1
    assert _parked(db)["ex-2"]["details"]["reopened_from"]["reason"] == "unattributable_order_404"


def test_no_adjudicator_branch_resolves_an_integrity_parked_fill_without_its_ledger_row(
    tmp_path: Path,
) -> None:
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    _one_row_per_order_constraint(db)
    assert runner.reconcile_fills(lane, _Quotes()) == 2

    def _adjudicate(*, dry_run: bool = False) -> dict[str, Any]:
        return runner.adjudicate_parked_fills(
            lane,
            _Quotes(),
            manifest_dir=tmp_path,
            audit_ref="AUDIT-799",
            lock_attempts=1,
            now_utc=T0 + _m(90),
            dry_run=dry_run,
        )

    def _resolved_without_a_ledger_row() -> list[tuple[Any, ...]]:
        return _sql(
            db,
            "SELECT p.execution_id, p.resolution_reason FROM paper_parked_fills p "
            "WHERE p.reason = ? AND p.resolved_at_utc IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM paper_tca_fills t WHERE t.account = p.lane AND ("
            "t.execution_id = p.execution_id OR "
            "(t.execution_id IS NULL AND t.broker_order_id = p.order_id)))",
            [paper_farm.INTEGRITY_ERROR_PARK_REASON],
        )

    # The ledger still refuses it: the row stays an open fault.
    out = _adjudicate()
    assert out["left_parked_integrity_error"] == 1 and out["rows_would_resolve"] == 0
    assert _parked(db)["ex-2"]["resolved_at_utc"] is None
    assert _resolved_without_a_ledger_row() == []
    # A dry run never writes the fill, so it never resolves the row either.
    _adjudicate(dry_run=True)
    assert _parked(db)["ex-2"]["resolved_at_utc"] is None
    assert _tca_ids(db) == ["ex-1", "ex-3"]
    assert _resolved_without_a_ledger_row() == []
    # Once it fits it is recorded, and only then resolved: the ledger row exists.
    _sql(db, "DROP INDEX one_row_per_order")
    assert _adjudicate(dry_run=True)["rows_would_resolve"] == 1
    assert _parked(db)["ex-2"]["resolved_at_utc"] is None and _tca_ids(db) == ["ex-1", "ex-3"]
    out = _adjudicate()
    assert out["owned_recorded"] == 1
    assert _tca_ids(db) == ["ex-1", "ex-2", "ex-3"]
    assert _resolved_without_a_ledger_row() == []


def test_an_offsetless_anchor_or_ledger_time_is_naive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        performance._parse_flat_anchor(ANCHOR.replace(tzinfo=_NoOffset()), account=PA1)
    instant, is_naive = performance._ledger_fill_instant(T0.replace(tzinfo=_NoOffset()))
    assert is_naive is True and instant is not None and instant.tzinfo is None
    rows = [
        {
            "ts_utc": (T0 + _m(1)).replace(tzinfo=_NoOffset()),
            "account": PA1,
            "broker_order_id": "o-1",
            "execution_id": "e-1",
            "symbol": "SPY",
            "side": "BUY",
            "filled_qty": Decimal("1"),
            "fill_price": Decimal("600"),
        }
    ]
    block = performance.compute_anchored_lane_accounting(rows, account=PA1, flat_anchor_utc=ANCHOR)
    assert block["anchored_unusable_fills_by_reason"] == {"naive_ts_not_provably_pre_anchor": 1}


def _spy_row(i: int, **overrides: Any) -> dict[str, Any]:
    return {
        "ts_utc": (T0 + _m(i)).isoformat(),
        "account": PA1,
        "broker_order_id": f"o-{i}",
        "execution_id": f"e-{i}",
        "symbol": "SPY",
        "side": "BUY",
        "filled_qty": Decimal("2"),
        "fill_price": Decimal("600"),
        **overrides,
    }


def test_blank_ids_never_match_and_ids_are_compared_stripped() -> None:
    blank_entry = performance.AnchoredFillExclusion(
        account=PA1,
        order_id="  ",
        execution_id="",
        symbol="SPY",
        signed_qty=Decimal("2"),
        classification="adopted_test_exit_residual",
        reason="a malformed entry",
        audit_ref="AUDIT-799",
    )
    # A row without ids is never excluded by an entry without ids: it is counted as a fill.
    row = _spy_row(1, broker_order_id=" ", execution_id=None)
    block = performance.compute_anchored_lane_accounting(
        [row], account=PA1, flat_anchor_utc=ANCHOR, exclusions=(blank_entry,)
    )
    assert block["anchored_excluded_fills_count"] == 0 and block["anchored_fills_count"] == 1
    # Padded ids of the row and of the registry match their stripped values.
    padded_entry = blank_entry._replace(order_id=" o-2 ", execution_id=" e-2\t")
    block = performance.compute_anchored_lane_accounting(
        [_spy_row(2, broker_order_id="o-2 ", execution_id=" e-2")],
        account=PA1,
        flat_anchor_utc=ANCHOR,
        exclusions=(padded_entry,),
    )
    assert block["anchored_excluded_fills_count"] == 1 and block["anchored_fills_count"] == 0
    # A zero quantity never forms a signed quantity, so it can never equal an entry's shares.
    zero_entry = blank_entry._replace(order_id="o-3", execution_id="e-3", signed_qty=Decimal("0"))
    block = performance.compute_anchored_lane_accounting(
        [_spy_row(3, filled_qty=Decimal("0"))],
        account=PA1,
        flat_anchor_utc=ANCHOR,
        exclusions=(zero_entry,),
    )
    assert block["anchored_excluded_fills_count"] == 0
    assert block["anchored_unusable_fills_by_reason"] == {"exclusion_identity_mismatch": 1}
    # Blank test-fill keys never classify a row that has no id either.
    block = performance.compute_anchored_lane_accounting(
        [_spy_row(4, broker_order_id="", execution_id="")],
        account=PA1,
        flat_anchor_utc=ANCHOR,
        test_execution_ids={"", "  "},
        test_order_ids={" "},
    )
    assert block["anchored_excluded_fills_count"] == 0 and block["anchored_fills_count"] == 1


def test_test_fill_keys_are_read_stripped_and_blank_keys_are_dropped(tmp_path: Path) -> None:
    db = _db(tmp_path, PA1)
    _park_test_fill(db, PA1, " ex-t1 ", "ord-t1\t", "noesis-e2e-w2-5f1c0ffee0a1")
    _park_test_fill(db, PA1, "ex-t2", "  ", "noesis-e2e-w2-5f1c0ffee0a2")
    con = duckdb.connect(str(db), read_only=True)
    try:
        keys = performance._read_test_fill_keys(con, {"paper_parked_fills"})
    finally:
        con.close()
    assert keys == {PA1: ({"ex-t1", "ex-t2"}, {"ord-t1"})}


def _write_off(db: Path, execution_id: str, order_id: str, side: str, at: Any, reason: str) -> None:
    con = duckdb.connect(str(db))
    try:
        assert runner._park_reconcile_fill(
            con,
            lane_account=PA1,
            fill={
                "id": execution_id,
                "order_id": order_id,
                "symbol": "TSLA",
                "side": side,
                "qty": "3",
                "price": "250.00",
                "transaction_time": at,
            },
            order=None,
            reason=reason,
            details={"missing_order_id": order_id},
            resolution_reason=reason,
        )
    finally:
        con.close()


def test_a_round_trip_written_off_on_broker_404s_after_the_anchor_blocks_the_verdict(
    tmp_path: Path,
) -> None:
    db = _db(tmp_path, PA1)
    _seed_roundtrips(db, PA1)
    _write_status(tmp_path, PA1)
    # A clean, flat lane verifies.
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}})["per_lane"][PA1]
    assert lane["realized_pnl_completeness_verified"] is True
    assert lane["anchored_written_off_404_fills_count"] == 0
    # Both legs of a TSLA round trip written off on 404s: the broker is flat, the ledger has
    # neither leg, and nothing else would notice.
    _write_off(db, "w-in", "w-o1", "buy", (T0 + _m(20)).isoformat(), "unattributable_order_404")
    _write_off(db, "w-out", "w-o2", "sell", (T0 + _m(25)).isoformat(), "unattributable_parent_404")
    # A pre-anchor write-off and a deliberate "not ours" decision are not counted.
    _write_off(db, "w-old", "w-o3", "buy", (ANCHOR - _m(5)).isoformat(), "unattributable_order_404")
    _write_off(db, "w-unowned", "w-o4", "buy", (T0 + _m(30)).isoformat(), "adjudicated_unowned")
    _park_test_fill(db, PA1, "w-test", "w-o5", "noesis-e2e-w2-5f1c0ffee0a1")
    manifest = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}})
    lane = manifest["per_lane"][PA1]
    assert lane["inventory_parity_ok"] is True
    assert lane["reconcile_faults"] == 0
    assert lane["realized_pnl_completeness_verified"] is False
    assert lane["realized_pnl_completeness_blockers"] == ["written_off_404_fills_after_anchor=2"]
    assert lane["anchored_written_off_404_fills_count"] == 2
    assert [r["execution_id"] for r in lane["anchored_written_off_404_fills"]] == ["w-in", "w-out"]
    assert [r["signed_qty"] for r in lane["anchored_written_off_404_fills"]] == [3.0, -3.0]
    assert (
        f"{PA1}:written_off_404_fills_after_anchor=2"
        in (manifest["summary"]["realized_pnl_completeness_blockers"])
    )
    # A row whose time cannot be placed counts (fail closed), and so does a legacy 404 write-off.
    _write_off(db, "w-notime", "w-o6", "buy", None, "unattributable_ancestor_404")
    _write_off(db, "w-legacy", "w-o7", "buy", (T0 + _m(40)).isoformat(), "order_not_found_404")
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}})["per_lane"][PA1]
    assert lane["realized_pnl_completeness_blockers"] == ["written_off_404_fills_after_anchor=4"]
    # The explicit registry is the only release: entries equal to every row in full.
    registry = tuple(
        performance.AnchoredFillExclusion(
            account=PA1,
            order_id=order_id,
            execution_id=execution_id,
            symbol="TSLA",
            signed_qty=Decimal(qty),
            classification="adopted_test_exit_residual",
            reason="reviewed write-off",
            audit_ref="AUDIT-799",
        )
        for execution_id, order_id, qty in (
            ("w-in", "w-o1", "3"),
            ("w-out", "w-o2", "-3"),
            ("w-notime", "w-o6", "3"),
            ("w-legacy", "w-o7", "3"),
        )
    )
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}}, anchored_exclusions=registry)[
        "per_lane"
    ][PA1]
    assert lane["realized_pnl_completeness_verified"] is True
    # A registry entry that differs in its shares releases nothing.
    wrong = (registry[0]._replace(signed_qty=Decimal("-3")), *registry[1:])
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}}, anchored_exclusions=wrong)[
        "per_lane"
    ][PA1]
    assert lane["realized_pnl_completeness_blockers"] == ["written_off_404_fills_after_anchor=1"]


def test_a_snapshot_read_without_the_wal_is_never_a_complete_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _db(tmp_path, PA1)
    _seed_roundtrips(db, PA1)
    _write_status(tmp_path, PA1)
    real_open = performance.open_bounded_duckdb

    def _locked_main_file(path: Path, *args: Any, **kwargs: Any) -> Any:
        if Path(path) == db:
            raise duckdb.IOException("Could not set lock on file: held by another process")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(performance, "open_bounded_duckdb", _locked_main_file)
    duck = performance._read_duckdb_counts(db)
    assert duck["tca_fills_count"] == 4  # the copy still feeds the display counters
    assert duck["ledger_read_ok"] is False
    assert duck["ledger_read_snapshot_without_wal"] is True
    lane = _aggregate(tmp_path, (PA1,), live_positions={PA1: {}})["per_lane"][PA1]
    assert lane["ledger_read_snapshot_without_wal"] is True
    assert lane["inventory_parity_ok"] is False
    assert lane["inventory_parity_reason"] == "ledger_snapshot_without_wal"
    assert lane["realized_pnl_completeness_verified"] is False
    assert lane["realized_pnl_completeness_blockers"] == [
        "ledger_snapshot_without_wal",
        "inventory_parity:ledger_snapshot_without_wal",
    ]


# A ``paper_tca_fills`` table as the base version (before this PR) created it: no
# ``causal_quote_status`` column, the unique execution index already built, a row present.
_PRE_PR_TCA_DDL = (
    "CREATE TABLE paper_tca_fills ("
    "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
    "symbol VARCHAR, side VARCHAR, session VARCHAR, route VARCHAR, "
    "protective_stop_mode VARCHAR, order_qty DECIMAL(18, 6), filled_qty DECIMAL(18, 6), "
    "decision_price DECIMAL(18, 6), arrival_price DECIMAL(18, 6), "
    "fill_price DECIMAL(18, 6), horizon_price DECIMAL(18, 6), "
    "delay_bps DECIMAL(18, 6), execution_bps DECIMAL(18, 6), "
    "implementation_shortfall_bps DECIMAL(18, 6), commission_usd DECIMAL(18, 6), "
    "commission_bps DECIMAL(18, 6), borrow_fee_usd DECIMAL(18, 6), "
    "borrow_bps DECIMAL(18, 6), opportunity_bps DECIMAL(18, 6), "
    "total_net_cost_bps DECIMAL(18, 6), total_is_usd DECIMAL(18, 6), "
    "borrow_tier VARCHAR, borrow_days INTEGER, markout_60s_bps DECIMAL(18, 6))"
)


def test_a_ledger_created_before_this_change_migrates_and_takes_a_null_arrival_row(
    tmp_path: Path,
) -> None:
    db = _db(tmp_path, PA1)
    con = duckdb.connect(str(db))
    try:
        con.execute(_PRE_PR_TCA_DDL)
        con.execute("ALTER TABLE paper_tca_fills ADD COLUMN execution_id VARCHAR")
        con.execute(
            "ALTER TABLE paper_tca_fills "
            "ADD COLUMN taken_under_paper_breaker_override BOOLEAN DEFAULT false"
        )
        con.execute(
            "CREATE UNIQUE INDEX paper_fill_execution ON paper_tca_fills(account, execution_id)"
        )
        con.execute(
            "INSERT INTO paper_tca_fills (ts_utc, account, broker_order_id, symbol, side, "
            "filled_qty, arrival_price, fill_price, implementation_shortfall_bps, execution_id) "
            "VALUES (?, ?, 'o-old', 'NVDA', 'BUY', 1, 100, 100.1, 10, 'ex-old')",
            [T0.isoformat(), PA1],
        )
    finally:
        con.close()
    assert "causal_quote_status" not in {r[0] for r in _sql(db, "DESCRIBE paper_tca_fills")}

    _record_past_grace_exit(db, "ex-null-1", T0 + _m(5))

    columns = {r[0]: r[1] for r in _sql(db, "DESCRIBE paper_tca_fills")}
    assert columns["causal_quote_status"] == "VARCHAR"
    rows = _sql(
        db,
        "SELECT execution_id, arrival_price, implementation_shortfall_bps, causal_quote_status "
        "FROM paper_tca_fills ORDER BY execution_id",
    )
    assert rows == [
        ("ex-null-1", None, None, paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE),
        ("ex-old", Decimal("100.000000"), Decimal("10.000000"), None),
    ]
    # A replay of the same execution is deduplicated by the pre-existing unique index.
    record = paper_farm.compute_tca_record(
        account=PA1,
        lane_id=paper_farm.ALPACA_LANE_PROFILES[PA1]["lane_id"],
        broker_order_id="o-ex-null-1",
        symbol="BIRK",
        side="SELL",
        order_qty=Decimal("10"),
        arrival_price=None,
        decision_price=Decimal("50.00"),
        fill_price=Decimal("50.00"),
        ts_utc=(T0 + _m(5)).isoformat(),
        execution_id="ex-null-1",
        causal_quote_status=paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE,
    )
    assert paper_farm.persist_tca_record_duckdb(db, record) is False
    assert _tca_ids(db) == ["ex-null-1", "ex-old"]


def test_an_order_level_legacy_row_resolves_an_integrity_parked_fill_without_a_second_row(
    tmp_path: Path,
) -> None:
    """The adjudicator's legacy shortcut: the order's fills are already in the ledger as one row."""
    orders, fills = _three_entry_fills()
    lane = _lane(tmp_path, _Broker(orders, fills))
    db = lane.duckdb_path
    _seed_decisions(db, [("noesis-799-nvda", "NVDA", "LONG"), ("noesis-799-amd", "AMD", "LONG")])
    _one_row_per_order_constraint(db)
    assert runner.reconcile_fills(lane, _Quotes()) == 2
    _sql(db, "DROP INDEX one_row_per_order")
    _sql(
        db,
        "INSERT INTO paper_tca_fills (ts_utc, account, broker_order_id, symbol, side, filled_qty, "
        "fill_price, execution_id) VALUES (?, ?, 'ord-a', 'NVDA', 'BUY', 2, 100, NULL)",
        [T0.isoformat(), PA1],
    )
    out = runner.adjudicate_parked_fills(
        lane,
        _Quotes(),
        manifest_dir=tmp_path,
        audit_ref="AUDIT-799",
        lock_attempts=1,
        now_utc=T0 + _m(90),
    )
    assert out["owned_already_recorded"] == 1 and out["owned_recorded"] == 0
    assert _parked(db)["ex-2"]["resolution_reason"] == "owned_already_recorded"
    # No per-execution row was added next to the order-level one.
    assert _tca_ids(db) == ["ex-1", "ex-3", "None"]  # NULL sorts last
    assert _sql(
        db,
        "SELECT COUNT(*) FROM paper_tca_fills WHERE broker_order_id = 'ord-a' "
        "AND execution_id IS NULL",
    ) == [(1,)]


def test_the_inventory_hand_off_keeps_every_position_read_and_drops_only_missing_read_times() -> (
    None
):
    checks = {
        PA1: {"positions": {"NVDA": 1}, "checked_at_utc": "2026-12-09T15:00:00+00:00"},
        PA2: {"positions": None, "checked_at_utc": None},  # the read failed: no read time
    }
    positions, checked_at = runner._aggregator_inventory_inputs(checks)
    assert positions == {PA1: {"NVDA": 1}, PA2: None}
    assert checked_at == {PA1: "2026-12-09T15:00:00+00:00"}


# ---------------------------------------------------------------------------
# Item 1616: a quote that cannot be read in time does not hold up the bookkeeping (PAPER)
# ---------------------------------------------------------------------------


class _Wire:
    """The connection pool under a real alpaca data client that a real ``ObserverCycle`` is on.

    Only the pool is made up: SDK, session, observer adapter and response hook are the real ones.
    ``quotes`` and ``trades`` answer the two requests of ``midpoint_asof``: an exception is
    raised, an ``int`` is that HTTP status, a ``dict`` is what was found by symbol, a
    ``(status, body)`` is an answer whose body does not arrive whole, and a callable is asked for
    one of these.
    """

    NONE: dict[str, Any] = {}  # the broker answers: nothing there

    def __init__(self, monkeypatch: pytest.MonkeyPatch, quotes: Any, trades: Any = NONE) -> None:
        self.answers = {"quotes": quotes, "trades": trades}
        self.log: list[Any] = []  # (kind, seconds the request looks back), as sent
        self.data = StockHistoricalDataClient("synthetic-key", "synthetic-secret")
        self.fresh_cycle()
        monkeypatch.setattr(
            urllib3.HTTPSConnectionPool, "urlopen", lambda _pool, **kw: self._urlopen(kw["url"])
        )

    @property
    def sent(self) -> list[str]:
        return [kind for kind, _ in self.log]

    def fresh_cycle(self) -> ObserverCycle:
        """What the next observe run starts with: a new cycle, no mark, a full slice."""
        self.data._session.hooks["response"].clear()
        self.cycle = ObserverCycle(datetime.now(UTC), time.monotonic(), [])
        self.cycle.mount(self.data)
        return self.cycle

    def _urlopen(self, target: str) -> urllib3.HTTPResponse:
        url = urlsplit(target)
        kind = url.path.rsplit("/", 1)[-1]
        asked = {key: value[0] for key, value in parse_qs(url.query).items()}
        start, end = (
            datetime.fromisoformat(asked[key].replace("Z", "+00:00")) for key in ("start", "end")
        )
        self.log.append((kind, (end - start).total_seconds()))
        answer = self.answers[kind]
        if callable(answer):
            answer = answer(start, end)
        if isinstance(answer, BaseException):
            raise answer
        found = answer if isinstance(answer, dict) else {}
        body: Any = io.BytesIO(json.dumps({kind: found, "next_page_token": None}).encode())
        status, headers = answer if isinstance(answer, int) else 200, {}
        if isinstance(answer, tuple):
            status, broken = answer
            if broken == "short":
                body, headers = io.BytesIO(b"cut"), {"Content-Length": "100"}
            elif broken == "garbled":
                body, headers = io.BytesIO(b"no gzip"), {"Content-Encoding": "gzip"}
            else:
                body = _BrokenBody(broken)
        return urllib3.HTTPResponse(
            body=body, headers=headers, status=status, preload_content=False, decode_content=False
        )


class _BrokenBody(io.BytesIO):
    """A body whose first read raises ``fault``."""

    def __init__(self, fault: OSError) -> None:
        super().__init__(b"")
        self.fault = fault

    def read(self, *_args: Any) -> bytes:
        raise self.fault


def _quote_tape(*tape: tuple[float, float, float]) -> Any:
    """BIRK quotes ``(age in seconds, bid, ask)``: the newest one inside the asked window."""

    def _answer(start: datetime, end: datetime) -> dict[str, Any]:
        for age, bid, ask in sorted(tape):
            if (at := end - timedelta(seconds=age)) >= start:
                quote = {"t": at.isoformat(), "bp": bid, "ap": ask, "bs": 1, "as": 1}
                return {"BIRK": [{**quote, "bx": "Q", "ax": "Q"}]}
        return _Wire.NONE

    return _answer


def _trade_tape(age: float, price: float) -> Any:
    def _answer(start: datetime, end: datetime) -> dict[str, Any]:
        at = end - timedelta(seconds=age)
        return (
            {"BIRK": [{"t": at.isoformat(), "p": price, "s": 1, "x": "Q"}]} if at >= start else {}
        )

    return _answer


_POOL = urllib3.HTTPSConnectionPool("data.alpaca.markets")


def _read_timeout() -> urllib3.exceptions.ReadTimeoutError:
    return urllib3.exceptions.ReadTimeoutError(_POOL, "/v2", "Read timed out. (read timeout=0.4)")


def _reset() -> urllib3.exceptions.ProtocolError:
    return urllib3.exceptions.ProtocolError(
        "Connection aborted.", ConnectionResetError(104, "reset")
    )


def _before_it_was_sent(reason: Exception) -> urllib3.exceptions.MaxRetryError:
    """What a pool without retries raises for a fault in connecting, in TLS or at the proxy."""
    return urllib3.exceptions.MaxRetryError(_POOL, "/v2", reason)


def _stopped_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """``time.monotonic`` stands still at the returned value, so no slice runs out by itself."""
    now = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    return now


def _birk_lane_entry_booked(tmp_path: Path) -> tuple[paper_farm.AlpacaPaperLane, _Broker]:
    """The BIRK lane whose entry is in the ledger: the exit is the first fill of the next run."""
    lane, broker = _birk_lane(tmp_path)
    everything, broker.fills = broker.fills, broker.fills[:1]
    assert runner.reconcile_fills(lane, _Quotes(), now_utc=BIRK_REF_TS) == 1
    broker.fills = everything
    broker.calls.clear()
    return lane, broker


def _unread_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        rec.getMessage()
        for rec in caplog.records
        if rec.levelname == "WARNING" and "CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE" in rec.getMessage()
    ]


_UNREAD_FAULTS = {
    "quote-read-timeout": (_read_timeout, None),
    "quote-connection-reset": (_reset, None),
    "quote-body-short": (lambda: (200, "short"), None),
    "quote-body-slow": (lambda: (200, TimeoutError("timed out")), None),
    "quote-http-429": (lambda: 429, None),
    "quote-http-503": (lambda: 503, None),
    "trade-read-timeout": (lambda: _Wire.NONE, _read_timeout),
}


@pytest.mark.parametrize("fault", sorted(_UNREAD_FAULTS))
def test_item1616_an_unread_quote_waits_for_300_s_and_is_then_booked_with_its_own_mark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
) -> None:
    lane, broker = _birk_lane_entry_booked(tmp_path)
    db = lane.duckdb_path
    quotes, trades = _UNREAD_FAULTS[fault]
    wire = _Wire(monkeypatch, quotes(), trades() if trades else _Wire.NONE)
    asked = ["quotes", "trades"] if trades else ["quotes"]
    filled = broker.orders["ord-birk-exit"].filled_at

    # Up to the closed end of the window it waits as on main: the fault itself is raised.
    with pytest.raises(requests.RequestException) as excinfo:
        runner.reconcile_fills(lane, wire.data, now_utc=filled + timedelta(seconds=300))
    assert runner._is_deferrable_reconcile_error(excinfo.value) is True
    assert wire.cycle.failure is excinfo.value  # the observe path clears it, not this function
    assert wire.sent == asked
    assert _tca_ids(db) == ["ex-birk-in"] and _parked(db) == {}
    assert _unread_warnings(caplog) == []

    # Past it the exit is booked without an arrival, and so is the fill behind it.
    wire.fresh_cycle()
    now = filled + timedelta(seconds=300.001)
    assert runner.reconcile_fills(lane, wire.data, now_utc=now) == 2
    assert wire.sent == asked * 2
    assert wire.cycle.failure is None
    rows = _tca(db)
    assert set(rows) == {"ex-birk-in", "ex-birk-out", "ex-later"}
    exit_row = rows["ex-birk-out"]
    assert exit_row["causal_quote_status"] == "CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE"
    for column in _QUOTE_DEPENDENT_COLUMNS - {"causal_quote_status"}:
        assert exit_row[column] is None, column
    assert (exit_row["symbol"], exit_row["side"]) == ("BIRK", "SELL")
    assert (exit_row["filled_qty"], exit_row["fill_price"]) == (Decimal("1"), Decimal("49.2"))
    assert exit_row["decision_price"] == Decimal("49.25")
    (warning,) = _unread_warnings(caplog)
    assert "order_id=ord-birk-exit execution_id=ex-birk-out symbol=BIRK" in warning
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert lane.counters.get("reconcile_faults", 0) == 0
    assert lane.counters["reconcile_missing_causal_quote_fills"] == 1

    # A second run has nothing left, and a replay of the whole feed adds no second row.
    assert runner.reconcile_fills(lane, wire.data, now_utc=now) == 0
    _sql(db, "DELETE FROM paper_activity_cursor")
    assert runner.reconcile_fills(lane, wire.data, now_utc=now) == 0
    assert _tca_ids(db) == ["ex-birk-in", "ex-birk-out", "ex-later"]


def test_item1616_an_unread_quote_changes_only_the_mark_of_the_booked_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shares, prices, fees, times and every NULL are those of a fill without any quote."""
    tables: list[list[dict[str, Any]]] = []
    for name, answer in (("missing", _Wire.NONE), ("unread", _read_timeout())):
        (tmp_path / name).mkdir()
        lane, _broker = _birk_lane_entry_booked(tmp_path / name)
        wire = _Wire(monkeypatch, answer)
        assert runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36)) == 2
        tables.append(_whole_table(lane.duckdb_path, "paper_tca_fills"))
    missing, unread = tables
    owners = ["noesis-799-birk", "noesis-799-birk", "noesis-799-nvda"]
    assert [row["owner_client_order_id"] for row in unread] == owners
    assert [row.pop("causal_quote_status") for row in missing] == [
        None,
        "MISSING_CAUSAL_QUOTE_AFTER_GRACE",
        None,
    ]
    assert [row.pop("causal_quote_status") for row in unread] == [
        None,
        "CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE",
        None,
    ]
    assert missing == unread


@pytest.mark.parametrize("case", ["deadline-passed", "short-tail", "short-tail-of-the-account"])
def test_item1616_a_slice_used_up_before_the_quote_was_asked_proves_nothing_and_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    db = lane.duckdb_path
    wire = _Wire(monkeypatch, _read_timeout())
    now = _stopped_clock(monkeypatch)
    fair = runner._RECONCILE_NEXT_FILL_MIN_HEADROOM_SECS
    kw: dict[str, Any] = {"now_utc": BIRK_REF_TS + _m(36)}
    if case == "short-tail-of-the-account":  # the mounted cycle has far more left
        kw["deadline_mono"] = now[0] + fair - 0.001
    else:
        wire.cycle.deadline = now[0] + (fair - 0.001 if case == "short-tail" else 0.0)
    with pytest.raises(requests.Timeout):
        runner.reconcile_fills(lane, wire.data, **kw)
    assert wire.sent == ([] if case == "deadline-passed" else ["quotes"])
    assert _tca_ids(db) == ["ex-birk-in"] and _parked(db) == {}
    assert lane.counters.get("reconcile_missing_causal_quote_fills", 0) == 0

    # With exactly the headroom left on both clocks the same request counts.
    wire.fresh_cycle().deadline = now[0] + fair
    kw["deadline_mono"] = now[0] + fair
    assert runner.reconcile_fills(lane, wire.data, **kw) == 2
    assert "ex-birk-out" in _tca_ids(db)


def test_item1616_an_older_mark_is_neither_a_proof_nor_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    wire = _Wire(monkeypatch, _read_timeout())
    # A real one, left on the client's cycle inside the 300 s: past them the transport raises it
    # again and sends nothing.
    with pytest.raises(requests.ReadTimeout) as excinfo:
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(1))
    older = wire.cycle.failure
    assert older is excinfo.value and wire.sent == ["quotes"]
    with pytest.raises(requests.ReadTimeout):
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36))
    assert wire.sent == ["quotes"] and wire.cycle.failure is older
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]

    # A mark of another request, left on a second cycle of the client while this one is out: the
    # exit is booked, its own mark goes and the other one stays.
    other = ObserverCycle(datetime.now(UTC), time.monotonic(), [])

    def _meanwhile(_start: datetime, _end: datetime) -> Exception:
        other.failure = older
        return _read_timeout()

    wire.answers["quotes"] = _meanwhile
    wire.fresh_cycle()
    wire.data._session.mount("http://", ObserverDeadlineHTTPAdapter(other))
    assert runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36)) == 2
    assert wire.cycle.failure is None and other.failure is older


@pytest.mark.parametrize("arrives", ["whole", "body-short", "clock-out-after-the-headers"])
def test_item1616_a_refusal_stops_the_account_as_before_however_it_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arrives: str
) -> None:
    """Holds on main as well."""
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    now = _stopped_clock(monkeypatch)
    kinds: dict[str, type[Exception]] = {
        "whole": requests.HTTPError,
        "body-short": requests.exceptions.ChunkedEncodingError,
        "clock-out-after-the-headers": requests.Timeout,
    }
    refused = [0]

    def _refused(_start: datetime, _end: datetime) -> Any:
        if arrives == "clock-out-after-the-headers":
            now[0] = wire.cycle.deadline
        return (refused[0], "short") if arrives == "body-short" else refused[0]

    wire = _Wire(monkeypatch, _refused)
    for refused[0] in (400, 401, 403, 422, 499):  # both ends of the range
        wire.fresh_cycle()
        wire.log.clear()
        with pytest.raises(kinds[arrives]) as excinfo:
            runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36))
        assert wire.sent == ["quotes"] and wire.cycle.failure is excinfo.value
        assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"], refused
        assert _parked(lane.duckdb_path) == {}


# What had arrived when the line went silent or was reset, and the statuses that then wait. All the
# others are booked: only a whole status line tells that the request was refused.
_REPLY_CUT_AFTER: dict[str, tuple[str, set[int]]] = {
    "nothing": ("", set()),
    "half-a-status-line": ("HTTP/1.1 {status} Unfinis", set()),
    "the-status-line": ("HTTP/1.1 {status} Whole\r\n", {401, 403, 422}),
    "a-header": ("HTTP/1.1 {status} Whole\r\nContent-Length: 100\r\n", {401, 403, 422}),
    "all-headers": ("HTTP/1.1 {status} Whole\r\nContent-Length: 100\r\n\r\n", {401, 403, 422}),
}


@pytest.mark.parametrize("fault", ["timeout", "reset"])
@pytest.mark.parametrize("cut_after", list(_REPLY_CUT_AFTER))
def test_item1616_a_reply_cut_off_anywhere_waits_only_if_its_status_line_was_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut_after: str, fault: str
) -> None:
    """Through the real header reader: the client gets one end of a socket pair as its line."""
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    db = lane.duckdb_path
    arrived, waits = _REPLY_CUT_AFTER[cut_after]
    read_reply = HTTPConnection.getresponse
    for status in (200, 401, 403, 422, 429, 503):
        # Plain HTTP: the reader is the same one, and no TLS has to be made up.
        data = StockHistoricalDataClient("key", "secret", url_override="http://data.alpaca.markets")
        cycle = ObserverCycle(datetime.now(UTC), time.monotonic(), [])
        cycle.request_timeout_cap = 0.05  # what is sent below is there before it is read
        cycle.mount(data)
        ours, theirs = socket.socketpair()
        asked: list[bytes] = []

        def _reply(
            conn: Any,
            theirs: socket.socket = theirs,
            asked: list[bytes] = asked,
            reply: bytes = arrived.format(status=status).encode(),
        ) -> Any:
            asked.append(theirs.recv(4, socket.MSG_PEEK))
            theirs.sendall(reply)
            if fault == "reset":
                theirs.close()  # with the request unread: a reset, not an end of the reply
            return read_reply(conn)

        monkeypatch.setattr(HTTPConnection, "_new_conn", lambda _conn, ours=ours: ours)
        monkeypatch.setattr(HTTPConnection, "getresponse", _reply)
        try:
            if status in waits:
                with pytest.raises(requests.RequestException) as excinfo:
                    runner.reconcile_fills(lane, data, now_utc=RTH_REF_TS + _m(36))
                assert isinstance(excinfo.value, requests.Timeout) is (fault == "timeout")
                assert cycle.failure is excinfo.value, status
                assert _tca_ids(db) == ["ex-birk-in"], status
            else:
                booked = runner.reconcile_fills(lane, data, now_utc=RTH_REF_TS + _m(36))
                assert booked == 2 and cycle.failure is None, status
                exit_row = _tca(db)["ex-birk-out"]
                assert exit_row["causal_quote_status"] == "CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE"
                # Back to the start for the next status.
                _sql(db, "DELETE FROM paper_tca_fills WHERE execution_id <> 'ex-birk-in'")
                _sql(db, "UPDATE paper_activity_cursor SET page_token = 'ex-birk-in'")
        finally:
            ours.close()
            theirs.close()
        assert asked == [b"GET "], status


@pytest.mark.parametrize("fault", ["timeout", "reset"])
def test_item1616_a_tls_handshake_without_an_end_is_booked_like_a_slow_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    data = StockHistoricalDataClient("synthetic-key", "synthetic-secret")
    cycle = ObserverCycle(datetime.now(UTC), time.monotonic(), [])
    cycle.request_timeout_cap = 0.4 if fault == "timeout" else None
    cycle.mount(data)
    ours, theirs = socket.socketpair()

    def _new_conn(conn: Any) -> socket.socket:
        ours.settimeout(conn.timeout)
        return ours

    def _hang_up() -> None:
        theirs.recv(1, socket.MSG_PEEK)
        theirs.close()  # with the client's hello unread: a reset

    monkeypatch.setattr(HTTPConnection, "_new_conn", _new_conn)
    peer = threading.Thread(target=_hang_up if fault == "reset" else lambda: None, daemon=True)
    peer.start()
    try:
        assert runner.reconcile_fills(lane, data, now_utc=RTH_REF_TS + _m(36)) == 2
        assert fault == "reset" or theirs.recv(1) == b"\x16"  # a TLS handshake record
    finally:
        ours.close()
        peer.join(5)
        theirs.close()
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE


def test_item1616_a_retry_fault_is_no_cut_off_request_whatever_status_came() -> None:
    fault = requests.exceptions.RetryError("too many 503 answers")
    vars(fault)["observer_sent_status"] = 503
    assert runner._quote_was_cut_off(fault, answered=False) is False
    assert runner._quote_was_cut_off(fault, answered=True) is False


def _tls_fault_after_a_timeout() -> ssl.SSLError:
    fault = ssl.SSLError("bad record mac")
    fault.__cause__ = TimeoutError("timed out")
    return fault


_NOT_CUT_OFF: dict[str, tuple[Any, type[Exception]]] = {
    "expired-certificate": (
        _before_it_was_sent(
            urllib3.exceptions.SSLError(ssl.SSLCertVerificationError("certificate has expired"))
        ),
        requests.exceptions.SSLError,
    ),
    "proxy": (
        _before_it_was_sent(urllib3.exceptions.ProxyError("no tunnel", OSError("407"))),
        requests.exceptions.ProxyError,
    ),
    # Not wrapped by the pool: only its class says that it is no cut-off request.
    "proxy-unwrapped": (
        urllib3.exceptions.ProxyError("no tunnel", OSError("407")),
        requests.exceptions.ProxyError,
    ),
    "never-connected": (
        _before_it_was_sent(urllib3.exceptions.ConnectTimeoutError("no route")),
        requests.ConnectTimeout,
    ),
    # The adapter reports it as a timeout, for the timeout behind it.
    "body-tls-fault": ((200, _tls_fault_after_a_timeout()), requests.Timeout),
    "body-garbled": ((200, "garbled"), requests.exceptions.ContentDecodingError),
}


@pytest.mark.parametrize("fault", sorted(_NOT_CUT_OFF))
def test_item1616_a_fault_that_is_not_a_cut_off_request_never_books_the_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Holds on main as well."""
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    answer, kind = _NOT_CUT_OFF[fault]
    wire = _Wire(monkeypatch, answer)
    with pytest.raises(kind) as excinfo:
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36))
    assert wire.cycle.failure is excinfo.value
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"] and _parked(lane.duckdb_path) == {}


@pytest.mark.parametrize("request_kind", ["fills", "order", "parent"])
def test_item1616_a_timeout_of_any_other_request_still_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request_kind: str
) -> None:
    lane, broker = _birk_lane_entry_booked(tmp_path)
    wire = _Wire(monkeypatch, _read_timeout())
    fault = requests.ReadTimeout(f"the {request_kind} request")
    lookup, late_id = broker.get_order_by_id, "ord-birk-exit"
    if request_kind == "parent":
        late_id = ENTRY_UUID

    def _late_order(order_id: str, request: Any = None) -> SimpleNamespace:
        if order_id == late_id:
            raise fault
        return lookup(order_id, request)

    def _late_fills(_path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
        raise fault

    if request_kind == "fills":
        monkeypatch.setattr(broker, "get", _late_fills)
    else:
        monkeypatch.setattr(broker, "get_order_by_id", _late_order)
    with pytest.raises(requests.ReadTimeout) as excinfo:
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36))
    assert excinfo.value is fault
    assert wire.sent == []
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]


def test_item1616_a_crossed_quote_keeps_the_old_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    wire = _Wire(monkeypatch, _quote_tape((0.5, 50.0, 49.0)))
    assert runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36)) == 2
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE
    assert exit_row["arrival_price"] is None and _unread_warnings(caplog) == []
    (warning,) = [line for line in caplog.messages if "NULL arrival" in line]
    assert "order_id=ord-birk-exit execution_id=ex-birk-out symbol=BIRK" in warning
    assert paper_farm.MISSING_CAUSAL_QUOTE_AFTER_GRACE in warning


def test_item1616_every_partial_fill_of_the_order_is_booked_with_its_own_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lane, broker = _birk_lane_entry_booked(tmp_path)
    first = broker.fills[1]
    first.update(qty="0.4", cum_qty="0.4")
    second = {**first, "id": "ex-birk-out-2", "qty": "0.3", "cum_qty": "0.7"}
    # Only 10 s old in this run: it shares the answer, and so the mark, of the first one.
    second["transaction_time"] = (BIRK_REF_TS + _m(36) - timedelta(seconds=10)).isoformat()
    # The rest is sold by another exit order of the same entry.
    broker.orders["ord-birk-exit-b"] = SimpleNamespace(
        **{
            **vars(broker.orders["ord-birk-exit"]),
            "id": "ord-birk-exit-b",
            "client_order_id": f"exit-{ENTRY_UUID}-2",
        }
    )
    third = {**first, "id": "ex-birk-out-3", "order_id": "ord-birk-exit-b", "qty": "0.3"}
    broker.fills[2:2] = [second, {**third, "cum_qty": "0.3"}]
    wire = _Wire(monkeypatch, _read_timeout())
    assert runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36)) == 4
    assert wire.sent == ["quotes", "quotes"]  # one question for each order
    booked = ("ex-birk-out", "ex-birk-out-2", "ex-birk-out-3")
    rows = _tca(lane.duckdb_path)
    assert [str(rows[eid]["filled_qty"].normalize()) for eid in booked] == ["0.4", "0.3", "0.3"]
    assert {rows[eid]["causal_quote_status"] for eid in booked} == {
        paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE
    }
    warnings = _unread_warnings(caplog)
    assert len(warnings) == lane.counters["reconcile_missing_causal_quote_fills"] == 3
    for eid, warning in zip(booked, warnings, strict=True):
        assert f"execution_id={eid} " in warning


def test_item1616_a_replay_that_inserts_nothing_counts_and_warns_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    kw: dict[str, Any] = {"now_utc": BIRK_REF_TS + _m(36)}
    wire = _Wire(monkeypatch, _quote_tape((30, 49.1, 49.3)))

    def _no_checkpoint(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("checkpoint failed")

    with monkeypatch.context() as broken:
        broken.setattr(runner, "_commit_reconcile_checkpoint", _no_checkpoint)
        with pytest.raises(RuntimeError, match="checkpoint failed"):
            runner.reconcile_fills(lane, wire.data, **kw)
    priced = _tca(lane.duckdb_path)
    assert priced["ex-birk-out"]["arrival_price"] == Decimal("49.2")

    for answer in (503, _Wire.NONE):  # the new mark and the old one
        wire.answers["quotes"] = answer
        _sql(lane.duckdb_path, "UPDATE paper_activity_cursor SET page_token = 'ex-birk-in'")
        wire.log.clear()
        assert runner.reconcile_fills(lane, wire.data, **kw) == 0
        assert wire.sent[:1] == ["quotes"]
        assert _tca(lane.duckdb_path) == priced
        assert "NULL arrival" not in caplog.text
        assert lane.counters.get("reconcile_missing_causal_quote_fills", 0) == 0


def test_item1616_a_native_stop_leg_is_booked_like_an_engine_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owned through the broker's order group, at no lookup of the entry."""
    lane, broker = _birk_lane_entry_booked(tmp_path)
    group = "7d0c1616-0000-4000-8000-000000000799"
    _sql(lane.duckdb_path, "ALTER TABLE paper_entry_decisions ADD COLUMN oto_group_id VARCHAR")
    _sql(
        lane.duckdb_path,
        "UPDATE paper_entry_decisions SET oto_group_id = ? WHERE symbol = 'BIRK'",
        [group],
    )
    vars(broker.orders["ord-birk-exit"]).update(
        client_order_id="4a5b1616-0000-4000-8000-000000000799",
        group_id=group,
        group_role="stop_loss",
        stop_price=49.25,
    )
    wire = _Wire(monkeypatch, _read_timeout())
    now = _stopped_clock(monkeypatch)
    kw: dict[str, Any] = {"now_utc": BIRK_REF_TS + _m(36)}
    with pytest.raises(requests.ReadTimeout):  # the account's own clock holds here as well
        runner.reconcile_fills(lane, wire.data, deadline_mono=now[0] + 0.2, **kw)
    wire.fresh_cycle()
    assert runner.reconcile_fills(lane, wire.data, deadline_mono=now[0] + 1.0, **kw) == 2
    assert ("get_order_by_id", ENTRY_UUID) not in broker.calls
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE


_ADOPTED = "adopted-ALPACA_PA1-EXT-16160001"
# How the exit order names its owner; ``exit-<entry order id>`` is the one all other tests use.
_OWNED_THROUGH = {
    "adopted-position": f"exit-{_ADOPTED}",
    "decision-in-the-stop-name": "stop-noesis-799-birk-16160001",
    "entry-order-in-the-stop-name": f"stop-{ENTRY_UUID}-16160001",
    "leg-of-the-entry-order": "4a5b1616-0000-4000-8000-000000000800",
}


@pytest.mark.parametrize("route", sorted(_OWNED_THROUGH))
def test_item1616_the_exit_is_booked_the_same_way_however_its_owner_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    lane, broker = _birk_lane_entry_booked(tmp_path)
    exit_order, owner = broker.orders["ord-birk-exit"], "noesis-799-birk"
    exit_order.client_order_id = _OWNED_THROUGH[route]
    if route == "adopted-position":
        owner = _ADOPTED
        _sql(
            lane.duckdb_path,
            "UPDATE paper_entry_decisions SET client_order_id = ? WHERE symbol = 'BIRK'",
            [owner],
        )
    elif route == "leg-of-the-entry-order":
        exit_order.stop_price = 49.25
        broker.orders[ENTRY_UUID].legs = [SimpleNamespace(id="ord-birk-exit")]
    wire = _Wire(monkeypatch, _read_timeout())
    now = _stopped_clock(monkeypatch)
    kw: dict[str, Any] = {"now_utc": BIRK_REF_TS + _m(36)}
    with pytest.raises(requests.ReadTimeout):  # the account's own clock holds here as well
        runner.reconcile_fills(lane, wire.data, deadline_mono=now[0] + 0.2, **kw)
    wire.fresh_cycle()
    assert runner.reconcile_fills(lane, wire.data, deadline_mono=now[0] + 1.0, **kw) == 2
    ((mark, booked_owner),) = _sql(
        lane.duckdb_path,
        "SELECT causal_quote_status, owner_client_order_id FROM paper_tca_fills "
        "WHERE execution_id = 'ex-birk-out'",
    )
    assert mark == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE and booked_owner == owner


def test_item1616_a_zero_fill_price_is_refused_and_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, broker = _birk_lane_entry_booked(tmp_path)
    broker.fills[1]["price"] = "0"
    wire = _Wire(monkeypatch, _read_timeout())
    with pytest.raises(ValueError, match="strictly positive"):
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36))
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]


def test_item1616_a_slice_spent_on_the_quote_still_moves_the_cursor_past_the_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    db = lane.duckdb_path
    now = _stopped_clock(monkeypatch)
    deadline = now[0] + 1.17

    def _slow(_start: datetime, _end: datetime) -> BaseException:
        now[0] = deadline - 0.2  # the read took nearly all of the account's slice
        return _read_timeout()

    wire = _Wire(monkeypatch, _slow)
    kw: dict[str, Any] = {"now_utc": BIRK_REF_TS + _m(36)}
    assert runner.reconcile_fills(lane, wire.data, deadline_mono=deadline, **kw) == 1
    assert _tca_ids(db) == ["ex-birk-in", "ex-birk-out"]
    cursor = _cursor(db)
    assert cursor is not None and cursor[0] == "ex-birk-out"
    assert lane.counters.get("reconcile_faults", 0) == 0
    # The next run starts behind it and books the fill that had waited.
    assert runner.reconcile_fills(lane, wire.data, **kw) == 1
    assert _tca_ids(db) == ["ex-birk-in", "ex-birk-out", "ex-later"]
    assert wire.sent == ["quotes"]


@pytest.mark.parametrize("path", ["accounts", "supervisor-snapshot"])
def test_item1616_the_observe_run_is_clean_once_the_unread_exit_is_booked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Both observe paths: no reconcile fault, no backlog, and the shared cycle has no mark."""
    held = SimpleNamespace(symbol="NVDA", qty="1", side=SimpleNamespace(value="long"))
    farm = _observe_farm(tmp_path, {PA1: [held]})
    lane, broker = _birk_lane_entry_booked(tmp_path)
    client: Any = farm.lanes[PA1].trading_client
    sim_get = client.get

    def _get(path: str, data: Any = None, **kwargs: Any) -> Any:
        fills = path == "/account/activities/FILL"
        return broker.get(path, data) if fills else sim_get(path, data, **kwargs)

    monkeypatch.setattr(client, "get", _get)
    _sql(lane.duckdb_path, "DELETE FROM paper_daily_fuse")  # the simulator's own account id
    monkeypatch.setattr(client, "get_order_by_id", broker.get_order_by_id)
    monkeypatch.setattr(runner, "refresh_markouts", lambda _lane, _data: None)
    now = datetime.now(UTC)
    if path == "supervisor-snapshot":
        snapshot = {
            "source": "execution_supervisor_broker_refresh",
            "synced_at_utc": now.isoformat(),
            "equity": "100000",
            "last_equity": "100000",
        }
        doc = {
            "status": "SUPERVISING",
            "generated_at_utc": now.isoformat(),
            "account_equity_snapshots": dict.fromkeys((PA1, PA2, PA3), snapshot),
            "active_positions": [],
        }
        (tmp_path / "paper_farm_execution_status.json").write_text(json.dumps(doc), "utf-8")
    wire = _Wire(monkeypatch, _read_timeout())

    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=wire.data,
        prefer_execution_status=path == "supervisor-snapshot",
        reconcile_timeout_secs=30.0,
    )

    assert wire.sent == ["quotes"] and wire.cycle.failure is None
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in", "ex-birk-out", "ex-later"]
    status = json.loads(farm.lanes[PA1].status_path.read_text("utf-8"))
    assert status["reconcile_status"] == "OK" and status["reconcile_faults"] == 0
    assert status["reconcile_cycle_backlog_remaining"] is False


def test_item1616_the_parked_fill_adjudicator_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its rows are tried one by one and hold up nobody: a timeout leaves the row parked."""
    lane, broker = _birk_lane_entry_booked(tmp_path)
    db = lane.duckdb_path
    con = duckdb.connect(str(db))
    try:
        assert runner._park_reconcile_fill(
            con,
            lane_account=PA1,
            fill=broker.fills[1],
            order=broker.orders["ord-birk-exit"],
            reason=paper_farm.INTEGRITY_ERROR_PARK_REASON,
        )
    finally:
        con.close()
    wire = _Wire(monkeypatch, _read_timeout())
    out = runner.adjudicate_parked_fills(
        lane,
        wire.data,
        manifest_dir=tmp_path,
        audit_ref="AUDIT-1616",
        lock_attempts=1,
        now_utc=BIRK_REF_TS + _m(36),
    )
    assert out["left_parked_transient"] == 1 and out["owned_recorded"] == 0
    assert _tca_ids(db) == ["ex-birk-in"]


def test_item1616_every_reader_treats_the_new_mark_like_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real fill for shares, P&L and parity; no sample of any cost average."""
    from tier0_sota.live import execution, tca_parity

    seen: list[tuple[Any, ...]] = []
    for name, answer in (("missing", _Wire.NONE), ("unread", _read_timeout())):
        root = tmp_path / name
        root.mkdir()
        lane, _broker = _birk_lane_entry_booked(root)
        wire = _Wire(monkeypatch, answer)
        assert runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36)) == 2
        status = lane.write_status(
            equity=100000.0,
            observation=True,
            reconcile_clean=True,
            reconcile_cycle=runner.last_reconcile_outcome(lane),
        )
        assert status["reconcile_status"] == "OK"
        lane_doc = _aggregate(root, (PA1,), live_positions={PA1: {"NVDA": 1}})["per_lane"][PA1]
        assert lane_doc["tca_fills_count"] == 3
        assert lane_doc["tca_missing_causal_quote_fills_count"] == 1
        assert lane_doc["tca_null_is_fills_count"] == 1
        assert lane_doc["anchored_realized_pnl_usd"] == -0.8
        assert lane_doc["anchored_ledger_net_qty_by_symbol"] == {"NVDA": 1.0}
        assert lane_doc["realized_pnl_completeness_verified"] is True
        measured, _lanes, errors, unmeasured = tca_parity._load_measured_paper_fills_from_duckdb(
            root
        )
        assert errors == [] and unmeasured == 1
        assert [row["execution_id"] for row in measured] == ["ex-birk-in", "ex-later"]
        calibration = execution.refresh_paper_tca_calibration_manifest(root)
        assert calibration is not None
        assert calibration["duckdb_tca_rows"] == 2
        assert calibration["unmeasured_tca_rows_excluded"] == 1
        seen.append((lane_doc["mean_is_bps"], calibration["realized_mean_is_bps"], len(measured)))
    assert seen[0] == seen[1]
    # The mark alone is enough: a row that carries it is no sample, whatever its cost columns say.
    row = {"implementation_shortfall_bps": 4.0, "arrival_price": 100.0}
    marked = {**row, "causal_quote_status": paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE}
    assert tca_parity._is_unmeasured_tca_row(row) is False
    assert tca_parity._is_unmeasured_tca_row(marked) is True


_LIVE_FAULTS: dict[str, tuple[Any, type[Exception], str]] = {
    "missing": (lambda: _Wire.NONE, ValueError, "Owned exit awaits a causal quote"),
    "read-timeout": (_read_timeout, requests.ReadTimeout, "read timeout=0.4"),
}


@pytest.mark.parametrize(
    ("environment", "fault"),
    [("LIVE", "missing"), ("LIVE", "read-timeout"), ("SHADOW", "read-timeout")],
)
def test_item1616_a_lane_that_is_not_paper_keeps_its_exception_and_its_order_of_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: str, fault: str
) -> None:
    """Holds on main as well: what the lane asks, in which order, and how it stops."""
    lane, broker = _birk_lane_entry_booked(tmp_path)
    answer, kind, text = _LIVE_FAULTS[fault]
    wire = _Wire(monkeypatch, answer())
    monkeypatch.setattr(
        paper_farm.AlpacaPaperLane, "environment", property(lambda _self: environment)
    )
    wire.log = broker.calls  # one list: the broker's and the data client's requests in order
    with pytest.raises(kind, match=text):
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(36))
    assert broker.calls == [
        ("get", "/account/activities/FILL"),
        ("get_order_by_id", "ord-birk-exit"),
        ("get_order_by_id", ENTRY_UUID),
        ("quotes", 60.0),
        *([("trades", 300.0)] if fault == "missing" else []),
    ]
    assert (wire.cycle.failure is None) is (fault == "missing")  # the mark stays with the cycle
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]
    cursor = _cursor(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-birk-in"
    assert lane.counters.get("reconcile_missing_causal_quote_fills", 0) == 0


# --- the last 5 s are asked first (PAPER, regular session) ---

RTH_REF_TS = datetime(2026, 12, 11, 18, 0, 2, 601238, tzinfo=UTC)  # 13:00:02.60 ET, a Friday
RTH_FILL_TS = RTH_REF_TS + timedelta(milliseconds=400)
_FIRST, _LONG, _TRADE = ("quotes", 5.0), ("quotes", 60.0), ("trades", 300.0)


def _birk_lane_rth_exit(
    tmp_path: Path, at: datetime = RTH_REF_TS
) -> tuple[paper_farm.AlpacaPaperLane, _Broker]:
    """The BIRK lane with its entry booked and its exit in the regular session (or ``at``)."""
    lane, broker = _birk_lane_entry_booked(tmp_path)
    exit_order = broker.orders["ord-birk-exit"]
    exit_order.submitted_at = at
    exit_order.filled_at = at + timedelta(milliseconds=400)
    broker.fills[1]["transaction_time"] = exit_order.filled_at.isoformat()
    return lane, broker


_TAPES: dict[str, tuple[Any, Any, str, list[tuple[str, float]]]] = {
    # The newest one is locked (bid = ask): usable, as on main.
    "quote-2-s-old": (_quote_tape((2, 49.2, 49.2), (30, 40.0, 41.0)), {}, "49.2", [_FIRST]),
    "quote-30-s-old": (
        _quote_tape((30, 49.1, 49.3)),
        _trade_tape(1, 48.0),  # never preferred to a quote the 60 s request finds
        "49.2",
        [_FIRST, _LONG],
    ),
    # Both ends of a look-back belong to it.
    "quote-5-s-old": (_quote_tape((5, 49.1, 49.3)), {}, "49.2", [_FIRST]),
    "quote-60-s-old": (_quote_tape((60, 49.1, 49.3)), {}, "49.2", [_FIRST, _LONG]),
    "newest-crossed": (
        _quote_tape((2, 49.4, 49.0), (30, 40.0, 41.0)),
        _trade_tape(100, 49.25),
        "49.25",
        [_FIRST, _LONG, _TRADE],
    ),
    "trade-only": ({}, _trade_tape(300, 49.3), "49.3", [_FIRST, _LONG, _TRADE]),
}


@pytest.mark.parametrize("tape", sorted(_TAPES))
def test_item1616_asking_for_5_s_first_gives_the_arrival_of_the_60_s_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tape: str
) -> None:
    quotes, trades, arrival, asked = _TAPES[tape]
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    wire = _Wire(monkeypatch, quotes, trades)
    # The single call main makes, on the same tape.
    on_main = runner.midpoint_asof(
        wire.data, "BIRK", RTH_REF_TS, allow_rth_trade_fallback=True, rth_quote_lookback_secs=60
    )
    assert on_main == Decimal(arrival)
    assert _FIRST not in wire.log
    wire.log.clear()
    now = RTH_REF_TS + timedelta(seconds=300)  # to the closed end of the wait
    assert runner.reconcile_fills(lane, wire.data, now_utc=now) == 2
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["arrival_price"] == on_main
    assert exit_row["causal_quote_status"] is None
    assert wire.log == asked


def test_item1616_a_busy_name_is_priced_by_the_5_s_request_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    fast = _quote_tape((2, 49.1, 49.3))

    def _quotes(start: datetime, end: datetime) -> Any:
        return fast(start, end) if end - start == timedelta(seconds=5) else _read_timeout()

    wire = _Wire(monkeypatch, _quotes)
    assert runner.reconcile_fills(lane, wire.data, now_utc=RTH_REF_TS + _m(1)) == 2
    assert wire.log == [_FIRST]
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["arrival_price"] == Decimal("49.2") and exit_row["causal_quote_status"] is None


def test_item1616_the_5_s_are_asked_up_to_300_s_and_never_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    db = lane.duckdb_path
    wire = _Wire(monkeypatch, _read_timeout())
    with pytest.raises(requests.ReadTimeout):
        runner.reconcile_fills(lane, wire.data, now_utc=RTH_FILL_TS + timedelta(seconds=300))
    assert wire.log == [_FIRST]  # the longer request is not sent in this run
    # Nor by a client without an observer cycle, whose transport would send it.
    plain = StockHistoricalDataClient("synthetic-key", "synthetic-secret")
    with pytest.raises(requests.ReadTimeout):
        runner.reconcile_fills(lane, plain, now_utc=RTH_FILL_TS + timedelta(seconds=300))
    assert wire.log == [_FIRST, _FIRST] and _tca_ids(db) == ["ex-birk-in"]
    wire.log.clear()
    past = RTH_FILL_TS + timedelta(seconds=300.001)
    # Asked with too little of the slice left it proves nothing.
    now = _stopped_clock(monkeypatch)
    wire.fresh_cycle().deadline = now[0] + 0.2
    with pytest.raises(requests.Timeout):
        runner.reconcile_fills(lane, wire.data, now_utc=past)
    assert _tca_ids(db) == ["ex-birk-in"]
    wire.fresh_cycle()
    assert runner.reconcile_fills(lane, wire.data, now_utc=past) == 2
    assert wire.log == [_LONG, _LONG]
    exit_row = _tca(db)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE


class _RunningClock(datetime):
    """A ``now_utc`` that goes on while the requests are on their way."""

    age: float  # seconds since the fill

    def astimezone(self, tz: tzinfo | None = None) -> Any:
        return (RTH_FILL_TS + timedelta(seconds=self.age)).astimezone(tz)


@pytest.mark.parametrize("late", ["5-s", "60-s", "trade"])
def test_item1616_a_run_that_asked_the_5_s_first_never_books_the_exit_as_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    """The 300 s run out between its first request and the fault: the next run decides."""
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    clock = _RunningClock(2026, 12, 11, tzinfo=UTC)
    clock.age = 299.0
    asked = [_FIRST, _LONG, _TRADE][: ["5-s", "60-s", "trade"].index(late) + 1]

    def _answer(_start: datetime, _end: datetime) -> Any:
        if wire.log != asked:
            return _Wire.NONE
        clock.age = 301.0
        return _read_timeout()

    wire = _Wire(monkeypatch, _answer, _answer)
    with pytest.raises(requests.ReadTimeout) as excinfo:
        runner.reconcile_fills(lane, wire.data, now_utc=clock)
    assert wire.log == asked and clock.age == 301.0
    assert wire.cycle.failure is excinfo.value
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]

    wire.fresh_cycle()
    wire.log.clear()
    asked = [_LONG]
    assert runner.reconcile_fills(lane, wire.data, now_utc=clock) == 2
    assert wire.log == [_LONG]
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE


def test_item1616_the_wait_counts_from_the_fill_and_not_from_the_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exit without a stop price is benchmarked at its submission, here an hour before."""
    lane, broker = _birk_lane_rth_exit(tmp_path)
    broker.orders["ord-birk-exit"].submitted_at = RTH_REF_TS - timedelta(hours=1)
    wire = _Wire(monkeypatch, _Wire.NONE, _read_timeout())
    with pytest.raises(requests.ReadTimeout):
        runner.reconcile_fills(lane, wire.data, now_utc=RTH_FILL_TS + timedelta(seconds=10))
    assert wire.log == [_FIRST, _LONG, _TRADE]
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]
    wire.fresh_cycle()
    wire.log.clear()
    past = RTH_FILL_TS + timedelta(seconds=300.001)
    assert runner.reconcile_fills(lane, wire.data, now_utc=past) == 2
    assert wire.log == [_LONG, _TRADE]
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE


@pytest.mark.parametrize("stated", [None, "", "soon", "2026-12-11T18:00:03"])
def test_item1616_a_fill_without_a_readable_time_never_ends_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stated: str | None
) -> None:
    lane, broker = _birk_lane_rth_exit(tmp_path)
    broker.fills[1]["transaction_time"] = stated
    wire = _Wire(monkeypatch, _Wire.NONE, _read_timeout())
    with pytest.raises(requests.ReadTimeout):
        runner.reconcile_fills(lane, wire.data, now_utc=RTH_REF_TS + _m(36))
    assert wire.log == [_FIRST, _LONG, _TRADE]
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]


@pytest.mark.parametrize(
    ("found", "first_look"), [("quote", 10), ("quote", 610), ("trade", 10), ("trade", 610)]
)
def test_item1616_a_slow_service_costs_the_exit_of_a_quiet_name_no_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, found: str, first_look: int
) -> None:
    """Three accounts share the time and the other two have marks waiting. Every answer is slow
    but whole, and the slice has room for the requests of main, not for the 5 s one as well."""
    farm = _observe_farm(tmp_path, {})
    lane, broker = _birk_lane_rth_exit(tmp_path)
    _sql(lane.duckdb_path, "UPDATE paper_tca_fills SET markout_60s_bps = 0")
    _sql(lane.duckdb_path, "DELETE FROM paper_daily_fuse")  # the simulator's own account id
    for account in (PA2, PA3):
        con = duckdb.connect(str(farm.lanes[account].duckdb_path))
        paper_farm.ensure_tca_table(con)
        con.executemany(
            "INSERT INTO paper_tca_fills (ts_utc, account, broker_order_id, symbol, side, "
            "filled_qty, arrival_price, fill_price, implementation_shortfall_bps, execution_id) "
            "VALUES (?, ?, ?, 'QQQ', 'BUY', 1, 100, 100, 0, ?)",
            [
                ((RTH_REF_TS - _m(20 + i)).isoformat(), account, f"ord-{i}", f"ex-{i}")
                for i in range(20)
            ],
        )
        con.close()
    now = _stopped_clock(monkeypatch)

    for account in (PA1, PA2, PA3):
        client: Any = farm.lanes[account].trading_client

        def _get(path: str, data: Any = None, _sim: Any = client.get, _of: str = account) -> Any:
            if path != "/account/activities/FILL":
                return _sim(path, data)
            now[0] += 0.15
            return broker.get(path, data) if _of == PA1 else []

        monkeypatch.setattr(client, "get", _get)

    def _order_by_id(order_id: str, _request: Any = None) -> SimpleNamespace:
        now[0] += 0.15
        return broker.get_order_by_id(order_id)

    monkeypatch.setattr(farm.lanes[PA1].trading_client, "get_order_by_id", _order_by_id)
    if found == "quote":
        slow, wire = 0.40, _Wire(monkeypatch, _quote_tape((30, 49.1, 49.3)))
    else:
        slow, wire = 0.28, _Wire(monkeypatch, _Wire.NONE, _trade_tape(30, 49.2))

    def _urlopen(_pool: Any, **kw: Any) -> Any:
        answer = wire._urlopen(kw["url"])
        now[0] += min(slow, kw["timeout"].read_timeout)
        if slow > kw["timeout"].read_timeout:
            raise _read_timeout()
        return answer

    monkeypatch.setattr(urllib3.HTTPSConnectionPool, "urlopen", _urlopen)
    reconcile, ages = runner.reconcile_fills, [0]

    def _at_age(lane: Any, data: Any, **kw: Any) -> int:
        return reconcile(lane, data, now_utc=RTH_REF_TS + timedelta(seconds=ages[-1]), **kw)

    monkeypatch.setattr(runner, "reconcile_fills", _at_age)
    for age in range(first_look, first_look + 361, 60):
        ages.append(age)
        now[0] += 60
        wire.fresh_cycle()
        wire.log.clear()
        runner.refresh_accounts(
            farm,
            datetime.now(UTC),
            "RTH",
            data_client=wire.data,
            reconcile_timeout_secs=runner._ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
        )
        if "ex-birk-out" in _tca_ids(lane.duckdb_path):
            break
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["arrival_price"] == Decimal("49.2") and exit_row["causal_quote_status"] is None
    # Put off while it may wait, priced by the first run after it at the latest.
    assert ages[-1] <= max(first_look, 310)
    if first_look == 610:
        assert wire.log[0] == _LONG  # this account is the first one of the first run


def test_item1616_adjudicator_and_backfill_ask_what_main_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holds on main as well: the last 5 s are a question of ``reconcile_fills`` alone."""
    lane, broker = _birk_lane_rth_exit(tmp_path)
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        assert runner._park_reconcile_fill(
            con,
            lane_account=PA1,
            fill=broker.fills[1],
            order=broker.orders["ord-birk-exit"],
            reason=paper_farm.INTEGRITY_ERROR_PARK_REASON,
        )
    finally:
        con.close()
    wire = _Wire(monkeypatch, _Wire.NONE)
    kw: dict[str, Any] = {
        "manifest_dir": tmp_path,
        "audit_ref": "AUDIT-1616",
        "lock_attempts": 1,
        "now_utc": RTH_REF_TS + _m(1),
    }
    runner.adjudicate_parked_fills(lane, wire.data, **kw)
    assert wire.log == [_LONG, _TRADE]
    wire.log.clear()
    _sql(lane.duckdb_path, "DELETE FROM paper_parked_fills")
    runner.backfill_lane_fills_since_anchor(
        lane, wire.data, anchor_utc=RTH_REF_TS - timedelta(days=2), **kw
    )
    assert wire.log == [_LONG, _TRADE]


@pytest.mark.parametrize("case", ["trade-timed-out", "trade-not-sent"])
def test_item1616_a_timeout_after_the_exits_own_empty_answer_books_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """An empty answer took the slice. The next request, cut off or never sent, would get no more
    in any later run: the exit does not wait for ever."""
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    now = _stopped_clock(monkeypatch)
    slow = timedelta(seconds=60)

    def _quotes(start: datetime, end: datetime) -> Any:
        if end - start == slow:
            now[0] = wire.cycle.deadline - 0.2
        return _Wire.NONE

    wire = _Wire(monkeypatch, _quotes, _read_timeout())
    if case == "trade-not-sent":
        _run_out_before_the_next_request(monkeypatch, wire, now, after=slow)
    kw: dict[str, Any] = {"now_utc": RTH_REF_TS + timedelta(seconds=300)}
    with pytest.raises(requests.Timeout):  # inside the 300 s it waits like any other
        runner.reconcile_fills(lane, wire.data, **kw)
    asked = [_LONG] if case == "trade-not-sent" else [_LONG, _TRADE]
    assert wire.log == [_FIRST, *asked] and _tca_ids(lane.duckdb_path) == ["ex-birk-in"]

    wire.fresh_cycle()
    wire.log.clear()
    kw["now_utc"] = RTH_REF_TS + _m(36)
    assert runner.reconcile_fills(lane, wire.data, **kw) == 2
    assert wire.log == asked and wire.cycle.failure is None
    exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
    assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE
    assert exit_row["arrival_price"] is None


_OTHER_SESSIONS = {
    "OVERNIGHT": BIRK_REF_TS,
    "PRE_MARKET": datetime(2026, 12, 11, 13, 0, 2, tzinfo=UTC),  # 08:00:02 ET
    "AFTER_HOURS": datetime(2026, 12, 11, 22, 0, 2, tzinfo=UTC),  # 17:00:02 ET
}


@pytest.mark.parametrize("session", sorted(_OTHER_SESSIONS))
def test_item1616_the_same_holds_for_the_trade_price_outside_the_regular_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session: str
) -> None:
    """There the 60 s request is the first one and the trade request the next."""
    ref_ts = _OTHER_SESSIONS[session]
    assert runner.engine.classify_us_equity_session_et(int(ref_ts.timestamp() * 1e9)) == session
    now = _stopped_clock(monkeypatch)
    for case in ("trade-not-sent", "trade-timed-out", "trade-403"):
        (tmp_path / case).mkdir()
        lane, _broker = _birk_lane_rth_exit(tmp_path / case, ref_ts)
        wire = _Wire(monkeypatch, _Wire.NONE, 403 if case == "trade-403" else _read_timeout())
        if case == "trade-not-sent":
            _run_out_before_the_next_request(monkeypatch, wire, now, after=timedelta(seconds=60))
        asked = [_LONG] if case == "trade-not-sent" else [_LONG, _TRADE]
        kind = requests.HTTPError if case == "trade-403" else requests.Timeout
        with pytest.raises(kind):
            runner.reconcile_fills(lane, wire.data, now_utc=ref_ts + timedelta(seconds=300))
        assert wire.log == asked and _tca_ids(lane.duckdb_path) == ["ex-birk-in"], case

        wire.fresh_cycle()
        wire.log.clear()
        if case == "trade-403":
            with pytest.raises(kind):
                runner.reconcile_fills(lane, wire.data, now_utc=ref_ts + _m(36))
            assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]
        else:
            assert runner.reconcile_fills(lane, wire.data, now_utc=ref_ts + _m(36)) == 2, case
            exit_row = _tca(lane.duckdb_path)["ex-birk-out"]
            assert exit_row["causal_quote_status"] == paper_farm.CAUSAL_QUOTE_UNREADABLE_AFTER_GRACE
        assert wire.log == asked, case


def _run_out_before_the_next_request(
    monkeypatch: pytest.MonkeyPatch, wire: _Wire, now: list[float], *, after: timedelta | None
) -> None:
    """The slice ends while the request after the ``after`` one (``None``: the first) is made."""
    for name in ("get_stock_quotes", "get_stock_trades"):
        ask = getattr(wire.data, name)

        def _late(request: Any, _ask: Any = ask) -> Any:
            asked = timedelta(seconds=wire.log[-1][1]) if wire.log else None
            if asked == after:
                now[0] = wire.cycle.deadline
            return _ask(request)

        monkeypatch.setattr(wire.data, name, _late)


def _certificate_fault_after_a_timeout() -> Exception:
    """The adapter reports it as a plain timeout, for the timeout behind it."""
    reason = urllib3.exceptions.SSLError("certificate has expired")
    reason.__cause__ = TimeoutError("timed out")
    fault = _before_it_was_sent(reason)
    fault.__cause__ = reason
    return fault


_AFTER_AN_EMPTY_ANSWER: dict[str, tuple[Any, type[Exception]]] = {
    "403": (403, requests.HTTPError),
    "403-clock-out": (403, requests.Timeout),
    "certificate": (_certificate_fault_after_a_timeout(), requests.Timeout),
    "no-connection": (
        _before_it_was_sent(urllib3.exceptions.ProtocolError("connection refused")),
        requests.ConnectionError,
    ),
}


@pytest.mark.parametrize("case", sorted(_AFTER_AN_EMPTY_ANSWER))
def test_item1616_after_an_empty_answer_every_other_fault_still_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    now = _stopped_clock(monkeypatch)
    answer, kind = _AFTER_AN_EMPTY_ANSWER[case]

    def _trades(_start: datetime, _end: datetime) -> Any:
        if case == "403-clock-out":
            now[0] = wire.cycle.deadline
        return answer

    wire = _Wire(monkeypatch, _Wire.NONE, _trades)
    with pytest.raises(kind) as excinfo:
        runner.reconcile_fills(lane, wire.data, now_utc=RTH_REF_TS + _m(36))
    assert wire.log == [_LONG, _TRADE] and wire.cycle.failure is excinfo.value
    assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]


def test_item1616_a_client_without_an_observer_waits_after_an_empty_answer_as_well(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holds on main as well: nothing vouches for the time its request had."""
    lane, _broker = _birk_lane_rth_exit(tmp_path)

    wire = _Wire(monkeypatch, _Wire.NONE, _read_timeout())
    plain = StockHistoricalDataClient("synthetic-key", "synthetic-secret")
    for deadline in (None, time.monotonic() + 60):
        wire.log.clear()
        with pytest.raises(requests.ReadTimeout):
            runner.reconcile_fills(lane, plain, now_utc=RTH_REF_TS + _m(36), deadline_mono=deadline)
        assert wire.log == [_LONG, _TRADE]
        assert _tca_ids(lane.duckdb_path) == ["ex-birk-in"]


def test_item1616_a_first_request_that_was_never_sent_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    now = _stopped_clock(monkeypatch)
    wire = _Wire(monkeypatch, _Wire.NONE)
    _run_out_before_the_next_request(monkeypatch, wire, now, after=None)
    with pytest.raises(requests.Timeout, match="deadline expired"):
        runner.reconcile_fills(lane, wire.data, now_utc=RTH_REF_TS + _m(36))
    assert wire.log == [] and _tca_ids(lane.duckdb_path) == ["ex-birk-in"]


def test_item1616_outside_the_regular_session_nothing_is_asked_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane, _broker = _birk_lane_entry_booked(tmp_path)
    wire = _Wire(monkeypatch, _Wire.NONE)
    with pytest.raises(ValueError, match="Owned exit awaits a causal quote"):
        runner.reconcile_fills(lane, wire.data, now_utc=BIRK_REF_TS + _m(1))
    assert wire.log == [_LONG, _TRADE]


def test_item1616_a_live_lane_sends_the_single_60_s_request_of_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Holds on main as well."""
    lane, _broker = _birk_lane_rth_exit(tmp_path)
    _as_live_lane(monkeypatch)
    wire = _Wire(monkeypatch, _quote_tape((2, 49.0, 49.4)))
    assert runner.reconcile_fills(lane, wire.data, now_utc=RTH_REF_TS + _m(1)) == 2
    assert _tca(lane.duckdb_path)["ex-birk-out"]["arrival_price"] == Decimal("49.2")
    assert wire.log == [_LONG]
