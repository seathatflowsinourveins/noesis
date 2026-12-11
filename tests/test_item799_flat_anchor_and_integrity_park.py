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
import json
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
import requests

from tier0_sota.live import paper_farm, performance, runner
from tier0_sota.live.scanner import ObserverCycle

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


def test_a_test_named_client_order_id_classifies_a_fill_without_a_parked_row() -> None:
    rows = [
        {
            "ts_utc": (T0 + _m(i)).isoformat(),
            "account": PA1,
            "broker_order_id": f"o-{i}",
            "execution_id": f"e-{i}",
            "symbol": "SPY",
            "side": side,
            "filled_qty": Decimal("2"),
            "fill_price": Decimal("600"),
            "client_order_id": cid,
        }
        for i, (side, cid) in enumerate(
            [
                ("BUY", "noesis-e2e-w2-5f1c0ffee0a1"),
                ("SELL", "adr0040-flat-0a1b2c3d4e5f"),
                ("BUY", "noesis-7b310998-spy"),  # an engine name: a strategy fill
            ]
        )
    ]
    block = performance.compute_anchored_lane_accounting(rows, account=PA1, flat_anchor_utc=ANCHOR)
    assert block["anchored_excluded_fills_by_classification"] == {"classified_test_fill": 2}
    assert block["anchored_fills_count"] == 1
    assert block["anchored_ledger_net_qty_by_symbol"] == {"SPY": 2.0}
    assert block["anchored_open_lots_count"] == 1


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
    assert manifest["summary"]["realized_pnl_completeness_verified"] is True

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
        f"{PA1}:inventory_parity:share_mismatch"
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

    assert set(_tca(db)) == {"ex-1", "ex-3"}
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
    assert set(_tca(db)) == {"ex-1", "ex-3"}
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
    assert set(_tca(db)) == {"ex-1", "ex-3"}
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
    assert set(_tca(db)) == {"ex-1", "ex-2", "ex-3"}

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
    assert set(_tca(db)) == {"ex-1"}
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
    assert set(_tca(db)) == {"ex-1", "ex-3"}

    # Once the cause is gone, the same run records the fill and resolves the row.
    _sql(db, "DROP INDEX one_row_per_order")
    out = _adjudicate()
    assert out["owned_recorded"] == 1 and out["left_parked_integrity_error"] == 0
    assert set(_tca(db)) == {"ex-1", "ex-2", "ex-3"}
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
        assert set(_tca(db)) == {"ex-birk-in"}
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
    assert set(_tca(db)) == set(rows)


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
    assert list(_tca(db)).count("ex-birk-out") == 1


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

    # The aggregator repeats the comparison against the very positions the cycle read.
    manifest = _aggregate(
        tmp_path,
        (PA1, PA2, PA3),
        live_positions={account: check["positions"] for account, check in checks.items()},
        live_positions_checked_at_utc={
            account: check["checked_at_utc"] for account, check in checks.items()
        },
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
