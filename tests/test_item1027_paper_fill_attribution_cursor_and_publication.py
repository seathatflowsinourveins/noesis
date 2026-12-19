"""Failing-first synthetic tests for MASTER item 1027 (B-1027w).

Covers:
1. Attribution of noesis-pyr- adds, exit-pyr- exits, and exit-frac- exits;
   parking unrecognized fills as open faults without cursor skip;
   adopted external position exits kept as named residuals out of P&L.
2. Old-format exit-pyr-<32hex> and exit-frac-<sym>-<ms> handling:
   recorded from broker execution alone, tagged unattributed, counted in lane totals,
   kept out of per-entry/per-arm figures.
3. Idempotence via ON CONFLICT (account, execution_id) DO NOTHING.
4. Carry cursor counterexamples (carry-1027w-cursor.md):
   - unrecognized fill before recognized fill on same page;
   - replay of same page;
   - same-timestamp pair;
   - interruption between ledger persistence and cursor persistence in both orders.
5. Matched publication (shared publication_generation_id across lane status and
   performance manifest, back-to-back after scan, reader refusal on mismatch and
   pass on match).
6. Record-only ENTRY_HELD hold records and performance manifest surfacing of
   entry_hold.positions and unprotected_reason (hold gating unchanged).
7. Synthetic-only backfill command since flat anchor (defaults dry-run, receipt,
   preserves unclaimed_fill log lines, parks unrecognized fills, execution-id
   reconciliation and net share agreement apart from named residuals).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
import requests

from tier0_sota.live import execution, merit, paper_farm, performance, runner

ROOT = Path(__file__).resolve().parents[1]
PA1 = "ALPACA_PA1"
PA2 = "ALPACA_PA2"
PA3 = "ALPACA_PA3"
T0 = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)
ANCHOR_UTC = "2026-12-08T17:38:02+00:00"
PARENT_UUID = "11111111-2222-4333-8444-555555555555"
PARENT_UUID_2 = "22222222-3333-4444-8555-666666666666"
PYR_ADD_UUID = "33333333-4444-4555-8666-777777777777"
EXIT_PYR_UUID = "44444444-5555-4666-8777-888888888888"
EXIT_FRAC_UUID = "55555555-6666-4777-8888-999999999999"
OLD_EXIT_PYR_UUID = "66666666-7777-4888-8999-aaaaaaaaaaaa"
OLD_EXIT_FRAC_UUID = "77777777-8888-4999-8aaa-bbbbbbbbbbbb"
ADOPTED_EXIT_UUID = "88888888-9999-4aaa-8bbb-cccccccccccc"
FOREIGN_UUID = "99999999-aaaa-4bbb-8ccc-dddddddddddd"


def _order(
    oid: str,
    cid: str,
    *,
    symbol: str = "SYN",
    side: str = "buy",
    qty: str = "10",
    at: datetime = T0,
    stop_price: str | None = None,
    legs: list[Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=oid,
        client_order_id=cid,
        symbol=symbol,
        side=SimpleNamespace(value=side),
        qty=qty,
        filled_qty=qty,
        stop_price=stop_price,
        submitted_at=at,
        created_at=at,
        filled_at=at,
        updated_at=at,
        replaces=None,
        replaced_by=None,
        group_id=None,
        group_role=None,
        legs=list(legs or ()),
    )


def _fill(
    eid: str,
    oid: str,
    *,
    symbol: str = "SYN",
    side: str = "buy",
    qty: str = "10",
    cum_qty: str | None = None,
    price: str = "100.00",
    at: datetime = T0,
) -> dict[str, Any]:
    return {
        "id": eid,
        "order_id": oid,
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "cum_qty": cum_qty or qty,
        "price": price,
        "transaction_time": at.isoformat(),
    }


class _SyntheticBroker:
    def __init__(
        self,
        orders: dict[str, Any],
        fills: list[dict[str, Any]],
        *,
        positions: list[Any] | None = None,
        account_id: str = "acct-syn-1027",
    ) -> None:
        self.orders = dict(orders)
        self.fills = list(fills)
        self.positions = list(positions or ())
        self.account_id = account_id
        self._session = requests.Session()
        self.get_calls: list[dict[str, Any]] = []

    def get(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        assert path == "/account/activities/FILL"
        req = dict(params or {})
        self.get_calls.append(req)
        token = req.get("page_token")
        after_raw = req.get("after")
        after_dt = (
            datetime.fromisoformat(str(after_raw).replace("Z", "+00:00")) if after_raw else None
        )
        rows = self.fills
        if after_dt is not None:
            rows = [
                f
                for f in rows
                if datetime.fromisoformat(str(f["transaction_time"]).replace("Z", "+00:00"))
                >= after_dt
            ]
        if token:
            ids = [str(f["id"]) for f in rows]
            if token in ids:
                rows = rows[ids.index(token) + 1 :]
        page_size = int(req.get("page_size") or 100)
        return list(rows[:page_size])

    def get_order_by_id(self, oid: str, *_args: Any, **_kwargs: Any) -> Any:
        order = self.orders.get(str(oid))
        if order is None:
            raise paper_farm.APIError(
                f"order {oid} not found", http_error=SimpleNamespace(status_code=404)
            )
        return order

    def get_order_by_client_id(self, cid: str) -> Any:
        for order in self.orders.values():
            if getattr(order, "client_order_id", None) == cid:
                return order
        raise paper_farm.APIError(
            f"order cid={cid} not found", http_error=SimpleNamespace(status_code=404)
        )

    def get_all_positions(self) -> list[Any]:
        return list(self.positions)

    def get_account(self) -> Any:
        return SimpleNamespace(
            id=self.account_id,
            equity="100000.00",
            last_equity="100000.00",
            status="ACTIVE",
            trading_blocked=False,
            account_blocked=False,
        )

    def get_orders(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    def get_asset(self, symbol: str) -> Any:
        return SimpleNamespace(symbol=symbol, tradable=True, fractionable=True)

    def submit_order(self, req: Any) -> Any:
        return SimpleNamespace(
            id=f"submitted-{req.client_order_id}",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            status=SimpleNamespace(value="accepted"),
        )


class _SyntheticQuotes:
    def __init__(self, px: float = 100.0) -> None:
        self.px = px
        self._session = requests.Session()

    def get_stock_quotes(self, req: Any) -> Any:
        sym = req.symbol_or_symbols
        quote = SimpleNamespace(
            bid_price=self.px - 0.01,
            ask_price=self.px + 0.01,
            timestamp=T0,
        )
        return SimpleNamespace(data={sym: [quote]})


def _lane(
    tmp_path: Path, broker: _SyntheticBroker, account: str = PA1
) -> paper_farm.AlpacaPaperLane:
    lane = paper_farm.AlpacaPaperLane(
        account,
        tmp_path,
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
    )
    lane.start_equity = Decimal("100000")
    lane.broker_last_equity = Decimal("100000")
    return lane


def _seed_decisions(
    db_path: Path,
    rows: list[tuple[str, str, str, str]],
    *,
    decided_at: datetime = T0 - timedelta(minutes=10),
    account_id: str = "acct-syn-1027",
) -> None:
    with paper_farm.open_bounded_duckdb(db_path) as conn:
        paper_farm._ensure_entry_decisions_table(conn)
        paper_farm.ensure_tca_table(conn)
        paper_farm.ensure_parked_fills_table(conn)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS paper_daily_fuse ("
            "day VARCHAR PRIMARY KEY, start_equity DECIMAL(18,2), "
            "min_equity DECIMAL(18,2), tripped BOOLEAN, account_id VARCHAR)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO paper_daily_fuse VALUES (?, 100000, 100000, false, ?)",
            [decided_at.date().isoformat(), account_id],
        )
        for cid, sym, side, origin in rows:
            conn.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id, symbol, side, decision_price, arrival_price, session, "
                "origin, annual_rate, prior_close, initial_stop, natr_pct, decided_at) "
                "VALUES (?, ?, ?, 100.0, 100.0, 'RTH', ?, 0.0, 99.0, 95.0, 2.0, ?)",
                [cid, sym, side, origin, decided_at],
            )


def _sql(db_path: Path, query: str) -> list[tuple[Any, ...]]:
    with duckdb.connect(str(db_path), read_only=True) as conn:
        return conn.execute(query).fetchall()


# ---------------------------------------------------------------------------
# 1. Attribution: noesis-pyr-, exit-pyr-, exit-frac-, unrecognized park, adopted residual
# ---------------------------------------------------------------------------


def test_reconcile_fills_attributes_noesis_pyr_add_to_parent_entry(tmp_path: Path) -> None:
    parent_cid = "noesis-parent-entry-001"
    pyr_cid = f"noesis-pyr-{PARENT_UUID}-a1b2c3d4"
    parent_ord = _order(
        PARENT_UUID, parent_cid, symbol="NVDA", side="buy", qty="10", at=T0 - timedelta(minutes=5)
    )
    pyr_ord = _order(PYR_ADD_UUID, pyr_cid, symbol="NVDA", side="buy", qty="5", at=T0)
    fills = [
        _fill(
            "exec-entry-1",
            PARENT_UUID,
            symbol="NVDA",
            side="buy",
            qty="10",
            price="100.00",
            at=T0 - timedelta(minutes=5),
        ),
        _fill(
            "exec-pyr-1", PYR_ADD_UUID, symbol="NVDA", side="buy", qty="5", price="102.00", at=T0
        ),
    ]
    broker = _SyntheticBroker({PARENT_UUID: parent_ord, PYR_ADD_UUID: pyr_ord}, fills)
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(lane.duckdb_path, [(parent_cid, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM")])

    recorded = runner.reconcile_fills(lane, _SyntheticQuotes(102.0))
    assert recorded == 2
    tca = _sql(
        lane.duckdb_path,
        "SELECT execution_id, broker_order_id, side, filled_qty, "
        "owner_client_order_id, attribution_status "
        "FROM paper_tca_fills ORDER BY ts_utc, execution_id",
    )
    assert len(tca) == 2
    assert tca[1][0] == "exec-pyr-1"
    assert tca[1][2] == "BUY"
    assert Decimal(str(tca[1][3])) == Decimal("5")
    assert tca[1][4] == parent_cid
    assert tca[1][5] is None
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_parked_fills") == [(0,)]

    parity = performance.verify_lane_inventory_parity(
        lane.duckdb_path, PA1, {"NVDA": Decimal("15")}, checked_at_utc=T0
    )
    assert parity["inventory_parity_ok"] is True


def test_reconcile_fills_attributes_new_exit_pyr_and_exit_frac_and_execution_emits_stem(
    tmp_path: Path,
) -> None:
    parent_cid = "noesis-parent-entry-002"
    exit_pyr_cid = f"exit-pyr-{PARENT_UUID}-deadbeef"
    exit_frac_cid = f"exit-frac-{PARENT_UUID}-cafebabe"
    parent_ord = _order(
        PARENT_UUID, parent_cid, symbol="AMD", side="buy", qty="10.5", at=T0 - timedelta(minutes=5)
    )
    exit_pyr_ord = _order(EXIT_PYR_UUID, exit_pyr_cid, symbol="AMD", side="sell", qty="10", at=T0)
    exit_frac_ord = _order(
        EXIT_FRAC_UUID,
        exit_frac_cid,
        symbol="AMD",
        side="sell",
        qty="0.5",
        at=T0 + timedelta(seconds=10),
    )
    fills = [
        _fill(
            "exec-entry-2",
            PARENT_UUID,
            symbol="AMD",
            side="buy",
            qty="10.5",
            price="50.00",
            at=T0 - timedelta(minutes=5),
        ),
        _fill(
            "exec-exit-pyr-2",
            EXIT_PYR_UUID,
            symbol="AMD",
            side="sell",
            qty="10",
            price="51.00",
            at=T0,
        ),
        _fill(
            "exec-exit-frac-2",
            EXIT_FRAC_UUID,
            symbol="AMD",
            side="sell",
            qty="0.5",
            price="51.05",
            at=T0 + timedelta(seconds=10),
        ),
    ]
    broker = _SyntheticBroker(
        {PARENT_UUID: parent_ord, EXIT_PYR_UUID: exit_pyr_ord, EXIT_FRAC_UUID: exit_frac_ord},
        fills,
    )
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(lane.duckdb_path, [(parent_cid, "AMD", "LONG", "PAPER_MODE1_EARLY_MOMENTUM")])

    recorded = runner.reconcile_fills(lane, _SyntheticQuotes(51.0))
    assert recorded == 3
    rows = _sql(
        lane.duckdb_path,
        "SELECT execution_id, owner_client_order_id, attribution_status "
        "FROM paper_tca_fills ORDER BY execution_id",
    )
    by_exec = {r[0]: (r[1], r[2]) for r in rows}
    assert by_exec["exec-exit-pyr-2"] == (parent_cid, None)
    assert by_exec["exec-exit-frac-2"] == (parent_cid, None)
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_parked_fills") == [(0,)]

    parity = performance.verify_lane_inventory_parity(
        lane.duckdb_path, PA1, {}, checked_at_utc=T0 + timedelta(seconds=20)
    )
    assert parity["inventory_parity_ok"] is True

    # Execution fractional exit helper encodes parent_stem when supplied.
    frac_res = execution.close_fractional_remainder_rth(
        lane,
        "AMD",
        side="LONG",
        qty=Decimal("0.5"),
        session="RTH",
        parent_stem=PARENT_UUID,
    )
    assert frac_res["submitted"] is True
    assert frac_res["client_order_id"].startswith(f"exit-frac-{PARENT_UUID}-")


def test_unrecognized_fill_parks_as_open_fault_and_cursor_never_passes_unparked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    foreign_ord = _order(FOREIGN_UUID, "manual-desk-999", symbol="SYN", side="buy", qty="3", at=T0)
    foreign_fill = _fill(
        "exec-foreign-1", FOREIGN_UUID, symbol="SYN", side="buy", qty="3", price="20.00", at=T0
    )
    broker = _SyntheticBroker({FOREIGN_UUID: foreign_ord}, [foreign_fill])
    lane = _lane(tmp_path, broker, PA3)
    _seed_decisions(
        lane.duckdb_path, [("noesis-other-1", "OTHER", "LONG", "PAPER_MODE1_EARLY_MOMENTUM")]
    )

    # Part A: If parking fails, cursor MUST NOT advance past the unrecognized fill.
    def _boom_park(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("simulated park failure")

    with monkeypatch.context() as mp:
        mp.setattr(runner, "_park_reconcile_fill", _boom_park)
        with pytest.raises(RuntimeError, match="simulated park failure"):
            runner.reconcile_fills(lane, _SyntheticQuotes())
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_activity_cursor") == [(0,)]
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills") == [(0,)]

    # Part B: Normal run parks unrecognized fill as open fault with lane, execution_id,
    # client_id_prefix, and tx_time; never writes to paper_tca_fills; keeps unclaimed_fill log.
    with caplog.at_level("WARNING"):
        recorded = runner.reconcile_fills(lane, _SyntheticQuotes())
    assert recorded == 0
    assert "ALPACA_PA3 unclaimed_fill outside strategy ledger" in caplog.text
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills") == [(0,)]
    parked = _sql(
        lane.duckdb_path,
        "SELECT lane, execution_id, reason, resolved_at_utc, tx_time, details_json "
        "FROM paper_parked_fills",
    )
    assert len(parked) == 1
    p_lane, p_eid, p_reason, p_resolved, p_tx, p_details_raw = parked[0]
    assert p_lane == PA3
    assert p_eid == "exec-foreign-1"
    assert p_reason == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert p_resolved is None
    assert p_tx == T0.isoformat()
    details = json.loads(p_details_raw)
    assert details["lane"] == PA3
    assert details["execution_id"] == "exec-foreign-1"
    assert details["client_id_prefix"] == "manual-"
    assert details["tx_time"] == T0.isoformat()
    cursor = _sql(
        lane.duckdb_path,
        "SELECT page_token FROM paper_activity_cursor WHERE account = 'ALPACA_PA3'",
    )
    assert cursor == [("exec-foreign-1",)]
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1


def test_adopted_external_position_exit_stays_named_residual_out_of_pnl(tmp_path: Path) -> None:
    adopted_cid = "adopted-ALPACA_PA2-EXT-abc12345"
    exit_cid = f"stop-{adopted_cid}-1234abcd"
    exit_ord = _order(
        ADOPTED_EXIT_UUID, exit_cid, symbol="EXT", side="sell", qty="12", at=T0, stop_price="45.00"
    )
    exit_fill = _fill(
        "exec-adopted-exit-1",
        ADOPTED_EXIT_UUID,
        symbol="EXT",
        side="sell",
        qty="12",
        price="44.90",
        at=T0,
    )
    broker = _SyntheticBroker({ADOPTED_EXIT_UUID: exit_ord}, [exit_fill])
    lane = _lane(tmp_path, broker, PA2)
    _seed_decisions(lane.duckdb_path, [(adopted_cid, "EXT", "LONG", "ADOPTED_EXTERNAL_POSITION")])

    recorded = runner.reconcile_fills(lane, _SyntheticQuotes(45.0))
    assert recorded == 1
    tca = _sql(
        lane.duckdb_path,
        "SELECT execution_id, owner_client_order_id, attribution_status FROM paper_tca_fills",
    )
    assert tca == [
        ("exec-adopted-exit-1", adopted_cid, paper_farm.ADOPTED_EXTERNAL_RESIDUAL_STATUS)
    ]

    # Anchored accounting treats it as a named residual and leaves it out of P&L and net qty.
    block = performance.compute_anchored_lane_accounting(
        performance._read_lane_anchor_ledger(lane.duckdb_path)["anchor_ledger_rows"],
        account=PA2,
        flat_anchor_utc=ANCHOR_UTC,
    )
    assert block["anchored_fills_count"] == 0
    assert block["anchored_realized_pnl_usd"] == 0.0
    assert block["anchored_ledger_net_qty_by_symbol"] == {}
    assert block["anchored_excluded_fills_count"] == 1
    assert (
        block["anchored_excluded_fills"][0]["classification"]
        == performance.ANCHORED_ADOPTED_EXTERNAL_RESIDUAL
    )
    assert block["anchored_excluded_fills"][0]["execution_id"] == "exec-adopted-exit-1"


# ---------------------------------------------------------------------------
# 2. Old-format exit-pyr- and exit-frac- IDs
# ---------------------------------------------------------------------------


def test_old_format_exit_pyr_and_exit_frac_written_unattributed_in_lane_totals_out_of_per_entry(
    tmp_path: Path,
) -> None:
    parent_cid = "noesis-parent-entry-003"
    old_pyr_cid = "exit-pyr-0123456789abcdef0123456789abcdef"
    old_frac_cid = "exit-frac-syn-1765378800000"
    parent_ord = _order(
        PARENT_UUID, parent_cid, symbol="SYN", side="buy", qty="5.5", at=T0 - timedelta(minutes=5)
    )
    old_pyr_ord = _order(OLD_EXIT_PYR_UUID, old_pyr_cid, symbol="SYN", side="sell", qty="5", at=T0)
    old_frac_ord = _order(
        OLD_EXIT_FRAC_UUID,
        old_frac_cid,
        symbol="SYN",
        side="sell",
        qty="0.5",
        at=T0 + timedelta(seconds=5),
    )
    fills = [
        _fill(
            "exec-open-3",
            PARENT_UUID,
            symbol="SYN",
            side="buy",
            qty="5.5",
            price="100.00",
            at=T0 - timedelta(minutes=5),
        ),
        _fill(
            "exec-old-pyr-3",
            OLD_EXIT_PYR_UUID,
            symbol="SYN",
            side="sell",
            qty="5",
            price="101.00",
            at=T0,
        ),
        _fill(
            "exec-old-frac-3",
            OLD_EXIT_FRAC_UUID,
            symbol="SYN",
            side="sell",
            qty="0.5",
            price="101.10",
            at=T0 + timedelta(seconds=5),
        ),
    ]
    broker = _SyntheticBroker(
        {PARENT_UUID: parent_ord, OLD_EXIT_PYR_UUID: old_pyr_ord, OLD_EXIT_FRAC_UUID: old_frac_ord},
        fills,
    )
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(lane.duckdb_path, [(parent_cid, "SYN", "LONG", "PAPER_MODE1_EARLY_MOMENTUM")])

    recorded = runner.reconcile_fills(lane, _SyntheticQuotes(101.0))
    assert recorded == 3
    rows = _sql(
        lane.duckdb_path,
        "SELECT execution_id, attribution_status, owner_client_order_id, "
        "arrival_price, implementation_shortfall_bps "
        "FROM paper_tca_fills ORDER BY execution_id",
    )
    by_exec = {r[0]: r[1:] for r in rows}
    assert by_exec["exec-old-pyr-3"] == (
        paper_farm.UNATTRIBUTED_LEGACY_EXIT_STATUS,
        None,
        None,
        None,
    )
    assert by_exec["exec-old-frac-3"] == (
        paper_farm.UNATTRIBUTED_LEGACY_EXIT_STATUS,
        None,
        None,
        None,
    )

    # Counted in lane totals and broker-vs-ledger share parity (flat = 0).
    parity = performance.verify_lane_inventory_parity(
        lane.duckdb_path, PA1, {}, checked_at_utc=T0 + timedelta(seconds=10)
    )
    assert parity["inventory_parity_ok"] is True

    # Kept out of per-entry / per-arm shortfall figures in merit.
    view = merit._LedgerView(
        reasons=(),
        detail=None,
        merged=True,
        fill_columns=frozenset(
            {"entry_client_order_id", "implementation_shortfall_bps", "attribution_status"}
        ),
        fills=(
            {
                merit._LEDGER_KEY: PA1,
                "entry_client_order_id": parent_cid,
                "implementation_shortfall_bps": Decimal("5.0"),
                "attribution_status": None,
            },
            {
                merit._LEDGER_KEY: PA1,
                "entry_client_order_id": parent_cid,
                "implementation_shortfall_bps": Decimal("99.0"),
                "attribution_status": paper_farm.UNATTRIBUTED_LEGACY_EXIT_STATUS,
            },
        ),
    )
    shortfalls = merit._shortfall_by_entry(view)
    assert shortfalls[(PA1, parent_cid)] == [Decimal("5.0")]


# ---------------------------------------------------------------------------
# 3. Idempotence: ON CONFLICT (account, execution_id) DO NOTHING
# ---------------------------------------------------------------------------


def test_attributed_fill_on_conflict_do_nothing_never_written_twice(tmp_path: Path) -> None:
    parent_cid = "noesis-idem-001"
    parent_ord = _order(PARENT_UUID, parent_cid, symbol="NVDA", side="buy", qty="4", at=T0)
    fill = _fill(
        "exec-idem-1", PARENT_UUID, symbol="NVDA", side="buy", qty="4", price="120.00", at=T0
    )
    broker = _SyntheticBroker({PARENT_UUID: parent_ord}, [fill])
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(lane.duckdb_path, [(parent_cid, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM")])

    rec = paper_farm.compute_tca_record(
        account=PA1,
        lane_id="L1_ORB_BURST",
        broker_order_id=PARENT_UUID,
        execution_id="exec-idem-1",
        symbol="NVDA",
        side="BUY",
        order_qty=Decimal("4"),
        filled_qty=Decimal("4"),
        decision_price=Decimal("120.00"),
        arrival_price=Decimal("120.00"),
        fill_price=Decimal("120.00"),
        ts_utc=T0.isoformat(),
    )
    assert paper_farm.persist_tca_record_duckdb(lane.duckdb_path, rec) is True
    assert paper_farm.persist_tca_record_duckdb(lane.duckdb_path, rec) is False
    assert _sql(
        lane.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills WHERE execution_id = 'exec-idem-1'"
    ) == [(1,)]

    # Reconciling the same execution is also a clean no-op with zero double count.
    assert runner.reconcile_fills(lane, _SyntheticQuotes()) == 0
    assert lane.counters["fills"] == 0
    assert _sql(
        lane.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills WHERE execution_id = 'exec-idem-1'"
    ) == [(1,)]


# ---------------------------------------------------------------------------
# 4. Carry cursor counterexamples (carry-1027w-cursor.md)
# ---------------------------------------------------------------------------


def test_cursor_unrecognized_fill_before_recognized_fill_on_same_page(tmp_path: Path) -> None:
    foreign_ord = _order(
        FOREIGN_UUID, "external-manual-1", symbol="FOO", side="buy", qty="2", at=T0
    )
    known_cid = "noesis-known-after-foreign"
    known_ord = _order(
        PARENT_UUID, known_cid, symbol="NVDA", side="buy", qty="7", at=T0 + timedelta(seconds=1)
    )
    fills = [
        _fill(
            "exec-1-foreign", FOREIGN_UUID, symbol="FOO", side="buy", qty="2", price="10.00", at=T0
        ),
        _fill(
            "exec-2-known",
            PARENT_UUID,
            symbol="NVDA",
            side="buy",
            qty="7",
            price="100.00",
            at=T0 + timedelta(seconds=1),
        ),
    ]
    broker = _SyntheticBroker({FOREIGN_UUID: foreign_ord, PARENT_UUID: known_ord}, fills)
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(lane.duckdb_path, [(known_cid, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM")])

    recorded = runner.reconcile_fills(lane, _SyntheticQuotes())
    assert recorded == 1
    assert _sql(lane.duckdb_path, "SELECT execution_id FROM paper_tca_fills") == [("exec-2-known",)]
    parked = _sql(
        lane.duckdb_path, "SELECT execution_id, reason, resolved_at_utc FROM paper_parked_fills"
    )
    assert parked == [("exec-1-foreign", paper_farm.UNRECOGNIZED_FILL_PARK_REASON, None)]
    assert _sql(lane.duckdb_path, "SELECT page_token FROM paper_activity_cursor") == [
        ("exec-2-known",)
    ]


def test_cursor_replay_of_same_page_no_doubled_attribution(tmp_path: Path) -> None:
    c1, c2 = "noesis-replay-1", "noesis-replay-2"
    o1 = _order(PARENT_UUID, c1, symbol="NVDA", side="buy", qty="3", at=T0)
    o2 = _order(PARENT_UUID_2, c2, symbol="AMD", side="buy", qty="4", at=T0 + timedelta(seconds=2))
    fills = [
        _fill("exec-r1", PARENT_UUID, symbol="NVDA", side="buy", qty="3", price="100.00", at=T0),
        _fill(
            "exec-r2",
            PARENT_UUID_2,
            symbol="AMD",
            side="buy",
            qty="4",
            price="50.00",
            at=T0 + timedelta(seconds=2),
        ),
    ]
    broker = _SyntheticBroker({PARENT_UUID: o1, PARENT_UUID_2: o2}, fills)
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(
        lane.duckdb_path,
        [
            (c1, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
            (c2, "AMD", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
        ],
    )

    assert runner.reconcile_fills(lane, _SyntheticQuotes()) == 2
    # Reset cursor to simulate exact page replay from broker.
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as conn:
        conn.execute("DELETE FROM paper_activity_cursor")
    assert runner.reconcile_fills(lane, _SyntheticQuotes()) == 0
    assert _sql(
        lane.duckdb_path, "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
    ) == [
        ("exec-r1",),
        ("exec-r2",),
    ]
    assert _sql(lane.duckdb_path, "SELECT page_token FROM paper_activity_cursor") == [("exec-r2",)]


def test_cursor_same_timestamp_pair_no_lost_or_doubled_attribution(tmp_path: Path) -> None:
    c1, c2 = "noesis-samets-1", "noesis-samets-2"
    o1 = _order(PARENT_UUID, c1, symbol="NVDA", side="buy", qty="2", at=T0)
    o2 = _order(PARENT_UUID_2, c2, symbol="AMD", side="buy", qty="3", at=T0)
    fills = [
        _fill(
            "20261210150000000::pair-a",
            PARENT_UUID,
            symbol="NVDA",
            side="buy",
            qty="2",
            price="100.00",
            at=T0,
        ),
        _fill(
            "20261210150000000::pair-b",
            PARENT_UUID_2,
            symbol="AMD",
            side="buy",
            qty="3",
            price="50.00",
            at=T0,
        ),
    ]
    broker = _SyntheticBroker({PARENT_UUID: o1, PARENT_UUID_2: o2}, fills)
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(
        lane.duckdb_path,
        [
            (c1, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
            (c2, "AMD", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
        ],
    )

    assert runner.reconcile_fills(lane, _SyntheticQuotes()) == 2
    assert _sql(
        lane.duckdb_path, "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
    ) == [
        ("20261210150000000::pair-a",),
        ("20261210150000000::pair-b",),
    ]
    assert _sql(lane.duckdb_path, "SELECT page_token FROM paper_activity_cursor") == [
        ("20261210150000000::pair-b",)
    ]
    # Second pass after cursor is caught up does not re-record either fill.
    assert runner.reconcile_fills(lane, _SyntheticQuotes()) == 0


def test_cursor_interruption_between_ledger_and_cursor_both_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Order A: ledger persisted for fill 1 & 2, then crash before cursor persists.
    dir_a = tmp_path / "order_a"
    dir_a.mkdir()
    c1, c2 = "noesis-int-a1", "noesis-int-a2"
    o1 = _order(PARENT_UUID, c1, symbol="NVDA", side="buy", qty="2", at=T0)
    o2 = _order(PARENT_UUID_2, c2, symbol="AMD", side="buy", qty="3", at=T0 + timedelta(seconds=1))
    fills = [
        _fill("exec-int-1", PARENT_UUID, symbol="NVDA", side="buy", qty="2", price="100.00", at=T0),
        _fill(
            "exec-int-2",
            PARENT_UUID_2,
            symbol="AMD",
            side="buy",
            qty="3",
            price="50.00",
            at=T0 + timedelta(seconds=1),
        ),
    ]
    broker_a = _SyntheticBroker({PARENT_UUID: o1, PARENT_UUID_2: o2}, fills)
    lane_a = _lane(dir_a, broker_a, PA1)
    _seed_decisions(
        lane_a.duckdb_path,
        [
            (c1, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
            (c2, "AMD", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
        ],
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            runner,
            "_commit_reconcile_checkpoint",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("crash before cursor commit")),
        )
        with pytest.raises(RuntimeError, match="crash before cursor commit"):
            runner.reconcile_fills(lane_a, _SyntheticQuotes())
    assert _sql(lane_a.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills") == [(2,)]
    assert _sql(lane_a.duckdb_path, "SELECT COUNT(*) FROM paper_activity_cursor") == [(0,)]
    # Recovery pass: zero doubled attribution, cursor advances to exec-int-2.
    assert runner.reconcile_fills(lane_a, _SyntheticQuotes()) == 0
    assert _sql(
        lane_a.duckdb_path, "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
    ) == [
        ("exec-int-1",),
        ("exec-int-2",),
    ]
    assert _sql(lane_a.duckdb_path, "SELECT page_token FROM paper_activity_cursor") == [
        ("exec-int-2",)
    ]

    # Order B: fill 1 persists, fill 2 fails BEFORE ledger write -> cursor checkpoints at fill 1
    # (never past fill 2); recovery pass attributes fill 2 and advances cursor to fill 2.
    dir_b = tmp_path / "order_b"
    dir_b.mkdir()
    broker_b = _SyntheticBroker({PARENT_UUID: o1, PARENT_UUID_2: o2}, fills)
    lane_b = _lane(dir_b, broker_b, PA1)
    _seed_decisions(
        lane_b.duckdb_path,
        [
            (c1, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
            (c2, "AMD", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
        ],
    )
    orig_record = runner._record_owned_broker_fill

    def _fail_second(ln: Any, fl: Any, od: Any, ctx: Any, ov: Any) -> None:
        if fl["id"] == "exec-int-2":
            raise RuntimeError("interrupted before ledger write on fill 2")
        orig_record(ln, fl, od, ctx, ov)

    with monkeypatch.context() as mp:
        mp.setattr(runner, "_record_owned_broker_fill", _fail_second)
        with pytest.raises(RuntimeError, match="interrupted before ledger write"):
            runner.reconcile_fills(lane_b, _SyntheticQuotes())
    assert _sql(lane_b.duckdb_path, "SELECT execution_id FROM paper_tca_fills") == [("exec-int-1",)]
    assert _sql(lane_b.duckdb_path, "SELECT page_token FROM paper_activity_cursor") == [
        ("exec-int-1",)
    ]
    # Recovery pass finishes fill 2 without losing or doubling either fill.
    assert runner.reconcile_fills(lane_b, _SyntheticQuotes()) == 1
    assert _sql(
        lane_b.duckdb_path, "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
    ) == [
        ("exec-int-1",),
        ("exec-int-2",),
    ]
    assert _sql(lane_b.duckdb_path, "SELECT page_token FROM paper_activity_cursor") == [
        ("exec-int-2",)
    ]


# ---------------------------------------------------------------------------
# 5. Matched publication: shared generation id, refusal on mismatch, pass on match
# ---------------------------------------------------------------------------


def test_matched_publication_shared_generation_refusal_and_pass(tmp_path: Path) -> None:
    checked_at = datetime.now(UTC).isoformat()
    gen_id = "pub-20261210T150000Z-a1b2c3d4e5f6"
    for n in (1, 2, 3):
        (tmp_path / f"alpaca_pa{n}_live_automation_status.json").write_text(
            json.dumps(
                {
                    "account_alias": f"ALPACA_PA{n}",
                    "reconcile_status": "OK",
                    "reconcile_faults": 0,
                    "reconcile_caught_up": True,
                    "reconcile_cycle_backlog_remaining": False,
                    "reconcile_parked_fills_count": 0,
                    "inventory_parity_ok": True,
                    "inventory_parity_reason": "ok",
                    "inventory_checked_at_utc": checked_at,
                    "publication_generation_id": gen_id,
                }
            ),
            encoding="utf-8",
        )
    perf_path = tmp_path / "paper_farm_live_performance_manifest.json"
    perf_doc = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "publication_generation_id": gen_id,
        "paper_live_deployed": True,
        "paper_live_deployed_blockers": [],
        "execution_status": "SUPERVISING",
        "paper_only": True,
        "live_execution_enabled": False,
        "per_lane": {
            f"ALPACA_PA{n}": {
                "inventory_checked_at_utc": checked_at,
                "inventory_parity_ok": True,
                "inventory_parity_reason": "ok",
                "reconcile_faults": 0,
                "reconcile_parked_fills_count": 0,
                "publication_generation_id": gen_id,
            }
            for n in (1, 2, 3)
        },
    }
    perf_path.write_text(json.dumps(perf_doc), encoding="utf-8")

    # Matched pass (Python reader + shell guard).
    matched = performance.verify_matched_publication_pair(tmp_path)
    assert matched["ok"] is True
    assert matched["publication_generation_id"] == gen_id

    bash = shutil.which("bash") or "/usr/bin/bash"
    guard_cmd = (
        f'source "{ROOT / "scripts/preflight_resume.sh"}"; '
        f'check_paper_farm_reconcile_health "{tmp_path}" OPEN'
    )
    guard_pass = subprocess.run(
        [bash, "-lc", guard_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard_pass.returncode == 0, guard_pass.stdout + guard_pass.stderr

    # Mismatched refusal: mutate PA2's generation id -> both Python reader and guard refuse!
    pa2_path = tmp_path / "alpaca_pa2_live_automation_status.json"
    pa2_doc = json.loads(pa2_path.read_text(encoding="utf-8"))
    pa2_doc["publication_generation_id"] = "pub-20261210T150045Z-ffffffffffff"
    pa2_path.write_text(json.dumps(pa2_doc), encoding="utf-8")

    refused = performance.verify_matched_publication_pair(tmp_path)
    assert refused["ok"] is False
    assert refused["reason"] == "publication_generation_mismatch"
    assert "ALPACA_PA2" in refused["mismatched_lanes"]

    guard_fail = subprocess.run(
        [bash, "-lc", guard_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard_fail.returncode == 1
    assert "publication_generation_mismatch" in guard_fail.stdout


def test_observer_deferred_publication_avoids_not_checked_during_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brokers = {
        PA1: _SyntheticBroker({}, [], positions=[]),
        PA2: _SyntheticBroker({}, [], positions=[]),
        PA3: _SyntheticBroker({}, [], positions=[]),
    }
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)
    monkeypatch.setattr(runner, "reconcile_fills", lambda _lane, _data, **_kw: 0)
    monkeypatch.setattr(runner, "refresh_markouts", lambda _lane, _data: None)
    now = datetime.now(UTC)
    snap = {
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
                "account_equity_snapshots": dict.fromkeys((PA1, PA2, PA3), snap),
                "active_positions": [],
            }
        ),
        encoding="utf-8",
    )

    # Seed an earlier matched pair on disk.
    old_gen = "pub-20261210T145915Z-000000000001"
    for acct, lane in farm.lanes.items():
        lane.status_path.write_text(
            json.dumps(
                {
                    "account_alias": acct,
                    "reconcile_status": "OK",
                    "reconcile_faults": 0,
                    "reconcile_caught_up": True,
                    "reconcile_cycle_backlog_remaining": False,
                    "reconcile_parked_fills_count": 0,
                    "inventory_parity_ok": True,
                    "inventory_parity_reason": "ok",
                    "inventory_checked_at_utc": (now - timedelta(seconds=45)).isoformat(),
                    "publication_generation_id": old_gen,
                }
            ),
            encoding="utf-8",
        )

    checks: dict[str, dict[str, Any]] = {}
    deferred: dict[str, dict[str, Any]] = {}
    new_gen = "pub-20261210T150000Z-000000000002"
    runner.refresh_accounts(
        farm,
        now,
        "RTH",
        publish=True,
        data_client=SimpleNamespace(),
        prefer_execution_status=True,
        inventory_checks=checks,
        publication_generation_id=new_gen,
        deferred_status_writes=deferred,
    )
    # While scanner.scan() would be running, old matched statuses stay untouched on disk.
    for lane in farm.lanes.values():
        on_disk = json.loads(lane.status_path.read_text(encoding="utf-8"))
        assert on_disk["publication_generation_id"] == old_gen
        assert on_disk["inventory_parity_reason"] == "ok"

    # Back-to-back matched publication writes lane statuses and performance manifest under new_gen.
    perf = runner.publish_matched_observer_manifests(
        tmp_path,
        farm=farm,
        deferred_status_writes=deferred,
        inventory_checks=checks,
        publication_generation_id=new_gen,
    )
    assert perf["publication_generation_id"] == new_gen
    verdict = performance.verify_matched_publication_pair(tmp_path)
    assert verdict["ok"] is True
    assert verdict["publication_generation_id"] == new_gen


# ---------------------------------------------------------------------------
# 6. Hold records (record-only, no threshold, hold unchanged)
# ---------------------------------------------------------------------------


def test_performance_manifest_surfaces_entry_hold_positions_and_unprotected_reason(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "ENTRY_HELD",
                "generated_at_utc": now.isoformat(),
                "entry_fault": True,
                "entry_hold": {
                    "held": True,
                    "cause": "PROTECTION_GAP",
                    "since_utc": (now - timedelta(seconds=15)).isoformat(),
                    "positions": ["ALPACA_PA1:NVDA"],
                    "unprotected_reasons": {"ALPACA_PA1:NVDA": "NO_WORKING_STOP"},
                    "holds_total": 1,
                    "last_cleared_utc": None,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "entry_hold_positions": ["ALPACA_PA1:NVDA"],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "unprotected_shares_count": 10,
                        "unprotected_reason": "NO_WORKING_STOP",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    agg = performance.PaperPerformanceAggregator(tmp_path)
    manifest = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now,
    )
    assert manifest["entry_hold"]["held"] is True
    assert manifest["entry_hold"]["positions"] == ["ALPACA_PA1:NVDA"]
    assert manifest["entry_hold"]["unprotected_reason"] == "NO_WORKING_STOP"
    assert manifest["entry_hold"]["unprotected_reasons"] == {"ALPACA_PA1:NVDA": "NO_WORKING_STOP"}
    assert manifest["unprotected_reason"] == "NO_WORKING_STOP"

    # R16-P1-5: Active protection gap in coverage surfaces held=True even without worker status.
    (tmp_path / "paper_farm_execution_status.json").unlink()
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "entry_hold_positions": ["ALPACA_PA3:BB"],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA3",
                        "symbol": "BB",
                        "unprotected_shares_count": 5,
                        "unprotected_reason": "NO_WORKING_STOP",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_missing_worker = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now,
    )
    assert manifest_missing_worker["entry_hold"]["held"] is True
    assert manifest_missing_worker["entry_hold"]["cause"] == "PROTECTION_GAP"
    assert manifest_missing_worker["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
    assert manifest_missing_worker["entry_hold"]["unprotected_reason"] == "NO_WORKING_STOP"
    assert manifest_missing_worker["entry_hold_positions"] == ["ALPACA_PA3:BB"]
    assert manifest_missing_worker["unprotected_reason"] == "NO_WORKING_STOP"

    # Phase-3 P1-3: Equal timestamps or missing coverage timestamp must NOT clear PA3:BB hold.
    for cov_ts in (now.isoformat(), None):
        (tmp_path / "paper_farm_execution_status.json").write_text(
            json.dumps(
                {
                    "status": "SUPERVISING",
                    "generated_at_utc": now.isoformat(),
                    "entry_fault": False,
                    "entry_hold": {"held": False, "positions": []},
                }
            ),
            encoding="utf-8",
        )
        cov_doc: dict[str, Any] = {
            "entry_hold_positions": ["ALPACA_PA3:BB"],
            "share_protection_table": [
                {
                    "account": "ALPACA_PA3",
                    "symbol": "BB",
                    "unprotected_shares_count": 5,
                    "unprotected_reason": "NO_WORKING_STOP",
                }
            ],
        }
        if cov_ts is not None:
            cov_doc["generated_at_utc"] = cov_ts
        (tmp_path / "lossless_coverage_manifest.json").write_text(
            json.dumps(cov_doc),
            encoding="utf-8",
        )
        manifest_tied = agg.aggregate(
            accounts=(PA1, PA2, PA3),
            output_path=tmp_path / "paper_farm_live_performance_manifest.json",
            finos_output_path=tmp_path / "finos_paper_farm_performance.json",
            now_utc=now,
        )
        assert manifest_tied["entry_hold"]["held"] is True, f"failed for cov_ts={cov_ts}"
        assert manifest_tied["entry_hold"]["cause"] == "PROTECTION_GAP"
        assert manifest_tied["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
        assert manifest_tied["paper_live_deployed"] is False
        assert any("entry_hold" in b for b in manifest_tied["paper_live_deployed_blockers"])
        prom_tied = tmp_path / "metrics_tied.prom"
        _, prom_text_tied = performance.export_prometheus_metrics(
            manifest_tied, output_path=prom_tied
        )
        assert "tier0_paper_farm_live_deployed 0.0" in prom_text_tied

    # Strictly newer explicit worker clearance clears held, cause, since_utc, and positions (P2-2).
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": (now + timedelta(seconds=5)).isoformat(),
                "entry_fault": False,
                "entry_hold": {"held": False, "positions": []},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "entry_hold": {
                    "held": True,
                    "cause": "PROTECTION_GAP",
                    "since_utc": now.isoformat(),
                },
                "entry_hold_positions": ["ALPACA_PA3:BB"],
            }
        ),
        encoding="utf-8",
    )
    manifest_cleared = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now + timedelta(seconds=5),
    )
    assert manifest_cleared["entry_hold"]["held"] is False
    assert manifest_cleared["entry_hold"]["cause"] is None
    assert manifest_cleared["entry_hold"]["since_utc"] is None
    assert manifest_cleared["entry_hold"]["positions"] == []
    assert manifest_cleared["entry_hold"]["unprotected_reason"] is None

    # P2-1: Dormant closed-session resting stops are exempted while missing cover stays held.
    (tmp_path / "paper_farm_execution_status.json").unlink()
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "session": "CLOSED",
                "entry_hold_positions": ["ALPACA_PA1:SOXL"],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "SOXL",
                        "whole_shares": 66667,
                        "resting_stop_shares": 0,
                        "unprotected_shares_count": 66667,
                        "mode": "UNPROTECTED:MARKET_CLOSED",
                        "unprotected_reason": "MARKET_CLOSED",
                    },
                    {
                        "account": "ALPACA_PA3",
                        "symbol": "SNDK",
                        "whole_shares": 1,
                        "resting_stop_shares": 1,
                        "unprotected_shares_count": 1,
                        "mode": "UNPROTECTED:MARKET_CLOSED",
                        "unprotected_reason": "MARKET_CLOSED",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_closed = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now,
    )
    assert manifest_closed["entry_hold"]["held"] is True
    assert manifest_closed["entry_hold"]["positions"] == ["ALPACA_PA1:SOXL"]

    # P2-3: Malformed unprotected_shares_count fails closed cleanly without ValueError crash.
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA3",
                        "symbol": "BB",
                        "unprotected_shares_count": "unknown",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_bad_count = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now,
    )
    assert manifest_bad_count["entry_hold"]["held"] is True
    assert manifest_bad_count["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
    assert manifest_bad_count["paper_live_deployed"] is False

    # Phase-4 P1: null, omitted, or huge-int unprotected_shares_count fails closed (never 0.0).
    for bad_row in (
        {"account": "ALPACA_PA3", "symbol": "BB", "unprotected_shares_count": None},
        {"account": "ALPACA_PA3", "symbol": "BB"},
        {"account": "ALPACA_PA3", "symbol": "BB", "unprotected_shares_count": 10**400},
    ):
        (tmp_path / "lossless_coverage_manifest.json").write_text(
            json.dumps({"generated_at_utc": now.isoformat(), "share_protection_table": [bad_row]}),
            encoding="utf-8",
        )
        manifest_null_count = agg.aggregate(
            accounts=(PA1, PA2, PA3),
            output_path=tmp_path / "paper_farm_live_performance_manifest.json",
            finos_output_path=tmp_path / "finos_paper_farm_performance.json",
            now_utc=now,
        )
        assert manifest_null_count["entry_hold"]["held"] is True
        assert manifest_null_count["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
        assert manifest_null_count["paper_live_deployed"] is False

    # Phase-4 P2-1 & P2-2: preserve HALT position at equal ts; never resurrect older coverage.
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "ENTRY_HELD",
                "generated_at_utc": now.isoformat(),
                "entry_fault": True,
                "entry_hold": {
                    "held": True,
                    "cause": "HALT",
                    "positions": ["ALPACA_PA1:NVDA"],
                    "unprotected_reasons": {"ALPACA_PA1:NVDA": "TRADING_STATUS_HALTED"},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "entry_hold_positions": ["ALPACA_PA3:BB"],
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA3",
                        "symbol": "BB",
                        "unprotected_shares_count": 5,
                        "unprotected_reason": "NO_WORKING_STOP",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_equal_halt = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now,
    )
    assert manifest_equal_halt["entry_hold"]["held"] is True
    assert manifest_equal_halt["entry_hold"]["cause"] == "HALT"
    assert manifest_equal_halt["entry_hold"]["positions"] == ["ALPACA_PA1:NVDA", "ALPACA_PA3:BB"]

    # When worker HALT is strictly newer & bound to coverage without active table gaps,
    # older PA3:BB metadata is NOT resurrected.
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "inputs_hash": "hash-halt",
                "entry_hold_positions": ["ALPACA_PA3:BB"],
                "share_protection_table": [],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "ENTRY_HELD",
                "generated_at_utc": (now + timedelta(seconds=5)).isoformat(),
                "entry_fault": True,
                "lossless_coverage": {
                    "inputs_hash": "hash-halt",
                    "generated_at_utc": now.isoformat(),
                },
                "entry_hold": {
                    "held": True,
                    "cause": "HALT",
                    "positions": ["ALPACA_PA1:NVDA"],
                    "unprotected_reasons": {"ALPACA_PA1:NVDA": "TRADING_STATUS_HALTED"},
                },
            }
        ),
        encoding="utf-8",
    )
    manifest_newer_halt = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now + timedelta(seconds=5),
    )
    assert manifest_newer_halt["entry_hold"]["held"] is True
    assert manifest_newer_halt["entry_hold"]["positions"] == ["ALPACA_PA1:NVDA"]

    # Phase-4 P2-3: Dormant closed-session row reason stays invariant to table row order.
    (tmp_path / "paper_farm_execution_status.json").unlink()
    dormant_sndk = {
        "account": "ALPACA_PA3",
        "symbol": "SNDK",
        "whole_shares": 1,
        "resting_stop_shares": 1,
        "unprotected_shares_count": 1,
        "mode": "UNPROTECTED:MARKET_CLOSED",
        "unprotected_reason": "MARKET_CLOSED",
    }
    unprot_bb = {
        "account": "ALPACA_PA3",
        "symbol": "BB",
        "whole_shares": 5,
        "resting_stop_shares": 0,
        "unprotected_shares_count": 5,
        "mode": "UNPROTECTED:NO_WORKING_STOP",
        "unprotected_reason": "NO_WORKING_STOP",
    }
    for ordered_rows in ([dormant_sndk, unprot_bb], [unprot_bb, dormant_sndk]):
        (tmp_path / "lossless_coverage_manifest.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": now.isoformat(),
                    "session": "CLOSED",
                    "share_protection_table": ordered_rows,
                }
            ),
            encoding="utf-8",
        )
        m_ord = agg.aggregate(
            accounts=(PA1, PA2, PA3),
            output_path=tmp_path / "paper_farm_live_performance_manifest.json",
            finos_output_path=tmp_path / "finos_paper_farm_performance.json",
            now_utc=now,
        )
        assert m_ord["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
        assert m_ord["entry_hold"]["unprotected_reasons"] == {"ALPACA_PA3:BB": "NO_WORKING_STOP"}

    # Phase-5 P1 & P2: newer worker with {} / {"held": None} NEVER clears coverage hold;
    # min-date OverflowError timestamp (0001-01-01T00:00:00+01:00) fails closed cleanly.
    for bad_eh, cov_ts_str in (
        ({}, now.isoformat()),
        ({"held": None}, now.isoformat()),
        ({"held": False}, "0001-01-01T00:00:00+01:00"),
    ):
        (tmp_path / "paper_farm_execution_status.json").write_text(
            json.dumps(
                {
                    "status": "SUPERVISING",
                    "generated_at_utc": (now + timedelta(seconds=5)).isoformat(),
                    "entry_fault": False,
                    "entry_hold": bad_eh,
                }
            ),
            encoding="utf-8",
        )
        (tmp_path / "lossless_coverage_manifest.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": cov_ts_str,
                    "share_protection_table": [unprot_bb],
                }
            ),
            encoding="utf-8",
        )
        m_p5 = agg.aggregate(
            accounts=(PA1, PA2, PA3),
            output_path=tmp_path / "paper_farm_live_performance_manifest.json",
            finos_output_path=tmp_path / "finos_paper_farm_performance.json",
            now_utc=now + timedelta(seconds=5),
        )
        assert m_p5["entry_hold"]["held"] is True
        assert m_p5["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
        assert m_p5["paper_live_deployed"] is False
        _, prom_p5 = performance.export_prometheus_metrics(m_p5)
        assert "tier0_paper_farm_live_deployed 0.0" in prom_p5

    # Phase-12 P1-1 & P2-1: bound clear worker never erases share_protection_table gap;
    # unbound/future/stale worker never clears metadata; malformed table/row/positions fail closed.
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "generated_at_utc": (now + timedelta(seconds=5)).isoformat(),
                "entry_fault": False,
                "lossless_coverage": {
                    "inputs_hash": "gen-keep",
                    "generated_at_utc": now.isoformat(),
                },
                "entry_hold": {"held": False, "positions": []},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": now.isoformat(),
                "inputs_hash": "gen-keep",
                "share_protection_table": [unprot_bb],
            }
        ),
        encoding="utf-8",
    )
    m_keep_table = agg.aggregate(
        accounts=(PA1, PA2, PA3),
        output_path=tmp_path / "paper_farm_live_performance_manifest.json",
        finos_output_path=tmp_path / "finos_paper_farm_performance.json",
        now_utc=now + timedelta(seconds=5),
    )
    assert m_keep_table["entry_hold"]["held"] is True
    assert m_keep_table["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]
    assert m_keep_table["paper_live_deployed"] is False

    for bad_w_ts, bad_w_hash in (
        ((now + timedelta(seconds=5)).isoformat(), "gen-mismatch"),
        ((now + timedelta(seconds=30)).isoformat(), "gen-meta"),
        ((now - timedelta(seconds=200)).isoformat(), "gen-meta"),
    ):
        (tmp_path / "paper_farm_execution_status.json").write_text(
            json.dumps(
                {
                    "status": "SUPERVISING",
                    "generated_at_utc": bad_w_ts,
                    "entry_fault": False,
                    "lossless_coverage": {"inputs_hash": bad_w_hash},
                    "entry_hold": {"held": False, "positions": []},
                }
            ),
            encoding="utf-8",
        )
        (tmp_path / "lossless_coverage_manifest.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": (now - timedelta(seconds=250)).isoformat(),
                    "inputs_hash": "gen-meta",
                    "entry_hold_positions": ["ALPACA_PA3:BB"],
                    "share_protection_table": [],
                }
            ),
            encoding="utf-8",
        )
        m_unbound = agg.aggregate(
            accounts=(PA1, PA2, PA3),
            output_path=tmp_path / "paper_farm_live_performance_manifest.json",
            finos_output_path=tmp_path / "finos_paper_farm_performance.json",
            now_utc=now + timedelta(seconds=5),
        )
        assert m_unbound["entry_hold"]["held"] is True
        assert m_unbound["entry_hold"]["positions"] == ["ALPACA_PA3:BB"]

    for bad_cov_payload in (
        {"generated_at_utc": now.isoformat(), "share_protection_table": "not-a-list"},
        {"generated_at_utc": now.isoformat(), "share_protection_table": ["bad-row"]},
        {"generated_at_utc": now.isoformat(), "entry_hold_positions": "not-a-list"},
    ):
        (tmp_path / "paper_farm_execution_status.json").unlink(missing_ok=True)
        (tmp_path / "lossless_coverage_manifest.json").write_text(
            json.dumps(bad_cov_payload),
            encoding="utf-8",
        )
        m_bad_shape = agg.aggregate(
            accounts=(PA1, PA2, PA3),
            output_path=tmp_path / "paper_farm_live_performance_manifest.json",
            finos_output_path=tmp_path / "finos_paper_farm_performance.json",
            now_utc=now,
        )
        assert m_bad_shape["entry_hold"]["held"] is True
        assert m_bad_shape["paper_live_deployed"] is False


def test_entry_hold_recorder_writes_one_record_per_hold(tmp_path: Path) -> None:
    record_path = tmp_path / "entry_hold_records.jsonl"
    rec = execution.EntryHoldRecorder(record_path)
    t_start = T0
    t_end = T0 + timedelta(seconds=12)

    rec.on_hold_active(
        now_utc=t_start,
        cause="PROTECTION_GAP",
        positions=["ALPACA_PA1:NVDA"],
        held_lanes=[PA1, PA2, PA3],
        unprotected_reasons={"ALPACA_PA1:NVDA": "NO_WORKING_STOP"},
    )
    rec.record_skip(candidate=True, pending_reverse=False)
    rec.record_skip(candidate=True, pending_reverse=False)
    rec.record_skip(candidate=False, pending_reverse=True)
    # Adding a second position during the same hold merges into the same episode.
    rec.on_hold_active(
        now_utc=t_start + timedelta(seconds=4),
        cause="PROTECTION_GAP",
        positions=["ALPACA_PA1:NVDA", "ALPACA_PA3:AMD"],
        held_lanes=[PA1, PA2, PA3],
        unprotected_reasons={
            "ALPACA_PA1:NVDA": "NO_WORKING_STOP",
            "ALPACA_PA3:AMD": "GUARD_MISSING",
        },
    )
    assert not record_path.exists()

    written = rec.on_hold_cleared(now_utc=t_end)
    assert written is not None
    lines = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    row = lines[0]
    assert row["start_utc"] == t_start.isoformat()
    assert row["end_utc"] == t_end.isoformat()
    assert row["cause"] == "PROTECTION_GAP"
    assert row["positions"] == ["ALPACA_PA1:NVDA", "ALPACA_PA3:AMD"]
    assert row["source_lanes"] == [PA1, PA3]
    assert row["held_lanes"] == [PA1, PA2, PA3]
    assert row["skipped_candidates_count"] == 2
    assert row["skipped_pending_reverses_count"] == 1
    assert row["unprotected_reasons"] == {
        "ALPACA_PA1:NVDA": "NO_WORKING_STOP",
        "ALPACA_PA3:AMD": "GUARD_MISSING",
    }
    # Clearing again when not held writes nothing.
    assert rec.on_hold_cleared(now_utc=t_end + timedelta(seconds=5)) is None
    assert len(record_path.read_text(encoding="utf-8").splitlines()) == 1


# ---------------------------------------------------------------------------
# 7. Backfill command (synthetic fixtures only, defaults dry-run)
# ---------------------------------------------------------------------------


def test_backfill_since_anchor_defaults_dry_run_and_reconciles_synthetic_fixture(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    parent_cid = "noesis-bf-entry-1"
    adopted_cid = "adopted-ALPACA_PA1-EXT-99990001"
    pyr_cid = f"noesis-pyr-{PARENT_UUID}-11223344"
    exit_pyr_cid = f"exit-pyr-{PARENT_UUID}-55667788"
    old_frac_cid = "exit-frac-nvda-1765378800000"
    adopted_exit_cid = f"stop-{adopted_cid}-99aabbcc"
    foreign_cid = "unknown-ext-01"

    orders = {
        PARENT_UUID: _order(PARENT_UUID, parent_cid, symbol="NVDA", side="buy", qty="10.5", at=T0),
        PYR_ADD_UUID: _order(
            PYR_ADD_UUID, pyr_cid, symbol="NVDA", side="buy", qty="5", at=T0 + timedelta(seconds=10)
        ),
        EXIT_PYR_UUID: _order(
            EXIT_PYR_UUID,
            exit_pyr_cid,
            symbol="NVDA",
            side="sell",
            qty="5",
            at=T0 + timedelta(seconds=20),
        ),
        OLD_EXIT_FRAC_UUID: _order(
            OLD_EXIT_FRAC_UUID,
            old_frac_cid,
            symbol="NVDA",
            side="sell",
            qty="0.5",
            at=T0 + timedelta(seconds=30),
        ),
        ADOPTED_EXIT_UUID: _order(
            ADOPTED_EXIT_UUID,
            adopted_exit_cid,
            symbol="EXT",
            side="sell",
            qty="4",
            at=T0 + timedelta(seconds=40),
            stop_price="30.00",
        ),
        FOREIGN_UUID: _order(
            FOREIGN_UUID,
            foreign_cid,
            symbol="FOO",
            side="buy",
            qty="2",
            at=T0 + timedelta(seconds=50),
        ),
    }
    fills = [
        _fill(
            "bf-1-entry", PARENT_UUID, symbol="NVDA", side="buy", qty="10.5", price="100.00", at=T0
        ),
        _fill(
            "bf-2-pyr",
            PYR_ADD_UUID,
            symbol="NVDA",
            side="buy",
            qty="5",
            price="101.00",
            at=T0 + timedelta(seconds=10),
        ),
        _fill(
            "bf-3-exit-pyr",
            EXIT_PYR_UUID,
            symbol="NVDA",
            side="sell",
            qty="5",
            price="102.00",
            at=T0 + timedelta(seconds=20),
        ),
        _fill(
            "bf-4-old-frac",
            OLD_EXIT_FRAC_UUID,
            symbol="NVDA",
            side="sell",
            qty="0.5",
            price="102.10",
            at=T0 + timedelta(seconds=30),
        ),
        _fill(
            "bf-5-adopted-exit",
            ADOPTED_EXIT_UUID,
            symbol="EXT",
            side="sell",
            qty="4",
            price="29.90",
            at=T0 + timedelta(seconds=40),
        ),
        _fill(
            "bf-6-foreign",
            FOREIGN_UUID,
            symbol="FOO",
            side="buy",
            qty="2",
            price="15.00",
            at=T0 + timedelta(seconds=50),
        ),
    ]
    # Broker holds 10 NVDA (10.5 + 5 - 5 - 0.5 = 10); EXT is flat; FOO is parked and absent.
    # Keep FOO absent so apart from parked/residuals NVDA matches 10 == 10.
    broker = _SyntheticBroker(
        orders,
        fills,
        positions=[SimpleNamespace(symbol="NVDA", qty="10", side=SimpleNamespace(value="long"))],
    )
    lane = _lane(tmp_path, broker, PA1)
    _seed_decisions(
        lane.duckdb_path,
        [
            (parent_cid, "NVDA", "LONG", "PAPER_MODE1_EARLY_MOMENTUM"),
            (adopted_cid, "EXT", "LONG", "ADOPTED_EXTERNAL_POSITION"),
        ],
    )
    # Pre-seed only the initial entry fill (simulating skipped pyr/exit/frac fills behind cursor).
    paper_farm.persist_tca_record_duckdb(
        lane.duckdb_path,
        paper_farm.compute_tca_record(
            account=PA1,
            lane_id="L1_ORB_BURST",
            broker_order_id=PARENT_UUID,
            execution_id="bf-1-entry",
            symbol="NVDA",
            side="BUY",
            order_qty=Decimal("10.5"),
            filled_qty=Decimal("10.5"),
            decision_price=Decimal("100.00"),
            arrival_price=Decimal("100.00"),
            fill_price=Decimal("100.00"),
            ts_utc=T0.isoformat(),
        ),
    )

    receipt_path = tmp_path / "backfill_receipt.json"
    # 1) Default call MUST be dry_run=True and mutate nothing.
    with caplog.at_level("WARNING"):
        dry = runner.backfill_lane_fills_since_anchor(
            lane,
            _SyntheticQuotes(102.0),
            manifest_dir=tmp_path,
            audit_ref="ITEM-1027-SYN",
            anchor_utc=ANCHOR_UTC,
            receipt_path=receipt_path,
        )
    assert dry["dry_run"] is True
    assert receipt_path.is_file()
    assert "ALPACA_PA1 unclaimed_fill outside strategy ledger" in caplog.text
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills") == [(1,)]
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_parked_fills") == [(0,)]
    assert len(dry["rows"]) == 6
    for row in dry["rows"]:
        assert {"lane", "execution_id", "client_id_prefix", "write_time_utc"} <= set(row)
        assert row["lane"] == PA1
        assert row["write_time_utc"] is None
    recon = dry["reconciliation"]
    assert recon["all_executions_accounted"] is True
    assert recon["unaccounted_execution_ids"] == []
    assert set(recon["in_ledger_execution_ids"]) == {
        "bf-1-entry",
        "bf-2-pyr",
        "bf-3-exit-pyr",
        "bf-4-old-frac",
    }
    assert recon["parked_execution_ids"] == ["bf-6-foreign"]
    assert recon["named_residual_execution_ids"] == ["bf-5-adopted-exit"]
    assert recon["net_share_agreement_apart_from_residuals"]["agrees"] is True

    # 2) Explicit dry_run=False writes the missing fills & parks unrecognized fill, idempotently.
    applied = runner.backfill_lane_fills_since_anchor(
        lane,
        _SyntheticQuotes(102.0),
        manifest_dir=tmp_path,
        audit_ref="ITEM-1027-SYN",
        anchor_utc=ANCHOR_UTC,
        dry_run=False,
        receipt_path=receipt_path,
    )
    assert applied["dry_run"] is False
    written_by_id = {r["execution_id"]: r for r in applied["rows"]}
    assert written_by_id["bf-2-pyr"]["write_time_utc"] is not None
    assert written_by_id["bf-3-exit-pyr"]["write_time_utc"] is not None
    assert written_by_id["bf-4-old-frac"]["write_time_utc"] is not None
    assert written_by_id["bf-6-foreign"]["client_id_prefix"] == "unknown-"
    assert _sql(lane.duckdb_path, "SELECT COUNT(*) FROM paper_tca_fills") == [(5,)]
    assert _sql(
        lane.duckdb_path, "SELECT execution_id, reason, resolved_at_utc FROM paper_parked_fills"
    ) == [("bf-6-foreign", paper_farm.UNRECOGNIZED_FILL_PARK_REASON, None)]
    assert applied["reconciliation"]["net_share_agreement_apart_from_residuals"]["agrees"] is True
