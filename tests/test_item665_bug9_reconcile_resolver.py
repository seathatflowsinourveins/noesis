"""Item 665 Bug 9: broker-backed parked-fill adjudicator, backfill, liveness and paper hardening.

Every test here drives real runtime behavior (DuckDB, ``AlpacaPaperLane``, the observe-cycle
flock, the aggregator and the Prometheus/OTel exporters) with offline broker stubs only.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
import requests
from alpaca.trading.enums import OrderGroupRole
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_quality_confidence_auto_leverage import (
    AS_OF_DATE,
    AS_OF_NS,
    _make_asset,
    _mrna_profiles,
    _slgl_profiles,
)

from tier0_sota import conviction as conv
from tier0_sota.live import paper_farm, performance, runner

LANE = "ALPACA_PA1"
AUDIT = "AUDIT-665-R2"
ACCOUNT_ID = "4c1f2a9e-0000-4000-8000-000000000665"
NOW = datetime(2026, 12, 8, 15, 30, tzinfo=UTC)  # 10:30 ET (RTH)


# ---------------------------------------------------------------------------
# Offline broker stub and seeding helpers
# ---------------------------------------------------------------------------


def _http_error(status: int) -> requests.exceptions.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    resp.url = "https://paper-api.alpaca.markets/v2/orders"
    resp._content = json.dumps({"code": status * 100_000, "message": f"http {status}"}).encode()
    resp.headers["Content-Type"] = "application/json"
    return requests.exceptions.HTTPError(f"{status} Error", response=resp)


def _order(
    oid: str,
    cid: str,
    *,
    symbol: str = "NVDA",
    side: str = "buy",
    replaces: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=oid,
        client_order_id=cid,
        symbol=symbol,
        side=SimpleNamespace(value=side),
        replaces=replaces,
        stop_price=None,
        legs=None,
        submitted_at=NOW - timedelta(seconds=5),
        filled_at=NOW,
    )


def _fill(
    eid: str,
    oid: str,
    *,
    symbol: str = "NVDA",
    side: str = "buy",
    tx: datetime = NOW,
    price: str = "120.00",
) -> dict[str, Any]:
    return {
        "id": eid,
        "order_id": oid,
        "symbol": symbol,
        "side": side,
        "qty": "1",
        "cum_qty": "1",
        "price": price,
        "transaction_time": tx.isoformat(),
    }


class _Broker:
    """Records every broker call; 404/5xx/401 are injected per order id."""

    def __init__(
        self,
        orders: dict[str, SimpleNamespace],
        fills: list[dict[str, Any]],
        errors: dict[str, BaseException] | None = None,
    ) -> None:
        self.orders = orders
        self.fills = fills
        self.errors = errors or {}
        self.calls: list[tuple[str, str]] = []
        self.params: list[dict[str, Any]] = []
        self.account_id = ACCOUNT_ID

    def get_account(self) -> SimpleNamespace:
        self.calls.append(("get_account", ""))
        return SimpleNamespace(id=self.account_id)

    def get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("get", path))
        self.params.append(dict(params))
        if path in self.errors:
            raise self.errors[path]
        return [dict(f) for f in self.fills]

    def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
        self.calls.append(("get_order_by_id", oid))
        if oid in self.errors:
            raise self.errors[oid]
        if oid not in self.orders:
            raise _http_error(404)
        return self.orders[oid]

    def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
        self.calls.append(("get_order_by_client_id", cid))
        if cid in self.errors:
            raise self.errors[cid]
        for order in self.orders.values():
            if getattr(order, "client_order_id", None) == cid:
                return order
        raise _http_error(404)


def _seed_ledger_identity(db: Path, account_id: str = ACCOUNT_ID) -> None:
    con = duckdb.connect(str(db))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS paper_daily_fuse "
            "(day DATE PRIMARY KEY, account_id UUID, tripped BOOLEAN)"
        )
        con.execute(
            "INSERT OR REPLACE INTO paper_daily_fuse VALUES (?, ?, FALSE)",
            [NOW.date(), account_id],
        )
    finally:
        con.close()


def _lane(tmp_path: Path, broker: Any, *, ledger: bool = True) -> paper_farm.AlpacaPaperLane:
    lane = paper_farm.AlpacaPaperLane(
        account=LANE,
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )
    if ledger:
        _seed_ledger_identity(lane.duckdb_path)
    return lane


_DECISION = (
    "NVDA",
    "LONG",
    120.0,
    120.0,
    "RTH",
    "TREND_ALIGNED_LONG",
    0.0,
    119.0,
    NOW - timedelta(minutes=25),
)


def _seed_decisions(db: Path, cids: list[str]) -> None:
    con = duckdb.connect(str(db))
    try:
        paper_farm.ensure_tca_table(con)
        con.execute(
            "CREATE TABLE IF NOT EXISTS paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "decided_at TIMESTAMPTZ)"
        )
        for cid in cids:
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [cid, *_DECISION],
            )
    finally:
        con.close()


def _seed_parked(db: Path, rows: list[tuple[str, str, datetime]]) -> None:
    con = duckdb.connect(str(db))
    try:
        paper_farm.ensure_parked_fills_table(con)
        for eid, oid, tx in rows:
            con.execute(
                "INSERT INTO paper_parked_fills (lane, execution_id, order_id, tx_time, reason, "
                "parked_at_utc) VALUES (?, ?, ?, ?, 'unattributed', ?)",
                [LANE, eid, oid, tx.isoformat(), "2026-12-08T16:00:00+00:00"],
            )
    finally:
        con.close()


def _parked(db: Path) -> dict[str, tuple[Any, ...]]:
    con = duckdb.connect(str(db))
    try:
        return {
            str(r[0]): (r[1], r[2], r[3])
            for r in con.execute(
                "SELECT execution_id, resolved_at_utc, resolution_reason, resolution_audit_ref "
                "FROM paper_parked_fills ORDER BY execution_id"
            ).fetchall()
        }
    finally:
        con.close()


def _tca_exec_ids(db: Path) -> list[str]:
    con = duckdb.connect(str(db))
    try:
        return [
            str(r[0])
            for r in con.execute(
                "SELECT execution_id FROM paper_tca_fills ORDER BY execution_id"
            ).fetchall()
        ]
    finally:
        con.close()


def _adjudicate(lane: paper_farm.AlpacaPaperLane, tmp_path: Path, **kw: Any) -> dict[str, Any]:
    kw.setdefault("now_utc", NOW + timedelta(hours=1))
    return runner.adjudicate_parked_fills(
        lane, None, manifest_dir=tmp_path, audit_ref=AUDIT, lock_attempts=1, **kw
    )


# ---------------------------------------------------------------------------
# P0: adjudicator routing, one runtime test per branch
# ---------------------------------------------------------------------------


def test_adjudicator_owned_fill_recorded_idempotently(tmp_path: Path) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["owned_recorded"] == 1
    assert out["unresolved_parked_fills_remaining"] == 0
    stamped = _parked(lane.duckdb_path)["ex-own"]
    assert stamped[0] is not None and stamped[1:] == ("owned_recorded", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-own"]

    # Re-run against an un-stamped row: record_broker_fill stays idempotent (one TCA row).
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("UPDATE paper_parked_fills SET resolved_at_utc = NULL, resolution_reason = NULL")
    con.close()
    again = _adjudicate(lane, tmp_path)
    assert again["owned_already_recorded"] == 1 and again["owned_recorded"] == 0
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-own"]
    assert _parked(lane.duckdb_path)["ex-own"][1] == "owned_already_recorded"


def test_adjudicator_proven_unowned_never_writes_tca_and_is_exported(tmp_path: Path) -> None:
    # The decision set holds NVDA only, so exit_context proves no AMD parent (returns None).
    broker = _Broker(
        {"ord-amd": _order("ord-amd", "foreign-cid", symbol="AMD", side="sell")},
        [_fill("ex-amd", "ord-amd", symbol="AMD", side="sell")],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-amd", "ord-amd", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["adjudicated_unowned"] == 1
    assert _parked(lane.duckdb_path)["ex-amd"][1:] == ("adjudicated_unowned", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == []

    # Status payload (observer path).
    lane.write_status(equity=100000.0, observation=True)
    status = json.loads(lane.status_path.read_text("utf-8"))
    assert status["adjudicated_unowned_fills_count"] == 1
    assert status["non_tca_resolved_parked_fills_count"] == 1

    # Aggregator (DuckDB-backed), Prometheus and OTel.
    manifest = performance.PaperPerformanceAggregator(tmp_path).aggregate(accounts=(LANE,))
    row = manifest["per_lane"][LANE]
    assert row["adjudicated_unowned_fills_count"] == 1
    assert row["non_tca_resolved_parked_fills_count"] == 1
    assert manifest["summary"]["adjudicated_unowned_fills_total"] == 1
    _, prom = performance.export_prometheus_metrics(manifest)
    assert f'tier0_paper_farm_adjudicated_unowned_fills{{account="{LANE}"' in prom
    assert "tier0_paper_farm_adjudicated_unowned_fills_total 1.0" in prom
    assert "tier0_paper_farm_non_tca_resolved_parked_fills_total 1.0" in prom

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    try:
        performance.record_otel_metrics(manifest, meter_provider=provider, host_telemetry={})
        data = reader.get_metrics_data()
    finally:
        provider.shutdown()
    assert data is not None
    points: dict[str, list[float]] = {}
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                for dp in metric.data.data_points:
                    if isinstance(dp, NumberDataPoint):
                        points.setdefault(metric.name, []).append(float(dp.value))
    assert points["tier0.paper_farm.adjudicated_unowned_fills"] == [1.0]
    assert points["tier0.paper_farm.adjudicated_unowned_fills_total"] == [1.0]


def test_adjudicator_replaces_ancestor_404_stays_parked(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-rep": _order("ord-rep", "stop-repl", side="sell", replaces="ord-gone")},
        [_fill("ex-rep", "ord-rep", side="sell")],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-rep", "ord-rep", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["replaces_ancestor_404"] == 1 and out["adjudicated_unowned"] == 0
    row = out["outcomes"][0]
    assert row["detail"] == "ord-gone"
    # A missing ancestor never disproves ownership: the row is NOT resolved.
    assert row["resolved"] is False and row["would_resolve"] is False
    assert out["rows_would_resolve"] == 0 and out["unresolved_parked_fills_remaining"] == 1
    assert _parked(lane.duckdb_path)["ex-rep"] == (None, None, None)  # resolved_at_utc IS NULL
    assert _tca_exec_ids(lane.duckdb_path) == []
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as con:
        counts = paper_farm.count_non_tca_resolved_parked_fills(con, LANE)
    assert counts == {
        "adjudicated_unowned": 0,
        "replaces_ancestor_404": 0,
        "order_not_found_404": 0,
    }


def test_adjudicator_direct_order_404_stays_parked(tmp_path: Path) -> None:
    broker = _Broker({}, [_fill("ex-404", "ord-purged")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-404", "ord-purged", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["left_parked_order_404"] == 1
    assert out["outcomes"][0]["resolved"] is False
    assert _parked(lane.duckdb_path)["ex-404"] == (None, None, None)  # resolved_at_utc IS NULL
    assert out["unresolved_parked_fills_remaining"] == 1
    assert _tca_exec_ids(lane.duckdb_path) == []
    # The FILL activity is re-fetched before the order lookup.
    lookups = [c for c in broker.calls if c[0] != "get_account"]
    assert lookups == [("get", "/account/activities/FILL"), ("get_order_by_id", "ord-purged")]


def test_adjudicator_owned_path_value_error_leaves_row_parked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) live-path sanity check: a SELL order against a LONG entry decision disagrees.
    broker = _Broker(
        {
            "ord-bad": _order("ord-bad", "cid-own", side="sell"),
            "ord-exit": _order("ord-exit", "stop-x", side="sell"),
        },
        [_fill("ex-bad", "ord-bad", side="sell"), _fill("ex-exit", "ord-exit", side="sell")],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-bad", "ord-bad", NOW), ("ex-exit", "ord-exit", NOW)])

    # (b) owned exit whose causal quote/stop is missing raises inside exit_context.
    def _missing_quote(*_a: Any, **_k: Any) -> Any:
        raise ValueError("Missing causal quote for exit stop")

    monkeypatch.setattr(runner, "exit_context", _missing_quote)
    out = _adjudicate(lane, tmp_path)
    assert out["left_parked_value_error"] == 2
    assert all(r[0] is None and r[1] is None for r in _parked(lane.duckdb_path).values())
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize(
    ("sentinel", "outcome"),
    [
        (runner._ExitContextDeferred(), "left_parked_budget_or_deadline"),
        (runner._ExitContextCapped(), "left_parked_deferred"),
        (runner._ExitContextReplacesChainLimited(hops=16), "left_parked_deferred"),
    ],
)
def test_adjudicator_deferred_and_capped_leave_row_parked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sentinel: Any, outcome: str
) -> None:
    broker = _Broker(
        {"ord-x": _order("ord-x", "stop-x", side="sell")}, [_fill("ex-x", "ord-x", side="sell")]
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-x", "ord-x", NOW)])
    monkeypatch.setattr(runner, "exit_context", lambda *_a, **_k: sentinel)

    out = _adjudicate(lane, tmp_path)
    assert out[outcome] == 1
    assert _parked(lane.duckdb_path)["ex-x"] == (None, None, None)


def test_adjudicator_missing_fill_and_transient_leave_parked_auth_raises(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-nofill": _order("ord-nofill", "cid-own")},
        [_fill("ex-503", "ord-503", tx=NOW + timedelta(seconds=1))],
        errors={"ord-503": _http_error(503)},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(
        lane.duckdb_path,
        [("ex-nofill", "ord-nofill", NOW), ("ex-503", "ord-503", NOW + timedelta(seconds=1))],
    )
    out = _adjudicate(lane, tmp_path)
    assert out["left_parked_deferred"] == 1 and out["left_parked_transient"] == 1
    assert all(r[0] is None for r in _parked(lane.duckdb_path).values())

    broker.errors = {"ord-503": _http_error(401)}
    with pytest.raises(requests.exceptions.HTTPError):
        _adjudicate(lane, tmp_path)
    assert all(r[0] is None for r in _parked(lane.duckdb_path).values())


def test_adjudicator_budget_and_deadline_leave_rows_parked(tmp_path: Path) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])

    out = _adjudicate(lane, tmp_path, max_lookups=1)
    assert out["left_parked_budget_or_deadline"] == 1
    out = _adjudicate(lane, tmp_path, deadline_mono=time.monotonic() - 1.0)
    assert out["left_parked_budget_or_deadline"] == 1
    out = _adjudicate(lane, tmp_path, max_rows=0)
    assert out["rows_loaded"] == 0
    assert [c for c in broker.calls if c[0] != "get_account"] == []
    assert _parked(lane.duckdb_path)["ex-own"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


def test_adjudicator_honors_observe_cycle_lock(tmp_path: Path) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])

    with (
        runner._observe_cycle_lock(tmp_path / ".paper_farm_observe_cycle.lock"),
        pytest.raises(BlockingIOError),
    ):
        _adjudicate(lane, tmp_path)
    assert broker.calls == []
    assert _parked(lane.duckdb_path)["ex-own"][0] is None

    assert _adjudicate(lane, tmp_path)["owned_recorded"] == 1


def test_adjudicator_refuses_non_paper_lane_and_empty_audit_ref(tmp_path: Path) -> None:
    lane = _lane(tmp_path, _Broker({}, []))
    with pytest.raises(ValueError, match="audit_ref"):
        runner.adjudicate_parked_fills(lane, None, manifest_dir=tmp_path, audit_ref="  ")
    fake: Any = SimpleNamespace(account="ALPACA_LIVE1", environment="LIVE")
    with pytest.raises(PermissionError):
        runner.adjudicate_parked_fills(fake, None, manifest_dir=tmp_path, audit_ref=AUDIT)


# ---------------------------------------------------------------------------
# P1-7: 13-order backfill never moves the live cursor
# ---------------------------------------------------------------------------


def test_backfill_13_orders_skips_recorded_parks_and_adjudicates(tmp_path: Path) -> None:
    orders: dict[str, SimpleNamespace] = {}
    fills: list[dict[str, Any]] = []
    owned_cids: list[str] = []
    for i in range(13):
        oid, tx = f"ord-{i:02d}", NOW + timedelta(seconds=i)
        if i < 8:  # 0-1 already recorded, 2-7 owned entries
            owned_cids.append(f"cid-{i:02d}")
            orders[oid] = _order(oid, f"cid-{i:02d}")
            fills.append(_fill(f"ex-{i:02d}", oid, tx=tx))
        else:  # 8-12 unowned (no AMD decision)
            orders[oid] = _order(oid, f"foreign-{i:02d}", symbol="AMD", side="sell")
            fills.append(_fill(f"ex-{i:02d}", oid, symbol="AMD", side="sell", tx=tx))
    fills.append(_fill("ex-other", "ord-other", tx=NOW))  # filtered out by order_ids
    broker = _Broker(orders, fills)
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, owned_cids)
    for i in range(2):
        lane.record_broker_fill(
            execution_id=f"ex-{i:02d}",
            broker_order_id=f"ord-{i:02d}",
            symbol="NVDA",
            side="LONG",
            order_qty=Decimal(1),
            filled_qty=Decimal(1),
            decision_price=Decimal("120"),
            arrival_price=Decimal("120"),
            fill_price=Decimal("120"),
            ts_utc=NOW.isoformat(),
            trade_date=date(2026, 12, 8),
        )
    cursor_row = ("ALPACA_PA1", "20261209100000::tok-live", "2026-12-09T10:00:00+00:00")
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute(
        "CREATE TABLE paper_activity_cursor (account VARCHAR PRIMARY KEY, page_token VARCHAR, "
        "updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR, "
        "last_caught_up_utc VARCHAR)"
    )
    con.execute(
        "INSERT INTO paper_activity_cursor VALUES (?, ?, ?, ?, NULL, NULL)",
        [*cursor_row, cursor_row[2]],
    )
    before = con.execute("SELECT * FROM paper_activity_cursor").fetchall()
    con.close()

    out = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        window_start="2026-12-08T14:00:00Z",
        window_end="2026-12-08T17:00:00Z",
        order_ids=[f"ord-{i:02d}" for i in range(13)] + ["ord-missing"],
        now_utc=NOW + timedelta(hours=2),
        lock_attempts=1,
    )
    assert out["backfill_fills_seen"] == 13
    assert out["backfill_already_recorded"] == 2
    assert out["backfill_parked_or_pending"] == 11
    assert out["owned_recorded"] == 6
    assert out["adjudicated_unowned"] == 5
    assert out["backfill_order_ids_not_seen"] == ["ord-missing"]
    parked = _parked(lane.duckdb_path)
    assert sorted(parked) == [f"ex-{i:02d}" for i in range(2, 13)]
    assert all(r[0] is not None for r in parked.values())
    assert _tca_exec_ids(lane.duckdb_path) == [f"ex-{i:02d}" for i in range(8)]

    con = duckdb.connect(str(lane.duckdb_path))
    after = con.execute("SELECT * FROM paper_activity_cursor").fetchall()
    con.close()
    assert after == before  # live cursor never moved (backward or forward)

    # Idempotent rerun: nothing new parked, nothing re-recorded.
    rerun = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        window_start="2026-12-08T14:00:00Z",
        window_end="2026-12-08T17:00:00Z",
        order_ids=[f"ord-{i:02d}" for i in range(13)],
        lock_attempts=1,
    )
    assert rerun["backfill_already_recorded"] == 8
    assert rerun["backfill_parked_or_pending"] == 5  # park is idempotent on (lane, execution_id)
    assert rerun["rows_loaded"] == 0  # unowned rows are already resolved: none re-adjudicated
    assert len(_parked(lane.duckdb_path)) == 11
    assert _tca_exec_ids(lane.duckdb_path) == [f"ex-{i:02d}" for i in range(8)]


def test_backfill_window_fails_closed(tmp_path: Path) -> None:
    lane = _lane(tmp_path, _Broker({}, []))
    kw: dict[str, Any] = {"manifest_dir": tmp_path, "audit_ref": AUDIT}
    kw["order_ids"] = ["ord-1"]
    with pytest.raises(ValueError):
        runner.backfill_skipped_fills(
            lane, None, window_start="2026-12-08T00:00:00", window_end="2026-12-08T01:00:00Z", **kw
        )
    with pytest.raises(ValueError):
        runner.backfill_skipped_fills(
            lane, None, window_start="2026-12-08T00:00:00Z", window_end="2026-12-09T01:00:00Z", **kw
        )
    with pytest.raises(ValueError, match="both"):
        runner.backfill_skipped_fills(lane, None, window_start="2026-12-08T00:00:00Z", **kw)
    del kw["order_ids"]
    with pytest.raises(ValueError):
        runner.backfill_skipped_fills(
            lane,
            None,
            window_start="2026-12-08T00:00:00Z",
            window_end="2026-12-08T01:00:00Z",
            order_ids=["  "],
            **kw,
        )


@pytest.mark.parametrize(
    ("argv", "exc"),
    [
        (["--resolve-parked-fills", "LIVE_X", "--audit-ref", AUDIT], PermissionError),
        (["--resolve-parked-fills", LANE], ValueError),
        (
            ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--backfill-window-start", "x"],
            ValueError,
        ),
        (
            ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--backfill-order-ids", " , "],
            ValueError,
        ),
        (
            [
                "--resolve-parked-fills",
                LANE,
                "--audit-ref",
                AUDIT,
                "--backfill-window-start",
                "2026-12-08T14:00:00Z",
                "--backfill-window-end",
                "2026-12-08T17:00:00Z",
            ],
            ValueError,
        ),
        (["--resolve-parked-fills", "", "--audit-ref", AUDIT], ValueError),
        (["--resolve-parked-fills", "   ", "--audit-ref", AUDIT], ValueError),
        (
            ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--deadline-secs", "121"],
            ValueError,
        ),
        (
            ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--deadline-secs", "0"],
            ValueError,
        ),
        (
            ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--deadline-secs", "nan"],
            ValueError,
        ),
        (["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--offset", "-1"], ValueError),
        (
            [
                "--resolve-parked-fills",
                LANE,
                "--audit-ref",
                AUDIT,
                "--offset",
                "1",
                "--backfill-order-ids",
                "ord-1",
            ],
            ValueError,
        ),
    ],
)
def test_resolver_cli_fails_closed_before_any_broker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], exc: type[Exception]
) -> None:
    def _no_broker(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("broker lane must not be built")

    monkeypatch.setattr(runner, "_build_paper_adjudication_lane", _no_broker)
    monkeypatch.setattr("sys.argv", ["runner", "--manifest-dir", str(tmp_path), *argv])
    with pytest.raises(exc):
        runner.main()


# ---------------------------------------------------------------------------
# P2-1: caught-up liveness stamping in reconcile_fills
# ---------------------------------------------------------------------------


def _cursor(db: Path) -> tuple[Any, ...] | None:
    con = duckdb.connect(str(db))
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        if "paper_activity_cursor" not in tables:
            return None
        return con.execute(
            "SELECT last_caught_up_utc, last_reconcile_ok_utc FROM paper_activity_cursor "
            "WHERE account = ?",
            [LANE],
        ).fetchone()
    finally:
        con.close()


def test_reconcile_empty_decisions_never_stamps_caught_up(tmp_path: Path) -> None:
    broker = _Broker({}, [])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, [])
    assert runner.reconcile_fills(lane) == 0
    assert broker.calls == []
    row = _cursor(lane.duckdb_path)
    assert row is not None and row[0] is None and row[1] is not None


def test_reconcile_empty_broker_page_stamps_caught_up_not_clean(tmp_path: Path) -> None:
    broker = _Broker({}, [])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-old", "ord-old", NOW - timedelta(days=3))])
    assert runner.reconcile_fills(lane) == 0
    assert ("get", "/account/activities/FILL") in broker.calls
    row = _cursor(lane.duckdb_path)
    assert row is not None and row[0] is not None
    assert row[1] is None  # parked fault: never a clean reconcile stamp
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_caught_up"] is True


@pytest.mark.parametrize("err", [_http_error(503), RuntimeError("broker exploded")])
def test_reconcile_deferral_or_exception_never_stamps_caught_up(
    tmp_path: Path, err: BaseException
) -> None:
    class _FailingBroker(_Broker):
        def get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            self.calls.append(("get", path))
            raise err

    broker = _FailingBroker({}, [])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute(
        "CREATE TABLE paper_activity_cursor (account VARCHAR PRIMARY KEY, page_token VARCHAR "
        "NOT NULL, updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR, "
        "last_caught_up_utc VARCHAR)"
    )
    con.execute(
        "INSERT INTO paper_activity_cursor VALUES (?, 'tok-1', ?, NULL, NULL, NULL)",
        [LANE, "2026-12-08T15:00:00+00:00"],
    )
    con.close()
    # Pre-condition: a real cursor row exists and carries no caught-up or clean stamp.
    assert _cursor(lane.duckdb_path) == (None, None)

    with pytest.raises(type(err), match=str(err)):
        runner.reconcile_fills(lane)
    assert broker.calls == [("get", "/account/activities/FILL")]  # the broker page was reached
    assert _cursor(lane.duckdb_path) == (None, None)  # the row survives, never stamped


@pytest.mark.parametrize("flag", [True, False])
def test_aggregator_reads_record_only_flag_from_lane_status(tmp_path: Path, flag: bool) -> None:
    lane = _lane(tmp_path, _Broker({}, []))
    lane.write_status(equity=100000.0)
    doc = json.loads(lane.status_path.read_text("utf-8"))
    doc["paper_breaker_record_only"] = flag
    lane.status_path.write_text(json.dumps(doc), "utf-8")
    manifest = performance.PaperPerformanceAggregator(tmp_path).aggregate(accounts=(LANE,))
    assert manifest["per_lane"][LANE]["paper_breaker_record_only"] is flag
    _, prom = performance.export_prometheus_metrics(manifest)
    assert f'paper_breaker_record_only{{account="{LANE}",lane_id="' in prom
    assert any(
        line.startswith(f'paper_breaker_record_only{{account="{LANE}"')
        and line.endswith(" 1.0" if flag else " 0.0")
        for line in prom.splitlines()
    )


def test_cursor_liveness_prefers_caught_up_stamp(tmp_path: Path) -> None:
    con = duckdb.connect(str(tmp_path / "cur.duckdb"))
    con.execute(
        "CREATE TABLE paper_activity_cursor (account VARCHAR PRIMARY KEY, page_token VARCHAR, "
        "updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR, "
        "last_caught_up_utc VARCHAR)"
    )
    con.execute(
        "INSERT INTO paper_activity_cursor VALUES (?, '', ?, NULL, NULL, ?)",
        [LANE, "2026-11-01T00:00:00+00:00", "2026-12-09T12:00:00+00:00"],
    )
    out: dict[str, Any] = {}
    performance._populate_duckdb_counts(con, out, date(2026, 12, 9))
    assert str(out["activity_cursor_updated_at_utc"]).startswith("2026-12-09T12:00:00")
    con.execute("UPDATE paper_activity_cursor SET last_caught_up_utc = NULL")
    out = {}
    performance._populate_duckdb_counts(con, out, date(2026, 12, 9))
    con.close()
    assert str(out["activity_cursor_updated_at_utc"]).startswith("2026-11-01")


# ---------------------------------------------------------------------------
# P1-5: markout refresh starvation and deferral
# ---------------------------------------------------------------------------


class _Lane:
    """Weak-referenceable stand-in for the reconcile-outcome registry."""


@pytest.mark.parametrize(
    ("outcome", "blocks"),
    [
        ({"reconcile_clean": False, "error": "unresolved_parked_fills=189"}, False),
        ({"deferred": True}, True),
        ({"zero_progress_deferral": True}, True),
        ({"backlog_remaining": True}, True),
    ],
)
def test_parked_fills_never_block_markout_refresh(outcome: dict[str, Any], blocks: bool) -> None:
    lane: Any = _Lane()
    runner._set_last_reconcile_outcome(lane, outcome)
    assert runner._reconcile_blocks_markout_refresh(lane) is blocks


def test_unquotable_newest_fills_do_not_starve_older_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane = _lane(tmp_path, _Broker({}, []))
    base = datetime.now(UTC) - timedelta(hours=1)
    for eid, sym, age_min in (("ex-new1", "NEW1", 0), ("ex-new2", "NEW2", 1), ("ex-old", "OLD", 2)):
        ts = base - timedelta(minutes=age_min)
        lane.record_broker_fill(
            execution_id=eid,
            broker_order_id=f"o-{eid}",
            symbol=sym,
            side="LONG",
            order_qty=Decimal(1),
            filled_qty=Decimal(1),
            arrival_price=Decimal("100"),
            fill_price=Decimal("100"),
            ts_utc=ts.isoformat(),
            trade_date=ts.date(),
        )
    asked: list[str] = []

    def _mid(_data: Any, symbol: str, _at: datetime) -> Decimal | None:
        asked.append(symbol)
        return Decimal("101") if symbol == "OLD" else None

    monkeypatch.setattr(runner, "midpoint_asof", _mid)
    runner.refresh_markouts(lane, object(), max_fills=2)
    assert asked == ["NEW1", "NEW2"]  # newest-first, both unquotable
    runner.refresh_markouts(lane, object(), max_fills=2)
    assert asked[2:] == ["OLD"]  # unquotable rows are in cooldown: the older fill is reached
    con = duckdb.connect(str(lane.duckdb_path))
    marks = dict(
        con.execute("SELECT execution_id, markout_60s_bps FROM paper_tca_fills").fetchall()
    )
    con.close()
    assert marks["ex-old"] is not None and float(marks["ex-old"]) == pytest.approx(100.0)
    assert marks["ex-new1"] is None and marks["ex-new2"] is None


class _Cycle:
    def __init__(self, failure: BaseException | None) -> None:
        self.failure = failure


def _client_with_cycle(cycle: _Cycle) -> SimpleNamespace:
    return SimpleNamespace(
        _session=SimpleNamespace(adapters={"https://": SimpleNamespace(cycle=cycle)})
    )


@pytest.mark.parametrize("status", [429, 500, 503])
def test_markout_transient_faults_defer_and_clear_only_new_latch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    new_cycle, old_cycle = _Cycle(None), _Cycle(RuntimeError("pre-existing observer failure"))
    prior_failure = old_cycle.failure
    lane = _lane(tmp_path, _client_with_cycle(new_cycle))
    data = _client_with_cycle(old_cycle)
    err = _http_error(status)

    def _boom(*_a: Any, **_k: Any) -> None:
        new_cycle.failure = err
        old_cycle.failure = err if old_cycle.failure is None else old_cycle.failure
        raise err

    monkeypatch.setattr(runner, "refresh_markouts", _boom)
    runner._refresh_markouts_best_effort(lane, data, None)
    assert lane.counters["markout_refresh_deferrals"] == 1
    assert new_cycle.failure is None  # latch introduced inside the helper is cleared
    assert old_cycle.failure is prior_failure  # pre-existing failure is never cleared


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_markout_permanent_and_auth_errors_are_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    lane = _lane(tmp_path, _Broker({}, []))
    err = _http_error(status)

    def _boom(*_a: Any, **_k: Any) -> None:
        raise err

    monkeypatch.setattr(runner, "refresh_markouts", _boom)
    with pytest.raises(requests.exceptions.HTTPError):
        runner._refresh_markouts_best_effort(lane, None, None)
    assert lane.counters.get("markout_refresh_deferrals", 0) == 0


# ---------------------------------------------------------------------------
# P1-4 D(ii): tripped PAPER record-only breaker sizes on the base 1.0x path
# ---------------------------------------------------------------------------


def _quality_farm(tmp_path: Path) -> paper_farm.PaperFarmCoordinator:
    sims = {
        acct: FaultInjectingAlpacaSim(session="RTH") for acct in paper_farm.ALPACA_LANE_PROFILES
    }
    for s in sims.values():
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset("MRNA", marginable=True, margin_requirement_long="25")
        s.set_asset("SLGL", marginable=True, margin_requirement_long="25")
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    runner.refresh_accounts(farm, next(iter(sims.values())).now, "RTH", publish=False)
    return farm


def _plan(
    farm: paper_farm.PaperFarmCoordinator, symbol: str, *, session: str = "RTH"
) -> paper_farm.PaperLaneEntryPlan | None:
    if symbol == "MRNA":
        fund, liq = _mrna_profiles()
        price, spread, extra = Decimal("236.50"), Decimal("5.0"), {}
        es = conv.EarlySecondBreakingPointSignal(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            trigger_interval="1s",
            breaking_point_stage="EARLY_IGNITION",
            volume_impulse_ratio=Decimal("6.5"),
            mtf_alignment_count=5,
            intervals_available_count=5,
            n_ignition_events=1350,
            hit_1r_rate=Decimal("0.3874"),
            hit_2r_rate=Decimal("0.2452"),
            stop_survival_rate=Decimal("0.1948"),
            fundamental_quality=fund,
            liquidity_quality=liq,
            natr_pct=Decimal("0.015"),
            tod_rvol=Decimal("3.2"),
            bar_vol_ratio=Decimal("4.2"),
            vol_zscore=Decimal("3.5"),
            move_from_open_pct=Decimal("2.8"),
            session_count=700,
            research_conviction_score=Decimal("85.0"),
            as_of_ns=AS_OF_NS,
            as_of_date=AS_OF_DATE,
        )
    else:
        fund, liq = _slgl_profiles()
        price, spread, extra = Decimal("68.70"), Decimal("25.0"), {"rule612_boundary_crossed": True}
        es = conv.EarlySecondBreakingPointSignal(
            symbol="SLGL",
            side="LONG",
            session="RTH",
            trigger_interval="1m",
            breaking_point_stage="POST_CRITICAL_CONTINUATION",
            volume_impulse_ratio=Decimal("4.0"),
            mtf_alignment_count=3,
            intervals_available_count=4,
            n_ignition_events=216,
            hit_1r_rate=Decimal("0.3981"),
            hit_2r_rate=Decimal("0.2315"),
            stop_survival_rate=Decimal("0.0741"),
            rule612_boundary_crossed=True,
            fundamental_quality=fund,
            liquidity_quality=liq,
            natr_pct=Decimal("0.015"),
            tod_rvol=Decimal("3.0"),
            bar_vol_ratio=Decimal("3.8"),
            vol_zscore=Decimal("3.0"),
            move_from_open_pct=Decimal("4.0"),
            session_count=699,
            research_conviction_score=Decimal("40.0"),
            as_of_ns=AS_OF_NS,
            as_of_date=AS_OF_DATE,
        )
    return paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol=symbol,
        side="LONG",
        session=session,
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            symbol: {
                "last_price": price,
                "natr_pct": Decimal("0.015"),
                "spread_bps": spread,
                "fundamental_quality": fund,
                "liquidity_quality": liq,
                "asset_margin_policy": conv.extract_asset_margin_policy(
                    _make_asset(symbol), side="LONG"
                ),
                **extra,
            }
        },
        early_second_signal=es,
        symbol_lock=farm.symbol_lock,
    )


def _trip_all(farm: paper_farm.PaperFarmCoordinator) -> None:
    for lane in farm.lanes.values():
        lane.breaker.update(realized_pnl=Decimal("-5000"))
        assert lane.breaker.allow_entry() is False


def test_paper_record_only_trip_sizes_on_base_path_and_keeps_denials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    farm = _quality_farm(tmp_path)
    mrna_open = _plan(farm, "MRNA")
    slgl_open = _plan(farm, "SLGL")
    assert mrna_open is not None and slgl_open is not None
    assert mrna_open.opportunity_leverage is not None
    assert mrna_open.opportunity_leverage.tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"

    _trip_all(farm)
    assert all(lane.is_under_paper_breaker_override for lane in farm.lanes.values())

    mrna_trip = _plan(farm, "MRNA")
    assert mrna_trip is not None
    equity = Decimal("100000")  # every sim lane: equity 100000, Reg-T multiplier 4
    assert 1 <= mrna_trip.qty <= mrna_open.qty  # never larger than untripped
    assert mrna_trip.qty * mrna_trip.limit_price <= equity  # base 1.0x notional clamp
    assert mrna_trip.stop_price == mrna_open.stop_price  # session stop cap preserved

    slgl_trip = _plan(farm, "SLGL")
    assert slgl_trip is not None and slgl_trip.opportunity_leverage is not None
    assert slgl_trip.opportunity_leverage.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_trip.qty <= slgl_open.qty

    assert _plan(farm, "MRNA", session="CLOSED") is None  # CLOSED denial survives the trip

    # A tripped breaker on a lane that is not PAPER record-only (the LIVE shape) denies.
    monkeypatch.setattr(
        paper_farm.AlpacaPaperLane, "paper_breaker_record_only", property(lambda _s: False)
    )
    assert _plan(farm, "MRNA") is None


def test_paper_record_only_trip_preserves_proxy_margin_and_pyramid_metadata(
    tmp_path: Path,
) -> None:
    farm = _quality_farm(tmp_path)
    controls = {symbol: _plan(farm, symbol) for symbol in ("MRNA", "SLGL")}
    _trip_all(farm)
    for symbol, clean in controls.items():
        plan = _plan(farm, symbol)
        assert clean is not None and plan is not None and plan.symbol == clean.symbol
        assert plan.auto_leverage == clean.auto_leverage
        assert plan.opportunity_leverage == clean.opportunity_leverage
        assert plan.auto_leverage_plan == clean.auto_leverage_plan
        assert (
            "DAILY_DRAWDOWN_FUSE_TRIPPED"
            in plan.feedback_policy_tags()["compounding_feedback_policy_observation"]["breaches"]
        )


# ---------------------------------------------------------------------------
# R3: fail-closed identity/decisions, legacy dedup, 404/4xx parking, dry-run, bounds
# ---------------------------------------------------------------------------


class _OwnedExitBroker(_Broker):
    """Resolves candidate parents by client order id (the real ``exit_context`` lookup path)."""

    def __init__(self, *args: Any, by_cid: dict[str, SimpleNamespace], **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.by_cid = by_cid

    def get_order_by_client_id(self, cid: str) -> SimpleNamespace:
        self.calls.append(("get_order_by_client_id", cid))
        if cid in self.errors:
            raise self.errors[cid]
        if cid not in self.by_cid:
            raise _http_error(404)
        return self.by_cid[cid]


class _QuoteData:
    def get_stock_quotes(self, _req: Any) -> SimpleNamespace:
        quote = SimpleNamespace(
            bid_price=119.9, ask_price=120.1, timestamp=NOW - timedelta(seconds=1)
        )
        return SimpleNamespace(data={"NVDA": [quote]})


def _owned_exit_setup(tmp_path: Path) -> tuple[_OwnedExitBroker, paper_farm.AlpacaPaperLane]:
    exit_order = _order("ord-exit", "manual-stop-r3", side="sell")
    exit_order.stop_price = Decimal("118.50")
    entry = _order("ord-ent", "cid-ent", side="buy")
    entry.legs = [SimpleNamespace(id="ord-exit")]
    broker = _OwnedExitBroker(
        {"ord-exit": exit_order, "ord-ent": entry},
        [_fill("ex-exit", "ord-exit", side="sell")],
        by_cid={"cid-ent": entry},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-ent"])
    _seed_parked(lane.duckdb_path, [("ex-exit", "ord-exit", NOW)])
    return broker, lane


def _db_fingerprint(db: Path) -> tuple[bytes, bool]:
    import hashlib

    wal = db.with_name(db.name + ".wal")
    return hashlib.sha256(db.read_bytes()).digest(), wal.exists()


def test_real_exit_context_owned_path_dry_run_then_record_and_idempotent(tmp_path: Path) -> None:
    broker, lane = _owned_exit_setup(tmp_path)
    before = _db_fingerprint(lane.duckdb_path)

    dry = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
        dry_run=True,
    )
    assert dry["dry_run"] is True and dry["owned_recorded"] == 1 and dry["rows_would_resolve"] == 1
    row = dry["outcomes"][0]
    assert row["outcome"] == "owned_recorded" and row["would_resolve"] is True
    assert row["resolved"] is False and row["dry_run"] is True
    assert _db_fingerprint(lane.duckdb_path) == before  # zero DuckDB writes
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert _parked(lane.duckdb_path)["ex-exit"] == (None, None, None)
    assert ("get_order_by_client_id", "cid-ent") in broker.calls  # real exit_context ran

    live = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert live["owned_recorded"] == 1
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-exit"]
    assert _parked(lane.duckdb_path)["ex-exit"][1:] == ("owned_recorded", AUDIT)

    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("UPDATE paper_parked_fills SET resolved_at_utc = NULL, resolution_reason = NULL")
    con.close()
    calls_before = len(broker.calls)
    again = runner.adjudicate_parked_fills(
        lane, _QuoteData(), manifest_dir=tmp_path, audit_ref=AUDIT, lock_attempts=1
    )
    assert again["owned_already_recorded"] == 1 and again["owned_recorded"] == 0
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-exit"]
    assert [c[0] for c in broker.calls[calls_before:]] == ["get_account"]  # no re-lookup


def test_parent_404_stays_parked_never_unowned(tmp_path: Path) -> None:
    exit_order = _order("ord-exit", "manual-stop-r3", side="sell")
    exit_order.stop_price = Decimal("118.50")
    broker = _OwnedExitBroker(
        {"ord-exit": exit_order}, [_fill("ex-exit", "ord-exit", side="sell")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-gone"])
    _seed_parked(lane.duckdb_path, [("ex-exit", "ord-exit", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["left_parked_parent_404"] == 1 and out["adjudicated_unowned"] == 0
    assert out["outcomes"][0]["detail"] == "cid-gone"
    assert _parked(lane.duckdb_path)["ex-exit"] == (None, None, None)


@pytest.mark.parametrize("ledger", ["mismatch", "missing"])
def test_account_identity_fails_closed_before_any_lookup(tmp_path: Path, ledger: str) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker, ledger=ledger == "mismatch")
    if ledger == "mismatch":
        broker.account_id = "00000000-0000-4000-8000-000000000999"
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])

    with pytest.raises(PermissionError):
        _adjudicate(lane, tmp_path)
    with pytest.raises(PermissionError):
        runner.backfill_skipped_fills(
            lane,
            None,
            manifest_dir=tmp_path,
            audit_ref=AUDIT,
            order_ids=["ord-own"],
            lock_attempts=1,
        )
    assert [c for c in broker.calls if c[0] != "get_account"] == []
    assert _parked(lane.duckdb_path)["ex-own"] == (None, None, None)


@pytest.mark.parametrize("decisions", ["missing", "empty"])
def test_missing_or_empty_entry_decisions_fail_closed(tmp_path: Path, decisions: str) -> None:
    broker = _Broker(
        {"ord-amd": _order("ord-amd", "x", symbol="AMD")}, [_fill("ex-amd", "ord-amd")]
    )
    lane = _lane(tmp_path, broker)
    if decisions == "empty":
        _seed_decisions(lane.duckdb_path, [])
    _seed_parked(lane.duckdb_path, [("ex-amd", "ord-amd", NOW)])

    with pytest.raises(RuntimeError, match="paper_entry_decisions"):
        _adjudicate(lane, tmp_path)
    with pytest.raises(RuntimeError, match="paper_entry_decisions"):
        runner.backfill_skipped_fills(
            lane,
            None,
            manifest_dir=tmp_path,
            audit_ref=AUDIT,
            order_ids=["ord-amd"],
            lock_attempts=1,
        )
    assert [c for c in broker.calls if c[0] != "get_account"] == []
    assert _parked(lane.duckdb_path)["ex-amd"] == (None, None, None)


def test_legacy_null_execution_id_never_double_inserts(tmp_path: Path) -> None:
    broker = _Broker({"ord-leg": _order("ord-leg", "cid-leg")}, [_fill("ex-leg", "ord-leg")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-leg"])
    lane.record_broker_fill(
        execution_id="legacy-tmp",
        broker_order_id="ord-leg",
        symbol="NVDA",
        side="LONG",
        order_qty=Decimal(1),
        filled_qty=Decimal(1),
        decision_price=Decimal("120"),
        arrival_price=Decimal("120"),
        fill_price=Decimal("120"),
        ts_utc=NOW.isoformat(),
        trade_date=date(2026, 12, 8),
    )
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("UPDATE paper_tca_fills SET execution_id = NULL")
    con.close()
    _seed_parked(lane.duckdb_path, [("ex-leg", "ord-leg", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["owned_already_recorded"] == 1 and out["owned_recorded"] == 0
    assert _parked(lane.duckdb_path)["ex-leg"][1] == "owned_already_recorded"
    con = duckdb.connect(str(lane.duckdb_path))
    n = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
    con.close()
    assert n == (1,)
    assert [c for c in broker.calls if c[0] != "get_account"] == []

    # The order-id backfill skips the legacy order before any lookup.
    bf = runner.backfill_skipped_fills(
        lane, None, manifest_dir=tmp_path, audit_ref=AUDIT, order_ids=["ord-leg"], lock_attempts=1
    )
    assert bf["backfill_orders_legacy_skipped"] == ["ord-leg"]
    assert bf["backfill_parked_or_pending"] == 0
    assert [c for c in broker.calls if c[0] != "get_account"] == []


def test_backfill_direct_order_ids_without_window(tmp_path: Path) -> None:
    filled = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)  # older than any 24h window from now
    order = _order("ord-old", "cid-old")
    order.submitted_at, order.filled_at = filled - timedelta(seconds=30), filled
    broker = _Broker(
        {"ord-old": order},
        [_fill("ex-old", "ord-old", tx=filled), _fill("ex-noise", "ord-noise", tx=filled)],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-old"])

    with pytest.raises(ValueError, match="non-empty order_ids"):
        runner.backfill_skipped_fills(
            lane, None, manifest_dir=tmp_path, audit_ref=AUDIT, order_ids=[], lock_attempts=1
        )
    with pytest.raises(ValueError, match="non-empty order_ids"):
        runner.backfill_skipped_fills(
            lane, None, manifest_dir=tmp_path, audit_ref=AUDIT, order_ids=None, lock_attempts=1
        )
    assert broker.calls == []

    dry = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        order_ids=["ord-old", "ord-404"],
        lock_attempts=1,
        dry_run=True,
    )
    assert dry["backfill_mode"] == "order_ids" and dry["dry_run"] is True
    assert dry["backfill_orders_not_found_404"] == ["ord-404"]
    assert dry["backfill_parked_or_pending"] == 1 and dry["owned_recorded"] == 1
    con = duckdb.connect(str(lane.duckdb_path))
    tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
    con.close()
    assert "paper_parked_fills" not in tables  # dry run parks (and creates) nothing
    assert _tca_exec_ids(lane.duckdb_path) == []
    first = broker.params[0]
    assert first["after"] == (filled - timedelta(seconds=32)).isoformat()
    assert first["until"] == (filled + timedelta(seconds=2)).isoformat()

    out = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        order_ids=["ord-old"],
        lock_attempts=1,
        now_utc=NOW,
    )
    assert out["owned_recorded"] == 1 and out["backfill_fills_seen"] == 1
    assert sorted(_parked(lane.duckdb_path)) == ["ex-old"]  # the noise fill is never parked
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-old"]


def test_non_auth_4xx_skips_row_and_auth_raises(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-own": _order("ord-own", "cid-own")},
        [_fill("ex-422", "ord-422"), _fill("ex-own", "ord-own", tx=NOW + timedelta(seconds=1))],
        errors={"ord-422": _http_error(422)},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(
        lane.duckdb_path,
        [("ex-422", "ord-422", NOW), ("ex-own", "ord-own", NOW + timedelta(seconds=1))],
    )
    out = _adjudicate(lane, tmp_path)
    assert out["left_parked_broker_4xx"] == 1 and out["owned_recorded"] == 1
    assert _parked(lane.duckdb_path)["ex-422"] == (None, None, None)

    broker.errors = {"ord-422": _http_error(403)}
    with pytest.raises(requests.exceptions.HTTPError):
        _adjudicate(lane, tmp_path)


class _PagedBroker(_Broker):
    def get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("get", path))
        self.params.append(dict(params))
        filler = [_fill(f"ex-fill-{i:03d}", "ord-other") for i in range(100)]
        return filler if "page_token" not in params else [dict(f) for f in self.fills]


def test_parked_fill_activity_paginates(tmp_path: Path) -> None:
    broker = _PagedBroker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["owned_recorded"] == 1
    assert [p.get("page_token") for p in broker.params] == [None, "ex-fill-099"]

    # max_pages bounds the pages; a budget of one page cannot reach the fill.
    budget = [1]
    assert (
        runner._fetch_parked_fill_activity(
            broker,
            execution_id="ex-own",
            order_id="ord-own",
            tx_time=NOW,
            lookup_budget=budget,
            deadline_mono=time.monotonic() + 30,
        )
        is None
    )
    assert budget == [0]


def test_cli_dry_run_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])
    before = _db_fingerprint(lane.duckdb_path)
    seen: dict[str, Any] = {}

    def _build(_mdir: Path, acct: str, *, deadline_mono: float) -> Any:
        seen.update(acct=acct, remaining=deadline_mono - time.monotonic())
        return lane, None

    monkeypatch.setattr(runner, "_build_paper_adjudication_lane", _build)
    argv = ["--resolve-parked-fills", LANE.lower(), "--audit-ref", AUDIT, "--dry-run"]
    argv += ["--deadline-secs", "30"]
    monkeypatch.setattr("sys.argv", ["runner", "--manifest-dir", str(tmp_path), *argv])
    runner.main()
    summary = json.loads(capsys.readouterr().out)
    assert seen["acct"] == LANE and 0 < seen["remaining"] <= 30
    assert summary["dry_run"] is True and summary["owned_recorded"] == 1
    assert summary["outcomes"][0]["resolved"] is False
    assert _db_fingerprint(lane.duckdb_path) == before
    assert _parked(lane.duckdb_path)["ex-own"] == (None, None, None)


def test_request_timeout_clamped_to_deadline() -> None:
    sent: list[dict[str, Any]] = []
    session = SimpleNamespace(request=lambda _m, _u, **kw: sent.append(kw) or "ok")
    client = SimpleNamespace(_session=session)
    runner._bind_request_deadline(client, time.monotonic() + 3.0, name="t")
    assert session.request("GET", "https://x/v2/orders") == "ok"
    assert 0 < sent[0]["timeout"] <= 3.0

    far = SimpleNamespace(_session=SimpleNamespace(request=lambda _m, _u, **kw: kw["timeout"]))
    runner._bind_request_deadline(far, time.monotonic() + 600.0, name="t")
    assert far._session.request("GET", "u") == 10.0

    gone = SimpleNamespace(_session=SimpleNamespace(request=lambda *_a, **_k: "sent"))
    runner._bind_request_deadline(gone, time.monotonic() - 1.0, name="t")
    with pytest.raises(TimeoutError):
        gone._session.request("GET", "u")
    with pytest.raises(RuntimeError):
        runner._bind_request_deadline(SimpleNamespace(), time.monotonic() + 5, name="t")


# ---------------------------------------------------------------------------
# R4: anti-starvation rotation, read-only dry run, parent 404s, crash recovery, identity,
# backfill quantity reconciliation, GTC window and per-order error isolation
# ---------------------------------------------------------------------------

ENTRY_UUID = "0a1b2c3d-0000-4000-8000-000000000001"
GONE_UUID = "0a1b2c3d-0000-4000-8000-0000000000aa"


def _attempts(db: Path) -> dict[str, tuple[Any, ...]]:
    con = duckdb.connect(str(db))
    try:
        return {
            str(r[0]): (r[1], r[2])
            for r in con.execute(
                "SELECT execution_id, last_adjudication_attempt_utc, adjudication_attempts "
                "FROM paper_parked_fills ORDER BY execution_id"
            ).fetchall()
        }
    finally:
        con.close()


def test_stuck_parked_rows_rotate_so_later_rows_are_reached(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-own": _order("ord-own", "cid-own")},
        [
            _fill("ex-a", "ord-a"),
            _fill("ex-b", "ord-b", tx=NOW + timedelta(seconds=1)),
            _fill("ex-c", "ord-own", tx=NOW + timedelta(seconds=2)),
        ],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(
        lane.duckdb_path,
        [
            ("ex-a", "ord-a", NOW),
            ("ex-b", "ord-b", NOW + timedelta(seconds=1)),
            ("ex-c", "ord-own", NOW + timedelta(seconds=2)),
        ],
    )
    assert _attempts(lane.duckdb_path) == {e: (None, 0) for e in ("ex-a", "ex-b", "ex-c")}

    # Read-only paging: --offset skips rows without stamping anything.
    with pytest.raises(ValueError, match="offset"):
        _adjudicate(lane, tmp_path, offset=-1)
    before = _db_fingerprint(lane.duckdb_path)
    paged = _adjudicate(lane, tmp_path, max_rows=1, offset=1, dry_run=True)
    assert [o["execution_id"] for o in paged["outcomes"]] == ["ex-b"] and paged["offset"] == 1
    assert _db_fingerprint(lane.duckdb_path) == before

    seen: list[str] = []
    for hour in (1, 2, 3, 4):
        out = _adjudicate(lane, tmp_path, max_rows=1, now_utc=NOW + timedelta(hours=hour))
        (row,) = out["outcomes"]
        seen.append(f"{row['execution_id']}:{row['outcome']}")
    # A stuck head (404s) no longer starves ex-c; the oldest attempt comes round again last.
    assert seen == [
        "ex-a:left_parked_order_404",
        "ex-b:left_parked_order_404",
        "ex-c:owned_recorded",
        "ex-a:left_parked_order_404",
    ]
    attempts = _attempts(lane.duckdb_path)
    naive = NOW.replace(tzinfo=None)
    assert attempts["ex-a"] == (naive + timedelta(hours=4), 2)
    assert attempts["ex-b"] == (naive + timedelta(hours=2), 1)
    assert attempts["ex-c"] == (None, 0)  # resolved rows are stamped resolved, not attempted
    parked = _parked(lane.duckdb_path)
    assert parked["ex-a"] == (None, None, None) and parked["ex-b"] == (None, None, None)
    assert parked["ex-c"][1:] == ("owned_recorded", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-c"]


def test_pre_migration_ledger_dry_run_runs_no_ddl(tmp_path: Path) -> None:
    broker = _Broker({}, [_fill("ex-a", "ord-a")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-a", "ord-a", NOW)])
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("ALTER TABLE paper_parked_fills DROP COLUMN last_adjudication_attempt_utc")
    con.execute("ALTER TABLE paper_parked_fills DROP COLUMN adjudication_attempts")
    con.close()
    before = _db_fingerprint(lane.duckdb_path)

    out = _adjudicate(lane, tmp_path, dry_run=True)
    assert out["left_parked_order_404"] == 1 and out["outcomes"][0]["attempt_stamped"] is False
    assert _db_fingerprint(lane.duckdb_path) == before  # no ADD COLUMN, no attempt stamp
    con = duckdb.connect(str(lane.duckdb_path))
    cols = {str(c) for c in con.table("paper_parked_fills").columns}
    con.close()
    assert "last_adjudication_attempt_utc" not in cols

    live = _adjudicate(lane, tmp_path)  # the write path migrates, then stamps the attempt
    assert live["outcomes"][0]["attempt_stamped"] is True
    assert _attempts(lane.duckdb_path)["ex-a"][1] == 1


def test_dry_run_synthetic_exit_and_causal_drop_is_byte_identical(tmp_path: Path) -> None:
    entry = _order(ENTRY_UUID, "cid-ent", side="buy")
    synth = _order("ord-syn", f"exit-{ENTRY_UUID}", side="sell")
    synth.submitted_at = NOW  # synthetic exit: stop_price is None, benchmark is active_stop
    manual = _order("ord-man", "manual-cd", side="sell")
    manual.stop_price = Decimal("118.50")
    broker = _OwnedExitBroker(
        {ENTRY_UUID: entry, "ord-syn": synth, "ord-man": manual},
        [
            _fill("ex-syn", "ord-syn", side="sell"),
            _fill("ex-man", "ord-man", side="sell", tx=NOW + timedelta(seconds=1)),
        ],
        by_cid={"cid-ent": entry},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-ent", "cid-late"])
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("ALTER TABLE paper_entry_decisions ADD COLUMN active_stop DECIMAL(18,6)")
    con.execute("UPDATE paper_entry_decisions SET active_stop = 118.5")
    # cid-late was decided an hour after the manual exit: the causal guard must drop it.
    con.execute(
        "UPDATE paper_entry_decisions SET decided_at = ? WHERE client_order_id = 'cid-late'",
        [NOW + timedelta(hours=1)],
    )
    con.close()
    _seed_parked(
        lane.duckdb_path,
        [("ex-syn", "ord-syn", NOW), ("ex-man", "ord-man", NOW + timedelta(seconds=1))],
    )
    before = _db_fingerprint(lane.duckdb_path)
    counters_before = dict(lane.counters)
    assert "reconcile_causal_filter_dropped" not in counters_before

    dry = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
        dry_run=True,
    )
    by_eid = {o["execution_id"]: o for o in dry["outcomes"]}
    assert by_eid["ex-syn"]["outcome"] == "owned_recorded" and by_eid["ex-syn"]["would_resolve"]
    assert by_eid["ex-man"]["resolved"] is False
    assert all(o["attempt_stamped"] is False for o in dry["outcomes"])
    assert _db_fingerprint(lane.duckdb_path) == before  # identical bytes, no WAL
    assert dict(lane.counters) == counters_before  # causal drop never touched the counters
    assert _tca_exec_ids(lane.duckdb_path) == []

    live = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert {o["execution_id"]: o["outcome"] for o in live["outcomes"]}["ex-syn"] == (
        "owned_recorded"
    )
    assert lane.counters["reconcile_causal_filter_dropped"] == 1  # the drop path really ran
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-syn"]


@pytest.mark.parametrize(
    ("cid", "stop_price"),
    [(f"stop-{GONE_UUID}-deadbeef", Decimal("118.50")), (f"exit-{GONE_UUID}", None)],
    ids=["named_client_order_id", "exit_uuid"],
)
def test_named_and_synthetic_parent_404_stay_parked(
    tmp_path: Path, cid: str, stop_price: Decimal | None
) -> None:
    exit_order = _order("ord-exit", cid, side="sell")
    exit_order.stop_price = stop_price
    entry = _order(ENTRY_UUID, "cid-ent", side="buy")
    broker = _OwnedExitBroker(
        {"ord-exit": exit_order, ENTRY_UUID: entry},
        [_fill("ex-exit", "ord-exit", side="sell")],
        by_cid={"cid-ent": entry},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-ent"])
    _seed_parked(lane.duckdb_path, [("ex-exit", "ord-exit", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["left_parked_parent_404"] == 1 and out["adjudicated_unowned"] == 0
    assert GONE_UUID in out["outcomes"][0]["detail"]
    assert ("get_order_by_id", GONE_UUID) in broker.calls
    assert _parked(lane.duckdb_path)["ex-exit"] == (None, None, None)  # resolved_at_utc IS NULL
    assert _attempts(lane.duckdb_path)["ex-exit"][1] == 1
    assert _tca_exec_ids(lane.duckdb_path) == []


def test_crash_between_tca_write_and_stamp_recovers_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-own", "ord-own", NOW)])
    real_record = lane.record_broker_fill

    def _record_then_crash(**kw: Any) -> Any:
        real_record(**kw)
        raise RuntimeError("injected crash after the TCA write, before the parked stamp")

    monkeypatch.setattr(lane, "record_broker_fill", _record_then_crash)
    with pytest.raises(RuntimeError, match="injected crash"):
        _adjudicate(lane, tmp_path)
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-own"]
    assert _parked(lane.duckdb_path)["ex-own"] == (None, None, None)  # still parked

    monkeypatch.setattr(lane, "record_broker_fill", real_record)
    out = _adjudicate(lane, tmp_path)
    assert out["owned_already_recorded"] == 1 and out["owned_recorded"] == 0
    con = duckdb.connect(str(lane.duckdb_path))
    n = con.execute("SELECT COUNT(*) FROM paper_tca_fills").fetchone()
    con.close()
    assert n == (1,)  # zero duplicate TCA rows
    stamped = _parked(lane.duckdb_path)["ex-own"]
    assert stamped[0] is not None and stamped[1:] == ("owned_already_recorded", AUDIT)


@pytest.mark.parametrize("case", ["empty_broker_id", "ledger_db_missing", "null_ledger_id"])
def test_identity_check_fail_closed_branches(tmp_path: Path, case: str) -> None:
    broker = _Broker({"ord-own": _order("ord-own", "cid-own")}, [_fill("ex-own", "ord-own")])
    lane = _lane(tmp_path, broker, ledger=case == "empty_broker_id")
    if case == "empty_broker_id":
        broker.account_id = "   "
    if case == "null_ledger_id":
        _seed_decisions(lane.duckdb_path, ["cid-own"])
        con = duckdb.connect(str(lane.duckdb_path))
        con.execute("CREATE TABLE paper_daily_fuse (day DATE, account_id UUID, tripped BOOLEAN)")
        con.execute("INSERT INTO paper_daily_fuse VALUES (?, NULL, FALSE)", [NOW.date()])
        con.close()
    if case == "ledger_db_missing":
        assert not Path(lane.duckdb_path).exists()  # pre-condition: no ledger file at all

    with pytest.raises(PermissionError):
        _adjudicate(lane, tmp_path)
    with pytest.raises(PermissionError):
        runner.backfill_skipped_fills(
            lane,
            None,
            manifest_dir=tmp_path,
            audit_ref=AUDIT,
            order_ids=["ord-own"],
            lock_attempts=1,
        )
    assert [c for c in broker.calls if c[0] != "get_account"] == []
    if case == "ledger_db_missing":
        assert not Path(lane.duckdb_path).exists()  # the read-only check never creates it


def test_backfill_qty_mismatch_and_gtc_window(tmp_path: Path) -> None:
    filled = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    gtc = _order("ord-gtc", "cid-gtc")
    gtc.submitted_at, gtc.filled_at, gtc.filled_qty = filled - timedelta(days=3), filled, "3"
    ok = _order("ord-ok", "cid-ok")
    ok.submitted_at, ok.filled_at, ok.filled_qty = filled - timedelta(seconds=30), filled, "1"
    broker = _Broker(
        {"ord-gtc": gtc, "ord-ok": ok},
        [_fill("ex-gtc", "ord-gtc", tx=filled), _fill("ex-ok", "ord-ok", tx=filled)],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-gtc", "cid-ok"])

    out = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        order_ids=["ord-gtc", "ord-ok"],
        lock_attempts=1,
        dry_run=True,
    )
    # A GTC order submitted >24h before its fill pages the full trailing 24h window.
    assert broker.params[0]["after"] == (filled - timedelta(hours=24, seconds=2)).isoformat()
    assert broker.params[0]["until"] == (filled + timedelta(seconds=2)).isoformat()
    assert broker.params[1]["after"] == (filled - timedelta(seconds=32)).isoformat()
    by_oid = {o["order_id"]: o for o in out["backfill_order_outcomes"]}
    assert by_oid["ord-gtc"]["recovered_qty"] == "1"
    assert by_oid["ord-gtc"]["order_filled_qty"] == "3"
    assert by_oid["ord-gtc"]["qty_mismatch"] is True
    assert by_oid["ord-ok"]["qty_mismatch"] is False
    assert out["backfill_qty_mismatches"] == ["ord-gtc"]
    assert out["backfill_order_errors"] == []


def test_backfill_non_auth_order_error_skips_and_auth_raises(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-ok": _order("ord-ok", "cid-ok")},
        [_fill("ex-ok", "ord-ok")],
        errors={
            "ord-422": _http_error(422),
            "ord-conn": requests.exceptions.ConnectionError("connection reset"),
        },
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-ok"])
    before = _db_fingerprint(lane.duckdb_path)

    out = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        order_ids=["ord-422", "ord-conn", "ord-ok"],
        lock_attempts=1,
        dry_run=True,
    )
    errors = {e["order_id"]: e for e in out["backfill_order_errors"]}
    assert sorted(errors) == ["ord-422", "ord-conn"]
    assert errors["ord-422"]["http_status"] == 422 and errors["ord-conn"]["http_status"] is None
    by_oid = {o["order_id"]: o["status"] for o in out["backfill_order_outcomes"]}
    assert by_oid == {"ord-422": "error", "ord-conn": "error", "ord-ok": "fetched"}
    assert out["owned_recorded"] == 1  # the order after the failures still ran
    assert ("get_order_by_id", "ord-ok") in broker.calls
    assert _db_fingerprint(lane.duckdb_path) == before

    broker.errors = {"ord-422": _http_error(401)}
    with pytest.raises(requests.exceptions.HTTPError):
        runner.backfill_skipped_fills(
            lane,
            None,
            manifest_dir=tmp_path,
            audit_ref=AUDIT,
            order_ids=["ord-422", "ord-ok"],
            lock_attempts=1,
            dry_run=True,
        )


# ---------------------------------------------------------------------------
# Item 665/789: replaced entry repegs (Bug A), exit-<replaced_entry> fast exits (Bug B),
# per-run order cache, try/finally attempt stamp and --backfill-order-ids validation
# ---------------------------------------------------------------------------

ROOT_UUID = "0a1b2c3d-0000-4000-8000-0000000000b0"
HOP1_UUID = "0a1b2c3d-0000-4000-8000-0000000000b1"
HOP2_UUID = "0a1b2c3d-0000-4000-8000-0000000000b2"
REPEG_CID_1 = "3fa3ae17-0000-4000-8000-000000000001"  # broker-assigned on replace
REPEG_CID_2 = "3fa3ae17-0000-4000-8000-000000000002"
ROOT_CID = "noesis-2a200407-root"


DECISION_PX = Decimal("119.500000")  # != ARRIVAL_PX != the fill price, so no column can swap
ARRIVAL_PX = Decimal("119.750000")
QUOTE_MID_PX = Decimal("120.000000")  # the causal quote midpoint an owned exit arrives at


def _seed_decision_rows(db: Path, rows: list[tuple[Any, ...]]) -> None:
    """Seed ``paper_entry_decisions`` rows ``(cid, symbol, side, origin)`` on ``_DECISION``.

    The decision price and the arrival price differ from each other and from the fill prices.
    """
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
        for cid, symbol, side, origin in rows:
            dec = list(_DECISION)
            dec[0], dec[1], dec[5] = symbol, side, origin
            dec[2], dec[3] = float(DECISION_PX), float(ARRIVAL_PX)
            con.execute(
                "INSERT INTO paper_entry_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [cid, *dec, 118.5 if side == "LONG" else 121.5],
            )
    finally:
        con.close()


def _set_breaker_override(db: Path, cid: str, flag: bool) -> None:
    con = duckdb.connect(str(db))
    try:
        con.execute(
            "ALTER TABLE paper_entry_decisions "
            "ADD COLUMN IF NOT EXISTS taken_under_paper_breaker_override BOOLEAN DEFAULT FALSE"
        )
        con.execute(
            "UPDATE paper_entry_decisions SET taken_under_paper_breaker_override = ? "
            "WHERE client_order_id = ?",
            [flag, cid],
        )
    finally:
        con.close()


def _tca_rows(db: Path) -> dict[str, dict[str, Any]]:
    cols = (
        "broker_order_id",
        "side",
        "decision_price",
        "arrival_price",
        "fill_price",
        "filled_qty",
        "taken_under_paper_breaker_override",
    )
    con = duckdb.connect(str(db))
    try:
        rows = con.execute(
            "SELECT execution_id, broker_order_id, side, decision_price, arrival_price, "
            "fill_price, filled_qty, taken_under_paper_breaker_override FROM paper_tca_fills "
            "ORDER BY execution_id"
        ).fetchall()
    finally:
        con.close()
    return {str(r[0]): dict(zip(cols, r[1:], strict=True)) for r in rows}


def _repeg_chain(side: str) -> dict[str, SimpleNamespace]:
    """Root ``noesis-`` entry repegged twice; each replacement gets a random UUID cid."""
    return {
        ROOT_UUID: _order(ROOT_UUID, ROOT_CID, side=side),
        HOP1_UUID: _order(HOP1_UUID, REPEG_CID_1, side=side, replaces=ROOT_UUID),
        HOP2_UUID: _order(HOP2_UUID, REPEG_CID_2, side=side, replaces=HOP1_UUID),
    }


@pytest.mark.parametrize(
    ("dec_side", "order_side", "fill_side", "origin"),
    [
        ("LONG", "buy", "buy", "TREND_ALIGNED_LONG"),
        ("SHORT", "sell", "sell_short", "DIRECT_SHORT_ETB"),
    ],
    ids=["long_buy", "short_sell_short"],
)
def test_multi_hop_replaced_entry_repeg_is_owned_recorded(
    tmp_path: Path, dec_side: str, order_side: str, fill_side: str, origin: str
) -> None:
    broker = _Broker(_repeg_chain(order_side), [_fill("ex-repeg", HOP2_UUID, side=fill_side)])
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", dec_side, origin)])
    _set_breaker_override(lane.duckdb_path, ROOT_CID, True)
    _seed_parked(lane.duckdb_path, [("ex-repeg", HOP2_UUID, NOW)])

    out = _adjudicate(lane, tmp_path)  # real, un-monkeypatched exit_context
    assert out["owned_recorded"] == 1, out["outcomes"]
    assert out["adjudicated_unowned"] == 0
    assert _parked(lane.duckdb_path)["ex-repeg"][1:] == ("owned_recorded", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-repeg"]
    # The chain walk reached the root decision through both hops.
    fetched = [c[1] for c in broker.calls if c[0] == "get_order_by_id"]
    assert fetched == [HOP2_UUID, HOP1_UUID, ROOT_UUID]
    # The owning decision is the chain root, not the fill's broker-assigned cid.
    (row,) = out["outcomes"]
    assert row["owner_cid"] == ROOT_CID and row["detail"] == f"owner_cid={ROOT_CID}"
    # Exact TCA row: the decision's side and benchmarks, the owner's breaker-override tag.
    assert _tca_rows(lane.duckdb_path) == {
        "ex-repeg": {
            "broker_order_id": HOP2_UUID,
            "side": "BUY" if dec_side == "LONG" else "SELL",
            "decision_price": DECISION_PX,
            "arrival_price": ARRIVAL_PX,
            "fill_price": Decimal("120.000000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": True,
        }
    }


@pytest.mark.parametrize(
    ("chain_side", "fill_side", "expected"),
    [
        ("sell", "sell", "left_parked_engine_order"),
        ("buy", "buy", "owned_recorded"),
    ],
    ids=["sell_chain_vs_long_decision", "control_buy_chain_owned"],
)
def test_multi_hop_repeg_with_mismatched_side_is_not_owned(
    tmp_path: Path, chain_side: str, fill_side: str, expected: str
) -> None:
    # A SELL chain whose root carries a LONG (buy) decision's cid is not that entry's repeg;
    # the BUY control proves the side check (not anything else) is what refuses it. A chain cid
    # that is a decision makes the unowned chain the engine's: it stays parked under that label.
    chain = {
        ROOT_UUID: _order(ROOT_UUID, ROOT_CID, side=chain_side),
        HOP1_UUID: _order(HOP1_UUID, REPEG_CID_1, side=chain_side, replaces=ROOT_UUID),
    }
    broker = _Broker(chain, [_fill("ex-x", HOP1_UUID, side=fill_side)])
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-x", HOP1_UUID, NOW)])

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == [expected]
    assert out["adjudicated_unowned"] == 0
    if expected == "owned_recorded":
        assert _tca_exec_ids(lane.duckdb_path) == ["ex-x"]
    else:
        # Re-priced and unproven: never written off, never recorded, still parked.
        assert _tca_exec_ids(lane.duckdb_path) == []
        assert _parked(lane.duckdb_path)["ex-x"] == (None, None, None)


def _fast_exit_setup(
    tmp_path: Path,
    chain: dict[str, SimpleNamespace],
    *,
    exit_cid: str = f"exit-{HOP2_UUID}",
    exit_side: str = "sell",
    dec_side: str = "LONG",
    origin: str = "TREND_ALIGNED_LONG",
    stop_price: Decimal | None = None,
    fill_price: str = "120.00",
    by_cid: dict[str, SimpleNamespace] | None = None,
) -> tuple[_OwnedExitBroker, paper_farm.AlpacaPaperLane]:
    synth = _order("ord-fast", exit_cid, side=exit_side)
    synth.submitted_at = NOW  # STOP_MARKET_FAST_EXIT: no stop_price, benchmark is active_stop
    synth.stop_price = stop_price
    broker = _OwnedExitBroker(
        {**chain, "ord-fast": synth},
        [_fill("ex-fast", "ord-fast", side=exit_side, price=fill_price)],
        by_cid=by_cid or {},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", dec_side, origin)])
    _seed_parked(lane.duckdb_path, [("ex-fast", "ord-fast", NOW)])
    return broker, lane


def test_fast_exit_of_replaced_entry_walks_parent_replaces_to_owner(tmp_path: Path) -> None:
    broker, lane = _fast_exit_setup(tmp_path, _repeg_chain("buy"))

    out = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert out["owned_recorded"] == 1, out["outcomes"]
    assert out["adjudicated_unowned"] == 0
    assert _parked(lane.duckdb_path)["ex-fast"][1:] == ("owned_recorded", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-fast"]
    for oid in (HOP2_UUID, HOP1_UUID, ROOT_UUID):
        assert ("get_order_by_id", oid) in broker.calls


def test_fast_exit_replaced_parent_ancestor_404_stays_parked(tmp_path: Path) -> None:
    chain = _repeg_chain("buy")
    del chain[ROOT_UUID]  # the root of the replaced parent's chain is gone (404)
    broker, lane = _fast_exit_setup(tmp_path, chain)

    out = _adjudicate(lane, tmp_path)
    assert out["replaces_ancestor_404"] == 1, out["outcomes"]
    assert out["adjudicated_unowned"] == 0 and out["owned_recorded"] == 0
    assert out["outcomes"][0]["detail"] == ROOT_UUID
    assert ("get_order_by_id", ROOT_UUID) in broker.calls
    assert _parked(lane.duckdb_path)["ex-fast"] == (None, None, None)  # resolved_at_utc IS NULL
    assert _attempts(lane.duckdb_path)["ex-fast"][1] == 1
    assert _tca_exec_ids(lane.duckdb_path) == []


def test_partial_fills_of_one_repegged_order_fetch_each_order_once(tmp_path: Path) -> None:
    eids = [f"ex-part-{i}" for i in range(4)]
    fills = [_fill(eid, HOP2_UUID, tx=NOW + timedelta(seconds=i)) for i, eid in enumerate(eids)]
    broker = _Broker(_repeg_chain("buy"), fills)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(
        lane.duckdb_path,
        [(eid, HOP2_UUID, NOW + timedelta(seconds=i)) for i, eid in enumerate(eids)],
    )

    out = _adjudicate(lane, tmp_path)
    assert out["owned_recorded"] == 4, out["outcomes"]
    assert _tca_exec_ids(lane.duckdb_path) == eids
    fetched = [c[1] for c in broker.calls if c[0] == "get_order_by_id"]
    # One HTTP lookup per unique order/ancestor across the whole run, not per fill.
    assert sorted(fetched) == sorted([HOP2_UUID, HOP1_UUID, ROOT_UUID])


def test_raising_row_is_still_attempt_stamped(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-own": _order("ord-own", "cid-own")},
        [_fill("ex-boom", "ord-boom")],
        errors={"ord-boom": RuntimeError("unexpected broker client bug")},
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-boom", "ord-boom", NOW)])
    assert _attempts(lane.duckdb_path)["ex-boom"] == (None, 0)

    with pytest.raises(RuntimeError, match="unexpected broker client bug"):
        _adjudicate(lane, tmp_path, now_utc=NOW + timedelta(hours=2))
    # The row raised, but was rotated so it can never wedge the head of the queue.
    naive = NOW.replace(tzinfo=None)
    assert _attempts(lane.duckdb_path)["ex-boom"] == (naive + timedelta(hours=2), 1)
    assert _parked(lane.duckdb_path)["ex-boom"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize(
    "raw",
    ["ord-1", f"{ROOT_UUID},not-a-uuid", f"{{{ROOT_UUID}}}", ROOT_UUID.replace("-", "")],
    ids=["plain", "mixed", "braced", "unhyphenated"],
)
def test_malformed_backfill_order_ids_rejected_at_parse_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    with pytest.raises(ValueError, match="non-UUID"):
        runner._parse_backfill_order_ids(raw)

    def _no_broker(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("broker lane must not be built")

    monkeypatch.setattr(runner, "_build_paper_adjudication_lane", _no_broker)
    argv = ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--backfill-order-ids", raw]
    monkeypatch.setattr("sys.argv", ["runner", "--manifest-dir", str(tmp_path), *argv])
    with pytest.raises(ValueError, match="non-UUID"):
        runner.main()


def test_canonical_backfill_order_ids_parse() -> None:
    # Uppercase ids are normalized to the broker's lowercase form, then deduplicated.
    assert runner._parse_backfill_order_ids(f"{ROOT_UUID}, {HOP1_UUID.upper()}") == [
        ROOT_UUID,
        HOP1_UUID,
    ]
    assert runner._parse_backfill_order_ids(
        f"{ROOT_UUID.upper()},{ROOT_UUID},{HOP1_UUID},{HOP1_UUID.upper()}"
    ) == [ROOT_UUID, HOP1_UUID]


def test_uppercase_backfill_order_id_recovers_lowercase_broker_order(tmp_path: Path) -> None:
    order = _order(HOP1_UUID, "cid-up")
    order.filled_qty = "1"
    broker = _Broker({HOP1_UUID: order}, [_fill("ex-up", HOP1_UUID)])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-up"])

    order_ids = runner._parse_backfill_order_ids(HOP1_UUID.upper())
    assert order_ids == [HOP1_UUID]
    out = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        order_ids=order_ids,
        lock_attempts=1,
        now_utc=NOW,
    )
    assert ("get_order_by_id", HOP1_UUID) in broker.calls
    assert ("get_order_by_id", HOP1_UUID.upper()) not in broker.calls
    (outcome,) = out["backfill_order_outcomes"]
    assert outcome["order_id"] == HOP1_UUID and outcome["status"] == "fetched"
    assert outcome["qty_mismatch"] is False
    assert out["backfill_order_ids_not_seen"] == []
    assert out["backfill_orders_not_found_404"] == [] and out["backfill_order_errors"] == []
    assert out["owned_recorded"] == 1
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-up"]


def _tca_override_flags(db: Path) -> dict[str, bool]:
    con = duckdb.connect(str(db))
    try:
        return {
            str(r[0]): bool(r[1])
            for r in con.execute(
                "SELECT execution_id, taken_under_paper_breaker_override FROM paper_tca_fills"
            ).fetchall()
        }
    finally:
        con.close()


@pytest.mark.parametrize("override", [True, False], ids=["override", "no_override"])
def test_repeg_owner_cid_carries_breaker_override_tag(tmp_path: Path, override: bool) -> None:
    broker = _Broker(_repeg_chain("buy"), [_fill("ex-repeg", HOP2_UUID)])
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        con.execute(
            "ALTER TABLE paper_entry_decisions "
            "ADD COLUMN taken_under_paper_breaker_override BOOLEAN DEFAULT FALSE"
        )
        con.execute(
            "UPDATE paper_entry_decisions SET taken_under_paper_breaker_override = ? "
            "WHERE client_order_id = ?",
            [override, ROOT_CID],
        )
    finally:
        con.close()
    _seed_parked(lane.duckdb_path, [("ex-repeg", HOP2_UUID, NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["owned_recorded"] == 1, out["outcomes"]
    # The fill's own cid is the broker-assigned REPEG_CID_2; the tag comes from the owner.
    assert _tca_override_flags(lane.duckdb_path) == {"ex-repeg": override}


@pytest.mark.parametrize(
    ("exit_cid", "dec_side", "origin", "stop_price", "fill_price", "row_side", "benchmark"),
    [
        # No stop_price of its own: benchmarked on the decision's active_stop.
        (
            f"stop-{HOP2_UUID}-deadbeef",
            "LONG",
            "TREND_ALIGNED_LONG",
            None,
            "117.25",
            "SELL",
            "118.500000",
        ),
        # A priced stop: benchmarked on its own stop_price, not on active_stop.
        (
            f"stop-{HOP2_UUID}-deadbeef",
            "LONG",
            "TREND_ALIGNED_LONG",
            Decimal("118.25"),
            "117.25",
            "SELL",
            "118.250000",
        ),
        (f"exit-{HOP2_UUID}", "SHORT", "DIRECT_SHORT_ETB", None, "122.75", "BUY", "121.500000"),
        (
            f"stop-{HOP2_UUID}-deadbeef",
            "SHORT",
            "DIRECT_SHORT_ETB",
            Decimal("121.75"),
            "122.75",
            "BUY",
            "121.750000",
        ),
    ],
    ids=["stop_long_fast", "stop_long_priced", "exit_short", "stop_short_priced"],
)
def test_stop_and_short_exits_of_replaced_entry_are_owned(
    tmp_path: Path,
    exit_cid: str,
    dec_side: str,
    origin: str,
    stop_price: Decimal | None,
    fill_price: str,
    row_side: str,
    benchmark: str,
) -> None:
    broker, lane = _fast_exit_setup(
        tmp_path,
        _repeg_chain("buy" if dec_side == "LONG" else "sell"),
        exit_cid=exit_cid,
        exit_side="sell" if dec_side == "LONG" else "buy",
        dec_side=dec_side,
        origin=origin,
        stop_price=stop_price,
        fill_price=fill_price,
    )

    out = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert out["owned_recorded"] == 1, out["outcomes"]
    assert out["adjudicated_unowned"] == 0
    assert _parked(lane.duckdb_path)["ex-fast"][1:] == ("owned_recorded", AUDIT)
    # The exit row by content: the closing side, its benchmark, the causal arrival midpoint and
    # the fill price are four different numbers, so no two columns can trade places.
    assert _tca_rows(lane.duckdb_path) == {
        "ex-fast": {
            "broker_order_id": "ord-fast",
            "side": row_side,
            "decision_price": Decimal(benchmark),
            "arrival_price": QUOTE_MID_PX,
            "fill_price": Decimal(fill_price).quantize(Decimal("0.000001")),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": False,
        }
    }
    for oid in (HOP2_UUID, HOP1_UUID, ROOT_UUID):
        assert ("get_order_by_id", oid) in broker.calls


@pytest.mark.parametrize("exit_side", ["buy", "sell"])
def test_exit_parent_side_disagreeing_with_decision_is_not_owned(
    tmp_path: Path, exit_side: str
) -> None:
    # A LONG decision whose cid sits on a SELL parent: an ``exit-<parent>`` of it is not that
    # entry's exit, whichever side the exit has. A parent's side must be the entry side of its
    # decision (LONG buys, SHORT sells) and the opposite of the fill's side.
    parent = _order(ROOT_UUID, ROOT_CID, side="sell")
    parent.legs = []
    broker, lane = _fast_exit_setup(
        tmp_path,
        {ROOT_UUID: parent},
        exit_cid=f"exit-{ROOT_UUID}",
        exit_side=exit_side,
        by_cid={ROOT_CID: parent},
    )

    out = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert out["owned_recorded"] == 0 and out["left_parked_value_error"] == 0, out["outcomes"]
    # The named-parent path read the parent and refused it. The candidate path refuses it too:
    # a BUY cannot exit a LONG decision, so that candidate is dropped before any lookup; a SELL
    # could, so the parent is read by client order id and refused for its own side. Nothing is
    # replaced, so either way it is a definite "no".
    assert ("get_order_by_id", ROOT_UUID) in broker.calls
    by_cid_lookups = [c for c in broker.calls if c[0] == "get_order_by_client_id"]
    assert by_cid_lookups == ([] if exit_side == "buy" else [("get_order_by_client_id", ROOT_CID)])
    # Not that decision's exit, yet an engine-named order (``exit-<id>``): never written off.
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_engine_order"]
    assert _parked(lane.duckdb_path)["ex-fast"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


class _OnceFailingBroker(_Broker):
    """Raises each injected order error once, then serves the order (a cleared transient)."""

    def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
        if oid in self.errors:
            self.calls.append(("get_order_by_id", oid))
            raise self.errors.pop(oid)
        return super().get_order_by_id(oid, _req)


@pytest.mark.parametrize("status", [503, 429])
def test_transient_ancestor_failure_is_not_negatively_cached(tmp_path: Path, status: int) -> None:
    fills = [
        _fill("ex-t0", HOP2_UUID, tx=NOW),
        _fill("ex-t1", HOP2_UUID, tx=NOW + timedelta(seconds=1)),
    ]
    broker = _OnceFailingBroker(_repeg_chain("buy"), fills, errors={ROOT_UUID: _http_error(status)})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(
        lane.duckdb_path,
        [("ex-t0", HOP2_UUID, NOW), ("ex-t1", HOP2_UUID, NOW + timedelta(seconds=1))],
    )

    out = _adjudicate(lane, tmp_path)
    by_eid = {o["execution_id"]: o["outcome"] for o in out["outcomes"]}
    assert by_eid == {"ex-t0": "left_parked_transient", "ex-t1": "owned_recorded"}, out
    # The transient root failure was not memoized: the next row in the same run re-fetched it.
    assert [c for c in broker.calls if c == ("get_order_by_id", ROOT_UUID)] == [
        ("get_order_by_id", ROOT_UUID),
        ("get_order_by_id", ROOT_UUID),
    ]
    assert _parked(lane.duckdb_path)["ex-t0"] == (None, None, None)
    assert _attempts(lane.duckdb_path)["ex-t0"][1] == 1
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-t1"]

    retry = _adjudicate(lane, tmp_path)
    assert retry["owned_recorded"] == 1, retry["outcomes"]
    assert _parked(lane.duckdb_path)["ex-t0"][1:] == ("owned_recorded", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-t0", "ex-t1"]


class _StampFailBroker(_Broker):
    """Arms ``fail_stamp`` on the order lookup, so the next attempt-stamp DuckDB open fails."""

    fail_stamp = False

    def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
        self.fail_stamp = True
        return super().get_order_by_id(oid, _req)


@pytest.mark.parametrize("status", [401, 503])
def test_attempt_stamp_failure_never_masks_primary_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    broker = _StampFailBroker({}, [_fill("ex-s", "ord-s")], errors={"ord-s": _http_error(status)})
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-s", "ord-s", NOW)])
    real_open = runner.open_bounded_duckdb

    def _open(*a: Any, **k: Any) -> Any:
        if broker.fail_stamp:
            raise RuntimeError("attempt stamp DuckDB open failed")
        return real_open(*a, **k)

    monkeypatch.setattr(runner, "open_bounded_duckdb", _open)
    if status == 401:
        # The primary auth failure propagates; the stamp failure is only logged.
        with pytest.raises(requests.exceptions.HTTPError):
            _adjudicate(lane, tmp_path)
    else:
        # No primary exception (the row stays parked as transient): the stamp failure surfaces.
        with pytest.raises(RuntimeError, match="attempt stamp"):
            _adjudicate(lane, tmp_path)


# ---------------------------------------------------------------------------
# PR #327 R2: OTO re-price stop legs (replaced_by forward), the replaced-chain safety net,
# re-priced exit-<parent> / stop-<parent> exits and reconcile_fills parking of unproven fills
# ---------------------------------------------------------------------------

LEG_UUID = "0a1b2c3d-0000-4000-8000-0000000000c1"
LEG_CID = "5d1e9a77-0000-4000-8000-0000000000c1"  # broker-assigned OTO leg cid
EXIT1_UUID = "0a1b2c3d-0000-4000-8000-0000000000e1"
EXIT2_UUID = "0a1b2c3d-0000-4000-8000-0000000000e2"


class _EchoQuoteData:
    """A causal quote stamped at the request's ``end`` for whichever symbol is asked."""

    def get_stock_quotes(self, req: Any) -> SimpleNamespace:
        ts = req.end if req.end.tzinfo is not None else req.end.replace(tzinfo=UTC)
        quote = SimpleNamespace(bid_price=119.9, ask_price=120.1, timestamp=ts)
        return SimpleNamespace(data={str(req.symbol_or_symbols): [quote]})


def _sim_lane(tmp_path: Path, sim: FaultInjectingAlpacaSim) -> paper_farm.AlpacaPaperLane:
    lane = _lane(tmp_path, sim, ledger=False)
    _seed_ledger_identity(lane.duckdb_path, str(sim.get_account().id))
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _set_breaker_override(lane.duckdb_path, ROOT_CID, True)
    return lane


def _sim_oto_reprice_then_stop_out(
    sim: FaultInjectingAlpacaSim,
    submit: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any, Any, list[dict[str, Any]]]:
    """Submit an OTO entry, re-price its parent, fill it, then let the native stop leg fill.

    ``submit`` sends the entry (the simulator's own ``submit_order`` when not given).
    """
    from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
    from alpaca.trading.requests import (
        GetOrderByIdRequest,
        LimitOrderRequest,
        ReplaceOrderRequest,
        StopLossRequest,
    )

    sim.set_price("NVDA", "120")
    root = (submit or sim.submit_order)(
        LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY,
            limit_price=119.0,
            time_in_force=TimeInForce.GTC,
            client_order_id=ROOT_CID,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=115.0),
        )
    )
    repriced = sim.replace_order_by_id(root.id, ReplaceOrderRequest(limit_price=120.5))
    sim.advance(1)  # the re-priced parent fills at 120
    sim.set_price("NVDA", "114")
    sim.advance(1)  # the native stop leg triggers and fills
    nested = GetOrderByIdRequest(nested=True)
    old = sim.get_order_by_id(root.id, nested)
    new = sim.get_order_by_id(repriced.id, nested)
    fills = sim.get("/account/activities/FILL", {"direction": "asc"})
    assert isinstance(fills, list)
    return old, new, repriced, [dict(f) for f in fills]


def test_sim_oto_parent_replace_mirrors_legs_on_root_and_replacement() -> None:
    # The receipt shape observed on paper: root ``replaced``, replacement ``filled``, and the
    # identical stop leg (same id and client_order_id) listed under both.
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    old, new, repriced, fills = _sim_oto_reprice_then_stop_out(sim)
    assert str(old.status.value) == "replaced" and old.replaced_by == repriced.id
    assert str(new.status.value) == "filled" and new.replaces == old.id
    assert new.client_order_id != ROOT_CID  # the replacement's cid is broker-assigned
    (old_leg,) = old.legs or []
    (new_leg,) = new.legs or []
    assert (old_leg.id, old_leg.client_order_id) == (new_leg.id, new_leg.client_order_id)
    assert str(new_leg.status.value) == "filled"
    assert [(f["side"], f["order_id"]) for f in fills] == [
        ("buy", str(repriced.id)),
        ("sell", str(new_leg.id)),
    ]
    assert sim.inspect_position("NVDA") is None


def _net_long_qty(db: Path) -> Decimal:
    con = duckdb.connect(str(db))
    try:
        row = con.execute(
            "SELECT COALESCE(SUM(CASE WHEN side = 'BUY' THEN filled_qty ELSE -filled_qty END), 0) "
            "FROM paper_tca_fills WHERE symbol = 'NVDA'"
        ).fetchone()
    finally:
        con.close()
    assert row is not None
    return Decimal(row[0])


def _assert_sim_stop_leg_rows(db: Path, repriced: Any, fills: list[dict[str, Any]]) -> None:
    """The re-priced entry row and its native stop-leg exit row, by content, and a flat symbol."""
    entry, stop = fills
    assert _tca_rows(db) == {
        entry["id"]: {
            "broker_order_id": str(repriced.id),
            "side": "BUY",
            "decision_price": DECISION_PX,
            "arrival_price": ARRIVAL_PX,
            "fill_price": Decimal("120.000000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": True,
        },
        stop["id"]: {
            "broker_order_id": stop["order_id"],
            "side": "SELL",  # the protective SELL exit
            "decision_price": Decimal("115.000000"),  # the leg's own stop_price
            "arrival_price": QUOTE_MID_PX,
            "fill_price": Decimal("114.000000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": False,
        },
    }
    assert _net_long_qty(db) == 0


def test_sim_oto_reprice_stop_leg_adjudicated_end_to_end(tmp_path: Path) -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    _old, _new, repriced, fills = _sim_oto_reprice_then_stop_out(sim)
    lane = _sim_lane(tmp_path, sim)
    _seed_parked(
        lane.duckdb_path,
        [(f["id"], f["order_id"], datetime.fromisoformat(f["transaction_time"])) for f in fills],
    )

    out = runner.adjudicate_parked_fills(
        lane,
        _EchoQuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=sim.now,
    )
    by_order = {o["order_id"]: o for o in out["outcomes"]}
    entry, stop = fills
    assert by_order[entry["order_id"]]["outcome"] == "owned_recorded", out["outcomes"]
    assert by_order[entry["order_id"]]["owner_cid"] == ROOT_CID
    assert by_order[stop["order_id"]]["outcome"] == "owned_recorded", out["outcomes"]
    assert out["adjudicated_unowned"] == 0 and out["unresolved_parked_fills_remaining"] == 0
    _assert_sim_stop_leg_rows(lane.duckdb_path, repriced, fills)


def test_sim_reconcile_fills_through_an_oto_reprice_records_both_fills(tmp_path: Path) -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    _old, _new, repriced, fills = _sim_oto_reprice_then_stop_out(sim)
    lane = _sim_lane(tmp_path, sim)

    runner.reconcile_fills(lane, _EchoQuoteData())
    _assert_sim_stop_leg_rows(lane.duckdb_path, repriced, fills)
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        parked = con.execute("SELECT COUNT(*) FROM paper_parked_fills").fetchone()
    finally:
        con.close()
    assert parked == (0,)


def _oto_stub_chain(layout: str) -> dict[str, SimpleNamespace]:
    """A re-priced OTO entry whose native stop leg ``LEG_UUID`` sits where ``layout`` says."""
    leg = SimpleNamespace(id=LEG_UUID, client_order_id=LEG_CID)
    root = _order(ROOT_UUID, ROOT_CID, side="buy")
    hop1 = _order(HOP1_UUID, REPEG_CID_1, side="buy", replaces=ROOT_UUID)
    hop2 = _order(HOP2_UUID, REPEG_CID_2, side="buy", replaces=HOP1_UUID)
    root.replaced_by = HOP1_UUID
    if layout == "mirrored":  # the observed receipt: the same leg under root and replacement
        root.legs, hop1.legs = [leg], [leg]
        chain = {ROOT_UUID: root, HOP1_UUID: hop1}
    elif layout == "moved":  # defensive: only the replacement lists the leg
        root.legs, hop1.legs = [], [leg]
        chain = {ROOT_UUID: root, HOP1_UUID: hop1}
    else:  # "moved_two_hops": re-priced twice, only the last replacement lists the leg
        hop1.replaced_by = HOP2_UUID
        root.legs, hop1.legs, hop2.legs = [], [], [leg]
        chain = {ROOT_UUID: root, HOP1_UUID: hop1, HOP2_UUID: hop2}
    stop_leg = _order(LEG_UUID, LEG_CID, side="sell")
    stop_leg.stop_price = Decimal("118.50")
    return {**chain, LEG_UUID: stop_leg}


@pytest.mark.parametrize("layout", ["mirrored", "moved", "moved_two_hops"])
def test_native_oto_stop_leg_of_repriced_entry_follows_replaced_by(
    tmp_path: Path, layout: str
) -> None:
    chain = _oto_stub_chain(layout)
    broker = _OwnedExitBroker(
        chain,
        [_fill("ex-leg", LEG_UUID, side="sell")],
        by_cid={ROOT_CID: chain[ROOT_UUID]},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-leg", LEG_UUID, NOW)])

    out = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert [o["outcome"] for o in out["outcomes"]] == ["owned_recorded"], out["outcomes"]
    assert out["adjudicated_unowned"] == 0
    assert _tca_rows(lane.duckdb_path)["ex-leg"]["side"] == "SELL"
    fetched = [c[1] for c in broker.calls if c[0] == "get_order_by_id"]
    expected_successors = {
        "mirrored": [],
        "moved": [HOP1_UUID],
        "moved_two_hops": [HOP1_UUID, HOP2_UUID],
    }[layout]
    # Mirrored legs prove ownership on the root itself; moved legs are found forward.
    assert [oid for oid in fetched if oid in {HOP1_UUID, HOP2_UUID}] == expected_successors


def test_replaced_candidate_parent_successor_404_stays_parked(tmp_path: Path) -> None:
    chain = _oto_stub_chain("moved")
    del chain[HOP1_UUID]  # the replacement is gone at the broker
    broker = _OwnedExitBroker(
        chain, [_fill("ex-leg", LEG_UUID, side="sell")], by_cid={ROOT_CID: chain[ROOT_UUID]}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-leg", LEG_UUID, NOW)])

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_parent_404"]
    assert out["outcomes"][0]["detail"] == HOP1_UUID
    assert _parked(lane.duckdb_path)["ex-leg"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("order_replaces", "left_parked_engine_order"),
        ("candidate_replaced", "adjudicated_unowned"),
        ("control_unreplaced", "adjudicated_unowned"),
    ],
)
def test_replaced_chain_unproven_fill_stays_parked_never_unowned(
    tmp_path: Path, case: str, expected: str
) -> None:
    # A manual SELL on a symbol with a LONG decision. A fill whose OWN order was re-priced stays
    # parked: its unnamed re-price overlaps the open decision on the symbol, so it may be the
    # engine's own replacement. A re-priced candidate parent whose chain was read to the end and
    # does not own the fill is a finished "no", exactly like the control with no replacement.
    root = _order(ROOT_UUID, ROOT_CID, side="buy")
    root.legs = []
    orders: dict[str, SimpleNamespace] = {ROOT_UUID: root}
    manual = _order("ord-man", "manual-sell-2", side="sell")
    if case == "order_replaces":
        manual.replaces = "ord-man-0"
        orders["ord-man-0"] = _order("ord-man-0", "manual-sell-1", side="sell")
    elif case == "candidate_replaced":
        root.replaced_by = HOP1_UUID
        hop1 = _order(HOP1_UUID, REPEG_CID_1, side="buy", replaces=ROOT_UUID)
        hop1.legs = []
        orders[HOP1_UUID] = hop1
    orders["ord-man"] = manual
    broker = _OwnedExitBroker(
        orders, [_fill("ex-man", "ord-man", side="sell")], by_cid={ROOT_CID: root}
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-man", "ord-man", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == [expected], out["outcomes"]
    assert _tca_exec_ids(lane.duckdb_path) == []
    if expected == "adjudicated_unowned":
        assert _parked(lane.duckdb_path)["ex-man"][1] == "adjudicated_unowned"
    else:
        assert out["adjudicated_unowned"] == 0
        assert _parked(lane.duckdb_path)["ex-man"] == (None, None, None)  # resolved_at IS NULL
        assert _attempts(lane.duckdb_path)["ex-man"][1] == 1


def test_replaced_fill_without_same_symbol_decision_is_never_unowned(tmp_path: Path) -> None:
    # Safety net (a) holds even with no same-symbol decision to test against.
    manual = _order("ord-amd", "manual-2", symbol="AMD", side="sell", replaces="ord-amd-0")
    broker = _Broker({"ord-amd": manual}, [_fill("ex-amd", "ord-amd", symbol="AMD", side="sell")])
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-amd", "ord-amd", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_replaced_unproven"]
    assert _parked(lane.duckdb_path)["ex-amd"] == (None, None, None)


@pytest.mark.parametrize(
    "exit1_cid",
    [f"exit-{HOP2_UUID}", f"stop-{HOP2_UUID}-deadbeef"],
    ids=["exit_parent", "stop_parent"],
)
def test_repriced_exit_of_replaced_entry_resolves_through_ancestor_cid(
    tmp_path: Path, exit1_cid: str
) -> None:
    # The harness exit (exit-<parent> / stop-<parent>-<hex>) was itself re-priced: the fill's
    # order carries a broker-assigned cid, and only its ``replaces`` ancestor names the parent.
    exit1 = _order(EXIT1_UUID, exit1_cid, side="sell")
    exit2 = _order(EXIT2_UUID, "9c0ffee0-0000-4000-8000-0000000000e2", side="sell")
    exit2.replaces = EXIT1_UUID
    exit2.submitted_at = NOW
    broker = _OwnedExitBroker(
        {**_repeg_chain("buy"), EXIT1_UUID: exit1, EXIT2_UUID: exit2},
        [_fill("ex-rp", EXIT2_UUID, side="sell")],
        by_cid={},  # the candidate fallback cannot prove it: only the ancestor cid can
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-rp", EXIT2_UUID, NOW)])

    out = runner.adjudicate_parked_fills(
        lane,
        _QuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=NOW + timedelta(hours=1),
    )
    assert [o["outcome"] for o in out["outcomes"]] == ["owned_recorded"], out["outcomes"]
    row = _tca_rows(lane.duckdb_path)["ex-rp"]
    # Recorded as the protective exit of the LONG (active_stop benchmark), never as an entry.
    assert row["side"] == "SELL" and row["decision_price"] == Decimal("118.500000")
    for oid in (EXIT1_UUID, HOP2_UUID, HOP1_UUID, ROOT_UUID):
        assert ("get_order_by_id", oid) in broker.calls


def test_replaced_exit_is_not_mistaken_for_an_entry_repeg(tmp_path: Path) -> None:
    # A re-priced SELL chain whose root carries the LONG entry decision's own client order id.
    # The walk does reach that decision, and the entry matcher refuses it on its side (a LONG
    # entry buys): the fill is neither an entry repeg nor written off as unowned.
    exit1 = _order(EXIT1_UUID, ROOT_CID, side="sell")
    exit1.legs = []
    exit2 = _order(EXIT2_UUID, "9c0ffee0-0000-4000-8000-0000000000e2", side="sell")
    exit2.replaces = EXIT1_UUID
    broker = _OwnedExitBroker(
        {EXIT1_UUID: exit1, EXIT2_UUID: exit2},
        [_fill("ex-ne", EXIT2_UUID, side="sell")],
        by_cid={ROOT_CID: exit1},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-ne", EXIT2_UUID, NOW)])

    out = _adjudicate(lane, tmp_path)
    # The chain was read to its root and head; its root cid is a decision's: the engine's order.
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_engine_order"]
    assert out["owned_recorded"] == 0 and out["adjudicated_unowned"] == 0
    assert out["left_parked_value_error"] == 0  # refused by the matcher, not by a later check
    assert out["outcomes"][0]["owner_cid"] is None
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert _parked(lane.duckdb_path)["ex-ne"] == (None, None, None)
    assert ("get_order_by_id", EXIT1_UUID) in broker.calls


def _parked_reasons(db: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    con = duckdb.connect(str(db))
    try:
        return {
            str(r[0]): (str(r[1]), json.loads(r[2]) if r[2] else {})
            for r in con.execute(
                "SELECT execution_id, reason, details_json FROM paper_parked_fills "
                "WHERE resolved_at_utc IS NULL ORDER BY execution_id"
            ).fetchall()
        }
    finally:
        con.close()


def _parked_rows(db: Path) -> dict[str, dict[str, Any]]:
    """Every ``paper_parked_fills`` row of the lane, keyed by execution id (full content)."""
    cols = (
        "order_id",
        "symbol",
        "side",
        "qty",
        "price",
        "reason",
        "parked_at_utc",
        "resolved_at_utc",
        "resolution_reason",
        "resolution_audit_ref",
    )
    con = duckdb.connect(str(db))
    try:
        rows = con.execute(
            "SELECT execution_id, order_id, symbol, side, qty, price, reason, parked_at_utc, "
            "resolved_at_utc, resolution_reason, resolution_audit_ref, details_json "
            "FROM paper_parked_fills WHERE lane = ? ORDER BY execution_id",
            [LANE],
        ).fetchall()
    finally:
        con.close()
    return {
        str(r[0]): {
            **dict(zip(cols, r[1:-1], strict=True)),
            "details": json.loads(r[-1]) if r[-1] else {},
        }
        for r in rows
    }


def _cursor_token(db: Path) -> tuple[Any, ...] | None:
    """``(page_token, last_reconcile_ok_utc)`` of the lane's activity cursor, if any."""
    con = duckdb.connect(str(db))
    try:
        tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
        if "paper_activity_cursor" not in tables:
            return None
        return con.execute(
            "SELECT page_token, last_reconcile_ok_utc FROM paper_activity_cursor WHERE account = ?",
            [LANE],
        ).fetchone()
    finally:
        con.close()


def _unattributable_log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        rec.getMessage()
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "recorded unattributable fill" in rec.getMessage()
    ]


# ---------------------------------------------------------------------------
# PR #327 R3: purged broker orders (404) in reconcile_fills are terminal, counted rows
# ---------------------------------------------------------------------------

REPLACER_UUID = "0a1b2c3d-0000-4000-8000-0000000000d1"  # the order that replaced the fill's own


def _purged_case(
    case: str,
) -> tuple[dict[str, SimpleNamespace], dict[str, Any], tuple[str, dict[str, Any]]]:
    """Orders, the fill and the expected ``(resolution_reason, details)`` of one 404 shape."""
    if case == "ancestor_404":
        # A re-priced fill whose ``replaces`` ancestor is gone at the broker.
        return (
            {HOP2_UUID: _repeg_chain("buy")[HOP2_UUID]},
            _fill("ex-anc", HOP2_UUID),
            (
                "unattributable_ancestor_404",
                {
                    "missing_order_id": HOP1_UUID,
                    "replaces": HOP1_UUID,
                    "client_order_id": REPEG_CID_2,
                },
            ),
        )
    if case == "parent_404":
        # An exit whose candidate parent (the decision's order) is gone at the broker.
        exit_order = _order("ord-x", "manual-stop-r3", side="sell")
        exit_order.stop_price = Decimal("118.50")
        return (
            {"ord-x": exit_order},
            _fill("ex-par", "ord-x", side="sell"),
            (
                "unattributable_parent_404",
                {"missing_order_ids": [ROOT_CID], "client_order_id": "manual-stop-r3"},
            ),
        )
    # The fill's own order is gone at the broker.
    return (
        {},
        _fill("ex-own", "ord-gone"),
        ("unattributable_order_404", {"missing_order_id": "ord-gone"}),
    )


@pytest.mark.parametrize("case", ["ancestor_404", "parent_404", "order_404"])
def test_reconcile_fills_records_a_purged_order_fill_as_a_terminal_counted_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    orders, fill, (reason, details) = _purged_case(case)
    broker = _OwnedExitBroker(orders, [fill], by_cid={})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    with caplog.at_level(logging.WARNING, logger=runner.LOG.name):
        assert runner.reconcile_fills(lane, _QuoteData()) == 0

    # One terminal row: resolved at insert, the reason and the missing order id on it.
    rows = _parked_rows(lane.duckdb_path)
    assert set(rows) == {fill["id"]}
    row = rows[fill["id"]]
    assert (row["reason"], row["resolution_reason"], row["details"]) == (reason, reason, details)
    assert row["resolved_at_utc"] is not None and row["resolved_at_utc"] == row["parked_at_utc"]
    assert row["resolution_audit_ref"] is None
    assert (row["order_id"], row["symbol"], row["side"], row["qty"], row["price"]) == (
        fill["order_id"],
        "NVDA",
        fill["side"],
        1.0,
        120.0,
    )
    assert _tca_exec_ids(lane.duckdb_path) == []
    # Not an open fault: nothing unresolved, no fault counted, the pass is clean.
    assert _parked_reasons(lane.duckdb_path) == {}
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_parked_fills_count"] == 0 and outcome["error"] is None
    assert lane.counters.get("reconcile_faults", 0) == 0
    # The same checkpoint moved the cursor past the fill and kept the clean stamp.
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == fill["id"] and cursor[1] is not None
    # Counted in the lane status next to the adjudicated-unowned count.
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["unattributable_fills_count"] == 1
    assert status["unattributable_fills_by_reason"] == {
        label: int(label == reason) for label in paper_farm.UNATTRIBUTABLE_FILL_RESOLUTION_REASONS
    }
    assert status["adjudicated_unowned_fills_count"] == 0
    assert status["unresolved_parked_fills_count"] == 0 and status["reconcile_status"] == "OK"
    # One WARNING naming the lane, the execution, the order and the reason.
    (line,) = _unattributable_log_lines(caplog)
    assert all(part in line for part in (LANE, fill["id"], fill["order_id"], reason))


class _PagedFillBroker(_OwnedExitBroker):
    """Serves the FILL activities after ``page_token``, as the broker does."""

    def get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("get", path))
        self.params.append(dict(params))
        ids = [f["id"] for f in self.fills]
        token = params.get("page_token")
        start = ids.index(token) + 1 if token in ids else 0
        return [dict(f) for f in self.fills[start:]]


def test_second_reconcile_pass_over_the_same_purged_fills_inserts_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # All three purged shapes on one page: own order, ``replaces`` ancestor, candidate parent.
    orders: dict[str, SimpleNamespace] = {}
    fills: list[dict[str, Any]] = []
    expected: dict[str, str] = {}
    for i, case in enumerate(["order_404", "ancestor_404", "parent_404"]):
        case_orders, fill, (reason, _details) = _purged_case(case)
        orders.update(case_orders)
        fill["transaction_time"] = (NOW + timedelta(seconds=i)).isoformat()
        fills.append(fill)
        expected[fill["id"]] = reason
    broker = _PagedFillBroker(orders, fills, by_cid={})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    with caplog.at_level(logging.WARNING, logger=runner.LOG.name):
        assert runner.reconcile_fills(lane, _QuoteData()) == 0
    first = _parked_rows(lane.duckdb_path)
    assert {eid: row["resolution_reason"] for eid, row in first.items()} == expected
    assert all(row["resolved_at_utc"] is not None for row in first.values())
    assert len(_unattributable_log_lines(caplog)) == 3
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == fills[-1]["id"] and cursor[1] is not None

    # A second pass with nothing new at the broker, then a replay of the very same fills (the
    # cursor rewound): no row is inserted and no existing row is rewritten.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=runner.LOG.name):
        assert runner.reconcile_fills(lane, _QuoteData()) == 0
        assert _parked_rows(lane.duckdb_path) == first
        con = duckdb.connect(str(lane.duckdb_path))
        try:
            con.execute("DELETE FROM paper_activity_cursor")
        finally:
            con.close()
        assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _parked_rows(lane.duckdb_path) == first
    assert _unattributable_log_lines(caplog) == []
    assert broker.params[-1].get("page_token") is None  # the replay really re-read the fills
    replayed = _cursor_token(lane.duckdb_path)
    assert replayed is not None and replayed[0] == fills[-1]["id"]
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert lane.counters.get("reconcile_faults", 0) == 0
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["unattributable_fills_count"] == 3
    assert status["unresolved_parked_fills_count"] == 0


def test_purged_fill_row_is_written_by_the_checkpoint_that_moves_the_cursor(
    tmp_path: Path,
) -> None:
    # A purged-order fill, then an owned entry fill, then a fill whose order lookup fails (503):
    # the abort checkpoint moves the cursor to the last completed fill and writes the terminal
    # row in that same transaction.
    fills = [
        _fill("ex-gone", "ord-gone"),
        _fill("ex-own", "ord-own", tx=NOW + timedelta(seconds=1)),
        _fill("ex-boom", "ord-boom", tx=NOW + timedelta(seconds=2)),
    ]
    broker = _OwnedExitBroker(
        {"ord-own": _order("ord-own", ROOT_CID)},
        fills,
        errors={"ord-boom": _http_error(503)},
        by_cid={},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    with pytest.raises(requests.exceptions.HTTPError):
        runner.reconcile_fills(lane, _QuoteData())
    rows = _parked_rows(lane.duckdb_path)
    assert set(rows) == {"ex-gone"}
    assert rows["ex-gone"]["resolution_reason"] == "unattributable_order_404"
    assert rows["ex-gone"]["resolved_at_utc"] is not None
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-own"]
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-own"
    assert cursor[1] is None  # an aborted pass never claims a clean reconcile


@pytest.mark.parametrize("kind", ["terminal_order_404", "open_replaced_unproven"])
def test_parked_row_and_cursor_move_commit_or_roll_back_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    if kind == "terminal_order_404":
        orders: dict[str, SimpleNamespace] = {}
    else:
        replaced = _order("ord-atom", "untracked-entry")
        replaced.replaced_by = REPLACER_UUID
        orders = {"ord-atom": replaced, ROOT_UUID: _order(ROOT_UUID, ROOT_CID)}
    broker = _OwnedExitBroker(
        orders,
        [_fill("ex-atom", "ord-atom")],
        by_cid={ROOT_CID: orders[ROOT_UUID]} if ROOT_UUID in orders else {},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    real_count = runner._count_unresolved_parked_fills
    seen = {"calls": 0}

    def _fail_inside_checkpoint(conn: Any, lane_account: str) -> int:
        seen["calls"] += 1
        if seen["calls"] == 2:  # the count taken inside the checkpoint transaction
            raise duckdb.IOException("simulated failure inside the checkpoint transaction")
        return real_count(conn, lane_account)

    monkeypatch.setattr(runner, "_count_unresolved_parked_fills", _fail_inside_checkpoint)
    with pytest.raises(duckdb.IOException, match="inside the checkpoint transaction"):
        runner.reconcile_fills(lane, _QuoteData())
    # Rolled back as one: no row without its cursor move, no cursor move without its row.
    assert _parked_rows(lane.duckdb_path) == {}
    assert _cursor_token(lane.duckdb_path) is None

    monkeypatch.undo()
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    row = _parked_rows(lane.duckdb_path)["ex-atom"]
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-atom"
    if kind == "terminal_order_404":
        assert row["resolution_reason"] == "unattributable_order_404"
        assert row["resolved_at_utc"] is not None and cursor[1] is not None
    else:
        assert (row["reason"], row["resolved_at_utc"]) == ("replaced_chain_unproven", None)
        assert cursor[1] is None  # an open fault withholds the clean stamp


# ---------------------------------------------------------------------------
# PR #327 R3 P1: the fill's own ``replaced_by`` (filled partly, then re-priced) is in the net
# ---------------------------------------------------------------------------


def _adjudicate_with_quotes(
    lane: paper_farm.AlpacaPaperLane, tmp_path: Path, **kw: Any
) -> dict[str, Any]:
    kw.setdefault("now_utc", NOW + timedelta(hours=1))
    return runner.adjudicate_parked_fills(
        lane, _QuoteData(), manifest_dir=tmp_path, audit_ref=AUDIT, lock_attempts=1, **kw
    )


def _replaced_by_case(
    case: str,
) -> tuple[dict[str, SimpleNamespace], dict[str, Any], dict[str, SimpleNamespace]]:
    """An order without a decision id that filled partly and was then re-priced.

    Its ``replaces`` is empty and its ``replaced_by`` names the replacement; the control is the
    same sell without any replacement reference.
    """
    root = _order(ROOT_UUID, ROOT_CID, side="buy")
    root.legs = []
    if case == "buy_entry_same_symbol":
        # An entry-side order the ledger holds no decision for.
        order = _order("ord-pf", "untracked-entry", side="buy")
    elif case == "no_same_symbol_decision":
        order = _order("ord-pf", "9c0ffee0-0000-4000-8000-0000000000d0", symbol="AMD", side="sell")
    else:
        # A stop that filled partly and was then re-priced.
        order = _order("ord-pf", "9c0ffee0-0000-4000-8000-0000000000d0", side="sell")
        order.stop_price = Decimal("118.25")
        if case == "successor_listed_as_leg":
            # The entry lists the stop's replacement as its leg: the replaced stop was that leg.
            root.legs = [SimpleNamespace(id=REPLACER_UUID)]
    if case != "control_not_replaced":
        order.replaced_by = REPLACER_UUID
    fill = _fill("ex-pf", "ord-pf", symbol=order.symbol, side=order.side.value, price="117.25")
    orders = {ROOT_UUID: root, "ord-pf": order}
    if case == "successor_listed_as_leg":
        # The re-price itself, read by the uncapped adjudicator (a member of the stop's chain).
        orders[REPLACER_UUID] = _order(
            REPLACER_UUID, "9c0ffee0-0000-4000-8000-0000000000d1", side="sell", replaces="ord-pf"
        )
    return orders, fill, {ROOT_CID: root}


_REPLACED_BY_CASES = [
    ("successor_listed_as_leg", "owned"),
    ("sell_unlisted_same_symbol", "unproven"),
    ("buy_entry_same_symbol", "unproven"),
    ("no_same_symbol_decision", "unproven"),
    ("control_not_replaced", "unowned"),
]
# The replaced stop leg, owned at no extra lookup through its successor on the parent's legs.
_REPLACED_LEG_ROW = {
    "ex-pf": {
        "broker_order_id": "ord-pf",
        "side": "SELL",
        "decision_price": Decimal("118.250000"),  # the stop's own stop_price
        "arrival_price": QUOTE_MID_PX,
        "fill_price": Decimal("117.250000"),
        "filled_qty": Decimal("1.000000"),
        "taken_under_paper_breaker_override": False,
    }
}


@pytest.mark.parametrize(("case", "verdict"), _REPLACED_BY_CASES)
def test_adjudicator_routes_a_partly_filled_then_replaced_order(
    tmp_path: Path, case: str, verdict: str
) -> None:
    orders, fill, by_cid = _replaced_by_case(case)
    broker = _OwnedExitBroker(orders, [fill], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-pf", "ord-pf", NOW)])
    expected = {
        "owned": "owned_recorded",
        "unproven": "left_parked_replaced_unproven",
        "unowned": "adjudicated_unowned",
    }[verdict]

    before = _db_fingerprint(lane.duckdb_path)
    dry = _adjudicate_with_quotes(lane, tmp_path, dry_run=True)
    assert [o["outcome"] for o in dry["outcomes"]] == [expected], dry["outcomes"]
    assert _db_fingerprint(lane.duckdb_path) == before  # a dry run writes nothing

    out = _adjudicate_with_quotes(lane, tmp_path)  # the real, un-monkeypatched exit_context
    assert [o["outcome"] for o in out["outcomes"]] == [expected], out["outcomes"]
    if verdict == "owned":
        # Provably owned, so it must not end parked: recorded once, as the protective exit.
        assert _tca_rows(lane.duckdb_path) == _REPLACED_LEG_ROW
        assert _parked(lane.duckdb_path)["ex-pf"][1:] == ("owned_recorded", AUDIT)
        # Uncapped, the re-price is read (once per run) and proven a member of the stop's chain.
        assert broker.calls.count(("get_order_by_id", REPLACER_UUID)) == 2  # dry run, real run
        return
    assert _tca_exec_ids(lane.duckdb_path) == []
    if verdict == "unproven":
        assert out["adjudicated_unowned"] == 0
        assert out["outcomes"][0]["detail"] == f"replaces=;replaced_by={REPLACER_UUID}"
        assert _parked(lane.duckdb_path)["ex-pf"] == (None, None, None)  # resolved_at IS NULL
        assert _attempts(lane.duckdb_path)["ex-pf"][1] == 1
    else:
        # Only an order outside any replacement chain is definitely "not ours".
        assert _parked(lane.duckdb_path)["ex-pf"][1:] == ("adjudicated_unowned", AUDIT)


@pytest.mark.parametrize(("case", "verdict"), _REPLACED_BY_CASES)
def test_reconcile_fills_routes_a_partly_filled_then_replaced_order(
    tmp_path: Path, case: str, verdict: str
) -> None:
    orders, fill, by_cid = _replaced_by_case(case)
    broker = _OwnedExitBroker(orders, [fill], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == int(verdict == "owned")
    rows = _parked_rows(lane.duckdb_path)
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-pf"  # the cursor moved with the verdict
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None
    if verdict == "owned":
        # Owned: recorded once, never parked. Clean.
        assert _tca_rows(lane.duckdb_path) == _REPLACED_LEG_ROW
        assert rows == {}
        assert outcome["reconcile_clean"] is True and cursor[1] is not None
        assert lane.counters.get("reconcile_faults", 0) == 0
        return
    if verdict == "unowned":
        # Updated for Item 1027 (B-1027w): unrecognized fills are no longer skipped cleanly;
        # they are parked as open ``unrecognized_fill`` faults atomically with the cursor advance
        # and never written to ``paper_tca_fills``.
        assert _tca_exec_ids(lane.duckdb_path) == []
        assert set(rows) == {"ex-pf"}
        assert rows["ex-pf"]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
        assert rows["ex-pf"]["resolved_at_utc"] is None
        assert outcome["reconcile_clean"] is False
        assert outcome["reconcile_parked_fills_count"] == 1
        return
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert set(rows) == {"ex-pf"}
    row = rows["ex-pf"]
    assert (row["reason"], row["resolved_at_utc"], row["resolution_reason"]) == (
        "replaced_chain_unproven",
        None,
        None,
    )
    assert row["details"] == {
        "replaces_order_ids": [],
        "replaced_by_order_id": REPLACER_UUID,
        "client_order_id": orders["ord-pf"].client_order_id,
    }
    assert (row["order_id"], row["symbol"], row["side"]) == ("ord-pf", fill["symbol"], fill["side"])
    # An open fault: counted as unresolved, the pass is not clean, no clean stamp.
    assert outcome["reconcile_clean"] is False and outcome["reconcile_parked_fills_count"] == 1
    assert lane.counters["reconcile_faults"] == 1 and cursor[1] is None
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["reconcile_status"] == "FAILING" and status["unattributable_fills_count"] == 0
    # The adjudicator then keeps the open row parked; it never stamps it unowned.
    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_replaced_unproven"]
    assert _parked(lane.duckdb_path)["ex-pf"] == (None, None, None)


@pytest.mark.parametrize("ref", ["replaces", "replaced_by"])
def test_a_purged_candidate_parent_never_writes_off_an_order_in_a_replacement_chain(
    tmp_path: Path, ref: str
) -> None:
    # The decision's own order is gone at the broker (404), which alone would make the fill a
    # terminal unattributable row. The fill's order is one hop of a replacement chain, though,
    # so the unproven re-price outranks the purge: it stays an open fault.
    order = _order("ord-pf", "9c0ffee0-0000-4000-8000-0000000000d0", side="sell")
    order.stop_price = Decimal("118.50")
    orders = {"ord-pf": order}
    if ref == "replaces":
        order.replaces = "ord-prev"
        orders["ord-prev"] = _order("ord-prev", "9c0ffee0-0000-4000-8000-0000000000d9", side="sell")
    else:
        order.replaced_by = REPLACER_UUID
    broker = _OwnedExitBroker(orders, [_fill("ex-pf", "ord-pf", side="sell")], by_cid={})
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert ("get_order_by_client_id", ROOT_CID) in broker.calls  # the candidate did 404
    row = _parked_rows(lane.duckdb_path)["ex-pf"]
    assert (row["reason"], row["resolved_at_utc"], row["resolution_reason"]) == (
        "replaced_chain_unproven",
        None,
        None,
    )
    assert row["details"] == {
        "replaces_order_ids": ["ord-prev"] if ref == "replaces" else [],
        "replaced_by_order_id": REPLACER_UUID if ref == "replaced_by" else None,
        "missing_order_ids": [ROOT_CID],
        "client_order_id": order.client_order_id,
    }
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert lane.counters["reconcile_faults"] == 1
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["unattributable_fills_count"] == 0 and status["reconcile_status"] == "FAILING"
    assert _tca_exec_ids(lane.duckdb_path) == []


@pytest.mark.parametrize("ref", ["replaces", "replaced_by"])
def test_a_bare_none_verdict_never_writes_off_an_order_in_a_replacement_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    # The callers' own net: even an ``exit_context`` that answers a bare "not ours" (``None``)
    # cannot write off an order that replaces another or was itself replaced.
    order = _order("ord-x", "manual-x", side="sell")
    setattr(order, ref, REPLACER_UUID)
    broker = _Broker({"ord-x": order}, [_fill("ex-x", "ord-x", side="sell")])
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    monkeypatch.setattr(runner, "exit_context", lambda *_a, **_k: None)

    assert runner.reconcile_fills(lane) == 0
    assert _parked_reasons(lane.duckdb_path)["ex-x"] == (
        "replaced_chain_unproven",
        {
            "replaces_order_ids": [REPLACER_UUID] if ref == "replaces" else [],
            "replaced_by_order_id": REPLACER_UUID if ref == "replaced_by" else None,
            "client_order_id": "manual-x",
        },
    )
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-x" and cursor[1] is None

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_replaced_unproven"]
    assert out["adjudicated_unowned"] == 0
    assert _parked(lane.duckdb_path)["ex-x"] == (None, None, None)
    assert _tca_exec_ids(lane.duckdb_path) == []


# ---------------------------------------------------------------------------
# PR #327 R3 M2: a re-priced candidate whose check finished without an owner is a plain "no"
# ---------------------------------------------------------------------------

MANUAL_UUID = "0a1b2c3d-0000-4000-8000-0000000000f1"
MANUAL_CID = "7e57ab1e-0000-4000-8000-0000000000f1"  # broker-assigned: no leg, no named exit


def _unrelated_sell_after_reprice(
    layout: str,
) -> tuple[dict[str, SimpleNamespace], dict[str, Any], dict[str, SimpleNamespace]]:
    """A re-priced LONG entry (``layout`` places its stop leg) and an unrelated SELL fill."""
    chain = _oto_stub_chain(layout)
    manual = _order(MANUAL_UUID, MANUAL_CID, side="sell")  # e.g. a close_all_positions flatten
    fill = _fill("ex-man", MANUAL_UUID, side="sell", price="117.25")
    return {**chain, MANUAL_UUID: manual}, fill, {ROOT_CID: chain[ROOT_UUID]}


def test_observe_skips_an_unrelated_fill_after_a_repriced_entry(tmp_path: Path) -> None:
    # Updated for Item 1027 (B-1027w): an unrelated SELL that is neither a leg nor a named exit
    # is still never written to ``paper_tca_fills`` and never reads the replacement, but is now
    # parked as an open ``unrecognized_fill`` fault atomically with the cursor advance instead of
    # being silently skipped with ``reconcile_clean=True``.
    orders, fill, by_cid = _unrelated_sell_after_reprice("mirrored")
    broker = _OwnedExitBroker(orders, [fill], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _tca_exec_ids(lane.duckdb_path) == []
    parked = _parked_rows(lane.duckdb_path)
    assert set(parked) == {"ex-man"}
    assert parked["ex-man"]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert parked["ex-man"]["resolved_at_utc"] is None
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-man"
    # Judged on the root alone, like any candidate: the replacement was never read.
    assert ("get_order_by_id", HOP1_UUID) not in broker.calls


@pytest.mark.parametrize("layout", ["mirrored", "moved"])
def test_adjudicator_resolves_an_unrelated_fill_after_a_repriced_entry_as_unowned(
    tmp_path: Path, layout: str
) -> None:
    # (b) The same fill, already parked: the candidate's check finishes, so it is "not ours".
    # (c) Legs only on the replacement and the fill is not one of them: the forward walk reads
    # the replacement, finds nothing, and that finished walk is a "no" as well.
    orders, fill, by_cid = _unrelated_sell_after_reprice(layout)
    broker = _OwnedExitBroker(orders, [fill], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-man", MANUAL_UUID, NOW)])

    out = _adjudicate_with_quotes(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["adjudicated_unowned"], out["outcomes"]
    assert out["unresolved_parked_fills_remaining"] == 0
    stamped = _parked(lane.duckdb_path)["ex-man"]
    assert stamped[0] is not None and stamped[1:] == ("adjudicated_unowned", AUDIT)
    assert _tca_exec_ids(lane.duckdb_path) == []
    # The uncapped adjudicator did follow replaced_by to the end of the chain.
    assert ("get_order_by_id", HOP1_UUID) in broker.calls
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["adjudicated_unowned_fills_count"] == 1
    assert status["unresolved_parked_fills_count"] == 0


@pytest.mark.parametrize("stopper", ["hop_limit", "cycle"])
def test_adjudicator_keeps_a_fill_parked_when_the_forward_walk_cannot_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopper: str
) -> None:
    # (d) The forward walk is stopped before the end of the chain (the hop limit, or a cyclic
    # chain): the candidate's check did not finish, so the fill stays parked.
    orders, fill, by_cid = _unrelated_sell_after_reprice("moved_two_hops")
    if stopper == "cycle":
        orders[HOP2_UUID].replaced_by = ROOT_UUID
    else:
        real_exit_context: Any = runner.exit_context

        def _one_hop(*args: Any, **kwargs: Any) -> Any:
            return real_exit_context(*args, **{**kwargs, "max_replaces_hops": 1})

        monkeypatch.setattr(runner, "exit_context", _one_hop)
    broker = _OwnedExitBroker(orders, [fill], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-man", MANUAL_UUID, NOW)])

    out = _adjudicate_with_quotes(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_deferred"], out["outcomes"]
    assert out["outcomes"][0]["detail"] == f"replaces chain cyclic={stopper == 'cycle'}"
    assert out["adjudicated_unowned"] == 0
    assert _parked(lane.duckdb_path)["ex-man"] == (None, None, None)  # resolved_at IS NULL
    assert _attempts(lane.duckdb_path)["ex-man"][1] == 1
    assert _tca_exec_ids(lane.duckdb_path) == []


# ---------------------------------------------------------------------------
# PR #327 R3 M1: under the candidate cap a re-priced candidate costs what any candidate costs
# ---------------------------------------------------------------------------


def test_observe_reaches_the_third_repriced_candidate_within_the_lookup_cap(
    tmp_path: Path,
) -> None:
    # Three LONG decisions on one symbol, each an OTO entry re-priced once; root and replacement
    # both list their own stop leg. The stop leg of the OLDEST decision fills. Candidates are
    # tried newest first at two lookups each, so the default cap of six reaches the third.
    orders: dict[str, SimpleNamespace] = {}
    by_cid: dict[str, SimpleNamespace] = {}
    cids = [f"noesis-2a200407-d{n}" for n in (1, 2, 3)]  # d1 is the oldest decision
    for n, cid in enumerate(cids, start=1):
        root_id = f"0a1b2c3d-0000-4000-8000-0000000001{n}0"
        repl_id = f"0a1b2c3d-0000-4000-8000-0000000001{n}1"
        leg = SimpleNamespace(id=f"0a1b2c3d-0000-4000-8000-0000000001{n}9")
        root = _order(root_id, cid, side="buy")
        repl = _order(repl_id, f"3fa3ae17-0000-4000-8000-0000000001{n}1", replaces=root_id)
        root.replaced_by = repl_id
        root.legs, repl.legs = [leg], [leg]  # the observed receipt: mirrored on both
        orders.update({root_id: root, repl_id: repl})
        by_cid[cid] = root
    oldest_leg_id = "0a1b2c3d-0000-4000-8000-000000000119"
    stop_leg = _order(oldest_leg_id, "5d1e9a77-0000-4000-8000-000000000119", side="sell")
    stop_leg.stop_price = Decimal("118.25")
    orders[oldest_leg_id] = stop_leg
    broker = _OwnedExitBroker(
        orders, [_fill("ex-leg", oldest_leg_id, side="sell", price="117.25")], by_cid=by_cid
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(
        lane.duckdb_path, [(cid, "NVDA", "LONG", "TREND_ALIGNED_LONG") for cid in cids]
    )
    con = duckdb.connect(str(lane.duckdb_path))
    try:
        for n, cid in enumerate(cids):
            con.execute(
                "UPDATE paper_entry_decisions SET decided_at = ? WHERE client_order_id = ?",
                [NOW - timedelta(minutes=30 - n), cid],
            )
    finally:
        con.close()

    assert runner.reconcile_fills(lane, _QuoteData()) == 1  # the default cap of 6 lookups
    assert _tca_rows(lane.duckdb_path) == {
        "ex-leg": {
            "broker_order_id": oldest_leg_id,
            "side": "SELL",
            "decision_price": Decimal("118.250000"),
            "arrival_price": QUOTE_MID_PX,
            "fill_price": Decimal("117.250000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": False,
        }
    }
    assert _parked_rows(lane.duckdb_path) == {}
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_exit_context_capped"] == 0
    # Exactly the lookups an un-replaced candidate costs: the fill's own order, then per
    # candidate (newest first) one by client order id and one nested by id. No replacement read.
    lookups = [c for c in broker.calls if c[0].startswith("get_order")]
    assert lookups == [
        ("get_order_by_id", oldest_leg_id),
        *[
            call
            for cid in reversed(cids)
            for call in (("get_order_by_client_id", cid), ("get_order_by_id", str(by_cid[cid].id)))
        ],
    ]
    assert len(lookups) - 1 == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER == 6


# ---------------------------------------------------------------------------
# PR #327 R3 P2: a ``replaced_by`` successor must be a member of the parent's chain, and a
# successor-named ``exit-<id>`` market exit is benchmarked on ``active_stop``
# ---------------------------------------------------------------------------

OTHER_CID = "noesis-7b310998-amd"


@pytest.mark.parametrize(
    ("tamper", "owned"),
    [
        ("consistent", True),
        ("backlink_absent", True),
        ("symbol_mismatch", False),
        ("side_mismatch", False),
        ("backlink_mismatch", False),
        ("foreign_decision_cid", False),
    ],
)
def test_replaced_by_successor_must_be_a_member_of_the_candidate_parents_chain(
    tmp_path: Path, tamper: str, owned: bool
) -> None:
    chain = _oto_stub_chain("moved")  # only the successor HOP1 lists the stop leg
    hop1 = chain[HOP1_UUID]
    if tamper == "backlink_absent":
        hop1.replaces = None  # the forward link alone still names it as the re-price
    elif tamper == "symbol_mismatch":
        hop1.symbol = "AMD"
    elif tamper == "side_mismatch":
        hop1.side = SimpleNamespace(value="sell_short")
    elif tamper == "backlink_mismatch":
        hop1.replaces = HOP2_UUID  # it says it replaced some other order
    elif tamper == "foreign_decision_cid":
        hop1.client_order_id = OTHER_CID  # it is another entry decision's order
    broker = _OwnedExitBroker(
        chain,
        [_fill("ex-leg", LEG_UUID, side="sell", price="117.25")],
        by_cid={ROOT_CID: chain[ROOT_UUID]},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(
        lane.duckdb_path,
        [
            (ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG"),
            (OTHER_CID, "AMD", "LONG", "TREND_ALIGNED_LONG"),
        ],
    )
    _seed_parked(lane.duckdb_path, [("ex-leg", LEG_UUID, NOW)])

    out = _adjudicate_with_quotes(lane, tmp_path)
    assert ("get_order_by_id", HOP1_UUID) in broker.calls  # the successor was read
    if owned:
        assert [o["outcome"] for o in out["outcomes"]] == ["owned_recorded"], out["outcomes"]
        assert _tca_rows(lane.duckdb_path) == {
            "ex-leg": {
                "broker_order_id": LEG_UUID,
                "side": "SELL",
                "decision_price": Decimal("118.500000"),  # the leg's own stop_price
                "arrival_price": QUOTE_MID_PX,
                "fill_price": Decimal("117.250000"),
                "filled_qty": Decimal("1.000000"),
                "taken_under_paper_breaker_override": False,
            }
        }
        assert _parked(lane.duckdb_path)["ex-leg"][1:] == ("owned_recorded", AUDIT)
    else:
        # Not this parent's re-price, so it proves nothing, yet it lists the fill: the broker
        # data is inconsistent, the candidate's check is inconclusive (P2-11) and the fill is
        # neither attributed to its decision nor written off.
        assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_replaced_unproven"], out[
            "outcomes"
        ]
        assert out["owned_recorded"] == 0 and out["adjudicated_unowned"] == 0
        assert _tca_exec_ids(lane.duckdb_path) == []
        assert _parked(lane.duckdb_path)["ex-leg"] == (None, None, None)


def test_successor_named_market_exit_is_recorded_on_the_active_stop(tmp_path: Path) -> None:
    # ``exit-<replacement id>`` market exit of a re-priced entry whose replacement carries no
    # ``replaces`` back-link, so only the adjudicator's forward ``replaced_by`` walk from the
    # root proves it. A named exit has no stop_price: its benchmark is the decision's
    # active_stop (it used to raise for the missing stop_price and stay parked).
    root = _order(ROOT_UUID, ROOT_CID, side="buy")
    root.legs, root.replaced_by = [], HOP1_UUID
    hop1 = _order(HOP1_UUID, REPEG_CID_1, side="buy")
    hop1.legs = []
    fast = _order("ord-fast", f"exit-{HOP1_UUID}", side="sell")
    fast.submitted_at = NOW  # a market order: no stop_price of its own
    broker = _OwnedExitBroker(
        {ROOT_UUID: root, HOP1_UUID: hop1, "ord-fast": fast},
        [_fill("ex-fast", "ord-fast", side="sell", price="117.25")],
        by_cid={ROOT_CID: root},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-fast", "ord-fast", NOW)])

    out = _adjudicate_with_quotes(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["owned_recorded"], out["outcomes"]
    assert out["left_parked_value_error"] == 0
    assert _parked(lane.duckdb_path)["ex-fast"][1:] == ("owned_recorded", AUDIT)
    # The protective exit of the LONG, benchmarked on the decision's active_stop.
    assert _tca_rows(lane.duckdb_path) == {
        "ex-fast": {
            "broker_order_id": "ord-fast",
            "side": "SELL",
            "decision_price": Decimal("118.500000"),
            "arrival_price": QUOTE_MID_PX,
            "fill_price": Decimal("117.250000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": False,
        }
    }


# ---------------------------------------------------------------------------
# PR #327 R3 S2: backfill_skipped_fills lowercases the order ids itself
# ---------------------------------------------------------------------------


def test_backfill_lowercases_order_ids_for_any_caller(tmp_path: Path) -> None:
    # Called directly (not through the CLI parser) with uppercase ids: one order has a legacy
    # NULL-execution_id TCA row (the legacy skip compares ids), the other is recovered.
    order = _order(HOP1_UUID, "cid-up")
    order.filled_qty = "1"
    broker = _Broker({HOP1_UUID: order}, [_fill("ex-up", HOP1_UUID)])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-up"])
    lane.record_broker_fill(
        execution_id="legacy-tmp",
        broker_order_id=HOP2_UUID,
        symbol="NVDA",
        side="LONG",
        order_qty=Decimal(1),
        filled_qty=Decimal(1),
        decision_price=Decimal("120"),
        arrival_price=Decimal("120"),
        fill_price=Decimal("120"),
        ts_utc=NOW.isoformat(),
        trade_date=date(2026, 12, 8),
    )
    con = duckdb.connect(str(lane.duckdb_path))
    con.execute("UPDATE paper_tca_fills SET execution_id = NULL")
    con.close()

    out = runner.backfill_skipped_fills(
        lane,
        None,
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        order_ids=[HOP1_UUID.upper(), HOP2_UUID.upper(), HOP1_UUID],
        lock_attempts=1,
        now_utc=NOW,
    )
    fetched = {c[1] for c in broker.calls if c[0] == "get_order_by_id"}
    # Only ever asked in the broker's lowercase form; the legacy order is skipped unasked.
    assert fetched == {HOP1_UUID}
    assert out["backfill_orders_legacy_skipped"] == [HOP2_UUID]
    assert [o["order_id"] for o in out["backfill_order_outcomes"]] == [HOP1_UUID, HOP2_UUID]
    assert out["backfill_order_ids_not_seen"] == [] and out["backfill_order_errors"] == []
    assert out["owned_recorded"] == 1
    assert sorted(_tca_exec_ids(lane.duckdb_path)) == ["None", "ex-up"]  # legacy row + new one


# ---------------------------------------------------------------------------
# PR #327 R3 P2: the real receipt shape end to end on the simulator. OTO entry, re-price, the
# root ``replaced`` and the replacement ``filled`` both listing the same stop leg, then a market
# exit named ``exit-<replacement id>``
# ---------------------------------------------------------------------------


def _sim_oto_reprice_then_named_market_exit(
    sim: FaultInjectingAlpacaSim,
) -> tuple[Any, Any, Any, list[dict[str, Any]]]:
    """Submit an OTO entry, re-price it, let it fill, cancel its stop leg and exit at market."""
    from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
    from alpaca.trading.requests import (
        GetOrderByIdRequest,
        LimitOrderRequest,
        MarketOrderRequest,
        ReplaceOrderRequest,
        StopLossRequest,
    )

    sim.set_price("NVDA", "120")
    root = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY,
            limit_price=119.0,
            time_in_force=TimeInForce.GTC,
            client_order_id=ROOT_CID,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=115.0),
        )
    )
    repriced = sim.replace_order_by_id(root.id, ReplaceOrderRequest(limit_price=120.5))
    sim.advance(1)  # the re-priced parent fills at 120
    nested = GetOrderByIdRequest(nested=True)
    (leg,) = sim.get_order_by_id(repriced.id, nested).legs or []
    sim.set_price("NVDA", "117")
    sim.cancel_order_by_id(leg.id)  # the fast exit first pulls the resting stop leg
    exit_order = sim.submit_order(
        MarketOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            client_order_id=f"exit-{repriced.id}",
        )
    )
    sim.advance(1)
    old = sim.get_order_by_id(root.id, nested)
    new = sim.get_order_by_id(repriced.id, nested)
    fills = sim.get("/account/activities/FILL", {"direction": "asc"})
    assert isinstance(fills, list)
    return old, new, sim.get_order_by_id(exit_order.id), [dict(f) for f in fills]


def _assert_sim_named_exit_rows(
    db: Path, new: Any, exit_order: Any, fills: list[dict[str, Any]]
) -> None:
    """The entry row and the exit row, by content, and a flat symbol."""
    entry, exit_fill = fills
    assert _tca_rows(db) == {
        entry["id"]: {
            "broker_order_id": str(new.id),  # the replacement, owned through its root decision
            "side": "BUY",
            "decision_price": DECISION_PX,
            "arrival_price": ARRIVAL_PX,
            "fill_price": Decimal("120.000000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": True,
        },
        exit_fill["id"]: {
            "broker_order_id": str(exit_order.id),
            "side": "SELL",  # the protective exit of the LONG
            "decision_price": Decimal("118.500000"),  # the decision's active_stop
            "arrival_price": QUOTE_MID_PX,
            "fill_price": Decimal("117.000000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": False,
        },
    }
    assert _net_long_qty(db) == 0


def test_sim_named_market_exit_of_repriced_oto_entry_has_the_real_receipt_shape() -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    old, new, exit_order, fills = _sim_oto_reprice_then_named_market_exit(sim)
    assert str(old.status.value) == "replaced" and old.client_order_id == ROOT_CID
    assert old.replaced_by == new.id and old.replaces is None
    assert str(new.status.value) == "filled" and new.replaces == old.id
    assert new.client_order_id != ROOT_CID  # the replacement's cid is broker-assigned
    (old_leg,) = old.legs or []
    (new_leg,) = new.legs or []
    assert (old_leg.id, old_leg.client_order_id) == (new_leg.id, new_leg.client_order_id)
    assert str(new_leg.status.value) == "canceled"  # pulled, it never filled
    assert exit_order.client_order_id == f"exit-{new.id}"
    assert str(exit_order.type.value) == "market" and exit_order.stop_price is None
    assert str(exit_order.status.value) == "filled"
    assert [(f["side"], f["order_id"], f["price"]) for f in fills] == [
        ("buy", str(new.id), "120"),
        ("sell", str(exit_order.id), "117"),
    ]
    assert sim.inspect_position("NVDA") is None


def test_sim_named_market_exit_of_repriced_oto_entry_adjudicated_end_to_end(
    tmp_path: Path,
) -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    _old, new, exit_order, fills = _sim_oto_reprice_then_named_market_exit(sim)
    lane = _sim_lane(tmp_path, sim)
    _seed_parked(
        lane.duckdb_path,
        [(f["id"], f["order_id"], datetime.fromisoformat(f["transaction_time"])) for f in fills],
    )

    out = runner.adjudicate_parked_fills(
        lane,
        _EchoQuoteData(),
        manifest_dir=tmp_path,
        audit_ref=AUDIT,
        lock_attempts=1,
        now_utc=sim.now,
    )
    by_order = {o["order_id"]: o for o in out["outcomes"]}
    assert by_order[str(new.id)]["outcome"] == "owned_recorded", out["outcomes"]
    assert by_order[str(new.id)]["owner_cid"] == ROOT_CID
    assert by_order[str(exit_order.id)]["outcome"] == "owned_recorded", out["outcomes"]
    assert out["adjudicated_unowned"] == 0 and out["unresolved_parked_fills_remaining"] == 0
    assert {eid: row[1:] for eid, row in _parked(lane.duckdb_path).items()} == {
        f["id"]: ("owned_recorded", AUDIT) for f in fills
    }
    _assert_sim_named_exit_rows(lane.duckdb_path, new, exit_order, fills)


def test_sim_reconcile_fills_through_a_named_market_exit_of_a_repriced_oto_entry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    _old, new, exit_order, fills = _sim_oto_reprice_then_named_market_exit(sim)
    lane = _sim_lane(tmp_path, sim)

    with caplog.at_level(logging.INFO, logger=runner.LOG.name):
        assert runner.reconcile_fills(lane, _EchoQuoteData()) == 2
    _assert_sim_named_exit_rows(lane.duckdb_path, new, exit_order, fills)
    # One INFO line names the decision the re-priced entry was recorded for; the exit, recorded
    # under its own order, gets none.
    (owner_line,) = [
        rec.getMessage()
        for rec in caplog.records
        if rec.levelno == logging.INFO and "owner_cid=" in rec.getMessage()
    ]
    assert f"owner_cid={ROOT_CID}" in owner_line
    assert all(part in owner_line for part in (LANE, fills[0]["id"], str(new.id)))
    assert f"client_order_id={new.client_order_id}" in owner_line
    # Both fills are provably owned, so nothing is parked and the pass is clean.
    assert _parked_rows(lane.duckdb_path) == {}
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == fills[-1]["id"] and cursor[1] is not None
    # A second pass finds nothing new and writes nothing twice.
    assert runner.reconcile_fills(lane, _EchoQuoteData()) == 0
    _assert_sim_named_exit_rows(lane.duckdb_path, new, exit_order, fills)


# ---------------------------------------------------------------------------
# Stop-leg attribution through the broker's order group id, at no candidate lookup
# ---------------------------------------------------------------------------

GROUP_UUID = uuid.UUID("6f0e1d2c-0000-4000-8000-0000000000a1")  # the owner's OTO group
OTHER_GROUP_UUID = uuid.UUID("6f0e1d2c-0000-4000-8000-0000000000a2")
FOREIGN_GROUP_UUID = uuid.UUID("6f0e1d2c-0000-4000-8000-0000000000ff")  # a bracket placed by hand
GROUP_CIDS = [f"noesis-2a200407-g{n}" for n in range(1, 6)]  # g1 is the oldest decision
SHORT_CID = "noesis-2a200407-short"
ADOPTED_CID = "adopted-NVDA-2a200407"
L0_UUID = "0a1b2c3d-0000-4000-8000-0000000003a0"  # a stop leg before it was resized
L1_UUID = "0a1b2c3d-0000-4000-8000-0000000003a1"  # the order that replaced it
PYR_UUID = "0a1b2c3d-0000-4000-8000-0000000004a0"

_GROUP_LEG_ROW = {
    "side": "SELL",
    "decision_price": Decimal("118.250000"),  # the leg's own stop_price
    "arrival_price": QUOTE_MID_PX,
    "fill_price": Decimal("117.250000"),
    "filled_qty": Decimal("1.000000"),
    "taken_under_paper_breaker_override": False,
}


def _entry_uuid(n: int) -> str:
    return f"0a1b2c3d-0000-4000-8000-0000000002{n}0"


def _leg_uuid(n: int) -> str:
    return f"0a1b2c3d-0000-4000-8000-0000000002{n}9"


def _group_leg(
    oid: str,
    cid: str,
    *,
    group: uuid.UUID | None = GROUP_UUID,
    role: Any = OrderGroupRole.STOP_LOSS,
    side: str = "sell",
    replaces: str | None = None,
) -> SimpleNamespace:
    """A native stop-leg order as the broker states it when read by its own id."""
    leg = _order(oid, cid, side=side, replaces=replaces)
    leg.stop_price = Decimal("118.25")
    leg.group_id, leg.group_role = group, role
    return leg


def _entries_with_own_legs(
    rows: list[tuple[str, str, str]],
) -> tuple[dict[str, SimpleNamespace], dict[str, SimpleNamespace]]:
    """One OTO entry per decision ``(cid, symbol, side)``, each listing a stop leg of its own.

    The n-th decision's entry is ``_entry_uuid(n)`` and its leg ``_leg_uuid(n)`` (n from 1).
    """
    orders: dict[str, SimpleNamespace] = {}
    by_cid: dict[str, SimpleNamespace] = {}
    for n, (cid, symbol, side) in enumerate(rows, start=1):
        entry = _order(_entry_uuid(n), cid, symbol=symbol, side="buy" if side == "LONG" else "sell")
        entry.legs = [SimpleNamespace(id=_leg_uuid(n))]
        orders[entry.id] = entry
        by_cid[cid] = entry
    return orders, by_cid


def _seed_group_decisions(
    db: Path, rows: list[tuple[str, str, str]], groups: dict[str, Any] | None
) -> None:
    """Seed decisions ``(cid, symbol, side)``, oldest first, and store order group ids.

    ``groups=None`` leaves the table as a ledger written before the column existed. Otherwise the
    lane's own migration adds the column and each ``cid -> group id`` is stored on its row.
    """
    _seed_decision_rows(
        db,
        [
            (cid, symbol, side, "TREND_ALIGNED_LONG" if side == "LONG" else "DIRECT_SHORT_ETB")
            for cid, symbol, side in rows
        ],
    )
    con = duckdb.connect(str(db))
    try:
        for n, (cid, _symbol, _side) in enumerate(rows):
            con.execute(
                "UPDATE paper_entry_decisions SET decided_at = ? WHERE client_order_id = ?",
                [NOW - timedelta(minutes=30 - n), cid],
            )
        if groups is not None:
            paper_farm._ensure_entry_decisions_table(con)
            # Already there after the migration (asserted by its own test below). Stated again
            # so that this helper stores the id on any code base and the tests using it show
            # the attribution behaviour itself.
            con.execute(
                "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS oto_group_id VARCHAR"
            )
            for cid, group in groups.items():
                con.execute(
                    "UPDATE paper_entry_decisions SET oto_group_id = ? WHERE client_order_id = ?",
                    [str(group), cid],
                )
    finally:
        con.close()


def _order_lookups(broker: _Broker) -> list[tuple[str, str]]:
    return [c for c in broker.calls if c[0].startswith("get_order")]


def _candidate_lookups(broker: _Broker) -> list[str]:
    """The decision cids whose order was looked up as a candidate parent, in call order."""
    return [c[1] for c in broker.calls if c[0] == "get_order_by_client_id"]


def _decision_columns(db: Path) -> list[tuple[str, str]]:
    con = duckdb.connect(str(db))
    try:
        described = con.execute("DESCRIBE paper_entry_decisions").fetchall()
    finally:
        con.close()
    return [(str(r[0]), str(r[1])) for r in described]


def _stored_group(db: Path, cid: str) -> str | None:
    con = duckdb.connect(str(db))
    try:
        row = con.execute(
            "SELECT oto_group_id FROM paper_entry_decisions WHERE client_order_id = ?", [cid]
        ).fetchone()
    finally:
        con.close()
    assert row is not None
    return row[0]


def _five_long_decisions_oldest_owns(
    tmp_path: Path, *, groups: dict[str, Any] | None, n_decisions: int = 5
) -> tuple[_PagedFillBroker, paper_farm.AlpacaPaperLane, SimpleNamespace]:
    """LONG decisions on one symbol, newest first g5..g1; the stop leg of the OLDEST fills."""
    rows = [(cid, "NVDA", "LONG") for cid in GROUP_CIDS[:n_decisions]]
    orders, by_cid = _entries_with_own_legs(rows)
    leg = _group_leg(_leg_uuid(1), LEG_CID)  # a random client order id, as the broker assigns
    broker = _PagedFillBroker(
        {**orders, leg.id: leg},
        [_fill("ex-grp", leg.id, side="sell", price="117.25")],
        by_cid=by_cid,
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, rows, groups)
    return broker, lane, leg


def test_stop_leg_of_the_oldest_of_five_decisions_is_attributed_by_its_group_id(
    tmp_path: Path,
) -> None:
    # Candidates are tried newest first at two lookups each under a cap of six, so the walk
    # never reaches the oldest of five decisions. Its stored order group id names it directly.
    broker, lane, leg = _five_long_decisions_oldest_owns(
        tmp_path, groups={GROUP_CIDS[0]: GROUP_UUID}
    )

    assert runner.reconcile_fills(lane, _QuoteData()) == 1
    assert _tca_rows(lane.duckdb_path) == {"ex-grp": {"broker_order_id": leg.id, **_GROUP_LEG_ROW}}
    assert _parked_rows(lane.duckdb_path) == {}
    # The fetch of the fill's own order is the only broker lookup.
    assert _order_lookups(broker) == [("get_order_by_id", leg.id)]
    assert _candidate_lookups(broker) == []
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is True
    assert outcome["reconcile_exit_context_capped"] == 0
    assert lane.counters.get("reconcile_faults", 0) == 0
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-grp" and cursor[1] is not None
    # A second pass finds nothing new: still exactly one row.
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-grp"]


@pytest.mark.parametrize("variant", ["resized", "renamed_parent_ancestor_gone"])
def test_resized_stop_leg_is_attributed_by_group_without_reading_another_order(
    tmp_path: Path, variant: str
) -> None:
    # A resized stop leg is a new order (L1 replaces L0) in the same group.
    if variant == "resized":
        # The replaced leg L0 is never read, although the fill's order names it in ``replaces``.
        entry = _order(ROOT_UUID, ROOT_CID, side="buy")
        entry.legs = [SimpleNamespace(id=L1_UUID)]
        leg = _group_leg(L1_UUID, LEG_CID, replaces=L0_UUID)
        orders = {ROOT_UUID: entry, L0_UUID: _group_leg(L0_UUID, MANUAL_CID), L1_UUID: leg}
        by_cid = {ROOT_CID: entry}
        stored: Any = str(GROUP_UUID).upper()  # compared in one normal form
    else:
        # The resized leg carries a harness name ``stop-<entry id>-<8hex>`` after a re-priced
        # entry whose replaced root is gone at the broker (404), and so is L0. The name alone
        # would end at the purged ancestor; the group needs neither order.
        entry = _order(HOP1_UUID, REPEG_CID_1, side="buy", replaces=ROOT_UUID)
        entry.legs = [SimpleNamespace(id=L1_UUID)]
        leg = _group_leg(L1_UUID, f"stop-{HOP1_UUID}-0a1b2c3d", role="stop_loss", replaces=L0_UUID)
        orders = {HOP1_UUID: entry, L1_UUID: leg}
        by_cid = {}
        stored = GROUP_UUID
    broker = _PagedFillBroker(
        orders, [_fill("ex-grp", L1_UUID, side="sell", price="117.25")], by_cid=by_cid
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG")], {ROOT_CID: stored})

    assert runner.reconcile_fills(lane, _QuoteData()) == 1
    assert _tca_rows(lane.duckdb_path) == {"ex-grp": {"broker_order_id": L1_UUID, **_GROUP_LEG_ROW}}
    assert _parked_rows(lane.duckdb_path) == {}
    assert _order_lookups(broker) == [("get_order_by_id", L1_UUID)]
    assert lane.counters.get("reconcile_faults", 0) == 0


def test_stop_leg_of_a_repriced_entry_is_attributed_by_group_at_no_candidate_lookup(
    tmp_path: Path,
) -> None:
    # The observed receipt: the replaced root and its replacement both list the leg, and the
    # leg states the group both of them carry.
    chain = _oto_stub_chain("mirrored")
    chain[LEG_UUID].group_id, chain[LEG_UUID].group_role = GROUP_UUID, OrderGroupRole.STOP_LOSS
    broker = _PagedFillBroker(
        chain,
        [_fill("ex-leg", LEG_UUID, side="sell", price="117.25")],
        by_cid={ROOT_CID: chain[ROOT_UUID]},
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG")], {ROOT_CID: GROUP_UUID})

    assert runner.reconcile_fills(lane, _QuoteData()) == 1
    assert _tca_rows(lane.duckdb_path) == {
        "ex-leg": {
            "broker_order_id": LEG_UUID,
            **_GROUP_LEG_ROW,
            "decision_price": Decimal("118.500000"),  # this leg's own stop_price
        }
    }
    assert _parked_rows(lane.duckdb_path) == {}
    assert _candidate_lookups(broker) == []
    assert _order_lookups(broker) == [("get_order_by_id", LEG_UUID)]
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-leg"]


def _migrate_decisions(db: Path) -> None:
    """Bring ``paper_entry_decisions`` to the lane's current columns, as its journal step does."""
    con = duckdb.connect(str(db))
    try:
        paper_farm._ensure_entry_decisions_table(con)
    finally:
        con.close()


def test_lane_migration_adds_a_nullable_group_column_to_the_decisions_table(tmp_path: Path) -> None:
    lane = _lane(tmp_path, _Broker({}, []))
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    before = _decision_columns(lane.duckdb_path)
    assert "oto_group_id" not in dict(before)

    _migrate_decisions(lane.duckdb_path)
    after = _decision_columns(lane.duckdb_path)
    assert dict(after)["oto_group_id"] == "VARCHAR"
    assert after[: len(before)] == before  # the existing columns and their order are untouched
    assert _stored_group(lane.duckdb_path, ROOT_CID) is None  # nullable, NULL on old rows
    _migrate_decisions(lane.duckdb_path)  # idempotent
    assert _decision_columns(lane.duckdb_path) == after


def _strip_group_from_submit_response(
    sim: FaultInjectingAlpacaSim, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make the simulator's submit response state no order group.

    Whether the broker's POST response carries ``group_id`` is not confirmed; every later read
    of the order does, and the simulator keeps doing so.
    """
    real_submit = sim.submit_order

    def _submit(request: Any) -> Any:
        return real_submit(request).model_copy(update={"group_id": None, "group_role": None})

    monkeypatch.setattr(sim, "submit_order", _submit)


@pytest.mark.parametrize("submit_states_group", [True, False])
def test_sim_oto_entry_sent_through_the_lane_gets_its_stop_leg_attributed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, submit_states_group: bool
) -> None:
    # End to end on the simulator's real ``Order`` models (``group_id`` a UUID, ``group_role`` an
    # enum): the lane's choke point sends the journaled OTO entry and stores its group, the
    # entry is re-priced, the native stop leg fills. When the submit response states no group
    # the miss is counted and the same rows are written through the candidate walk.
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    lane = _sim_lane(tmp_path, sim)
    _migrate_decisions(lane.duckdb_path)
    if not submit_states_group:
        _strip_group_from_submit_response(sim, monkeypatch)

    def _send(request: Any) -> Any:
        return lane.broker_submit(request, intent="AUTONOMOUS_ENTRY", journaled_entry=True)

    old, new, repriced, fills = _sim_oto_reprice_then_stop_out(sim, _send)
    (leg,) = new.legs or []
    assert isinstance(old.group_id, uuid.UUID) and old.group_id == new.group_id == leg.group_id
    assert (old.group_role, new.group_role, leg.group_role) == (
        OrderGroupRole.ENTRY,
        OrderGroupRole.ENTRY,
        OrderGroupRole.STOP_LOSS,
    )
    stored = _stored_group(lane.duckdb_path, ROOT_CID)
    assert stored == (str(old.group_id) if submit_states_group else None)
    assert lane.counters.get("oto_group_id_missing_on_submit", 0) == int(not submit_states_group)
    assert lane.counters.get("oto_group_id_write_failures", 0) == 0

    sim.reset_call_log()
    assert runner.reconcile_fills(lane, _EchoQuoteData()) == 2
    _assert_sim_stop_leg_rows(lane.duckdb_path, repriced, fills)
    assert _parked_rows(lane.duckdb_path) == {}
    # With the stored group the stop leg costs no candidate lookup: the three reads are each
    # fill's own order and the re-priced entry's ``replaces`` ancestor. Without it the walk pays
    # the two lookups of the one decision.
    by_cid_reads = len(sim.calls("get_order_by_client_id"))
    by_id_reads = len(sim.calls("get_order_by_id"))
    assert (by_cid_reads, by_id_reads) == ((0, 3) if submit_states_group else (1, 4))
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    assert status["oto_group_id_missing_on_submit"] == int(not submit_states_group)
    assert status["oto_group_id_write_failures"] == 0
    assert status["unresolved_parked_fills_count"] == 0


@pytest.mark.parametrize(("n_decisions", "recorded"), [(1, True), (5, False)])
def test_ledger_written_before_the_group_column_behaves_as_before(
    tmp_path: Path, n_decisions: int, recorded: bool
) -> None:
    # No ``oto_group_id`` column: none is added, the group the order states is ignored and the
    # candidate walk decides. One decision is reached; with five the oldest is not, and the fill
    # is parked under the cap exactly as before.
    broker, lane, leg = _five_long_decisions_oldest_owns(
        tmp_path, groups=None, n_decisions=n_decisions
    )
    columns_before = _decision_columns(lane.duckdb_path)
    assert "oto_group_id" not in dict(columns_before)

    assert runner.reconcile_fills(lane, _QuoteData()) == int(recorded)
    assert _decision_columns(lane.duckdb_path) == columns_before
    assert _candidate_lookups(broker) == list(reversed(GROUP_CIDS[:n_decisions]))[:3]
    if recorded:
        assert _tca_rows(lane.duckdb_path) == {
            "ex-grp": {"broker_order_id": leg.id, **_GROUP_LEG_ROW}
        }
        assert _parked_rows(lane.duckdb_path) == {}
        return
    assert _tca_exec_ids(lane.duckdb_path) == []
    parked = _parked_rows(lane.duckdb_path)["ex-grp"]
    assert (parked["reason"], parked["resolved_at_utc"]) == ("candidate_parent_fanout_capped", None)
    assert parked["details"]["max_candidate_lookups"] == 6
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_exit_context_capped"] == 1
    # The adjudicator's dry run on the same ledger adds no column either and, uncapped, still
    # finds the owner by walking all five decisions.
    before = _db_fingerprint(lane.duckdb_path)
    dry = _adjudicate_with_quotes(lane, tmp_path, dry_run=True)
    assert dry["rows_would_resolve"] == 1 and dry["outcomes"][0]["outcome"] == "owned_recorded"
    assert _db_fingerprint(lane.duckdb_path) == before
    assert _decision_columns(lane.duckdb_path) == columns_before
    assert _candidate_lookups(broker)[3:] == list(reversed(GROUP_CIDS))


def _ledger_tables(db: Path) -> set[str]:
    con = duckdb.connect(str(db))
    try:
        return {str(r[0]).lower() for r in con.execute("SHOW TABLES").fetchall()}
    finally:
        con.close()


@pytest.mark.parametrize("parked", [False, True])
def test_ledger_without_a_decisions_table_has_no_group_owners_and_never_raises_for_it(
    tmp_path: Path, parked: bool
) -> None:
    # A fresh ledger file: no ``paper_entry_decisions`` table at all. The group map of such a
    # ledger is empty, read-only, and its loader does not raise.
    leg = _group_leg(LEG_UUID, LEG_CID)
    broker = _OwnedExitBroker(
        {LEG_UUID: leg}, [_fill("ex-grp", LEG_UUID, side="sell", price="117.25")], by_cid={}
    )
    lane = _lane(tmp_path, broker)
    if parked:
        _seed_parked(lane.duckdb_path, [("ex-grp", LEG_UUID, NOW)])
    assert "paper_entry_decisions" not in _ledger_tables(lane.duckdb_path)
    con = duckdb.connect(str(lane.duckdb_path), read_only=True)
    try:
        assert runner._load_decision_group_owners(con, {}) == {}
        assert runner._load_decision_group_owners(con, {ROOT_CID: ("NVDA", "LONG")}) == {}
    finally:
        con.close()

    # The adjudicator's dry run keeps the answer it gave such a ledger before: its own stated
    # refusal (no decisions, so ownership cannot be judged), raised before the group map is
    # loaded, with or without a parked row. No catalog error escapes and no byte is written.
    before = _db_fingerprint(lane.duckdb_path)
    with pytest.raises(
        RuntimeError, match="adjudication refused: paper_entry_decisions is missing"
    ):
        _adjudicate_with_quotes(lane, tmp_path, dry_run=True)
    assert _db_fingerprint(lane.duckdb_path) == before
    assert "paper_entry_decisions" not in _ledger_tables(lane.duckdb_path)

    # ``reconcile_fills`` returns without reading a fill, as before, and creates no such table.
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert "paper_entry_decisions" not in _ledger_tables(lane.duckdb_path)
    assert _order_lookups(broker) == []
    assert _tca_exec_ids_or_none(lane.duckdb_path) in (None, [])
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is (not parked)
    assert outcome["reconcile_parked_fills_count"] == int(parked)


def _tca_exec_ids_or_none(db: Path) -> list[str] | None:
    """The recorded execution ids, or ``None`` when the ledger has no TCA table yet."""
    if "paper_tca_fills" not in _ledger_tables(db):
        return None
    return _tca_exec_ids(db)


@pytest.mark.parametrize(
    "miss",
    [
        "unknown_group",
        "other_symbol",
        "same_side",
        "role_entry",
        "role_absent",
        "group_on_two_decisions",
        "adopted_decision",
        "rejected_decision",
        "decided_after_the_fill_order",
    ],
)
def test_group_miss_falls_through_to_the_candidate_walk(tmp_path: Path, miss: str) -> None:
    # One broken condition each. Every case has a decision on the fill's symbol whose entry does
    # not list the leg, so the walk runs, reads that entry and finishes with "not ours": the
    # group never writes a row on its own here.
    rows = [(ROOT_CID, "NVDA", "LONG")]
    groups: dict[str, Any] = {ROOT_CID: GROUP_UUID}
    leg_kwargs: dict[str, Any] = {}
    walked = [ROOT_CID]
    if miss == "unknown_group":
        groups = {ROOT_CID: OTHER_GROUP_UUID}
    elif miss == "other_symbol":
        rows.append((OTHER_CID, "AMD", "LONG"))
        groups = {OTHER_CID: GROUP_UUID}
    elif miss == "same_side":
        # The group's decision is LONG and the fill is a BUY. The LONG decision is not a
        # candidate either (dropped for its side before any lookup); a SHORT one is.
        rows.append((SHORT_CID, "NVDA", "SHORT"))
        leg_kwargs = {"side": "buy"}
        walked = [SHORT_CID]
    elif miss == "role_entry":
        leg_kwargs = {"role": OrderGroupRole.ENTRY}
    elif miss == "role_absent":
        leg_kwargs = {"role": None}
    elif miss == "group_on_two_decisions":
        rows.append((GROUP_CIDS[1], "NVDA", "LONG"))
        groups = {ROOT_CID: GROUP_UUID, GROUP_CIDS[1]: GROUP_UUID}
        walked = [GROUP_CIDS[1], ROOT_CID]  # newest first
    elif miss == "adopted_decision":
        rows.append((ADOPTED_CID, "NVDA", "LONG"))
        groups = {ADOPTED_CID: GROUP_UUID}
    elif miss == "rejected_decision":  # the group's decision is not among the admitted ones
        rows.append((GROUP_CIDS[1], "NVDA", "LONG"))
        groups = {GROUP_CIDS[1]: GROUP_UUID}
    else:
        # "decided_after_the_fill_order": the group's decision was made ten minutes after the
        # leg was submitted, far past the skew the walk allows. The walk drops it for the same
        # reason and reads the older decision only.
        rows.insert(0, (GROUP_CIDS[1], "NVDA", "LONG"))
        walked = [GROUP_CIDS[1]]
    orders, by_cid = _entries_with_own_legs(rows)
    leg = _group_leg(LEG_UUID, LEG_CID, **leg_kwargs)  # no entry lists it
    broker = _OwnedExitBroker(
        {**orders, LEG_UUID: leg},
        [_fill("ex-miss", LEG_UUID, side=leg.side.value, price="117.25")],
        by_cid=by_cid,
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, rows, groups)
    if miss in {"rejected_decision", "decided_after_the_fill_order"}:
        con = duckdb.connect(str(lane.duckdb_path))
        try:
            if miss == "rejected_decision":
                con.execute(
                    "UPDATE paper_entry_decisions SET close_cause = ? WHERE client_order_id = ?",
                    [f"{runner._ENTRY_REJECT_CAUSE_PREFIX}422", GROUP_CIDS[1]],
                )
            else:
                assert leg.submitted_at == NOW - timedelta(seconds=5)
                con.execute(
                    "UPDATE paper_entry_decisions SET decided_at = ? WHERE client_order_id = ?",
                    [NOW + timedelta(minutes=10), ROOT_CID],
                )
        finally:
            con.close()

    # Updated for Item 1027 (B-1027w): after the candidate walk finishes with no owner, the
    # unrecognized fill is parked as an open ``unrecognized_fill`` fault instead of skipped.
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _tca_exec_ids(lane.duckdb_path) == []
    parked = _parked_rows(lane.duckdb_path)
    assert set(parked) == {"ex-miss"}
    assert parked["ex-miss"]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert parked["ex-miss"]["resolved_at_utc"] is None
    assert _candidate_lookups(broker) == walked
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1
    assert outcome["reconcile_causal_filter_dropped"] == int(miss == "decided_after_the_fill_order")


@pytest.mark.parametrize("foreign_group", [FOREIGN_GROUP_UUID, None])
def test_foreign_fill_is_neither_recorded_nor_parked_whatever_group_it_states(
    tmp_path: Path, foreign_group: uuid.UUID | None
) -> None:
    # Not the engine's order: the stop leg of a bracket placed by hand (a group of its own) or
    # a plain order (no group). Both decisions on the symbol have stored groups.
    rows = [(cid, "NVDA", "LONG") for cid in GROUP_CIDS[:2]]
    orders, by_cid = _entries_with_own_legs(rows)
    foreign = _group_leg(
        MANUAL_UUID,
        MANUAL_CID,
        group=foreign_group,
        role=OrderGroupRole.STOP_LOSS if foreign_group is not None else None,
    )
    broker = _OwnedExitBroker(
        {**orders, MANUAL_UUID: foreign},
        [_fill("ex-man", MANUAL_UUID, side="sell", price="117.25")],
        by_cid=by_cid,
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(
        lane.duckdb_path, rows, {GROUP_CIDS[0]: GROUP_UUID, GROUP_CIDS[1]: OTHER_GROUP_UUID}
    )

    # Updated for Item 1027 (B-1027w): an unrecognized foreign fill is never written as a trade
    # and is parked as an open ``unrecognized_fill`` fault atomically with cursor movement.
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _tca_exec_ids(lane.duckdb_path) == []
    parked = _parked_rows(lane.duckdb_path)
    assert set(parked) == {"ex-man"}
    assert parked["ex-man"]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert parked["ex-man"]["resolved_at_utc"] is None
    assert _candidate_lookups(broker) == [GROUP_CIDS[1], GROUP_CIDS[0]]
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_parked_fills_count"] == 1


def test_adjudicator_dry_run_resolves_a_parked_stop_leg_through_its_group(tmp_path: Path) -> None:
    broker, lane, leg = _five_long_decisions_oldest_owns(
        tmp_path, groups={GROUP_CIDS[0]: GROUP_UUID}
    )
    _seed_parked(lane.duckdb_path, [("ex-grp", leg.id, NOW)])
    before = _db_fingerprint(lane.duckdb_path)

    dry = _adjudicate_with_quotes(lane, tmp_path, dry_run=True)
    assert dry["dry_run"] is True and dry["rows_would_resolve"] == 1
    (row,) = dry["outcomes"]
    assert row["outcome"] == "owned_recorded" and row["would_resolve"] is True
    assert row["resolved"] is False and row["dry_run"] is True
    assert _db_fingerprint(lane.duckdb_path) == before  # zero DuckDB writes
    assert _tca_exec_ids(lane.duckdb_path) == []
    assert _parked(lane.duckdb_path)["ex-grp"] == (None, None, None)
    assert _candidate_lookups(broker) == []
    assert _order_lookups(broker) == [("get_order_by_id", leg.id)]

    # The real run writes the same fill once, still at no candidate lookup.
    out = _adjudicate_with_quotes(lane, tmp_path)
    assert out["owned_recorded"] == 1 and out["unresolved_parked_fills_remaining"] == 0
    assert _tca_rows(lane.duckdb_path) == {"ex-grp": {"broker_order_id": leg.id, **_GROUP_LEG_ROW}}
    assert _parked(lane.duckdb_path)["ex-grp"][1:] == ("owned_recorded", AUDIT)
    assert _candidate_lookups(broker) == []


# ---------------------------------------------------------------------------
# ``broker_submit`` stores the order group id of a journaled PAPER entry
# ---------------------------------------------------------------------------


def _oto_entry_request(cid: str = ROOT_CID) -> Any:
    from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest, StopLossRequest

    return LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=OrderSide.BUY,
        limit_price=119.0,
        time_in_force=TimeInForce.GTC,
        client_order_id=cid,
        order_class=OrderClass.OTO,
        stop_loss=StopLossRequest(stop_price=115.0),
    )


def _submit_lane(tmp_path: Path) -> tuple[FaultInjectingAlpacaSim, paper_farm.AlpacaPaperLane]:
    """A PAPER lane on the simulator with the journaled decision ``ROOT_CID`` in its ledger."""
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    sim.set_price("NVDA", "120")
    lane = _sim_lane(tmp_path, sim)
    _migrate_decisions(lane.duckdb_path)
    return sim, lane


def _group_counters(lane: paper_farm.AlpacaPaperLane) -> tuple[int, int]:
    """``(missing on submit, write failures)`` as the lane status states them."""
    status = lane.write_status(equity=100000.0, observation=True, reconcile_clean=True)
    stated = (status["oto_group_id_missing_on_submit"], status["oto_group_id_write_failures"])
    assert stated == (
        lane.counters.get("oto_group_id_missing_on_submit", 0),
        lane.counters.get("oto_group_id_write_failures", 0),
    )
    return stated


def test_paper_oto_entry_submit_stores_the_order_group_id(tmp_path: Path) -> None:
    sim, lane = _submit_lane(tmp_path)

    order = lane.broker_submit(
        _oto_entry_request(), intent="AUTONOMOUS_ENTRY", journaled_entry=True
    )
    assert order.client_order_id == ROOT_CID and isinstance(order.group_id, uuid.UUID)
    assert _stored_group(lane.duckdb_path, ROOT_CID) == str(order.group_id)
    assert _group_counters(lane) == (0, 0)
    assert len(sim.calls("submit_order")) == 1


@pytest.mark.parametrize(
    ("case", "stored", "missing_counted"),
    [
        ("not_journaled", None, 0),
        ("protective_intent", None, 0),
        ("no_group_in_response", None, 1),
        # The counter means "an id we would have stored was missing": a submit that would not
        # have stored one leaves it at 0, whatever its response states.
        ("not_journaled_no_group_in_response", None, 0),
        ("protective_intent_no_group_in_response", None, 0),
        ("already_stored", str(OTHER_GROUP_UUID), 0),
    ],
)
def test_paper_submit_that_must_not_store_a_group_id_leaves_the_row_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    stored: str | None,
    missing_counted: int,
) -> None:
    sim, lane = _submit_lane(tmp_path)
    intent: Any = "PROTECTIVE" if case.startswith("protective_intent") else "AUTONOMOUS_ENTRY"
    no_group = case.endswith("no_group_in_response")
    if no_group:
        _strip_group_from_submit_response(sim, monkeypatch)
    elif case == "already_stored":  # the first stored id is kept
        con = duckdb.connect(str(lane.duckdb_path))
        try:
            con.execute("UPDATE paper_entry_decisions SET oto_group_id = ?", [stored])
        finally:
            con.close()

    order = lane.broker_submit(
        _oto_entry_request(), intent=intent, journaled_entry=not case.startswith("not_journaled")
    )
    assert order.client_order_id == ROOT_CID
    assert (order.group_id is None) == no_group
    assert _stored_group(lane.duckdb_path, ROOT_CID) == stored
    assert _group_counters(lane) == (missing_counted, 0)


@pytest.mark.parametrize("journaled", [True, False])
def test_paper_entry_without_an_order_group_is_not_a_missing_group(
    tmp_path: Path, journaled: bool
) -> None:
    # A plain entry (no OTO class) never has a group: nothing is stored and nothing is counted.
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest

    _sim, lane = _submit_lane(tmp_path)
    plain = LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=OrderSide.BUY,
        limit_price=119.0,
        time_in_force=TimeInForce.DAY,
        client_order_id=ROOT_CID,
    )
    order = lane.broker_submit(plain, intent="AUTONOMOUS_ENTRY", journaled_entry=journaled)
    assert order.group_id is None and order.client_order_id == ROOT_CID
    assert _stored_group(lane.duckdb_path, ROOT_CID) is None
    assert _group_counters(lane) == (0, 0)


def test_group_id_write_that_cannot_open_the_ledger_still_returns_the_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sim, lane = _submit_lane(tmp_path)
    opened: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _locked(*args: Any, **kwargs: Any) -> Any:
        opened.append((args, kwargs))
        raise duckdb.IOException("IO Error: Could not set lock on file: Conflicting lock is held")

    monkeypatch.setattr(paper_farm, "open_bounded_duckdb", _locked)
    with caplog.at_level(logging.WARNING, logger=paper_farm.__name__):
        order = lane.broker_submit(
            _oto_entry_request(), intent="AUTONOMOUS_ENTRY", journaled_entry=True
        )
    monkeypatch.undo()

    # The order is at the broker and is returned; the write was tried once and never waited.
    assert order.client_order_id == ROOT_CID and isinstance(order.group_id, uuid.UUID)
    assert len(sim.calls("submit_order")) == 1
    assert opened == [((lane.duckdb_path,), {"lock_attempts": 1})]
    assert _stored_group(lane.duckdb_path, ROOT_CID) is None
    assert _group_counters(lane) == (0, 1)
    (line,) = [
        rec.getMessage()
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "order group id" in rec.getMessage()
    ]
    assert LANE in line and ROOT_CID in line


def test_group_id_write_under_the_batch_connection_keeps_it_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    sim.set_price("NVDA", "120")
    lane = _sim_lane(tmp_path, sim)  # its decisions table has no group column yet

    def _no_second_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a second ledger connection was opened under the batch connection")

    # The burst's connection brings the table to the current columns (the group column too).
    with lane.batch_ledger_conn() as conn:
        monkeypatch.setattr(paper_farm, "open_bounded_duckdb", _no_second_open)
        order = lane.broker_submit(
            _oto_entry_request(), intent="AUTONOMOUS_ENTRY", journaled_entry=True
        )
        monkeypatch.undo()
        # Written through the batch connection, which is still open and still writes.
        select = "SELECT oto_group_id, active_stop FROM paper_entry_decisions"
        assert conn.execute(select).fetchall() == [(str(order.group_id), Decimal("118.500000"))]
        conn.execute("UPDATE paper_entry_decisions SET active_stop = 117.0")
        assert conn.execute(select).fetchall() == [(str(order.group_id), Decimal("117.000000"))]
    assert isinstance(order.group_id, uuid.UUID)
    assert _stored_group(lane.duckdb_path, ROOT_CID) == str(order.group_id)
    assert _group_counters(lane) == (0, 0)


def test_live_lane_stores_no_group_id_and_attributes_exactly_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real money: the submit writes nothing to the ledger, a matching group in the map is
    # ignored and a same-side candidate is still looked up.
    sim = FaultInjectingAlpacaSim(paper=False, replace_pending="never")
    sim.set_price("NVDA", "120")
    lane = paper_farm.AlpacaPaperLane(
        account=next(iter(paper_farm.ALPACA_LIVE_LANE_PROFILES)),
        trading_client=sim,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=False,
        venue_profile=paper_farm.eng.LIVE_TIERED_VENUE_ID,
    )
    assert lane.environment == "LIVE"
    lane.equity_verified_at = time.time()
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _migrate_decisions(lane.duckdb_path)
    opened: list[Any] = []
    real_open = paper_farm.open_bounded_duckdb

    def _counting_open(*args: Any, **kwargs: Any) -> Any:
        opened.append(args)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(paper_farm, "open_bounded_duckdb", _counting_open)
    entry = lane.broker_submit(
        _oto_entry_request(), intent="OPERATOR_CONFIRMED_ENTRY", journaled_entry=True
    )
    monkeypatch.undo()
    assert isinstance(entry.group_id, uuid.UUID)
    assert opened == []  # no ledger access at all
    assert _stored_group(lane.duckdb_path, ROOT_CID) is None
    assert "oto_group_id_missing_on_submit" not in lane.counters
    assert "oto_group_id_write_failures" not in lane.counters

    from alpaca.trading.requests import GetOrderByIdRequest

    sim.advance(1)  # the entry fills at 119
    sim.set_price("NVDA", "114")
    sim.advance(1)  # its native stop leg fills
    (leg_ref,) = sim.get_order_by_id(entry.id, GetOrderByIdRequest(nested=True)).legs or []
    leg = sim.get_order_by_id(leg_ref.id)
    assert leg.group_id == entry.group_id and leg.group_role == OrderGroupRole.STOP_LOSS
    decisions = {ROOT_CID: ("NVDA", "LONG", *_DECISION[2:])}
    owners = {str(entry.group_id): ROOT_CID}

    sim.reset_call_log()
    ctx = runner.exit_context(lane, leg, decisions, _EchoQuoteData(), group_owners=owners)
    assert ctx is not None and ctx[:3] == ("NVDA", "SHORT", Decimal("115.0"))
    # Owned through the candidate walk, at its two lookups: the map was not used.
    assert len(sim.calls("get_order_by_client_id")) == 1
    assert len(sim.calls("get_order_by_id")) == 1

    sim.reset_call_log()
    filled_entry = sim.get_order_by_id(entry.id)
    stranger = filled_entry.model_copy(update={"client_order_id": "noesis-pyr-2a200407-1"})
    sim.reset_call_log()
    assert runner.exit_context(lane, stranger, decisions, _EchoQuoteData()) is None
    assert len(sim.calls("get_order_by_client_id")) == 1  # a BUY against a LONG decision


# ---------------------------------------------------------------------------
# A candidate that cannot own the fill for its side costs no lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ledger", ["pre_column", "with_column"])
def test_buy_fill_on_a_symbol_with_five_long_decisions_costs_no_candidate_lookup(
    tmp_path: Path, ledger: str
) -> None:
    # A pyramid add (``noesis-pyr-...``, a BUY) is no decision's own order. No LONG decision can
    # be the entry a BUY exits, so none is looked up; before, three of them used up the cap of
    # six and the fill was parked.
    rows = [(cid, "NVDA", "LONG") for cid in GROUP_CIDS]
    orders, by_cid = _entries_with_own_legs(rows)
    add = _order(PYR_UUID, "noesis-pyr-2a200407-1", side="buy")
    broker = _OwnedExitBroker({**orders, PYR_UUID: add}, [_fill("ex-pyr", PYR_UUID)], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, rows, None if ledger == "pre_column" else {})

    # Updated for Item 1027 (B-1027w): an unrecognized BUY still costs 0 candidate lookups
    # (never hits fan-out cap) and is never written as a trade, but is now parked as an open
    # ``unrecognized_fill`` fault atomically with the cursor advance.
    assert runner.reconcile_fills(lane, _QuoteData()) == 0
    assert _candidate_lookups(broker) == []
    assert _order_lookups(broker) == [("get_order_by_id", PYR_UUID)]
    assert _tca_exec_ids(lane.duckdb_path) == []
    parked = _parked_rows(lane.duckdb_path)
    assert set(parked) == {"ex-pyr"}
    assert parked["ex-pyr"]["reason"] == paper_farm.UNRECOGNIZED_FILL_PARK_REASON
    assert parked["ex-pyr"]["resolved_at_utc"] is None
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_clean"] is False
    assert outcome["reconcile_exit_context_capped"] == 0
    assert outcome["reconcile_parked_fills_count"] == 1
    cursor = _cursor_token(lane.duckdb_path)
    assert cursor is not None and cursor[0] == "ex-pyr"


def test_sell_stop_leg_reaches_the_third_long_decision_past_three_short_ones(
    tmp_path: Path,
) -> None:
    # Three LONG and three SHORT decisions on one symbol, newest first s3, l3, s2, l2, s1, l1.
    # No group is stored, so the walk attributes the SELL stop leg of the oldest LONG decision.
    # The SHORT decisions cannot be the entry a SELL exits and cost nothing, so the cap of six
    # lookups reaches the third LONG one; before, it was spent on s3, l3 and s2.
    rows: list[tuple[str, str, str]] = []
    for n in (1, 2, 3):
        rows += [
            (f"noesis-2a200407-l{n}", "NVDA", "LONG"),
            (f"noesis-2a200407-s{n}", "NVDA", "SHORT"),
        ]
    orders, by_cid = _entries_with_own_legs(rows)
    leg = _group_leg(_leg_uuid(1), LEG_CID)  # listed by the entry of l1
    broker = _OwnedExitBroker(
        {**orders, leg.id: leg},
        [_fill("ex-grp", leg.id, side="sell", price="117.25")],
        by_cid=by_cid,
    )
    lane = _lane(tmp_path, broker)
    _seed_group_decisions(lane.duckdb_path, rows, {})

    assert runner.reconcile_fills(lane, _QuoteData()) == 1
    assert _tca_rows(lane.duckdb_path) == {"ex-grp": {"broker_order_id": leg.id, **_GROUP_LEG_ROW}}
    assert _parked_rows(lane.duckdb_path) == {}
    assert _candidate_lookups(broker) == [f"noesis-2a200407-l{n}" for n in (3, 2, 1)]
    assert len(_order_lookups(broker)) - 1 == runner._DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_exit_context_capped"] == 0


@pytest.mark.parametrize(("leg_side", "owned"), [("sell", True), ("buy", False)])
def test_decision_tuple_without_a_side_element_stays_a_candidate(
    tmp_path: Path, leg_side: str, owned: bool
) -> None:
    # A symbol-only decision tuple states no side, so it cannot be dropped for one: its entry is
    # looked up whichever side the fill has, and judged on the order's own side as before.
    entry = _order(ROOT_UUID, ROOT_CID, side="buy")
    entry.legs = [SimpleNamespace(id=LEG_UUID)]
    leg = _group_leg(LEG_UUID, LEG_CID, side=leg_side)
    broker = _OwnedExitBroker({ROOT_UUID: entry, LEG_UUID: leg}, [], by_cid={ROOT_CID: entry})
    lane = _lane(tmp_path, broker)

    ctx = runner.exit_context(lane, leg, {ROOT_CID: ("NVDA",)}, _QuoteData())
    assert _candidate_lookups(broker) == [ROOT_CID]
    if owned:
        assert ctx is not None and ctx[:4] == ("NVDA", "SHORT", Decimal("118.25"), QUOTE_MID_PX)
    else:
        assert ctx is None
