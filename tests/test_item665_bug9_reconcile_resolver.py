"""Item 665 Bug 9: broker-backed parked-fill adjudicator, backfill, liveness and paper hardening.

Every test here drives real runtime behavior (DuckDB, ``AlpacaPaperLane``, the observe-cycle
flock, the aggregator and the Prometheus/OTel exporters) with offline broker stubs only.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
import requests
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
    eid: str, oid: str, *, symbol: str = "NVDA", side: str = "buy", tx: datetime = NOW
) -> dict[str, Any]:
    return {
        "id": eid,
        "order_id": oid,
        "symbol": symbol,
        "side": side,
        "qty": "1",
        "cum_qty": "1",
        "price": "120.00",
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


def test_paper_record_only_trip_suppresses_proxy_margin_and_pyramid_metadata(
    tmp_path: Path,
) -> None:
    farm = _quality_farm(tmp_path)
    _trip_all(farm)
    for symbol in ("MRNA", "SLGL"):
        plan = _plan(farm, symbol)
        assert plan is not None and plan.symbol == symbol  # no ETF proxy substitution
        if plan.auto_leverage is not None:
            assert plan.auto_leverage.leverage_stage != "STAGE1_ETF_PROXY"
            assert plan.auto_leverage.leverage_factor <= Decimal("1.0")
        opp = plan.opportunity_leverage
        assert opp is not None
        assert opp.arm_house_money_pyramid is False
        assert opp.arm_rth_pyramid_on_open is False
        assert opp.target_cumulative_notional_mult <= Decimal("1.0")
        assert opp.rth_pyramid_target_mult <= Decimal("1.0")
        assert opp.max_permitted_leverage <= Decimal("1.0")
        lev_plan = plan.auto_leverage_plan
        target = (
            lev_plan.get("target_leverage_factor")
            if isinstance(lev_plan, dict)
            else getattr(lev_plan, "target_leverage_factor", None)
        )
        assert target is None or Decimal(str(target)) <= Decimal("1.0")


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


def _seed_decision_rows(db: Path, rows: list[tuple[Any, ...]]) -> None:
    """Seed ``paper_entry_decisions`` rows ``(cid, symbol, side, origin)`` on ``_DECISION``."""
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
            "decision_price": Decimal("120.000000"),
            "arrival_price": Decimal("120.000000"),
            "fill_price": Decimal("120.000000"),
            "filled_qty": Decimal("1.000000"),
            "taken_under_paper_breaker_override": True,
        }
    }


@pytest.mark.parametrize(
    ("chain_side", "fill_side", "expected"),
    [
        ("sell", "sell", "left_parked_replaced_unproven"),
        ("buy", "buy", "owned_recorded"),
    ],
    ids=["sell_chain_vs_long_decision", "control_buy_chain_owned"],
)
def test_multi_hop_repeg_with_mismatched_side_is_not_owned(
    tmp_path: Path, chain_side: str, fill_side: str, expected: str
) -> None:
    # A SELL chain whose root carries a LONG (buy) decision's cid is not that entry's repeg;
    # the BUY control proves the side check (not anything else) is what refuses it.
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
) -> tuple[_OwnedExitBroker, paper_farm.AlpacaPaperLane]:
    synth = _order("ord-fast", exit_cid, side=exit_side)
    synth.submitted_at = NOW  # STOP_MARKET_FAST_EXIT: no stop_price, benchmark is active_stop
    synth.stop_price = stop_price
    broker = _OwnedExitBroker(
        {**chain, "ord-fast": synth},
        [_fill("ex-fast", "ord-fast", side=exit_side)],
        by_cid={},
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
    ("exit_cid", "chain_side", "exit_side", "dec_side", "origin", "stop_price"),
    [
        (f"stop-{HOP2_UUID}-deadbeef", "buy", "sell", "LONG", "TREND_ALIGNED_LONG", None),
        (
            f"stop-{HOP2_UUID}-deadbeef",
            "buy",
            "sell",
            "LONG",
            "TREND_ALIGNED_LONG",
            Decimal("118.50"),
        ),
        (f"exit-{HOP2_UUID}", "sell", "buy", "SHORT", "DIRECT_SHORT_ETB", None),
        (
            f"stop-{HOP2_UUID}-deadbeef",
            "sell",
            "buy",
            "SHORT",
            "DIRECT_SHORT_ETB",
            Decimal("121.50"),
        ),
    ],
    ids=["stop_long_fast", "stop_long_priced", "exit_short", "stop_short_priced"],
)
def test_stop_and_short_exits_of_replaced_entry_are_owned(
    tmp_path: Path,
    exit_cid: str,
    chain_side: str,
    exit_side: str,
    dec_side: str,
    origin: str,
    stop_price: Decimal | None,
) -> None:
    broker, lane = _fast_exit_setup(
        tmp_path,
        _repeg_chain(chain_side),
        exit_cid=exit_cid,
        exit_side=exit_side,
        dec_side=dec_side,
        origin=origin,
        stop_price=stop_price,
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
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-fast"]
    for oid in (HOP2_UUID, HOP1_UUID, ROOT_UUID):
        assert ("get_order_by_id", oid) in broker.calls


def test_exit_parent_side_disagreeing_with_decision_is_not_owned(tmp_path: Path) -> None:
    # A LONG decision whose cid sits on a SELL parent: a BUY exit of it is not that entry's exit.
    parent = _order(ROOT_UUID, ROOT_CID, side="sell")
    broker, lane = _fast_exit_setup(
        tmp_path, {ROOT_UUID: parent}, exit_cid=f"exit-{ROOT_UUID}", exit_side="buy"
    )

    out = _adjudicate(lane, tmp_path)
    assert out["owned_recorded"] == 0 and out["left_parked_value_error"] == 0, out["outcomes"]
    # The named parent is rejected as an owner, so only the candidate-parent fallback runs
    # (its by-cid lookup 404s here) instead of claiming the exit for the LONG decision.
    assert out["outcomes"][0]["outcome"] == "left_parked_parent_404"
    assert ("get_order_by_client_id", ROOT_CID) in broker.calls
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
) -> tuple[Any, Any, Any, list[dict[str, Any]]]:
    """Submit an OTO entry, re-price its parent, fill it, then let the native stop leg fill."""
    from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
    from alpaca.trading.requests import (
        GetOrderByIdRequest,
        LimitOrderRequest,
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
    rows = _tca_rows(lane.duckdb_path)
    assert rows[entry["id"]]["side"] == "BUY"
    assert rows[entry["id"]]["broker_order_id"] == str(repriced.id)
    assert rows[entry["id"]]["taken_under_paper_breaker_override"] is True
    assert rows[stop["id"]]["side"] == "SELL"  # the protective SELL exit
    assert rows[stop["id"]]["decision_price"] == Decimal("115.000000")  # the leg's stop
    assert rows[stop["id"]]["fill_price"] == Decimal("114.000000")
    assert _net_long_qty(lane.duckdb_path) == 0


def test_sim_reconcile_fills_through_an_oto_reprice_records_both_fills(tmp_path: Path) -> None:
    sim = FaultInjectingAlpacaSim(replace_pending="never")
    _old, _new, repriced, fills = _sim_oto_reprice_then_stop_out(sim)
    lane = _sim_lane(tmp_path, sim)

    runner.reconcile_fills(lane, _EchoQuoteData())
    rows = _tca_rows(lane.duckdb_path)
    entry, stop = fills
    assert set(rows) == {entry["id"], stop["id"]}
    assert rows[entry["id"]]["side"] == "BUY" and rows[stop["id"]]["side"] == "SELL"
    assert rows[entry["id"]]["broker_order_id"] == str(repriced.id)
    assert _net_long_qty(lane.duckdb_path) == 0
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
        ("order_replaces", "left_parked_replaced_unproven"),
        ("candidate_replaced", "left_parked_replaced_unproven"),
        ("control_unreplaced", "adjudicated_unowned"),
    ],
)
def test_replaced_chain_unproven_fill_stays_parked_never_unowned(
    tmp_path: Path, case: str, expected: str
) -> None:
    # A manual SELL on a symbol with a LONG decision. Only the control (no replacement anywhere)
    # is definitely "not ours"; a re-priced fill or a replaced candidate parent stays parked.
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
    # A re-priced SELL (a manual exit chain) on a symbol with a LONG entry decision: the walk
    # reaches no entry decision, so it is neither an entry repeg nor written off as unowned.
    exit1 = _order(EXIT1_UUID, "manual-exit-1", side="sell")
    exit2 = _order(EXIT2_UUID, "9c0ffee0-0000-4000-8000-0000000000e2", side="sell")
    exit2.replaces = EXIT1_UUID
    root = _order(ROOT_UUID, ROOT_CID, side="buy")
    root.legs = []
    broker = _OwnedExitBroker(
        {ROOT_UUID: root, EXIT1_UUID: exit1, EXIT2_UUID: exit2},
        [_fill("ex-ne", EXIT2_UUID, side="sell")],
        by_cid={ROOT_CID: root},
    )
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])
    _seed_parked(lane.duckdb_path, [("ex-ne", EXIT2_UUID, NOW)])

    out = _adjudicate(lane, tmp_path)
    assert [o["outcome"] for o in out["outcomes"]] == ["left_parked_replaced_unproven"]
    assert out["owned_recorded"] == 0 and out["adjudicated_unowned"] == 0
    assert out["outcomes"][0]["owner_cid"] is None
    assert _tca_exec_ids(lane.duckdb_path) == []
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


@pytest.mark.parametrize("case", ["ancestor_404", "parent_404", "replaced_unproven"])
def test_reconcile_fills_parks_unproven_fills_and_advances(tmp_path: Path, case: str) -> None:
    if case == "ancestor_404":
        # A re-priced fill whose ``replaces`` ancestor is gone at the broker.
        orders = {HOP2_UUID: _repeg_chain("buy")[HOP2_UUID]}
        fill = _fill("ex-rc", HOP2_UUID)
        by_cid: dict[str, SimpleNamespace] = {}
        expected = ("replaces_ancestor_404", {"missing_order_id": HOP1_UUID})
    elif case == "parent_404":
        # An exit whose candidate parent (the decision's order) is gone at the broker.
        exit_order = _order("ord-x", "manual-stop-r3", side="sell")
        exit_order.stop_price = Decimal("118.50")
        orders, fill, by_cid = {"ord-x": exit_order}, _fill("ex-rc", "ord-x", side="sell"), {}
        expected = ("parent_order_404", {"missing_order_ids": [ROOT_CID]})
    else:
        # A manual sell while the candidate entry was replaced and lists no leg of it.
        root = _order(ROOT_UUID, ROOT_CID, side="buy")
        root.legs, root.replaced_by = [], HOP1_UUID
        hop1 = _order(HOP1_UUID, REPEG_CID_1, side="buy", replaces=ROOT_UUID)
        hop1.legs = []
        manual = _order("ord-x", "manual-sell", side="sell")
        orders = {ROOT_UUID: root, HOP1_UUID: hop1, "ord-x": manual}
        fill, by_cid = _fill("ex-rc", "ord-x", side="sell"), {ROOT_CID: root}
        expected = (
            "replaced_chain_unproven",
            {"replaces_order_ids": [], "replaced_parent_cids": [ROOT_CID]},
        )
    broker = _OwnedExitBroker(orders, [fill], by_cid=by_cid)
    lane = _lane(tmp_path, broker)
    _seed_decision_rows(lane.duckdb_path, [(ROOT_CID, "NVDA", "LONG", "TREND_ALIGNED_LONG")])

    runner.reconcile_fills(lane, _QuoteData())
    reason, details = _parked_reasons(lane.duckdb_path)["ex-rc"]
    assert (reason, {k: v for k, v in details.items() if k != "client_order_id"}) == expected
    assert _tca_exec_ids(lane.duckdb_path) == []
    outcome = runner.last_reconcile_outcome(lane)
    assert outcome is not None and outcome["reconcile_parked_fills_count"] == 1
    assert outcome["reconcile_clean"] is False
    cursor = duckdb.connect(str(lane.duckdb_path))
    try:
        token = cursor.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account = ?", [LANE]
        ).fetchone()
    finally:
        cursor.close()
    assert token == ("ex-rc",)  # the cursor advanced past the durably parked fill
