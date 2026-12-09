"""Item 665 Bug 9: broker-backed parked-fill adjudicator, backfill, liveness and paper hardening.

Every test here drives real runtime behavior (DuckDB, ``AlpacaPaperLane``, the observe-cycle
flock, the aggregator and the Prometheus/OTel exporters) with offline broker stubs only.
"""

from __future__ import annotations

import contextlib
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

    def get(self, path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(("get", path))
        return [dict(f) for f in self.fills]

    def get_order_by_id(self, oid: str, _req: Any = None) -> SimpleNamespace:
        self.calls.append(("get_order_by_id", oid))
        if oid in self.errors:
            raise self.errors[oid]
        if oid not in self.orders:
            raise _http_error(404)
        return self.orders[oid]

    def get_order_by_client_id(self, _cid: str) -> SimpleNamespace:
        self.calls.append(("get_order_by_client_id", _cid))
        raise _http_error(404)


def _lane(tmp_path: Path, broker: Any) -> paper_farm.AlpacaPaperLane:
    return paper_farm.AlpacaPaperLane(
        account=LANE,
        trading_client=broker,
        symbol_lock=paper_farm.CrossLaneSymbolLock(),
        manifest_dir=tmp_path,
        paper_only=True,
        live_execution_enabled=False,
    )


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
    assert again["owned_recorded"] == 1
    assert _tca_exec_ids(lane.duckdb_path) == ["ex-own"]
    assert _parked(lane.duckdb_path)["ex-own"][1] == "owned_recorded"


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


def test_adjudicator_replaces_ancestor_404_distinct_from_unowned(tmp_path: Path) -> None:
    broker = _Broker(
        {"ord-rep": _order("ord-rep", "stop-repl", side="sell", replaces="ord-gone")},
        [_fill("ex-rep", "ord-rep", side="sell")],
    )
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-rep", "ord-rep", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["replaces_ancestor_404"] == 1 and out["adjudicated_unowned"] == 0
    assert out["outcomes"][0]["detail"] == "ord-gone"
    assert _parked(lane.duckdb_path)["ex-rep"][1] == "replaces_ancestor_404"
    assert _tca_exec_ids(lane.duckdb_path) == []
    with paper_farm.open_bounded_duckdb(lane.duckdb_path) as con:
        counts = paper_farm.count_non_tca_resolved_parked_fills(con, LANE)
    assert counts == {
        "adjudicated_unowned": 0,
        "replaces_ancestor_404": 1,
        "order_not_found_404": 0,
    }


def test_adjudicator_direct_order_404(tmp_path: Path) -> None:
    broker = _Broker({}, [])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    _seed_parked(lane.duckdb_path, [("ex-404", "ord-purged", NOW)])

    out = _adjudicate(lane, tmp_path)
    assert out["order_not_found_404"] == 1
    assert _parked(lane.duckdb_path)["ex-404"][1:] == ("order_not_found_404", AUDIT)
    assert ("get", "/account/activities/FILL") not in broker.calls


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
        [],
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

    broker.errors = {"ord-nofill": _http_error(401)}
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
    assert broker.calls == []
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
    fake = SimpleNamespace(account="ALPACA_LIVE1", environment="LIVE")
    with pytest.raises(PermissionError):
        runner.adjudicate_parked_fills(fake, None, manifest_dir=tmp_path, audit_ref=AUDIT)  # type: ignore[arg-type]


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
    with pytest.raises(ValueError):
        runner.backfill_skipped_fills(
            lane, None, window_start="2026-12-08T00:00:00", window_end="2026-12-08T01:00:00Z", **kw
        )
    with pytest.raises(ValueError):
        runner.backfill_skipped_fills(
            lane, None, window_start="2026-12-08T00:00:00Z", window_end="2026-12-09T01:00:00Z", **kw
        )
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
            ["--resolve-parked-fills", LANE, "--audit-ref", AUDIT, "--backfill-order-ids", "a"],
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
        def get(self, path: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
            self.calls.append(("get", path))
            raise err

    broker = _FailingBroker({}, [])
    lane = _lane(tmp_path, broker)
    _seed_decisions(lane.duckdb_path, ["cid-own"])
    with contextlib.suppress(RuntimeError, requests.exceptions.RequestException):
        runner.reconcile_fills(lane)
    row = _cursor(lane.duckdb_path)
    assert row is None or row[0] is None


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
