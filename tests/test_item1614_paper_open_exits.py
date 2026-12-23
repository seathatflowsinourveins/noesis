"""Item 1614, PAPER only: exits and fills right after the open. Simulated brokers only.

A market exit sent from 09:30 to before 09:40 New York time that is still ``pending_new`` is
kept for 180 s instead of 15 s. The fills of orders sent then, and of stops filled then, carry
``PAPER_OPEN_FILL_DELAY`` and no benchmark, so they enter no assessment of price or speed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pytest
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from tests import test_item799_flat_anchor_and_integrity_park as book
from tests import test_live_merit as evidence
from tests import test_live_perf_early_entry_and_leverage as prints
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import definitions
from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import performance, runner, tca_parity

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_NY = ZoneInfo("America/New_York")
_TAG = "PAPER_OPEN_FILL_DELAY"


def _at(clock: str) -> datetime:
    hour, minute, second = (int(part) for part in clock.split(":"))
    return datetime(2026, 12, 16, hour, minute, second, tzinfo=_NY).astimezone(UTC)


# --- the exit ladder ------------------------------------------------------------------------


def _pending_exit(
    root: Path, monkeypatch: pytest.MonkeyPatch, live: bool, sent: datetime
) -> tuple[FaultInjectingAlpacaSim, ex.Guard, Any]:
    """A long of ten whose market exit was sent at ``sent`` and is still ``pending_new``."""
    sim = FaultInjectingAlpacaSim(paper=not live, start=sent, auto_fill=False)

    class Clock(datetime, metaclass=tiers._AnchoredDateTimeMeta):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return sim.now.astimezone(tz) if tz else sim.now.replace(tzinfo=None)

    for module in (ex, runner, pf):
        monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(
        ex,
        "time",
        SimpleNamespace(
            monotonic=lambda: sim.now.timestamp(),
            time=lambda: sim.now.timestamp(),
            time_ns=lambda: int(sim.now.timestamp() * 1e9),
            sleep=lambda _secs: None,
        ),
    )
    farm: pf.PaperFarmCoordinator
    if live:
        farm, _ = tiers._live_farm(root, sim)
    else:
        sims = dict.fromkeys(pf.ALPACA_LANE_PROFILES, sim) | {
            acct: FaultInjectingAlpacaSim(start=sent) for acct in ("ALPACA_PA2", "ALPACA_PA3")
        }
        farm = pf.PaperFarmCoordinator(root, alpaca_clients=sims, auto_wire_ibkr_submitter=False)
    sim.open_position("NVDA", 10, "100.00")
    guards: dict[str, ex.Guard] = {}
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    guard._set_triggered()
    guard.last_price = Decimal("99")
    for _ in range(4):
        _run(guard)
    (order,) = _exits(sim)
    assert order.type.value == "market"
    sim._orders[order.id].status = "pending_new"
    return sim, guard, order


def _run(guard: ex.Guard) -> None:
    guard.last_exit_check = 0.0
    ex.advance_guard_exit(guard, "RTH")


def _exits(sim: FaultInjectingAlpacaSim) -> list[Any]:
    return [
        order
        for order in sim.inspect_orders("all", "NVDA")
        if str(order.client_order_id or "").startswith(ex._HARNESS_EXIT_PREFIX)
    ]


def _cancels(sim: FaultInjectingAlpacaSim, order: Any) -> int:
    return sum(str(order.id) in call.path for call in sim.calls("cancel_order_by_id"))


@pytest.mark.parametrize(
    ("live", "sent", "limit"),
    [
        (False, "9:30:00", 180),
        (False, "9:35:00", 180),
        (False, "9:39:59", 180),
        (False, "9:40:00", 15),
        (False, "9:41:00", 15),
        (False, "15:00:00", 15),
        (True, "9:30:00", 15),
        (True, "9:35:00", 15),
        (True, "9:39:59", 15),
        (True, "9:41:00", 15),
    ],
)
def test_when_a_pending_market_exit_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool, sent: str, limit: int
) -> None:
    start = _at(sent)
    sim, guard, order = _pending_exit(tmp_path, monkeypatch, live, start)
    first = None
    for age in (1, 14, 16, 100, 179, 181):
        sim.set_time(start + timedelta(seconds=age))
        sim._orders[order.id].status = "pending_new"
        assert guard._exit_repeg_due_locally(Decimal("99"), "RTH", ex.time.monotonic()) is (
            age >= limit
        )
        _run(guard)
        if age == 1:
            # The ladder's own time for its next acting run moves with the rule.
            assert guard.exit_act_at_mono == pytest.approx(start.timestamp() + limit, abs=0.01)
        if _cancels(sim, order):
            first = age
            break
    assert first == (181 if limit == 180 else 16)


def _order(status: str = "pending_new", kind: str = "market", **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(status=status, type=kind, created_at=_at("9:35:00"), **fields)


def test_every_other_reason_to_cancel_stays() -> None:
    def cancel(order: Any, session: str, age: float, environment: str = "PAPER") -> str:
        return ex._should_cancel_stale_exit_for_repeg(
            order,
            side="LONG",
            price=Decimal("98"),
            target_limit=Decimal("97.9"),
            session=session,
            now_utc=_at("9:35:00") + timedelta(seconds=age),
            min_age_secs=ex._exit_repeg_min_age_secs(order, environment),
        )[1]

    for environment in ("PAPER", "LIVE"):
        assert cancel(_order(), "AFTER_HOURS", 1, environment) == "CROSS_SESSION_RTH_TO_AFTER_HOURS"
        extended = _order(extended_hours=True)
        assert cancel(extended, "RTH", 1, environment) == "EXTENDED_HOURS_EXIT_IN_RTH"
        limit = _order("accepted", "limit", limit_price="99")
        assert cancel(limit, "RTH", 14, environment) == ""
        assert cancel(limit, "RTH", 16, environment) == "OUT_OF_MARKET_COLLAR_REPEG"
        # Only a market order waits longer, and only while the broker has not accepted it.
        assert cancel(_order(kind="limit"), "RTH", 16, environment) == "STUCK_PENDING_NEW"
        assert ex._exit_repeg_min_age_secs(_order("new"), environment) == 15
    # An order that states no time keeps the 15 s.
    untimed = _order()
    untimed.created_at = None
    assert ex._exit_repeg_min_age_secs(untimed, "PAPER") == 15


# --- the fills ------------------------------------------------------------------------------


def _sql(lane: pf.AlpacaPaperLane, query: str) -> list[tuple[Any, ...]]:
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        return db.execute(query).fetchall()


def _record(
    lane: pf.AlpacaPaperLane,
    sent: datetime,
    execution_id: str,
    *,
    kind: OrderType = OrderType.MARKET,
    filled: datetime | None = None,
    arrival: Decimal | None = Decimal("99.90"),
) -> dict[str, Any]:
    """One exit fill, by default 100 s after its order was sent, through the reconcile's writer."""
    filled = filled or sent + timedelta(seconds=100)
    fill = {
        "id": execution_id,
        "order_id": f"order-{execution_id}",
        "symbol": "NVDA",
        "side": "sell",
        "qty": "10",
        "cum_qty": "10",
        "price": "98.00",
        "transaction_time": filled.isoformat(),
    }
    order = SimpleNamespace(
        side=SimpleNamespace(value="sell"), client_order_id="exit-x", created_at=sent, type=kind
    )
    context: tuple[Any, ...] = runner._OwnedExitContext(
        (
            "NVDA",
            "SHORT",
            Decimal("100"),
            arrival,
            "RTH",
            "PROTECTIVE_EXIT",
            Decimal(0),
            None,
            sent,
        ),
        owner_cid="entry-x",
    )
    if arrival is None:
        context = runner._OwnedExitMissingCausalQuoteContext(context)
    runner._record_owned_broker_fill(lane, fill, order, context, {})
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        cursor = db.execute("SELECT * FROM paper_tca_fills WHERE execution_id = ?", [execution_id])
        (row,) = cursor.fetchall()
        return dict(zip([d[0] for d in cursor.description], row, strict=True))


def test_fills_of_open_orders_carry_the_tag_and_no_benchmark(tmp_path: Path) -> None:
    paper = tiers._paper_lane(tmp_path / "paper")
    live = tiers._live_lane(tmp_path / "live")
    benchmark = {
        "arrival_price",
        "delay_bps",
        "execution_bps",
        "implementation_shortfall_bps",
        "total_net_cost_bps",
        "total_is_usd",
        "markout_60s_bps",
    }
    for index, (clock, tagged) in enumerate(
        (("9:29:59", False), ("9:30:00", True), ("9:39:59", True), ("9:40:00", False))
    ):
        row = _record(paper, _at(clock), f"paper-{index}")
        other = _record(live, _at(clock), f"live-{index}")
        assert row["causal_quote_status"] == (_TAG if tagged else None)
        assert other["causal_quote_status"] is None and other["arrival_price"] is not None
        assert all((row[column] is None) for column in benchmark - {"markout_60s_bps"}) is tagged
        # The measured price is kept, but where no reader of the benchmark finds it.
        assert row["measured_arrival_price"] == (Decimal("99.90") if tagged else None)
        assert other["measured_arrival_price"] is None
        # Shares, prices and fees are the same facts with the tag as without it.
        for column in ("filled_qty", "fill_price", "decision_price", "commission_usd", "ts_utc"):
            assert row[column] == other[column]


@pytest.mark.parametrize("kind", [OrderType.STOP, OrderType.STOP_LIMIT, OrderType.TRAILING_STOP])
def test_a_stop_goes_by_the_time_of_its_fill(tmp_path: Path, kind: OrderType) -> None:
    paper, live = tiers._paper_lane(tmp_path / "paper"), tiers._live_lane(tmp_path / "live")
    cases = (
        ("8:00:00", "9:29:59", None),
        ("8:00:00", "9:30:00", _TAG),
        ("8:00:00", "9:39:59", _TAG),
        ("8:00:00", "9:40:00", None),
        # The attached stop of an entry sent at 09:35 that fills at 14:00.
        ("9:35:00", "14:00:00", None),
    )
    for index, (sent, filled, tag) in enumerate(cases):
        for lane, expected in ((paper, tag), (live, None)):
            row = _record(lane, _at(sent), f"stop-{index}", kind=kind, filled=_at(filled))
            assert row["causal_quote_status"] == expected, (sent, filled)


def test_the_tag_wins_over_a_missing_quote(tmp_path: Path) -> None:
    lane = tiers._paper_lane(tmp_path)
    late = _record(lane, _at("9:35:00"), "late", arrival=None)
    assert late["causal_quote_status"] == _TAG and late["measured_arrival_price"] is None
    usual = _record(lane, _at("11:00:00"), "usual", arrival=None)
    assert usual["causal_quote_status"] == "MISSING_CAUSAL_QUOTE_AFTER_GRACE"


@pytest.mark.parametrize(("clock", "tagged"), [("9:35:00", True), ("11:00:00", False)])
def test_an_exit_waits_for_its_quote_as_before(tmp_path: Path, clock: str, tagged: bool) -> None:
    """The reconcile waits its 300 s for the quote, then books: once, under the tag."""
    sent, filled = _at(clock), _at(clock) + timedelta(seconds=90)

    def lane_with_exit(root: Path) -> pf.AlpacaPaperLane:
        orders = {
            book.ENTRY_UUID: book._order(
                book.ENTRY_UUID, "in-nvda", symbol="NVDA", side="buy", at=sent - timedelta(hours=1)
            ),
            "out": book._order(
                "out", f"exit-{book.ENTRY_UUID}", symbol="NVDA", side="sell", at=sent
            ),
        }
        fill = book._fill("ex-out", "out", symbol="NVDA", side="sell", at=filled, price="98.00")
        root.mkdir()
        lane = book._lane(root, book._Broker(orders, [fill]))
        book._seed_decisions(lane.duckdb_path, [("in-nvda", "NVDA", "LONG")])
        return lane

    lane = lane_with_exit(tmp_path / "none")
    none = book._Quotes(empty=True)
    # The broker got the order a second before ``sent``.
    for waited in (100, 299):
        with pytest.raises(ValueError, match="awaits a causal quote"):
            runner.reconcile_fills(lane, none, now_utc=sent + timedelta(seconds=waited))
    assert runner.reconcile_fills(lane, none, now_utc=sent + timedelta(seconds=300)) == 1
    (row,) = book._ledger_rows(lane.duckdb_path)
    assert row["causal_quote_status"] == (_TAG if tagged else "MISSING_CAUSAL_QUOTE_AFTER_GRACE")
    assert row["arrival_price"] is None and row["measured_arrival_price"] is None
    missing = lane.counters.get("reconcile_missing_causal_quote_fills", 0)
    assert missing == (0 if tagged else 1)

    # With a quote the price is kept, for a tagged fill in its own field.
    lane = lane_with_exit(tmp_path / "quoted")
    assert runner.reconcile_fills(lane, book._Quotes(), now_utc=filled) == 1
    (row,) = book._ledger_rows(lane.duckdb_path)
    prices = (row["arrival_price"], row["measured_arrival_price"])
    assert prices == ((None, 100) if tagged else (100, None))


@pytest.mark.parametrize("quoted", [False, True])
@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
def test_the_legacy_order_sync_tags_too(tmp_path: Path, live: bool, quoted: bool) -> None:
    client = FaultInjectingAlpacaSim(paper=not live, start=_at("9:35:00"))
    client.set_price("NVDA", "100.00")
    client.submit_order(
        MarketOrderRequest(symbol="NVDA", qty=1, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
    )
    lane = (tiers._live_lane if live else tiers._paper_lane)(tmp_path, client)
    quotes = prints._QuoteDataClient({"NVDA": (99.90, 99.94)}, _at("9:35:00"))
    lane.sync_broker_fills_and_status(publish_status=False, data_client=quotes if quoted else None)
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        rows = db.execute(
            "SELECT causal_quote_status, arrival_price IS NULL, measured_arrival_price, filled_qty "
            "FROM paper_tca_fills"
        ).fetchall()
    # Without a quote the sync has no measured price to keep.
    kept = Decimal("99.92") if quoted and not live else None
    assert rows == [(None if live else _TAG, not live, kept, 1)]


def test_no_reader_of_cost_takes_a_tagged_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lane = tiers._paper_lane(tmp_path)
    late = _record(lane, _at("9:35:00"), "late")
    usual = _record(lane, _at("11:00:00"), "usual")
    # LIVE's cost file is the one reader that keeps it, with the measured price put back.
    unread = _record(lane, _at("11:05:00"), "unread", arrival=None)
    measured, left_out = tca_parity._split_measured_tca_rows([late, usual, unread])
    assert [row["execution_id"] for row in measured] == ["late", "usual"] and left_out == 1
    # The performance report: three fills, one sample, and each other fill under one number.
    out: dict[str, Any] = {}
    with duckdb.connect(str(lane.duckdb_path)) as db:
        performance._populate_duckdb_counts(db, out, _at("11:00:00").date())
        # OpenBB and Dagster average or count the shortfall column, which skips a NULL.
        assert db.execute(
            "SELECT count(implementation_shortfall_bps), count(execution_bps), "
            "count(total_net_cost_bps) FROM paper_tca_fills"
        ).fetchone() == (1, 1, 1)
    assert out["tca_fills_count"] == 3 and len(out["tca_is_bps"]) == 1
    assert out["tca_null_is_fills_count"] == 1
    assert out["tca_missing_causal_quote_fills_count"] == 1
    assert out["tca_paper_open_delay_fills_count"] == 1
    # The markout job keeps its markout apart, so no reader finds one on it.
    monkeypatch.setattr(runner, "midpoint_asof", lambda *_args: Decimal("97.00"))
    runner.refresh_markouts(lane, object())
    query = "SELECT execution_id, markout_60s_bps, measured_markout_60s_bps FROM paper_tca_fills"
    rows = {name: (usual_one, apart) for name, usual_one, apart in _sql(lane, query)}
    assert rows["late"][0] is None and rows["late"][1] is not None
    for name in ("usual", "unread"):
        assert rows[name][0] is not None and rows[name][1] is None


@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
def test_the_markout_job_asks_as_without_the_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The same requests in the same order, run by run, and the same figure for LIVE's file."""
    fills = [
        ("9:31:00", "AAA", None),
        ("9:32:00", "NOQUOTE", None),
        ("9:33:00", "BBB", "-7.5"),
        ("9:34:00", "CCC", None),
        ("11:00:00", "DDD", None),
        ("11:01:00", "EEE", "4"),
        ("11:02:00", "FFF", None),
    ]
    asked: list[tuple[str, datetime]] = []

    def midpoint(_data: Any, symbol: str, at: datetime) -> Decimal | None:
        asked.append((symbol, at))
        return None if symbol == "NOQUOTE" else Decimal("50.37")

    monkeypatch.setattr(runner, "midpoint_asof", midpoint)

    def book_and_ask(root: Path) -> tuple[list[Any], dict[str, Any], pf.AlpacaPaperLane]:
        lane = (tiers._live_lane if live else tiers._paper_lane)(root)
        for index, (clock, symbol, markout) in enumerate(fills):
            lane.record_broker_fill(
                broker_order_id=symbol,
                execution_id=symbol,
                symbol=symbol,
                side=("BUY", "SELL")[index % 2],
                order_qty=10,
                arrival_price=Decimal("50"),
                fill_price=Decimal("50.01"),
                markout_60s_bps=None if markout is None else Decimal(markout),
                ts_utc=_at(clock).isoformat(),
                broker_order=SimpleNamespace(type="market", created_at=_at(clock)),
            )
        runs = []
        # Three fills a run; the one without a quote waits, then is asked for again.
        for cooldown in (900, 900, 900, 0):
            asked.clear()
            runner.refresh_markouts(lane, object(), max_fills=3, retry_cooldown_secs=cooldown)
            runs.append(list(asked))
        rows = tca_parity._read_paper_tca_rows_from_duckdb(root)[0]
        restored = {
            row["symbol"]: row["markout_60s_bps"]
            for row in map(tca_parity.restore_open_delay_fill, rows)
        }
        return runs, restored, lane

    runs, markouts, lane = book_and_ask(tmp_path / "tag")
    with monkeypatch.context() as untagged:
        untagged.setattr(pf, "is_paper_open_fill_delay", lambda *_args: False)
        base_runs, base_markouts, _ = book_and_ask(tmp_path / "base")
    assert runs == base_runs and [len(run) for run in runs] == [3, 2, 0, 1]
    assert markouts == base_markouts and markouts["BBB"] == Decimal("-7.5")
    assert [name for name, value in markouts.items() if value is None] == ["NOQUOTE"]
    apart = _sql(lane, "SELECT symbol FROM paper_tca_fills WHERE measured_markout_60s_bps <> 0")
    assert {symbol for (symbol,) in apart} == (set() if live else {"AAA", "BBB", "CCC"})


def _cost_file(root: Path, writer: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The file of one of its three writers, without the time it was made at."""
    path = root / "manifests" / "tca_calibration_manifest.json"
    path.unlink(missing_ok=True)
    if writer == "every fill":
        ex.refresh_paper_tca_calibration_manifest(path.parent)
    elif writer == "parity run":
        tca_parity.run_tca_parity_reconciliation(
            path.parent, enable_default_sim_modules=False, compounding_run_id="item-1614"
        )
    else:
        monkeypatch.setenv("TIER0_DATA_ROOT", str(root))
        definitions.sim_vs_paper_parity_reconciliation()
    doc = json.loads(path.read_text())
    assert doc.pop("generated_at_utc")
    return doc


def _cost_ledger(root: Path, late: tuple[tuple[str, str], ...], priced: bool = True) -> None:
    """Six usual fills at 2 bps and the ``late`` ones (price, markout). Every arrival is 50."""
    lane = tiers._paper_lane(root / "manifests")
    fills = [("11:00:00", "50.01", "1")] * 6 + [("9:35:00", *fill) for fill in late]
    for index, (clock, price, markout) in enumerate(fills):
        measured = priced or index < 6
        lane.record_broker_fill(
            broker_order_id=f"o{index}",
            execution_id=f"e{index}",
            symbol="NVDA",
            side=("BUY", "SELL")[index % 2 * (index < 6)],
            order_qty=100,
            decision_price=Decimal("49.99"),
            arrival_price=Decimal("50") if measured else None,
            fill_price=Decimal(price),
            causal_quote_status=None if measured else "MISSING_CAUSAL_QUOTE_AFTER_GRACE",
            markout_60s_bps=Decimal(markout),
            ts_utc=_at(clock).isoformat(),
            broker_order=SimpleNamespace(type="market", created_at=_at(clock)),
        )


_WRITERS = ["every fill", "parity run", "scheduled job"]
_REPORT = "tca_parity_reconciliation_manifest.json"
_DEAR = (("50.15", "3"),) * 6
_BAD_MARKOUT = (("50.01", "-90"),) * 6


@pytest.mark.parametrize("priced", [True, False], ids=["priced", "no price"])
@pytest.mark.parametrize(
    "late",
    [_DEAR, (("50.02", "-41.5"), ("49.98", "12.25")), _BAD_MARKOUT, ()],
    ids=["dear", "mixed", "bad markout", "none"],
)
@pytest.mark.parametrize("writer", _WRITERS)
def test_the_cost_file_of_live_is_as_without_the_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer: str,
    late: tuple[tuple[str, str], ...],
    priced: bool,
) -> None:
    _cost_ledger(tmp_path / "tag", late, priced)
    with monkeypatch.context() as untagged:
        untagged.setattr(pf, "is_paper_open_fill_delay", lambda *_args: False)
        _cost_ledger(tmp_path / "base", late, priced)
    tag, base = (_cost_file(tmp_path / name, writer, monkeypatch) for name in ("tag", "base"))
    assert tag == base
    assert tag["duckdb_tca_rows"] == 6 + len(late) * priced
    if writer == "parity run":
        # The parity report keeps them as well and says how many they are.
        reports = [
            json.loads((tmp_path / name / "manifests" / _REPORT).read_text())
            for name in ("tag", "base")
        ]
        counts = [report.pop("paper_open_delay_fills_included") for report in reports]
        for report in reports:
            assert report.pop("generated_at_utc") and report.pop("manifest_path")
        assert reports[0] == reports[1]
        assert counts == [len(late) * priced, 0]
        assert reports[0]["total_paper_fills"] == 6 + len(late) * priced


@pytest.mark.parametrize("writer", _WRITERS)
def test_expensive_late_fills_still_close_the_gate_of_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    for name, late, closed in (("late", _DEAR, True), ("none", (), False)):
        _cost_ledger(tmp_path / name, late)
        doc = _cost_file(tmp_path / name, writer, monkeypatch)
        assert doc["liquid_ge10_within_2x_envelope"] is not closed
        assert doc["parity_within_2x_envelope"] is not closed
        verdict = ex.evaluate_cost_calibration_detail(
            tmp_path / name / "manifests", environment="LIVE"
        )
        assert verdict == (
            (False, "TCA_LIQUID_GE10_ADVERSE") if closed else (True, "OK_PARITY_WITHIN_2X")
        )


@pytest.mark.parametrize("writer", _WRITERS)
def test_late_fills_with_a_bad_markout_alone_close_the_gate_of_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    """Costs in order, markout far below -10 bps. The scheduled job never asks for a markout.

    The writer at every fill asks for it in the answer on liquid names only, which LIVE reads too.
    """
    _cost_ledger(tmp_path, _BAD_MARKOUT)
    doc = _cost_file(tmp_path, writer, monkeypatch)
    closed = writer != "scheduled job"
    assert doc["liquid_ge10_within_2x_envelope"] is not closed
    assert doc["parity_within_2x_envelope"] is (writer != "parity run")
    verdict = ex.evaluate_cost_calibration_detail(tmp_path / "manifests", environment="LIVE")
    assert verdict == (
        (False, "TCA_LIQUID_GE10_ADVERSE") if closed else (True, "OK_PARITY_WITHIN_2X")
    )


def test_the_report_names_the_tagged_round_trips(tmp_path: Path) -> None:
    """Wins and losses stay over every trade. A late fill on either leg marks the trade."""
    lane = tiers._paper_lane(tmp_path)
    trades = (("9:35:00", "11:00:00"), ("8:00:00", "9:35:00"), ("11:05:00", "11:10:00"))
    for index, clocks in enumerate(trades):
        for side, clock, price in zip(("BUY", "SELL"), clocks, ("100", "101"), strict=True):
            lane.record_broker_fill(
                broker_order_id=f"{index}-{side}",
                execution_id=f"{index}-{side}",
                symbol=f"SYN{index}",
                side=side,
                order_qty=10,
                arrival_price=Decimal("100.5"),
                fill_price=Decimal(price),
                markout_60s_bps=Decimal("5"),
                ts_utc=_at(clock).isoformat(),
                broker_order=SimpleNamespace(type="market", created_at=_at(clock)),
            )
    markouts = {
        execution_id
        for execution_id, value in _sql(
            lane, "SELECT execution_id, markout_60s_bps FROM paper_tca_fills"
        )
        if value is None
    }
    assert markouts == {"0-BUY", "1-SELL"}
    report = performance.aggregate_paper_farm_performance(
        tmp_path,
        now_utc=_at("12:00:00"),
        flat_anchors={"ALPACA_PA1": _at("7:00:00")},
        live_positions={},
    )
    doc = report["per_lane"]["ALPACA_PA1"]
    for figures in (doc, report["summary"]):
        assert (figures["win_count"], figures["loss_count"]) == (3, 0)
        assert figures["paper_open_delay_roundtrips"] == 2
        assert figures["anchored_wins_count"] == 3
        assert figures["anchored_paper_open_delay_roundtrips"] == 2
    assert doc["tca_paper_open_delay_fills_count"] == 2
    assert doc["tca_null_is_fills_count"] == doc["tca_missing_causal_quote_fills_count"] == 0


@pytest.mark.parametrize("legs", [("in",), ("out",), ("in", "out")], ids="+".join)
@pytest.mark.parametrize(
    ("late", "unread", "status"),
    [(0, 0, "pass"), (2, 0, "pass"), (3, 0, "missing"), (0, 1, "missing"), (2, 1, "missing")],
)
def test_the_shortfall_test_leaves_the_whole_trade_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legs: tuple[str, ...],
    late: int,
    unread: int,
    status: str,
) -> None:
    """Eight made-up trades, six needed. One late leg takes the other one out with it."""
    plan = evidence._base_plan()
    entries, fills = evidence._round_trips("LONG", 8)
    paper = plan["paper"]
    paper["entries"] = [row for row in paper["entries"] if row["side"] == "SHORT"] + entries
    paper["fills"] = [
        fill for fill in paper["fills"] if fill["execution_id"].startswith("rt-SHORT-")
    ] + fills
    tagged = {f"rt-LONG-{i}-{leg}" for i in range(late) for leg in legs}
    for fill in fills:
        if fill["execution_id"] in tagged:
            fill["implementation_shortfall_bps"] = None
        elif fill["execution_id"][:-1].startswith(tuple(f"rt-LONG-{i}-" for i in range(late))):
            # The leg in time of a trade that stays out: it would lift the mean over the limit.
            fill["implementation_shortfall_bps"] = "900.000"
        elif fill["execution_id"] in {f"rt-LONG-{7 - i}-out" for i in range(unread)}:
            fill["implementation_shortfall_bps"] = None
    real = evidence._write_ledger

    def write(path: Path, **spec: Any) -> None:
        real(path, **spec)
        if spec.get("entries") and spec.get("fills"):
            with duckdb.connect(str(path)) as db:
                db.execute("ALTER TABLE paper_tca_fills ADD COLUMN causal_quote_status VARCHAR")
                db.execute(
                    "UPDATE paper_tca_fills SET causal_quote_status = CASE "
                    "WHEN list_contains(?, execution_id) THEN ? "
                    "ELSE 'MISSING_CAUSAL_QUOTE_AFTER_GRACE' END "
                    "WHERE implementation_shortfall_bps IS NULL",
                    [sorted(tagged), _TAG],
                )

    monkeypatch.setattr(evidence, "_write_ledger", write)
    record = evidence._compute(tmp_path, plan)
    criteria = record["legs"]["LONG"]["criteria"]
    assert criteria["paper_shortfall"]["status"] == status
    if status == "pass":
        assert Decimal(str(criteria["paper_shortfall"]["observed"]["mean_bps"])) == 3
        assert criteria["paper_shortfall"]["observed"]["trailing_round_trips"] == 6
    # The trades themselves still count.
    assert criteria["paper_round_trips"]["observed"] == 8
    assert record["legs"]["SHORT"]["criteria"]["paper_shortfall"]["status"] == "pass"
