"""The last regular close comes from SIP while an overnight feed is in use (item 1606)."""

import copy
import hashlib
import json
import logging
import threading
import time
from contextvars import ContextVar
from dataclasses import fields, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import parse_qsl, urlsplit

import polars
import pytest
import requests
from alpaca.data.historical import StockHistoricalDataClient
from requests.adapters import HTTPAdapter
from tests import test_ibkr_paper_native_submitter as ibkr
from tests import test_live_tiers as tiers
from tests import test_scanner_feedback_policy_snapshot as fixtures
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.last_close_support import ADDED_FIELDS, join_last_closes

from tier0_sota import conviction
from tier0_sota.live import execution, paper_farm, scanner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
BOATS, SIP = scanner.DataFeed.BOATS, scanner.DataFeed.SIP
TUESDAY = {"day": "2026-12-22", "prior_day": "2026-12-21"}  # 20:32 is Monday evening.


def _bars(snapshot: Any, **changes: Any) -> None:
    for name in ("daily_bar", "previous_daily_bar"):
        bar = copy.copy(getattr(snapshot, name))
        for key, value in changes.items():
            setattr(bar, key, value(getattr(bar, key)) if callable(value) else value)
        setattr(snapshot, name, bar)


def _older(stamp: datetime) -> datetime:
    return stamp - timedelta(days=7)


def _scan(
    tmp_path,
    monkeypatch,
    clock="20:32",
    *,
    sip="bar",
    own=None,
    trade=True,
    broken=None,
    observer=False,
    **kwargs,
):
    """Two feeds behind the shared fixture. Its bars are the SIP view of the last session."""
    asked: list[Any] = []
    release = threading.Event()
    guard = threading.Lock()
    original = scanner.ExtremeMoverScanner.scan

    def scan(self, **scan_kwargs):
        data = self.data_client
        inner, minutes = data.get_stock_snapshot, data.get_stock_bars

        def snapshots(req):
            background = threading.current_thread().name.startswith("last-close")
            asked.append((req.feed, req.symbol_or_symbols, background))
            with guard:
                out = {sym: copy.copy(snap) for sym, snap in inner(req).items()}
            if background:
                assert req.feed == SIP
                if sip == "refused":
                    raise requests.HTTPError("429 Too Many Requests")
                if sip == "unreadable":
                    raise KeyError("dailyBar")
                if sip in {"late", "after the sweep"} and not release.wait(10):
                    raise AssertionError("the scan waited for SIP")
                if sip == "empty":
                    return {}
                if sip == "half":
                    del out["TWIN"]
                if sip == "no benchmarks":
                    out = {"TWIN": out["TWIN"]}
                for snap in out.values():
                    if sip == "older":
                        _bars(snap, timestamp=_older)
                    if sip == "no close":
                        _bars(snap, close=None)
            elif req.feed == BOATS:
                for snap in out.values():
                    _bars(snap, **({"close": own} if own else {"timestamp": _older}))
                    if not trade:
                        snap.latest_trade = None
                if sip not in {"late", "after the sweep"}:
                    join_last_closes()
            if broken and req.feed == broken[0]:
                for snap in out.values():
                    _bars(snap, **broken[1])
            return out

        def history(req):
            if sip == "after the sweep":
                release.set()
            if sip != "late":
                join_last_closes()
            return minutes(req)

        data.get_stock_snapshot, data.get_stock_bars = snapshots, history
        cycle = scanner.ObserverCycle(scan_kwargs["now_utc"], time.monotonic(), [])
        try:
            return original(replace(self, observer=cycle) if observer else self, **scan_kwargs)
        finally:
            release.set()
            join_last_closes()

    sweep = scanner.ExtremeMoverScanner._sweep_full_market_movers

    def swept(self, *args, **kwargs):
        out = sweep(self, *args, **kwargs)
        if sip not in {"late", "after the sweep"}:
            join_last_closes()  # The sweep asked for the SIP volumes. The rows name them.
        return out

    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_sweep_full_market_movers", swept)
    monkeypatch.setattr(scanner.ExtremeMoverScanner, "scan", scan)
    doc, bars = fixtures._session_document(tmp_path, monkeypatch, clock, **(TUESDAY | kwargs))
    return doc, asked, bars


def _plan(tmp_path, doc, regime=1, symbol="TWIN", session="OVERNIGHT"):
    rows = paper_farm._paper_scanner_rows(doc, {})
    now = datetime.fromisoformat(doc["generated_at_utc"])
    farm = paper_farm.PaperFarmCoordinator(
        tmp_path / "manifests",
        alpaca_clients={a: FaultInjectingAlpacaSim() for a in paper_farm.ALPACA_LANE_PROFILES},
    )
    farm.ibkr.attach_native_submitter(
        account_id=ibkr._du_test_account(), transport=ibkr._StubIbkrTransport()
    )
    farm.ibkr.write_status(gateway_ready=True, equity=100000, tcp_reachable=True, now_utc=now)
    if symbol not in rows:
        return None
    return farm.route_situations(
        rows[symbol],
        rows,
        session=session,
        macro_regime=regime,
        ibkr_ready=session == "OVERNIGHT",
        now_s=now.timestamp(),
        adverse_watch_symbols={},
        market_indicator_mtf_sync=doc["market_indicator_mtf_sync"],
    )


def _unknown(doc, symbol="TWIN"):
    (row,) = (r for r in doc["unknown_moves"] if r["symbol"] == symbol)
    assert row["reason"] == "NO_VALID_PRIOR_SESSION_CLOSE"
    assert row["prior_close_date"] is row["prior_close_feed"] is None
    assert all(r["symbol"] != symbol for name in fixtures._READ_LISTS for r in doc[name])
    assert symbol not in json.dumps(doc["grand_market_ranking"])
    return row


@pytest.mark.parametrize(("price", "side"), [(106, "LONG"), (94, "SHORT")])
def test_move_side_and_plan(tmp_path, monkeypatch, price, side):
    plans = []
    for clock in ("20:32", "21:00"):
        with monkeypatch.context() as local:
            doc, asked, bars = _scan(
                tmp_path / clock[:2], local, clock, prior=100, price=price, paper=True
            )
            row = fixtures._twin(doc)
            assert row["prior_close"] == 100 and row["change_pct"] == price - 100
            assert row["side"] == ("BUY" if side == "LONG" else "SELL")
            assert row["prior_close_date"] == "2026-12-21" and row["prior_close_feed"] == "sip"
            assert row["last_session_dollar_vol"] == 100 * 60_000_000
            assert not doc["unknown_moves"]
            # Price, quote and minute bars stay with the feed of the session.
            session_feed = BOATS if clock == "20:32" else SIP
            assert doc["market_data_feed"] == session_feed.value
            enrichment = [r for r in bars if r.timeframe.value == "1Min" and r.adjustment is None]
            assert enrichment and {r.feed for r in enrichment} == {session_feed}
            assert {feed for feed, *_ in asked} == {session_feed, SIP}
            plans.append(_plan(tmp_path / clock[:2], doc, 1 if side == "LONG" else -1))
    evening, night = plans
    assert evening is not None and evening.side == side and evening.qty > 0
    assert (evening.account, evening.symbol, evening.qty) == (
        night.account,
        night.symbol,
        night.qty,
    )


@pytest.mark.parametrize("price", [106, 94])
def test_no_sip_bar_stays_unknown(tmp_path, monkeypatch, price):
    doc, _, _ = _scan(tmp_path, monkeypatch, sip="older", prior=100, price=price, paper=True)
    row = _unknown(doc)
    assert row["last_price"] == price and row["feed"] == "boats"
    assert _plan(tmp_path, doc, 1 if price > 100 else -1) is None


def test_overnight_bar_is_never_the_base(tmp_path, monkeypatch):
    """The overnight feed's own bar can carry the right date and another price."""
    known, _, _ = _scan(tmp_path / "a", monkeypatch, own=103, prior=100, price=106)
    assert fixtures._twin(known)["prior_close"] == 100
    monkeypatch.undo()
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    unknown, _, _ = _scan(tmp_path / "b", monkeypatch, own=103, sip="older", prior=100, price=106)
    _unknown(unknown)


def test_name_without_a_price_keeps_its_base_evidence(tmp_path, monkeypatch):
    doc, _, _ = _scan(tmp_path, monkeypatch, trade=False, prior=100, price=106)
    (row,) = (r for r in doc["unknown_moves"] if r["symbol"] == "TWIN")
    assert row["reason"] == "NO_PRICE" and row["last_price"] == 106
    assert row["prior_close_date"] == "2026-12-21" and row["prior_close_feed"] == "sip"


@pytest.mark.parametrize(
    "sip", ["refused", "unreadable", "late", "after the sweep", "empty", "half", "no close"]
)
def test_unusable_answer_leaves_names_unknown(tmp_path, monkeypatch, caplog, sip):
    caplog.set_level(logging.WARNING, logger=scanner.LOG.name)
    doc, _, _ = _scan(tmp_path, monkeypatch, sip=sip, observer=True, prior=100, price=106)
    _unknown(doc)
    assert doc["observer"]["degraded_count"] == 0
    assert doc["market_data_budgeter"]["throttle_waits"] == 0
    assert ("Last closes unavailable" in caplog.text) == (sip in {"refused", "unreadable"})
    if sip == "half":
        assert [r["symbol"] for r in doc["unknown_moves"]] == ["TWIN"]
        assert doc["macro_regime"]["spy_daily_pct"] is not None


def test_request_respects_the_reserve(tmp_path, monkeypatch):
    budget = scanner.AlgoTraderPlusBudgeter(limit_rpm=1000, safety_floor=1000)
    doc, asked, _ = _scan(tmp_path, monkeypatch, budget=budget, prior=100, price=106)
    assert {feed for feed, *_ in asked} == {BOATS}
    assert not budget.throttle_waits
    _unknown(doc)


def test_optional_failure_does_not_reach_a_required_stage(monkeypatch):
    def send(*_args, **_kwargs):
        raise requests.ConnectionError("reset") from ConnectionResetError()

    monkeypatch.setattr(HTTPAdapter, "send", send)
    cycle = scanner.ObserverCycle(datetime(2026, 12, 22, 1, 32, tzinfo=UTC), time.monotonic(), [])
    with requests.Session() as session:
        client = SimpleNamespace(
            _session=session,
            get=lambda path, data: session.get("https://fixture.invalid" + path).json(),
            get_stock_snapshot=None,
        )
        cycle.mount(client)
        sc = scanner.ExtremeMoverScanner(
            data_client=client,
            observer=cycle,
            market_data_budgeter=scanner.AlgoTraderPlusBudgeter(),
        )
        arrived: dict[str, Any] = {}

        def required():
            sc._request_last_closes(["TWIN"], arrived)
            join_last_closes()

        cycle.call("discover", 10, required)
    assert cycle.status == {"discover": "ok"} and not arrived


@pytest.mark.parametrize("sweep", [True, False])
def test_split_adjusts_once(tmp_path, monkeypatch, sweep):
    doc, asked, _ = _scan(tmp_path, monkeypatch, price=56.15, split=True, sweep=sweep)
    row = fixtures._twin(doc)
    assert row["prior_close"] == 56 and row["change_pct"] == 0.27
    assert row["split_adjusted"] and row["split_factor"] == 0.5
    if not sweep:
        # Without a sweep the shortlist is asked. Only the proxy still reads an overnight snapshot.
        assert doc["macro_regime"]["vix_proxy_daily_pct"] == round((56.15 / 112 - 1) * 100, 3)
        overnight = [names for feed, names, _ in asked if feed == BOATS]
        assert overnight == [[scanner.VIX_PROXY_SYMBOL]]
        assert [background for feed, _, background in asked if feed == SIP] == [True]


@pytest.mark.parametrize(
    ("day", "prior_day"),
    [
        ("2026-12-21", "2026-12-18"),  # Sunday evening.
        ("2026-12-28", "2026-12-24"),  # Sunday after Christmas. The 24th closed at 13:00.
        ("2026-09-08", "2026-09-04"),  # Evening of Labor Day.
    ],
)
def test_calendar(tmp_path, monkeypatch, day, prior_day):
    doc, _, _ = _scan(tmp_path, monkeypatch, day=day, prior_day=prior_day, prior=100, price=106)
    row = fixtures._twin(doc)
    assert row["prior_close"] == 100 and row["prior_close_date"] == prior_day


@pytest.mark.parametrize("day", ["2026-11-26", "2026-12-25"])
def test_no_request_on_the_evening_before_a_holiday(tmp_path, monkeypatch, day):
    """No overnight session follows on 25 November or on the half day of 24 December."""
    prior_day = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    doc, asked, _ = _scan(tmp_path, monkeypatch, day=day, prior_day=prior_day)
    assert doc["grand_market_ranking"]["active_session"] == "CLOSED"
    assert fixtures._twin(doc)["prior_close_date"] == prior_day
    assert all(feed == SIP and not background for feed, _, background in asked)


@pytest.mark.parametrize("clock", ["09:14", "09:30", "11:00", "21:00"])
def test_other_hours_keep_their_document(tmp_path, monkeypatch, clock):
    doc, _, _ = _scan(tmp_path, monkeypatch, clock, prior=100, price=106)
    assert fixtures._twin(doc)["prior_close_feed"] == "sip"

    def without_feed(pairs):
        return {k: v for k, v in pairs if k not in ADDED_FIELDS}

    old = json.loads(json.dumps(doc), object_pairs_hook=without_feed)
    old["full_market_sweep_summary"]["elapsed_secs"] = 0
    payload = json.dumps(old).replace(str(tmp_path), "TMP")
    # Captured from ff19f5ed9c4e with the same inputs.
    assert (
        hashlib.sha256(payload.encode()).hexdigest()
        == {
            "09:14": "85838cdb763eadac23dd83e6bc8b011119b0ba26267c8a700c9a6cafce2f4406",
            "09:30": "d123af0cbf6298e214daa5ae6e141c1639d8f62d4da6cc31bcd755c17e079234",
            "11:00": "6ea2d1640dcc9da3e5deb75eec8c3684e7ceb2c5208bc97487839d6007c95942",
            "21:00": "a99eaac4c8a051668f3f5d0d2f1eea86f4d801d30a250c4e9df8a76405645c8a",
        }[clock]
    )


def test_each_missing_name_is_asked_once_in_pages():
    pages: list[list[str]] = []

    def answer(path, data):
        url = requests.Request("GET", "https://fixture.invalid" + path, params=data).prepare().url
        assert url is not None and url.endswith(
            "&symbols=" + "%2C".join(names := data["symbols"].split(","))
        )
        assert "/stocks/snapshots?feed=sip&" in url
        pages.append(names)
        return {sym: {"dailyBar": {"t": "2026-12-21T05:00:00Z", "c": 7}} for sym in names}

    sc = scanner.ExtremeMoverScanner(
        data_client=SimpleNamespace(get=answer, get_stock_snapshot=None),
        market_data_budgeter=scanner.AlgoTraderPlusBudgeter(),
    )
    names = [f"S{i:04d}" for i in range(2500)]
    arrived: dict[str, Any] = {"S0000": None}
    sc._request_last_closes(names, arrived)
    join_last_closes()
    assert sorted(map(len, pages)) == [499, 1000, 1000]
    assert sorted(sym for page in pages for sym in page) == names[1:]
    # The client's raw answers resolve like its typed ones.
    base = scanner._SessionBase.at(datetime(2026, 12, 22, 1, 32, tzinfo=UTC), {}, arrived)
    found = base.resolve("S2499", None)
    assert found is not None and found[1:] == (7, 1)
    sc._request_last_closes(names, arrived)
    sc._request_last_closes(names, None)
    join_last_closes()
    assert len(pages) == 3


def test_snapshot_radar_uses_the_same_base(tmp_path):
    now = datetime(2026, 12, 22, 1, 32, tzinfo=UTC)
    sc = replace(fixtures._offline_scanner(tmp_path, now), snapshot_clock=lambda: now)
    data: Any = sc.data_client
    inner = data.get_stock_snapshot

    def snapshots(req):
        out = {sym: copy.copy(snap) for sym, snap in inner(req).items()}
        for snap in out.values():
            _bars(
                snap,
                timestamp=_older if req.feed == BOATS else datetime(2026, 12, 21, 5, tzinfo=UTC),
            )
            _bars(snap, close=100)
        if req.feed == BOATS:
            join_last_closes()
        return out

    data.get_stock_snapshot = snapshots
    (row,) = (
        r
        for r in sc.sweep_fast_snapshot_top_movers(now, "OVERNIGHT", BOATS)
        if r["symbol"] == "CBRS"
    )
    assert row["prior_close"] == 100 and row["daily_change_pct"] == 17


# The 20-day volume, refused requests, the crash rule and broken bars.
def _daily_volumes(monkeypatch, cache, boats, sip, minute_volume=200_000, broken=False):
    """Give each feed its own 20-day volume, one day file for all scans, and TWIN no pin."""
    original = scanner.ExtremeMoverScanner.scan

    def scan(self, **kwargs):
        data: Any = self.data_client
        inner = data.get_stock_bars

        def bars(req):
            if req.timeframe.value == "1Day" and req.end - req.start > timedelta(days=20):
                volume = boats if req.feed == BOATS else sip
                if volume is None:
                    raise requests.HTTPError("refused")
                stamps = [kwargs["now_utc"] - timedelta(days=d) for d in range(4, 20)]
                rows = [SimpleNamespace(timestamp=t, volume=volume) for t in stamps]
                data = dict.fromkeys(req.symbol_or_symbols, rows)
                if broken and "SPY" in data:
                    year_one = datetime(1, 1, 1, tzinfo=UTC)
                    data["SPY"] = [SimpleNamespace(timestamp=year_one, volume=1), *rows]
                return SimpleNamespace(data=data)
            out = inner(req)
            if req.timeframe.value == "1Min":
                for rows in out.data.values():
                    for i, bar in enumerate(rows):
                        bar.volume = minute_volume * (6 if i >= len(rows) - 5 else 1)
            return out

        data.get_stock_bars = bars
        return original(replace(self, pin_symbols=("SPY",), adv20_cache_path=cache), **kwargs)

    monkeypatch.setattr(scanner.ExtremeMoverScanner, "scan", scan)


@pytest.mark.parametrize(
    "steps",
    [
        (("20:32", "2026-12-21", "2026-12-18"), ("21:00", "2026-12-21", "2026-12-18")),
        (
            ("16:05", "2026-12-21", "2026-12-18"),
            ("20:32", "2026-12-22", "2026-12-21"),
            ("21:00", "2026-12-22", "2026-12-21"),
        ),
    ],
    ids=["Sunday", "weekday"],
)
def test_one_cache_folder_from_the_evening_into_the_night(tmp_path, monkeypatch, steps):
    cache = tmp_path / "adv20.json"
    quantities = []
    for clock, day, prior_day in steps:
        folder = tmp_path / clock[:2]
        with monkeypatch.context() as local:
            _daily_volumes(local, cache, 30_000, 5_000_000)
            # By day the name does not move, so the evening scan is the first to need it.
            price = 100.1 if clock == "16:05" else 106
            doc, _, _ = _scan(
                folder,
                local,
                clock,
                day=day,
                prior_day=prior_day,
                prior=100,
                price=price,
                paper=True,
            )
            if clock == "16:05":
                assert "TWIN" not in json.loads(cache.read_text())["adv20"]
                continue
            row = fixtures._twin(doc)
            assert row["adv_20"] == 5_000_000 and row.get("tod_rvol") is None
            assert json.loads(cache.read_text())["adv20_feed"] == "sip"
            plan = _plan(folder, doc)
            assert plan is not None
            quantities.append(plan.qty)
    assert quantities[0] == quantities[1] > 1
    stored = json.loads(cache.read_text())
    assert stored["adv20"]["TWIN"] == 5_000_000 and stored["adv20_boats"]["TWIN"] == 30_000


def _marks(doc):
    """The early-rocket mark of TWIN by list, and its size policy in the ranking."""
    ranking = doc["grand_market_ranking"]
    lists = {k: v for k, v in (doc | ranking["tracks"]).items() if isinstance(v, list)}
    found = {
        name: row["early_momentum_rocket"]
        for name, rows in lists.items()
        for row in rows
        if isinstance(row, dict) and row.get("symbol") == "TWIN" and "early_momentum_rocket" in row
    }
    (ranked,) = (r for r in ranking["top_candidates"] if r["symbol"] == "TWIN")
    return found, ranked["lossless_1000rpm_plan"]["size_cap_policy"]


CAPPED = "TIER_3_ADV20_NOT_ARRIVED"


@pytest.mark.parametrize(
    ("price", "boats", "sip", "marked", "size", "status"),
    [
        (106, 30_000, 5_000_000, False, 94, "ARRIVED"),
        (106, 30_000, 800_000, True, 1, "ARRIVED"),
        (106, 30_000, None, False, 1, "NOT_ARRIVED"),
        (106, None, None, False, 1, "NOT_ARRIVED"),
        (106, 50_000_000, None, False, 1, "NOT_ARRIVED"),
        (106, 30_000, 0, False, 94, "NO_VOLUME"),
        (94, 30_000, 5_000_000, False, 23, "ARRIVED"),
        (94, 30_000, None, False, 1, "NOT_ARRIVED"),
        (94, 30_000, 0, False, 23, "NO_VOLUME"),
    ],
)
def test_maybe_thin_name_gets_the_cap_and_not_the_mark(
    tmp_path, monkeypatch, price, boats, sip, marked, size, status
):
    """None is a refused request, 0 an answer without a volume, such as for a new listing."""
    cache = tmp_path / "adv20.json"
    _daily_volumes(monkeypatch, cache, boats, sip, 40_000)
    doc, _, _ = _scan(tmp_path, monkeypatch, prior=100, price=price, paper=True, observer=True)
    row = fixtures._twin(doc)
    assert row["adv_20_status"] == status and row["adv_20"] == (sip or None)
    capped = status == "NOT_ARRIVED"
    marks, policy = _marks(doc)
    # The sweep has no ratio before the open, so its lists never carry the mark.
    assert marks.pop("full_market_top_movers") is False
    assert marks["first_hint_unusual_volume_movers"] is marked
    assert marks["mega_trend_mtf_unanimous"] is marked and set(marks.values()) == {marked}
    assert (policy == CAPPED) is capped
    assert bool(doc["full_market_sweep_summary"]["adv20_not_arrived_capped_count"]) is capped
    twin = paper_farm._paper_scanner_rows(doc, {})["TWIN"]
    reasons = paper_farm.classify_symbol_liquidity_quality(twin)["reasons"]
    assert reasons == (["ADV20_NOT_ARRIVED"] if capped else ["THIN_PRIOR_ADV20"] if marked else [])
    plan = _plan(tmp_path, doc, 0 if price < 100 else 1)
    assert plan is not None and plan.qty == size and plan.symbol == "TWIN"
    if not capped:
        return
    assert "adv20" not in json.loads(cache.read_text() if cache.exists() else "{}")
    # The next scan gets its answer, and with it the size of any other name.
    monkeypatch.undo()
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    _daily_volumes(monkeypatch, cache, boats, 5_000_000, 40_000)
    doc, _, _ = _scan(
        tmp_path / "next", monkeypatch, "20:33", prior=100, price=price, paper=True, observer=True
    )
    plan = _plan(tmp_path / "next", doc, 0 if price < 100 else 1)
    assert plan is not None and plan.qty == (23 if price < 100 else 94)
    assert doc["full_market_sweep_summary"]["adv20_not_arrived_capped_count"] == 0


@pytest.mark.parametrize(("price", "minutes"), [(102, 40_000), (106, 40_000)])
def test_cap_needs_the_other_signs_and_the_evening(tmp_path, monkeypatch, price, minutes):
    clock = "20:32" if price == 102 else "21:00"
    _daily_volumes(monkeypatch, tmp_path / "adv20.json", None, None, minutes)
    doc, _, _ = _scan(tmp_path, monkeypatch, clock, prior=100, price=price, paper=True)
    assert _marks(doc)[1] != CAPPED
    assert ("adv_20_status" in fixtures._twin(doc)) is (clock == "20:32")
    assert doc["full_market_sweep_summary"]["adv20_not_arrived_capped_count"] == 0


@pytest.mark.parametrize("environment", ["PAPER", "LIVE"])
@pytest.mark.parametrize("votes", [2, 3, 4, 5])
@pytest.mark.parametrize("spread", [4, 12])
def test_cap_costs_no_entry(environment, votes, spread):
    """The tier of the cap would take up to five points, and 65 points are needed."""
    intervals = dict.fromkeys(("1m", "5m", "15m", "1h", "1D")[:votes], "LONG")
    row = {
        "symbol": "TWIN",
        "side": "BUY",
        "last_price": 106,
        "dollar_vol": 900_000_000,
        "spread_bps": spread,
        "rvol_normalized": 6,
        "daily_change_pct": 6,
        "mtf_summary": {"per_interval_votes": intervals},
    }
    plain, capped = (
        paper_farm.evaluate_mtf_decisive_entry(
            row | {"lossless_1000rpm_plan": {"size_cap_policy": policy}},
            side="LONG",
            environment=environment,
        )
        for policy in ("TIER_1_SCALED_INSTITUTIONAL", CAPPED)
    )
    for key in ("admitted", "decisive_confidence_score", "confidence_tier", "disarm_reasons"):
        assert plain[key] == capped[key]
    assert capped["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"


@pytest.mark.parametrize(
    ("boats", "sip", "price", "marked"),
    [
        (30_000, 5_000_000, 106, False),
        (30_000, 800_000, 106, True),
        (1_500_000, 800_000, 106, True),
        (30_000, None, 106, False),
        (30_000, 5_000_000, 113, True),
    ],
)
def test_early_rocket_mark_reads_the_sip_volume(tmp_path, monkeypatch, boats, sip, price, marked):
    _daily_volumes(monkeypatch, tmp_path / "adv20.json", boats, sip)
    doc, _, _ = _scan(tmp_path, monkeypatch, prior=100, price=price)
    (row,) = (r for r in doc["first_hint_unusual_volume_movers"] if r["symbol"] == "TWIN")
    assert row["early_momentum_rocket"] is marked


def test_scan_does_not_wait_for_the_sip_volume(tmp_path, monkeypatch):
    """What the file holds already counts at once. The rest may come too late."""
    cache = tmp_path / "adv20.json"
    cache.write_text(
        json.dumps({"ny_date": "2026-12-21", "adv20": {"TWIN": 5_000_000}, "adv20_feed": "sip"})
    )
    _daily_volumes(monkeypatch, cache, 30_000, 7_000_000)
    closes_are_in, asked, release = (threading.Event() for _ in range(3))
    released: list[bool] = []
    fetch = scanner.fetch_stock_bars_paginated

    def held(dc, req, **kwargs):
        if threading.current_thread().name.startswith("last-close"):
            assert "TWIN" not in req.symbol_or_symbols
            asked.set()
            released.append(release.wait(10))
        out = fetch(dc, req, **kwargs)
        if req.feed == BOATS and req.end - req.start > timedelta(days=20):
            closes_are_in.set()  # The overnight feed's own 20-day request comes first.
        return out

    monkeypatch.setattr(scanner, "fetch_stock_bars_paginated", held)
    monkeypatch.setitem(
        globals(),
        "join_last_closes",
        lambda join=join_last_closes: asked.wait(10) if closes_are_in.is_set() else join(),
    )
    doc, _, _ = _scan(tmp_path, monkeypatch, prior=100, price=106, paper=True)
    assert not released
    release.set()
    monkeypatch.undo()
    join_last_closes()
    assert released == [True]
    assert fixtures._twin(doc)["adv_20"] == 5_000_000
    assert doc["full_market_sweep_summary"]["adv20_covered_count"] == 1


@pytest.mark.parametrize("error", [requests.Timeout("no quota"), KeyError("bars")])
def test_failed_volume_page_costs_its_own_names_only(tmp_path, monkeypatch, caplog, error):
    caplog.set_level(logging.WARNING, logger=scanner.LOG.name)

    def fetch(_dc, req, **_kwargs):
        if "N0000" in req.symbol_or_symbols:
            raise error
        rows = [SimpleNamespace(timestamp=NOW - timedelta(days=d), volume=5e6) for d in range(2, 9)]
        return dict.fromkeys(req.symbol_or_symbols, rows)

    monkeypatch.setattr(scanner, "fetch_stock_bars_paginated", fetch)
    sc = scanner.ExtremeMoverScanner(
        data_client=SimpleNamespace(get_stock_bars=None),
        observer=scanner.ObserverCycle(NOW, time.monotonic(), []),
        adv20_cache_path=tmp_path / "adv20.json",
    )
    names, arrived = [f"N{i:04d}" for i in range(250)], {}
    sc._load_or_fetch_adv20(names, NOW, SIP, arrived)
    assert arrived == dict.fromkeys(names[200:], 5e6)
    (line,) = caplog.messages
    assert line == f"20-day volumes unavailable for 200 ({type(error).__name__})"
    with pytest.raises(type(error)):
        sc._load_or_fetch_adv20(names, NOW + timedelta(hours=9), SIP)


@pytest.mark.parametrize("clock", ["11:00", "20:32", "21:00"])
def test_year_one_bar_in_the_history_costs_nothing(tmp_path, monkeypatch, clock):
    _daily_volumes(monkeypatch, tmp_path / "adv20.json", 30_000, 5_000_000, broken=True)
    days = {} if clock != "11:00" else {"day": "2026-12-21", "prior_day": "2026-12-18"}
    doc, _, _ = _scan(tmp_path, monkeypatch, clock, prior=100, price=106, observer=True, **days)
    assert {r["adv_20"] for r in doc["entries"]} == {5_000_000}


@pytest.mark.parametrize("stamp", ["0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00"])
def test_day_of_a_bar_beyond_the_calendar_is_unknown(stamp):
    assert scanner._daily_bar_date({"timestamp": stamp}) is None


@pytest.mark.parametrize("hour", [9, 20])
def test_volumes_an_older_program_stored_late_are_asked_again(tmp_path, hour):
    """It wrote the overnight feed's numbers under the SIP key. A marker tells them apart."""
    cache = tmp_path / "adv20.json"
    cache.write_text(json.dumps({"ny_date": "2026-12-21", "adv20": {"TWIN": 30_000}}))
    now = datetime(2026, 12, 21, 14, tzinfo=UTC) if hour == 9 else NOW
    sc = scanner.ExtremeMoverScanner(adv20_cache_path=cache, universe_cache_path=tmp_path / "u")
    assert sc._load_or_fetch_adv20(["TWIN"], now, SIP) == ({"TWIN": 30_000} if hour == 9 else {})
    cache.write_text(
        json.dumps({"ny_date": "2026-12-21", "adv20": {"TWIN": 5e6}, "adv20_feed": "sip"})
    )
    assert sc._load_or_fetch_adv20(["TWIN"], now, SIP) == {"TWIN": 5e6}


def test_covered_count_means_the_same_at_every_hour(tmp_path, monkeypatch):
    """A quiet flagship with a wide spread is in no list, and it is counted all the same."""
    counts = {}
    for clock in ("20:32", "21:00"):
        with monkeypatch.context() as local:
            _daily_volumes(local, tmp_path / f"{clock[:2]}.json", 30_000, 5_000_000)
            original = scanner.ExtremeMoverScanner.scan

            def scan(self, original=original, **kwargs):
                data: Any = self.data_client
                inner = data.get_stock_snapshot

                def snapshots(req):
                    out = inner(req)
                    if "SPY" in out:
                        spy = out["SPY"] = copy.copy(out["SPY"])
                        spy.latest_trade = SimpleNamespace(timestamp=kwargs["now_utc"], price=101)
                        spy.latest_quote = SimpleNamespace(
                            timestamp=kwargs["now_utc"], bid_price=100.8, ask_price=101.2
                        )
                    return out

                data.get_stock_snapshot = snapshots
                return original(self, **kwargs)

            local.setattr(scanner.ExtremeMoverScanner, "scan", scan)
            doc, _, _ = _scan(tmp_path / clock[:2], local, clock, prior=100, price=106)
            assert all(r["symbol"] != "SPY" for r in doc["full_market_top_movers"])
            counts[clock] = doc["full_market_sweep_summary"]["adv20_covered_count"]
    assert counts["20:32"] == counts["21:00"] > 1


def test_daily_archive_fills_the_sip_volume_only(tmp_path, monkeypatch):
    monkeypatch.setattr(
        scanner, "reconcile_adv20_with_df10", lambda _, names, **kw: dict.fromkeys(names, 5e6)
    )
    sc = scanner.ExtremeMoverScanner(adv20_cache_path=tmp_path / "adv20.json")
    assert sc._load_or_fetch_adv20(["TWIN"], NOW, SIP) == {"TWIN": 5e6}
    assert sc._load_or_fetch_adv20(["TWIN"], NOW, BOATS) == {}


def test_ratio_never_mixes_feeds(tmp_path, monkeypatch):
    """An overnight volume over the SIP bar of the last session would look tiny."""
    monkeypatch.setattr(scanner, "_estimate_session_elapsed_fraction", lambda *_: 1.0)
    now = datetime(2026, 12, 22, 1, 32, tzinfo=UTC)
    sc = replace(fixtures._offline_scanner(tmp_path, now), snapshot_clock=lambda: now)
    data: Any = sc.data_client
    snap = data.get_stock_snapshot(SimpleNamespace(symbol_or_symbols=["CBRS"]))["CBRS"]
    _bars(snap, timestamp=datetime(2026, 12, 21, 5, tzinfo=UTC), close=100, volume=8_000_000)
    seen = {}
    for own in ({}, {"CBRS": 2_000_000.0}):
        monkeypatch.setattr(
            scanner.ExtremeMoverScanner, "_load_or_fetch_adv20", lambda *_, own=own: own
        )
        base = scanner._SessionBase.at(now, {}, {"CBRS": snap})
        today = copy.copy(snap)
        _bars(today, timestamp=datetime(2026, 12, 22, 5, tzinfo=UTC), close=106, volume=4_000_000)
        monkeypatch.setattr(data, "get_stock_snapshot", lambda _, today=today: {"CBRS": today})
        # Regular hours stand in for a feed that reports a volume of the day.
        *_, meta = sc._sweep_full_market_movers(now, "RTH", BOATS, base=base)
        join_last_closes()
        seen[bool(own)] = meta["CBRS"]["daily_rvol"]
    assert seen == {False: 0, True: 2}


NOW = datetime(2026, 12, 22, 1, 32, tzinfo=UTC)


class _Wire:
    """The real client, hook and observer adapter over a made-up socket."""

    def __init__(self, refuse=lambda _kind, _names, _feed: False, left=9_000):
        self.refuse, self.left = refuse, left
        self.sent: list[tuple[str, str | None, bool]] = []
        self.refused = 0
        self.volume = ContextVar("volume", default=False)

    def send(self, _adapter, request, *_args, **_kwargs):
        url = urlsplit(request.url)
        query = dict(parse_qsl(url.query))
        names = query.get("symbols", "").split(",")
        background = threading.current_thread().name.startswith("last-close") or self.volume.get()
        self.sent.append((url.path.rsplit("/", 1)[-1], query.get("feed"), background))
        self.left -= 1
        headers = {"X-RateLimit-Limit": "10000", "X-RateLimit-Remaining": str(self.left)}
        reset = int(time.time()) + 40
        body: Any
        status = 200
        if background and self.refuse(url.path.rsplit("/", 1)[-1], names, query["feed"]):
            # The other pages of the round are out before this one pauses the rest.
            limit = time.monotonic() + 5
            while sum(b for *_, b in self.sent) < 3 and time.monotonic() < limit:
                time.sleep(0.001)
            status, body = 429, {"message": "too many requests."}
            self.refused += 1
            headers |= {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)}
        elif url.path.endswith("/snapshots"):
            body = {name: self.snapshot(query["feed"]) for name in names}
        elif query.get("timeframe") == "1Min":
            start = NOW.replace(second=0)
            rows = [self.bar(start - timedelta(minutes=i), 106, 20_000) for i in range(20, 0, -1)]
            body = {"bars": dict.fromkeys(names, rows), "next_page_token": None}
        else:
            body = {"bars": {}, "trades": {}, "next_page_token": None}
        if self.left < 100:
            headers["X-RateLimit-Reset"] = str(reset)
        response = requests.Response()
        response.status_code, response.url, response.request = status, request.url, request
        response._content = json.dumps(body).encode()
        response._content_consumed = True
        response.headers.update(headers)
        return response

    @staticmethod
    def bar(stamp, price, volume=60_000_000):
        text = stamp if isinstance(stamp, str) else stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "t": text,
            "o": price,
            "h": price,
            "l": price,
            "c": price,
            "v": volume,
            "n": 9,
            "vw": price,
        }

    def snapshot(self, feed):
        stamp = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")
        last, older = (
            ("2026-12-21", "2026-12-18") if feed == "sip" else ("2026-12-18", "2026-12-17")
        )
        return {
            "latestTrade": {"t": stamp, "p": 106, "s": 100, "x": "V"},
            "latestQuote": {"t": stamp, "bp": 105.98, "ap": 106.02, "bs": 1, "as": 1},
            "dailyBar": self.bar(f"{last}T05:00:00Z", 100),
            "prevDailyBar": self.bar(f"{older}T05:00:00Z", 90),
        }

    def scan(self, tmp_path, monkeypatch, observer):
        monkeypatch.setattr(HTTPAdapter, "send", lambda *args, **kwargs: self.send(*args, **kwargs))
        monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
        fetch = scanner.fetch_stock_bars_paginated

        def bars(dc, req, **kwargs):
            # The 20-day volumes have threads of their own.
            token = self.volume.set(req.end - req.start > timedelta(days=20))
            try:
                return fetch(dc, req, **kwargs)
            finally:
                self.volume.reset(token)

        monkeypatch.setattr(scanner, "fetch_stock_bars_paginated", bars)
        monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
        # Three pages: benchmarks and TWIN fall in the first and the last.
        names = [*(f"N{i:04d}" for i in range(2_400)), "QQQ", "RSP", "SOXX", "SPY", "TWIN"]
        assets = {"symbols": dict.fromkeys(names, "NASDAQ"), "overnight_halted": []}
        (tmp_path / "u.json").write_text(json.dumps({"ny_date": "2026-12-21"} | assets))
        client = StockHistoricalDataClient("key", "secret")
        client._retry_wait = 0
        budget = scanner.AlgoTraderPlusBudgeter(wait_fn=lambda s: pytest.fail(f"waited {s} s"))
        budget.attach_to_client(client)
        cycle = scanner.ObserverCycle(NOW, time.monotonic(), []) if observer else None
        if cycle:
            budget.observer = cycle
            cycle.mount(client)
        if self.left < 9_000:
            budget.update_from_headers(
                {"X-RateLimit-Remaining": self.left, "X-RateLimit-Reset": time.time() + 40}
            )
        sc = replace(
            fixtures._offline_scanner(tmp_path, NOW),
            data_client=client,
            pin_symbols=("TWIN",),
            screener_client=SimpleNamespace(
                # Discovery is the head start. The background answers land within it.
                get_most_actives=lambda _: join_last_closes(),
                get_market_movers=lambda _: join_last_closes(),
            ),
            observer=cycle,
            market_data_budgeter=budget,
        )
        try:
            return sc.scan(now_utc=NOW), budget
        finally:
            join_last_closes()


@pytest.mark.parametrize("observer", [True, False])
@pytest.mark.parametrize(
    "pages",
    ["all", "one of three", "only the second request", "20-day volume", "overnight 20-day volume"],
)
def test_refused_page_does_not_stop_the_required_requests(tmp_path, monkeypatch, pages, observer):
    refuse = {
        "all": lambda *_: True,
        "one of three": lambda kind, names, _: kind == "snapshots" and "TWIN" in names[200:],
        # VIXY is in no page of the universe, so the shortlist asks for it later.
        "only the second request": lambda kind, names, _: kind == "snapshots" and len(names) < 200,
        "20-day volume": lambda kind, _, feed: (kind, feed) == ("bars", "sip"),
        "overnight 20-day volume": lambda kind, _, feed: (kind, feed) == ("bars", "boats"),
    }[pages]
    wire = _Wire(refuse)
    doc, budget = wire.scan(tmp_path, monkeypatch, observer)
    required = [s for s in wire.sent if s[:2] == ("snapshots", "boats") and not s[2]]
    assert len(required) >= 3
    assert budget.throttle_waits == 0
    assert budget.rate_limit_429_count == wire.refused > 0
    unknown = {r["symbol"] for r in doc["unknown_moves"]}
    assert ("TWIN" in unknown) == (pages in {"all", "one of three"})
    assert ("N0000" in unknown) == (pages == "all")
    if observer:
        assert doc["observer"]["degraded_count"] == 0


@pytest.mark.parametrize("observer", [True, False])
@pytest.mark.parametrize(("left", "asked"), [(75, False), (149, False), (400, True)])
def test_background_pages_leave_the_last_calls(tmp_path, monkeypatch, left, asked, observer):
    wire = _Wire(left=left)
    doc, _ = wire.scan(tmp_path, monkeypatch, observer)
    assert any(background for *_, background in wire.sent) is asked
    assert doc["market_data_feed"] == "boats"
    assert any(r["symbol"] == "TWIN" for r in doc["unknown_moves"]) is not asked


def test_optional_refusal_pauses_optional_requests_only():
    clock = [1_000.0]
    budget = scanner.AlgoTraderPlusBudgeter(
        wall_fn=lambda: clock[0], wait_fn=lambda s: pytest.fail(f"waited {s} s")
    )
    budget.update_from_headers(
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1040"}, status_code=429, optional=True
    )
    assert budget.acquire() == 0 and budget.rate_limit_429_count == 1
    with pytest.raises(requests.Timeout):
        budget.acquire(optional=True)
    clock[0] = 1_040.0
    assert budget.acquire(optional=True) == 0
    budget.update_from_headers({"X-RateLimit-Remaining": "150"})
    with pytest.raises(requests.Timeout):
        budget.acquire(optional=150)
    assert budget.acquire(optional=True) == 0


def _reconcile(raw, spy, qqq, soxx):
    return scanner._reconcile_causal_macro_regime(
        raw_intraday_regime=raw,
        sess="OVERNIGHT",
        regime_ready=("SPY", "QQQ", "SOXX"),
        regime_basis="core_3_spy_qqq_soxx",
        spy_mv=-0.5,
        qqq_mv=-0.5,
        soxx_mv=-0.5,
        spy_daily_mv=spy,
        qqq_daily_mv=qqq,
        soxx_daily_mv=soxx,
        rsp_daily_mv=None,
        spy_intraday_mv=-0.5,
        qqq_intraday_mv=-0.5,
        soxx_intraday_mv=-0.5,
        vix_proxy_daily_pct=None,
    )


@pytest.mark.parametrize(
    ("raw", "moves", "regime", "missing"),
    [
        (-1, (None, None, None), -1, "SPY,QQQ,SOXX"),
        (-1, (0.1, None, 0.2), -1, "QQQ"),
        (-1, (None, 0.0, 1.0), -1, None),
        (-1, (-0.1, None, None), -1, None),
        (-1, (0.1, 0.1, 0.1), -1, None),
        (-1, (1.0, 1.0, 1.0), 0, None),
        (1, (None, None, None), 1, None),
        (0, (None, None, None), 0, None),
    ],
)
def test_crash_needs_the_daily_moves(raw, moves, regime, missing):
    found, substate, _ = _reconcile(raw, *moves)
    assert found == regime
    # The text is that of a crash too. Only the reason tells the two apart.
    assert (substate == "SYNCHRONIZED_BEAR_CRASH") == (regime == -1)
    reason = scanner._crash_unconfirmed_reason(raw, *moves)
    assert reason == (f"DAILY_MOVES_MISSING:{missing}" if missing else None)


@pytest.mark.parametrize("clock", ["09:14", "11:00", "20:32"])
@pytest.mark.parametrize("known", [True, False])
def test_document_says_whether_the_regime_is_known(tmp_path, monkeypatch, clock, known):
    _falling(monkeypatch)
    price = 94 if known else 106
    doc, _, _ = _scan(
        tmp_path,
        monkeypatch,
        clock,
        prior=100,
        price=price,
        prior_day="2026-12-21" if known else None,
    )
    macro = doc["macro_regime"]
    assert macro["raw_intraday_regime"] == -1
    assert macro["regime_known"] is known
    # A reader that does not know the new fields reads a crash both times, as before.
    assert (macro["regime"], macro["crash_detected"]) == (-1, True)
    assert (macro["regime_label"], macro["regime_substate"]) == ("CRASH", "SYNCHRONIZED_BEAR_CRASH")
    assert macro["regime_unknown_reason"] == (None if known else "DAILY_MOVES_MISSING:SPY,QQQ,SOXX")


@pytest.mark.parametrize("feed", ["sip", "boats"])
@pytest.mark.parametrize("fault", ["year one", "too large"])
def test_broken_bar_does_not_end_the_scan(tmp_path, monkeypatch, fault, feed):
    changes = (
        {"timestamp": datetime(1, 1, 1, tzinfo=UTC)} if fault == "year one" else {"close": 10**400}
    )
    doc, _, _ = _scan(
        tmp_path, monkeypatch, prior=100, price=106, broken=(scanner.DataFeed(feed), changes)
    )
    if feed == "sip":
        _unknown(doc)
    else:
        assert fixtures._twin(doc)["prior_close"] == 100


@pytest.mark.parametrize(
    ("sip", "late"), [("bar", 0), ("refused", 0), ("older", 0), ("after the sweep", 6)]
)
def test_summary_counts_closes_that_came_after_the_sweep(tmp_path, monkeypatch, sip, late):
    doc, _, _ = _scan(tmp_path, monkeypatch, sip=sip, prior=100, price=106)
    assert doc["full_market_sweep_summary"]["late_close_count"] == late


def _falling(monkeypatch):
    from tier0_sota import discovery

    class Falling(dict):
        def __contains__(self, _key):
            return True

        def __getitem__(self, _key):
            return -1

    monkeypatch.setattr(discovery, "compute_causal_market_regime", lambda _history: Falling())


REASON = "DAILY_MOVES_MISSING:SPY"
# The regime of the scan, and why it is not known.
STATES: dict[str, tuple[int, str | None]] = {
    "neutral": (0, None),
    "unknown": (-1, REASON),
    "crash": (-1, None),
}
SESSIONS = {"20:32": "OVERNIGHT", "09:14": "PRE_MARKET", "11:00": "RTH", "16:30": "AFTER_HOURS"}
CASES = [("TWIN", 106), ("TWIN", 94), ("NVDA", 94), ("SOXS", 106)]


def _named(monkeypatch, symbol, news):
    """The generated scanner knows one mover. Give it another name."""
    build = fixtures._offline_scanner

    def offline(*args, **kwargs):
        sc = build(*args, **kwargs)
        data, trading = sc.data_client, sc.trading_client
        assert data is not None and trading is not None
        snaps, bars, assets = data.get_stock_snapshot, data.get_stock_bars, trading.get_all_assets

        def renamed(ask, answer):
            def call(req):
                names = ["TWIN" if s == symbol else s for s in req.symbol_or_symbols]
                out = ask(SimpleNamespace(**(vars(req) | {"symbol_or_symbols": names})))
                found = answer(out)
                if "TWIN" in found:
                    found[symbol] = found.pop("TWIN")
                return out

            return call

        data.get_stock_snapshot = renamed(snaps, lambda out: out)
        data.get_stock_bars = renamed(bars, lambda out: out.data)
        trading.get_all_assets = lambda req: [
            SimpleNamespace(**(vars(a) | {"symbol": symbol if a.symbol == "TWIN" else a.symbol}))
            for a in assets(req)
        ]
        return replace(sc, news_client=cast("Any", object())) if news else sc

    # With news the calibrated category is written twice.
    monkeypatch.setattr(
        scanner,
        "enrich_catalyst_and_corp_actions",
        lambda names, **_: {
            s: scanner._EMPTY_CATALYST | {"catalyst_news_24h_count": 1} for s in names
        },
    )
    if symbol != "TWIN" or news:
        monkeypatch.setattr(fixtures, "_offline_scanner", offline)


def _state(monkeypatch, name):
    regime, reason = STATES[name]
    text = "SYNCHRONIZED_BEAR_CRASH" if regime else REASON
    monkeypatch.setattr(scanner, "_reconcile_causal_macro_regime", lambda **_: (regime, text, text))
    monkeypatch.setattr(scanner, "_crash_unconfirmed_reason", lambda *_: reason)


def _states(tmp_path, monkeypatch, clock, symbol, price):
    """The same scan in a neutral regime, in one that is not known, and in a crash."""
    docs = {}
    for name in STATES:
        with monkeypatch.context() as local:
            _named(local, symbol, news=clock in {"20:32", "11:00"})
            _state(local, name)
            doc, _, _ = _scan(
                tmp_path / name, local, clock, prior=100, price=price, paper=True, symbol=symbol
            )
        docs[name] = json.loads(json.dumps(doc).replace(str(tmp_path / name), ""))
    return docs


def _without(value, *names):
    if isinstance(value, dict):
        return {k: _without(v, *names) for k, v in value.items() if k not in names}
    return [_without(v, *names) for v in value] if isinstance(value, list) else value


NEW_IN_UNKNOWN = ("regime_neutral", "regime_known", "regime_unknown_reason")


@pytest.mark.parametrize(("symbol", "price"), CASES)
@pytest.mark.parametrize("clock", SESSIONS)
def test_unknown_regime_changes_paper_only(tmp_path, monkeypatch, clock, symbol, price):
    neutral, unknown, crash = _states(tmp_path, monkeypatch, clock, symbol, price).values()
    # Without the new fields the document is that of a crash, so LIVE reads what it read.
    assert _without(unknown, *NEW_IN_UNKNOWN) == _without(crash, *NEW_IN_UNKNOWN)
    assert "regime_neutral" not in json.dumps([neutral, crash])
    assert [k for k, v in unknown.items() if "regime_neutral" in json.dumps(v)] == ["entries"]
    fixtures._paper_clock(monkeypatch, datetime.fromisoformat(unknown["generated_at_utc"]))
    # Paper reads the rows of a neutral scan.
    view = paper_farm.paper_regime_view(unknown)
    assert _without(view["entries"], "regime_neutral") == neutral["entries"]
    rows, plain_rows = (paper_farm._paper_scanner_rows(d, {}) for d in (unknown, neutral))
    assert {r["crash_suspected"] for r in rows.values()} == {True}
    assert list(rows) == list(plain_rows) and symbol in rows
    # A name of the sweep alone has no labels. Its text says what the scan found.
    texts = ("ranking_reason", "market_feed_reason")
    for name, row in rows.items():
        found = _without(row, "regime_neutral", "crash_suspected", *texts)
        assert found == _without(plain_rows[name], *texts)

    plans = []
    for name, doc in (("a", unknown), ("b", neutral)):
        (tmp_path / name).mkdir()
        # The supervisor still hands over the regime of the document.
        regime = doc["macro_regime"]["regime"]
        plans.append(_plan(tmp_path / name, doc, regime, symbol, SESSIONS[clock]))
    suspected, plain = plans
    assert plain is not None and suspected is not None
    assert suspected.side == plain.side == ("LONG" if price > 100 else "SHORT")
    assert suspected.account == plain.account and suspected.symbol == plain.symbol
    changed = {"qty", "decisive_warnings"}
    assert suspected.model_dump(exclude=changed) == plain.model_dump(exclude=changed)
    assert 1 <= suspected.qty <= plain.qty
    assert '"CRASH_SUSPECTED"' in suspected.model_dump_json()
    assert "CRASH_SUSPECTED" not in plain.model_dump_json()
    # A known crash is planned as before, and the record keeps the two apart.
    (tmp_path / "c").mkdir()
    confirmed = _plan(tmp_path / "c", crash, -1, symbol, SESSIONS[clock])
    if symbol == "TWIN" and price < 100 and clock in {"11:00", "16:30"}:
        assert confirmed is not None and "CRASH_DETECTED" in confirmed.model_dump_json()
    if confirmed is not None:
        assert "CRASH_SUSPECTED" not in confirmed.model_dump_json()

    # LIVE reads both documents through its own rows, for an entry and for a reverse.
    routes = []
    for doc in (unknown, crash):
        rows = execution._merge_scanner_candidate_rows(doc, default_session=SESSIONS[clock])
        routes.append([_without(rows, "regime_neutral")])
        for name, row in rows.items():
            for side in ("BUY", "SELL"):
                route = paper_farm.select_short_or_inverse_fallback(
                    name,
                    market_regime=doc["macro_regime"]["regime"],
                    borrow_meta=row | {"side": side},
                    session=SESSIONS[clock],
                    mtf_sync=doc["market_indicator_mtf_sync"],
                    market_rows=rows,
                )
                routes[-1].append(route)
    assert routes[0] == routes[1] and symbol in routes[0][0]


def test_quiet_inverse_fund_gets_neutral_labels_too(tmp_path, monkeypatch):
    neutral, unknown, _ = _states(tmp_path, monkeypatch, "09:14", "SOXS", 101).values()
    (row,) = (r for r in unknown["entries"] if r["symbol"] == "SOXS")
    assert row["potential_category"] == "CRASH_INVERSE_HEDGE"
    assert row["regime_neutral"]["potential_category"] == "CRASH_HEDGE_INVERSE"
    view = paper_farm.paper_regime_view(unknown)
    assert _without(view["entries"], "regime_neutral") == neutral["entries"]


@pytest.mark.parametrize(
    ("price", "leg", "neutral", "smaller"),
    [(106, ("LONG", "ALPACA_PA1"), 94, 73), (94, ("SHORT", "IBKR_DU_4002"), 23, 18)],
)
def test_unconfirmed_crash_on_paper(tmp_path, monkeypatch, price, leg, neutral, smaller):
    """At 20:32 SIP has not answered for the benchmarks. Nothing else is arranged."""
    _falling(monkeypatch)
    doc, _, _ = _scan(
        tmp_path, monkeypatch, sip="no benchmarks", prior=100, price=price, paper=True
    )
    macro = doc["macro_regime"]
    assert macro["regime_known"] is False
    known = doc | {"macro_regime": macro | {"regime_known": True}}
    calm = paper_farm.paper_regime_view(doc)
    calm = {**calm, "macro_regime": {**calm["macro_regime"], "regime_known": True}}
    del calm["macro_regime"]["crash_suspected"]
    plans = {}
    for name, (each, regime) in {
        "suspected": (doc, -1),
        "neutral": (calm, 0),
        "confirmed": (known, -1),
    }.items():
        (tmp_path / name).mkdir()
        plans[name] = _plan(tmp_path / name, each, regime)
    suspected, plain, confirmed = plans.values()
    assert suspected is not None and plain is not None
    assert (suspected.side, suspected.account) == (plain.side, plain.account) == leg
    assert (plain.qty, suspected.qty) == (neutral, smaller)
    # The crash labels refuse the short as well, so paper must not read them here.
    assert confirmed is None


@pytest.mark.parametrize(
    "macro",
    [None, {}, {"regime": -1}, {"regime": -1, "regime_known": True}, {"regime_known": None}],
)
def test_paper_view_of_a_known_regime_is_the_document(macro):
    doc = {"macro_regime": macro, "entries": [{"regime_neutral": {"side": "SELL"}}]}
    before = copy.deepcopy(doc)
    assert paper_farm.paper_regime_view(doc) is doc and doc == before


def test_paper_view_copies_only_what_it_changes():
    neutral = {"setup_archetype": "HIDDEN_VOL_ACCUM"}
    labelled = {"symbol": "TWIN", "setup_archetype": "CRASH_ALIGNMENT", "regime_neutral": neutral}
    plain: dict[str, Any] = {"symbol": "CBRS", "technicals": {}}
    broken = {"symbol": "ODD", "regime_neutral": "text"}
    doc = {
        "macro_regime": {"regime": -1, "crash_detected": True, "regime_known": False},
        "entries": [labelled, plain, broken, "text"],
        "grand_market_ranking": {"tracks": {}},
    }
    before = copy.deepcopy(doc)
    view = paper_farm.paper_regime_view(doc)
    assert doc == before and view is not doc
    assert view["macro_regime"] == {
        "regime": 0,
        "crash_detected": False,
        "crash_suspected": True,
        "regime_known": False,
    }
    assert view["entries"][0] == labelled | neutral
    # Everything else is the object of the document. Another reader may hold it.
    assert all(a is b for a, b in zip(view["entries"][1:], doc["entries"][1:], strict=True))
    assert view["grand_market_ranking"] is doc["grand_market_ranking"]
    assert paper_farm.paper_regime_view(view) == view
    # A pool that is no list stays as it is. The row reader refuses it.
    for pool in ({"TWIN": labelled}, "text", None):
        assert paper_farm.paper_regime_view(doc | {"entries": pool})["entries"] is pool


@pytest.mark.parametrize("qty", [10, -10])
@pytest.mark.parametrize("clock", SESSIONS)
def test_live_position_does_the_same_without_the_unknown_state(tmp_path, monkeypatch, clock, qty):
    session, seen = SESSIONS[clock], []
    neutral, unknown, crash = _states(tmp_path, monkeypatch, clock, "NVDA", 94).values()
    for name, doc in (("a", unknown), ("b", crash), ("c", neutral)):
        sim = tiers._live_sim(session=session)
        sim.set_asset("NVDA", attributes=["overnight_tradable"])
        sim.open_position("NVDA", qty, "100.00")
        farm, _ = tiers._live_farm(tmp_path / name / "farm", sim)
        guards: dict[str, execution.Guard] = {}
        (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session=session)
        tags = [
            execution.apply_regime_flip_policy(
                guards,
                market_regime=doc["macro_regime"]["regime"],
                rows=execution._merge_scanner_candidate_rows(doc, default_session=session),
                session=session,
                generation_utc=sim.now + timedelta(seconds=seconds),
            )
            for seconds in (0, 100, 200)
        ]
        # The early cut below entry reads the last one.
        seen.append((tags, guard.reverse_flatten, guard.adverse_macro_regime))
    assert seen[0] == seen[1] != seen[2]
    assert seen[0][1:] == (qty > 0, -1)


def _crash_document(known):
    """NVDA is held long and its row says SELL. TSLA is held short with a gain. AMD is not held."""
    doc = tiers._scan_with_movers("NVDA", "AMD", "TSLA")
    doc |= tiers._clear_ssr(datetime.fromisoformat(doc["generated_at_utc"]))
    doc["macro_regime"] = {
        "regime": -1,
        "crash_detected": True,
        "stress_vix_level": 16,
        "regime_known": known,
        "regime_unknown_reason": None if known else REASON,
    }
    for row in doc["entries"]:
        side, state = ("BUY", "STRONG_LONG") if row["symbol"] == "AMD" else ("SELL", "STRONG_SHORT")
        row |= {
            "side": side,
            "mtf_sync_state": state,
            "mtf_summary": {"mtf_sync_state": state},
            "research_conviction_score": "90",
            "realized_vol_annual": "0.15",
            "confidence_tier": "DECISIVE_TIER_S",
            "setup_archetype": "CRASH_ALIGNMENT",
        }
        if not known:
            row["regime_neutral"] = {"setup_archetype": "HIDDEN_VOL_ACCUM"}
    return doc


def _seen(found, name, monkeypatch, note, *targets):
    """Note what a function is called with, and call it."""
    for target in targets or (execution,):
        real = getattr(target, name)

        def call(*args, real=real, **kwargs):
            note(found, *args, **kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(target, name, call)


@pytest.mark.parametrize("known", [False, True], ids=["unknown", "known"])
@pytest.mark.parametrize("live", [False, True], ids=["paper", "live"])
def test_supervisor_reads_one_regime(tmp_path, monkeypatch, live, known):
    """Entry, reverse, add and flip rule of both programs, from one scan."""
    neutral = not live and not known
    regime, crash = (0, False) if neutral else (-1, True)
    label = "HIDDEN_VOL_ACCUM" if neutral else "CRASH_ALIGNMENT"
    suspected = True if neutral else None
    found: dict[str, set[Any]] = {
        name: set() for name in ("entry", "crash flag", "flip", "add", "reverse", "same document")
    }

    def entry(found, symbol, *, market_regime, borrow_meta, mtf_sync=None, **_):
        if symbol == "AMD" and mtf_sync is None:
            found["entry"].add((market_regime, borrow_meta["setup_archetype"]))
            if not live:  # The rows of LIVE carry no crash flag.
                flags = borrow_meta["crash_detected"], borrow_meta.get("crash_suspected")
                found["entry"].add(flags)

    def crash_flag(found, _guard, *, macro_regime, crash_detected=None, **_):
        found["crash flag"].add((macro_regime, crash_detected))

    def flip(found, _guards, *, market_regime, rows, **_):
        found["flip"].add((market_regime, rows["NVDA"]["setup_archetype"]))

    def add(found, _lane, guard, **_):
        found["add"].add((guard.symbol, guard.macro_regime, guard.crash_detected))

    def reverse(found, _folder, *args):
        named: tuple[Any, ...] = ("NVDA", *args)  # LIVE asks for the regime, without a name.
        symbol, doc = named[-2:]
        macro = doc["macro_regime"]
        flags = macro["regime"], macro["crash_detected"], macro.get("crash_suspected")
        found["reverse"].add((symbol, *flags, *{r["setup_archetype"] for r in doc["entries"]}))

    _seen(found, "select_short_or_inverse_fallback", monkeypatch, entry, execution, paper_farm)
    _seen(found, "_sync_guard_pyramid_metadata", monkeypatch, crash_flag)
    _seen(found, "apply_regime_flip_policy", monkeypatch, flip)
    _seen(found, "_pyramid_in_memory_preflight_reason", monkeypatch, add)
    # Paper reads the row of its reverse from the file, LIVE the regime.
    _seen(found, "_lookup_mover_context", monkeypatch, reverse)
    _seen(found, "_load_mtf_sync_from_dir", monkeypatch, reverse)

    read, loaded = execution.read_json_retry, []

    def load(path):
        doc = read(path)
        if path.name == tiers._SCAN_MANIFEST:
            loaded.append((doc, copy.deepcopy(doc)))
        return doc

    monkeypatch.setattr(execution, "read_json_retry", load)
    _seen(
        found,
        "_merge_scanner_candidate_rows",
        monkeypatch,
        lambda found, doc, **_: found["same document"].add(any(doc is d for d, _ in loaded)),
    )
    # One scan is enough for LIVE to close, and the reverse follows at once.
    monkeypatch.setattr(execution.engine, "REGIME_FLIP_MIN_GENERATIONS", 1)
    monkeypatch.setattr(execution.engine, "REGIME_FLIP_MIN_SECONDS", 0)
    prices = {"NVDA": "100", "AMD": "100", "NVDS": "100", "TSLA": "95"}
    sims: Any = tiers._live_sim(session="RTH") if live else tiers._paper_sims("RTH")
    for sim in [sims] if live else sims.values():
        for symbol, price in prices.items():
            sim.set_price(symbol, price)
    held = sims if live else sims["ALPACA_PA1"]
    held.open_position("NVDA", 10, "100")
    held.open_position("TSLA", -10, "100")

    def prints(ctx):
        for symbol in ("NVDA", "AMD", "TSLA"):
            ctx.sip.deliver(symbol, prices[symbol])
        for guard in ctx.guards.values():
            guard.last_exit_check = guard.last_pyramid_mono = guard.last_stop_replace_mono = 0.0
            guard.lane.margin_snapshot = conviction.extract_broker_margin_snapshot(
                guard.lane.trading_client.get_account()
            )

    (tmp_path / "manifests").mkdir()
    receipt = json.dumps(tiers._MEASURED_TCA_RECEIPT)
    (tmp_path / "manifests" / tiers._TCA_MANIFEST).write_text(receipt)
    tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=20,
        script=dict.fromkeys(range(2, 20), prints),
        scan_doc=_crash_document(known),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS": 0.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    assert found["entry"] == {(regime, label)} | (set() if live else {(crash, suspected)})
    assert (regime, crash) in found["crash flag"]
    assert {seen[0] for seen in found["crash flag"]} == {regime}
    assert found["flip"] == {(regime, label)}
    assert ("TSLA", regime, crash) in found["add"]
    assert {seen[1:] for seen in found["add"]} == {(regime, crash)}
    assert ("NVDA", regime, crash, suspected, label) in found["reverse"]
    assert {seen[1:] for seen in found["reverse"]} == {(regime, crash, suspected, label)}
    assert (True in found["same document"]) is not neutral
    assert loaded and all(doc == before for doc, before in loaded)


@pytest.mark.parametrize("known", [False, True], ids=["unknown", "known"])
def test_paper_ticket_reads_the_same_labels(tmp_path, monkeypatch, known):
    from tests import test_live_automation as automation

    now = datetime(2026, 12, 21, 16, tzinfo=UTC)
    doc = _crash_document(known)
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    preset = automation._stage_sample_tv_preset(
        tmp_path,
        staged_at=now,
        symbol="AMD",
        side="BUY",
        session="RTH",
        trigger_price=100,
        stop_price=98.5,
        natr_pct=0.015,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_MARKET",
        limit_collar_bps=0,
    )
    quote = SimpleNamespace(bid_price=100, ask_price=100.02, timestamp=now)
    data = SimpleNamespace(get_stock_latest_quote=lambda _: {"AMD": quote})
    brokers = {k: automation._TvConfirmBroker() for k in paper_farm.ALPACA_LANE_PROFILES}
    farm = paper_farm.PaperFarmCoordinator(
        tmp_path, alpaca_clients=brokers, auto_wire_ibkr_submitter=False
    )
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(
        scanner.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=data)
    )
    found: dict[str, Any] = {}
    _seen(
        found,
        "_verified_preset_lineage",
        monkeypatch,
        lambda found, _reason, row: found.update(row),
    )
    execution.submit_confirmed_tv_preset_paper(
        tmp_path, alert_id=str(preset["alert_id"]), now_utc=now
    )
    assert found["symbol"] == "AMD"
    assert found["setup_archetype"] == ("CRASH_ALIGNMENT" if known else "HIDDEN_VOL_ACCUM")


def _left_behind(sc, folder):
    """What a scan keeps for the next one: its fields, its request budget and its files."""
    clients = {"screener_client", "data_client", "trading_client", "market_data_budgeter"}
    kept = {f.name: getattr(sc, f.name) for f in fields(sc) if f.name not in clients}
    kept["_volume_requests"] = {feed: f.result() for feed, f in sc._volume_requests.items()}
    budget = sc.market_data_budgeter
    kept["budget"] = [
        sum(n for _, n in budget._window),
        budget.remaining,
        budget.headers_seen,
        budget.throttle_waits,
        budget.rate_limit_429_count,
    ]
    files: dict[str, Any] = {}
    for path in (p for p in folder.rglob("*") if p.is_file()):
        if path.suffix == ".json":
            # The receipt names the document by its hash, and with it the two tables.
            made = ("movers_sha256", "all_market_5pillar_live.parquet")
            files[path.name] = _without(
                json.loads(path.read_text()), *NEW_IN_UNKNOWN, *made, "sector_rotation_live.parquet"
            )
        else:
            table = path.suffix == ".parquet"
            files[path.name] = polars.read_parquet(path).rows() if table else path.read_bytes()
    return repr(kept), files


@pytest.mark.parametrize("clock", ["20:32", "09:14", "11:00"])
def test_neutral_labels_leave_nothing_behind(tmp_path, monkeypatch, caplog, clock):
    """The row code runs a second time while the regime is unknown."""
    results = []
    for name in ("unknown", "crash"):
        folder = tmp_path / "scan"
        caplog.clear()
        runs = []
        with monkeypatch.context() as local:
            _state(local, name)
            scan = scanner.ExtremeMoverScanner.scan
            local.setattr(
                scanner.ExtremeMoverScanner,
                "scan",
                lambda sc, scan=scan, runs=runs, **kwargs: (
                    runs.append((sc, kwargs)) or scan(sc, **kwargs)
                ),
            )
            scored = []
            presets = paper_farm.build_symbol_24x5_session_presets
            local.setattr(
                paper_farm,
                "build_symbol_24x5_session_presets",
                lambda scored=scored, presets=presets, **kw: (
                    scored.append(kw["symbol"]) or presets(**kw)
                ),
            )
            doc, asked, bars = _scan(folder, local, clock, prior=100, price=106, paper=True)
            (sc, kwargs) = runs[0]
            first = _left_behind(sc, folder)
            requests_made = (len(asked), len(bars))
            log = [r.getMessage() for r in caplog.records if "ml4t" not in r.name]
            _state(local, "crash")
            then = scan(sc, **kwargs)
            join_last_closes()
            last = _left_behind(sc, folder)
        folder.rename(tmp_path / name)  # Both write the same paths into their files.
        docs = [_without(d, *NEW_IN_UNKNOWN) for d in (doc, then)]
        results.append((docs, first, requests_made, log, last))
        assert scored.count("TWIN") == (3 if name == "unknown" else 2)
    for unknown, crash in zip(*results, strict=True):
        assert unknown == crash


NVDA_SHORT = ("NVDA", "SHORT", "0.35", 60, "RTH")


def _signal(case, crash):
    symbol, side, volatility, score, session = case
    return conviction.ConvictionSignalInput(
        symbol=symbol,
        side=side,
        session=session,
        entry_price=Decimal(100),
        natr_pct=Decimal("0.015"),
        macro_regime=0,
        crash_detected=crash,
        etb_available=True,
        research_conviction_score=Decimal(score),
        realized_vol_annual=Decimal(volatility),
        target_vol_annual=Decimal("0.30"),
        as_of_ns=conviction.PREWALL_CUTOFF_UTC_NS,
    )


def _opportunity(case, crash):
    symbol, side, _, score, session = case
    return conviction.evaluate_symbol_opportunity_confidence(
        conviction.SymbolPlaybackQualityInput(
            symbol=symbol,
            side=side,
            session=session,
            spread_bps=Decimal(3),
            dollar_vol_usd=Decimal(900_000_000),
            natr_pct=Decimal("0.015"),
            mtf_alignment_score=Decimal(80),
            intervals_available_count=5,
            tod_rvol=Decimal(3),
            bar_vol_ratio=Decimal(3),
            vol_buildup_ratio=Decimal(2),
            vol_zscore=Decimal(3),
            move_from_open_pct=Decimal(3),
            n_ignition_events=60,
            n_reconcile_events=60,
            ignition_1r_hit_rate=Decimal("0.6"),
            ignition_stop_survival_rate=Decimal("0.8"),
            reconcile_reversal_hit_rate=Decimal("0.5"),
            macro_regime=0,
            crash_detected=crash,
            stress_vix_level=None,
            research_conviction_score=Decimal(score),
        )
    )


def _leg(folder, case, *, crash=False, suspected=False, scored=True, **extra):
    """The plan for one leg, from its signal and, if scored, its opportunity."""
    symbol, side, _, _, session = case
    row = {
        "last_price": 100,
        "natr_pct": 0.015,
        "spread_bps": 3,
        "dollar_vol": 900_000_000,
        "etb": True,
    }
    rows = {
        symbol: row | {"symbol": symbol, "side": "SELL" if side == "SHORT" else "BUY"} | extra,
        "NVDS": row | {"symbol": "NVDS", "side": "BUY"},
    }
    farm = paper_farm.PaperFarmCoordinator(
        folder,
        alpaca_clients={a: FaultInjectingAlpacaSim() for a in paper_farm.ALPACA_LANE_PROFILES},
    )
    return paper_farm.resolve_lane_entry_plan(
        farm.lanes,
        symbol=symbol,
        side=side,
        session=session,
        market_rows=rows,
        origin="DIRECT_SHORT_ETB" if side == "SHORT" else "",
        signal=_signal(case, crash),
        opportunity=_opportunity(case, crash) if scored else None,
        crash_suspected=suspected,
        now_s=NOW.timestamp(),
    )


@pytest.mark.parametrize("scored", [True, False], ids=["opportunity", "signal only"])
@pytest.mark.parametrize(
    ("case", "factors"),
    [
        (NVDA_SHORT, ("0.6857", "1.5")),
        (("TWIN", "LONG", "0.35", 80, "RTH"), ("0.7714", "0.5000")),
        (("TWIN", "LONG", "0.60", 60, "RTH"), ("0.4000", "0.5000")),
        (("TWIN", "SHORT", "0.72", 80, "RTH"), ("0.3750", "0.4167")),
        ((*NVDA_SHORT[:4], "OVERNIGHT"), ("1.5", "1.5")),
    ],
    ids=["NVDA short", "long", "volatile long", "volatile short", "NVDA short overnight"],
)
def test_suspicion_never_gives_more_or_another_leg(tmp_path, case, factors, scored):
    """The crash flag of the leverage calculation does both, so it must stay off here."""
    off, on = (
        conviction.resolve_two_stage_auto_leverage(_signal(case, crash)).leverage_factor
        for crash in (False, True)
    )
    assert (off, on) == tuple(map(Decimal, factors))
    plain = _leg(tmp_path / "off", case, scored=scored)
    flagged = _leg(tmp_path / "on", case, crash=True, scored=scored)
    suspected = _leg(tmp_path / "suspected", case, suspected=True, scored=scored)
    assert plain is not None and suspected is not None
    # Route, symbol, side, prices and leverage are those of a market without the suspicion.
    assert suspected.model_dump(exclude={"qty"}) == plain.model_dump(exclude={"qty"})
    if flagged is not None and flagged.symbol == plain.symbol:
        assert suspected.qty == min(plain.qty, flagged.qty)
    else:
        assert 1 <= suspected.qty < plain.qty


def test_caps_hold_for_a_well_scored_name(tmp_path):
    """Its opportunity is not in the scarce tier, which alone would cap it."""
    long = ("TWIN", "LONG", "0.35", 80, "RTH")
    assert _opportunity(long, False).leverage_tier != "SCARCE_OR_LOW_CONFIDENCE"
    plan = {"lossless_1000rpm_plan": {"size_cap_policy": CAPPED}}
    capped = _leg(tmp_path / "a", long, **plan)
    assert capped is not None and capped.qty == 1
    # A crash caps a wide name at one share, and so does the suspicion.
    sizes = [
        getattr(_leg(tmp_path / str(i), long, spread_bps=30, **kwargs), "qty", None)
        for i, kwargs in enumerate(({}, {"crash": True}, {"suspected": True}))
    ]
    assert (sizes[0] or 0) > 1 and sizes[1:] == [1, 1]


def test_suspicion_keeps_the_last_share(tmp_path):
    """Where a crash would leave nothing, one share stays. The suspicion refuses no entry."""
    long = ("TWIN", "LONG", "0.35", 80, "RTH")
    plain = _leg(tmp_path / "off", long, last_price=12_000)
    suspected = _leg(tmp_path / "suspected", long, last_price=12_000, suspected=True)
    assert plain is not None and suspected is not None and plain.qty == suspected.qty == 1
    assert _leg(tmp_path / "on", long, last_price=12_000, crash=True) is None
