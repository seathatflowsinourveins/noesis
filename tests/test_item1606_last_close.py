"""The last regular close comes from SIP while an overnight feed is in use (item 1606)."""

import copy
import hashlib
import json
import logging
import threading
import time
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests
from alpaca.data.historical import StockHistoricalDataClient
from requests.adapters import HTTPAdapter
from tests import test_ibkr_paper_native_submitter as ibkr
from tests import test_scanner_feedback_policy_snapshot as fixtures
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.last_close_support import ADDED_FIELDS, join_last_closes

from tier0_sota.live import paper_farm, scanner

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

    monkeypatch.setattr(scanner.ExtremeMoverScanner, "scan", scan)
    doc, bars = fixtures._session_document(tmp_path, monkeypatch, clock, **(TUESDAY | kwargs))
    return doc, asked, bars


def _plan(tmp_path, doc, regime=1):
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
    if "TWIN" not in rows:
        return None
    return farm.route_situations(
        rows["TWIN"],
        rows,
        session="OVERNIGHT",
        macro_regime=regime,
        ibkr_ready=True,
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
def _daily_volumes(monkeypatch, cache, boats, sip, minute_volume=200_000):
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
                return SimpleNamespace(data=dict.fromkeys(req.symbol_or_symbols, rows))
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
            plan = _plan(folder, doc)
            assert plan is not None
            quantities.append(plan.qty)
    assert quantities[0] == quantities[1] > 1
    stored = json.loads(cache.read_text())
    assert stored["adv20"]["TWIN"] == 5_000_000 and stored["adv20_boats"]["TWIN"] == 30_000


@pytest.mark.parametrize(("traded", "size"), [(3_000, 1), (40_000, 94)])
def test_no_sip_volume_gives_no_size_from_the_overnight_one(tmp_path, monkeypatch, traded, size):
    """The plan then rests on what the session itself traded."""
    cache = tmp_path / "adv20.json"
    _daily_volumes(monkeypatch, cache, 50_000_000, None, traded)
    doc, _, _ = _scan(
        tmp_path,
        monkeypatch,
        prior=100,
        price=106,
        paper=True,
        observer=True,
    )
    assert fixtures._twin(doc)["adv_20"] is None
    assert "adv20" not in json.loads(cache.read_text())
    plan = _plan(tmp_path, doc)
    assert plan is not None and plan.qty == size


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
    cache.write_text(json.dumps({"ny_date": "2026-12-21", "adv20": {"TWIN": 5_000_000}}))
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


def test_refused_volume_page_costs_its_own_names_only(tmp_path, monkeypatch):
    def fetch(_dc, req, **_kwargs):
        if "N0000" in req.symbol_or_symbols:
            raise requests.Timeout("no quota")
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
    with pytest.raises(requests.Timeout):
        sc._load_or_fetch_adv20(names, NOW, BOATS)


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

    def __init__(self, refuse=lambda _kind, _names: False, left=9_000):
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
        if background and self.refuse(url.path.rsplit("/", 1)[-1], names):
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
            # The SIP 20-day volume has threads of its own.
            token = self.volume.set(req.feed == SIP and req.end - req.start > timedelta(days=20))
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
    "pages", ["all", "one of three", "only the second request", "20-day volume"]
)
def test_refused_page_does_not_stop_the_required_requests(tmp_path, monkeypatch, pages, observer):
    refuse = {
        "all": lambda _, names: True,
        "one of three": lambda _, names: "TWIN" in names and len(names) > 200,
        # VIXY is in no page of the universe, so the shortlist asks for it later.
        "only the second request": lambda kind, names: kind == "snapshots" and len(names) < 200,
        "20-day volume": lambda kind, _: kind == "bars",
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
        (-1, (None, None, None), 0, "SPY,QQQ,SOXX"),
        (-1, (0.1, None, 0.2), 0, "QQQ"),
        (-1, (None, 0.0, 1.0), -1, None),
        (-1, (-0.1, None, None), -1, None),
        (-1, (0.1, 0.1, 0.1), -1, None),
        (-1, (1.0, 1.0, 1.0), 0, None),
        (1, (None, None, None), 1, None),
        (0, (None, None, None), 0, None),
    ],
)
def test_crash_needs_the_daily_moves(raw, moves, regime, missing):
    found, substate, reason = _reconcile(raw, *moves)
    assert found == regime
    assert (substate == "CRASH_UNCONFIRMED") == (missing is not None)
    if missing:
        assert reason == f"DAILY_MOVES_MISSING:{missing}"


@pytest.mark.parametrize("clock", ["09:14", "11:00", "20:32"])
@pytest.mark.parametrize("known", [True, False])
def test_document_says_whether_the_regime_is_known(tmp_path, monkeypatch, clock, known):
    from tier0_sota import discovery

    class Falling(dict):
        def __contains__(self, _key):
            return True

        def __getitem__(self, _key):
            return -1

    monkeypatch.setattr(discovery, "compute_causal_market_regime", lambda _history: Falling())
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
    assert macro["regime_known"] is known and macro["crash_detected"] is known
    assert macro["regime"] == (-1 if known else 0)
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
