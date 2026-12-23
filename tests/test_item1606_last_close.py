"""The last regular close comes from SIP while an overnight feed is in use (item 1606)."""

import copy
import hashlib
import json
import logging
import threading
import time
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from tests import test_ibkr_paper_native_submitter as ibkr
from tests import test_scanner_feedback_policy_snapshot as fixtures
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import paper_farm, scanner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
BOATS, SIP = scanner.DataFeed.BOATS, scanner.DataFeed.SIP
TUESDAY = {"day": "2026-12-22", "prior_day": "2026-12-21"}  # 20:32 is Monday evening.


def _join() -> None:
    for thread in threading.enumerate():
        if thread.name.startswith("last-close"):
            thread.join(10)
            assert not thread.is_alive()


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
                    _join()
            return out

        def history(req):
            if sip == "after the sweep":
                release.set()
                _join()
            return minutes(req)

        data.get_stock_snapshot, data.get_stock_bars = snapshots, history
        cycle = scanner.ObserverCycle(scan_kwargs["now_utc"], time.monotonic(), [])
        try:
            return original(replace(self, observer=cycle) if observer else self, **scan_kwargs)
        finally:
            release.set()
            _join()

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


@pytest.mark.parametrize("sip", ["refused", "late", "after the sweep", "empty", "half", "no close"])
def test_unusable_answer_leaves_names_unknown(tmp_path, monkeypatch, caplog, sip):
    caplog.set_level(logging.WARNING, logger=scanner.LOG.name)
    doc, _, _ = _scan(tmp_path, monkeypatch, sip=sip, observer=True, prior=100, price=106)
    _unknown(doc)
    assert doc["observer"]["degraded_count"] == 0
    assert doc["market_data_budgeter"]["throttle_waits"] == 0
    assert ("Last closes unavailable" in caplog.text) == (sip == "refused")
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
    from requests.adapters import HTTPAdapter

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
            _join()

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
        return {k: v for k, v in pairs if k != "prior_close_feed"}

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
    _join()
    assert sorted(map(len, pages)) == [499, 1000, 1000]
    assert sorted(sym for page in pages for sym in page) == names[1:]
    # The client's raw answers resolve like its typed ones.
    base = scanner._SessionBase.at(datetime(2026, 12, 22, 1, 32, tzinfo=UTC), {}, arrived)
    found = base.resolve("S2499", None)
    assert found is not None and found[1:] == (7, 1)
    sc._request_last_closes(names, arrived)
    sc._request_last_closes(names, None)
    _join()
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
            _join()
        return out

    data.get_stock_snapshot = snapshots
    (row,) = (
        r
        for r in sc.sweep_fast_snapshot_top_movers(now, "OVERNIGHT", BOATS)
        if r["symbol"] == "CBRS"
    )
    assert row["prior_close"] == 100 and row["daily_change_pct"] == 17
