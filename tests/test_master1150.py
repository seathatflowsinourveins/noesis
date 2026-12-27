"""Offline admission, evidence and launcher regressions for MASTER 1150."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.models import Snapshot, TradingStatus

from test_stage_manifest import _make_stub_scanner
from tier0_sota.live import all_market_sector_ranker as ranker
from tier0_sota.live.paper_farm import _paper_scanner_rows
from tier0_sota.live.scanner import ExtremeMoverScanner

NOW = datetime(2026, 9, 30, 14, 30, tzinfo=UTC)


def snapshot(at: datetime, condition: str = "R", symbol: str = "NVDA") -> Snapshot:
    return Snapshot(symbol, _snapshot_payload(at, condition))


def _snapshot_payload(at: datetime, condition: str = "R") -> dict[str, Any]:
    daily = {
        "n": 20,
        "o": 135,
        "h": 145,
        "l": 130,
        "c": 144,
        "v": 5000000,
        "vw": 140,
        "t": at.replace(hour=15),
    }
    return {
        "latestQuote": {
            "ap": 144,
            "bp": 144,
            "as": 1,
            "bs": 1,
            "ax": "Q",
            "bx": "Q",
            "t": at,
            "c": [condition],
            "z": "C",
        },
        "latestTrade": {"t": at, "p": 144, "s": 10, "i": 1, "x": "Q", "c": ["@"], "z": "C"},
        "dailyBar": daily,
        "prevDailyBar": daily
        | {"t": at.replace(hour=15) - timedelta(days=1), "c": 131, "v": 1000000},
    }


def _scan_clock_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, quote: float | None, trade: float | None
) -> tuple[str | None, bool]:
    # Independent scanners keep the rejection watermark from conflating these cases.
    sc, now = _make_stub_scanner()
    assert sc.data_client
    sdk = snapshot(now)
    assert sdk.latest_quote and sdk.latest_trade
    sdk.latest_quote = sdk.latest_quote.model_copy(
        update={"timestamp": None if quote is None else now + timedelta(seconds=quote)}
    )
    sdk.latest_trade = sdk.latest_trade.model_copy(
        update={"timestamp": None if trade is None else now + timedelta(seconds=trade)}
    )
    original = sc.data_client.get_stock_snapshot

    def response(req: Any) -> dict[str, Any]:
        return {sym: sdk if sym == "NVDA" else row for sym, row in original(req).items()}

    monkeypatch.setattr(sc.data_client, "get_stock_snapshot", response)
    result = sc.scan(now_utc=now, output_path=tmp_path / f"clock-{quote}-{trade}.json")
    summary = result["full_market_sweep_summary"]
    signed = summary["pure_signed_pct_movers"]["top_gainers"]
    leader = next(r for r in signed if r["symbol"] == "NVDA")
    assert leader["order_eligible"] is False
    candidates = _paper_scanner_rows(result, {})
    assert "TQQQ" in candidates
    return leader["quote_reject_reason"], "NVDA" in candidates


def test_scanner_to_paper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # When both ticks are invalid the book reports the quote fault first.
    for quote, trade, reason in (
        (0.000001, 0, "FUTURE_QUOTE"),
        (0, 0.000001, "FUTURE_TRADE"),
        (0.000001, 0.000001, "FUTURE_QUOTE"),
        (-10.000001, 0, "STALE_QUOTE"),
        (0, -60.000001, "STALE_TRADE"),
        (-10, -60, None),
        (3600, 3600, "FUTURE_QUOTE"),
        (3600, 0, "FUTURE_QUOTE"),
        (0, 3600, "FUTURE_TRADE"),
        (None, None, "UNDATED_QUOTE"),
        (None, 0, "UNDATED_QUOTE"),
        (0, None, "UNDATED_TRADE"),
        (0, 0, None),
        (-1, -2, None),
    ):
        assert _scan_clock_evidence(monkeypatch, tmp_path, quote, trade) == (reason, reason is None)

    sc, now = _make_stub_scanner()
    assert sc.data_client
    invalid = snapshot(now, "N")
    original = sc.data_client.get_stock_snapshot

    def response(req: Any) -> dict[str, Any]:
        rows = original(req)
        return {sym: invalid if sym == "NVDA" else row for sym, row in rows.items()}

    monkeypatch.setattr(sc.data_client, "get_stock_snapshot", response)
    out = tmp_path / "movers.json"
    doc = sc.scan(now_utc=now, output_path=out)
    assert doc["full_market_sweep_summary"]["quote_exception_counts"] == {"NON_FIRM": 1}
    for key in (
        "entries",
        "full_market_top_movers",
        "early_stage_ignition_movers",
        "first_hint_unusual_volume_movers",
        "unusual_volume_anomalies",
    ):
        assert all(r["symbol"] != "NVDA" for r in doc[key])
    assert all(
        r["symbol"] != "NVDA"
        for r in ranker.collect_grand_ranking_pools(doc["grand_market_ranking"])
    )
    rows = _paper_scanner_rows(doc, {})
    assert "NVDA" not in rows and "TQQQ" in rows
    # A subsequent missing sweep cannot readmit the rejected pin through discovery.
    with monkeypatch.context() as patch:
        patch.setattr(ExtremeMoverScanner, "_load_nms_universe", lambda *_: {})
        missing = sc.scan(now_utc=now, output_path=out)
    assert "NVDA" not in _paper_scanner_rows(missing, {})
    invalid = snapshot(now + timedelta(seconds=1))
    recovered = sc.scan(now_utc=now + timedelta(seconds=1), output_path=out)
    assert "NVDA" in _paper_scanner_rows(recovered, {})
    raw = doc["full_market_sweep_summary"]["pure_signed_pct_movers"]
    assert any(r["symbol"] == "NVDA" and r["order_eligible"] is False for r in raw["top_gainers"])


def test_no_false_cohort() -> None:
    base = {
        "symbol": "NVDA",
        "session": "RTH",
        "last_price": 144,
        "daily_change_pct": 7,
        "natr_pct": 2,
        "scan_id": "a",
        "as_of_utc": NOW.isoformat(),
    }
    anchor = base | {"is_true_anchored_vwap": True, "avwap_dist_pct": 0.0}
    aligned = base | {"mtf_aligned_intervals": 5}
    for compute in (
        ranker.compute_all_market_5pillar_polars,
        ranker.compute_all_market_5pillar_duckdb,
    ):
        for invalid in (
            {"scan_id": "b"},
            {"as_of_utc": None},
            {"as_of_utc": "2026-09-30T14:30:00"},
        ):
            for pair in ([aligned, anchor | invalid], [anchor | invalid, aligned]):
                assert compute(pair)["scenario_cohort"].item() != "HIGH_TECH_META_TREND"
        for truth, expected in ((True, "OBSERVED_ANCHORED_VWAP"), (False, "SESSION_VWAP_PROXY")):
            row = compute([anchor | aligned | {"is_true_anchored_vwap": truth}])
            for frame in (row, compute(row)):
                assert frame["avwap_provenance"].item() == expected
                assert frame["avwap_dist_pct"].item() == 0.0


def sweep(sc: ExtremeMoverScanner) -> tuple[dict[str, Any], dict[str, Any]]:
    qualified: list[dict[str, Any]] = []
    full, early, summary, meta = sc._sweep_full_market_movers(
        NOW, "RTH", DataFeed.SIP, qualifying_out=qualified, persist_all_market_parquets=False
    )
    rec = meta["NVDA"]
    assert not rec["order_eligible"]
    for pool in (qualified, full, early):
        assert bool(pool) == (rec["quote_reject_reason"] is None)
    return rec, summary


@pytest.fixture
def snapshots(monkeypatch: pytest.MonkeyPatch) -> dict[str, Snapshot]:
    monkeypatch.setattr(ExtremeMoverScanner, "_load_nms_universe", lambda *_: {"NVDA": "NASDAQ"})
    monkeypatch.setattr(ExtremeMoverScanner, "_load_recent_split_factors", lambda *_: {})
    monkeypatch.setattr(ExtremeMoverScanner, "_load_or_fetch_adv20", lambda *_: {})
    return {"NVDA": snapshot(NOW)}


def scanner(snapshots: dict[str, Snapshot], at: datetime = NOW) -> ExtremeMoverScanner:
    from types import SimpleNamespace

    client = SimpleNamespace(get_stock_snapshot=lambda _: snapshots)
    return ExtremeMoverScanner(data_client=client, environment="PAPER", snapshot_clock=lambda: at)


def test_source_clocks_and_duplicate_rejection(snapshots: dict[str, Snapshot]) -> None:
    for offset in (-1, 0, 1):
        for reverse in (True, False):
            valid = snapshot(NOW + timedelta(seconds=offset))
            items = [("nvda", snapshot(NOW, "L")), ("NVDA", valid)]
            data = dict(reversed(items) if reverse else items)
            sc = scanner(data, NOW + timedelta(seconds=2))
            rec, summary = sweep(sc)
            assert summary["quote_exception_counts"]["CLOSED_QUOTE"] == 1
            assert (rec["quote_reject_reason"] is None) == (offset > 0)
            assert rec["status_observed"] is False and rec["status_reason"] == "status not observed"
            assert rec["received_at_utc"] == (NOW + timedelta(seconds=2)).isoformat()
            assert not rec["halt_latched"]
            assert valid.latest_trade
            valid.latest_trade.timestamp = NOW
            data.pop("nvda")
            assert sweep(sc)[0]["quote_reject_reason"] == "NOT_NEWER_THAN_REJECTION"
    for field in ("latest_quote", "latest_trade"):
        for stamp, reason in (
            (NOW + timedelta(microseconds=1), "FUTURE"),
            (None, "UNDATED"),
            (NOW.replace(tzinfo=None), "UNDATED"),
            (NOW - timedelta(seconds=61), "STALE"),
        ):
            snap = snapshot(NOW)
            snap = snap.model_copy(
                update={field: getattr(snap, field).model_copy(update={"timestamp": stamp})}
            )
            snapshots["NVDA"] = snap
            assert sweep(scanner(snapshots))[0]["quote_reject_reason"].startswith(reason)
    snap = snapshot(NOW)
    snap.latest_trade = None
    snapshots["NVDA"] = snap
    assert sweep(scanner(snapshots))[0]["quote_reject_reason"] == "ABSENT_TRADE"


def test_sdk_status_latch(snapshots: dict[str, Snapshot]) -> None:
    for tape, stop, resume in (("A", "2", "3"), ("B", "2", "3"), ("C", "H", "T"), ("O", "P", "T")):
        sc = scanner(snapshots, NOW + timedelta(seconds=3))
        snapshots["NVDA"] = snapshot(NOW)

        def status(
            code: str, seconds: int, sym: str = "NVDA", stop: str = stop, tape: str = tape
        ) -> TradingStatus:
            return TradingStatus(
                sym,
                {
                    "sc": code,
                    "sm": "event",
                    "rc": "T1" if code == stop else "",
                    "rm": "",
                    "z": tape,
                    "t": NOW + timedelta(seconds=seconds),
                },
            )

        with pytest.raises(ValueError, match="source clock"):
            sc.observe_trading_status(status(resume, 1), received=NOW)
        sc.observe_trading_status(status(stop, -10), received=NOW)
        rec, summary = sweep(sc)
        assert rec["status_code"] == stop and rec["status_reason"] == "T1"
        assert summary["halt_state_conflicts"] == 1 and rec["quote_reject_reason"] == "LULD_HALTED"
        sc.mark_status_gap(NOW - timedelta(seconds=5))
        assert sweep(sc)[0]["status_reason"] == "status unknown since gap"
        for ev in (
            status(resume, -10),
            status(resume, -6),
            status("3" if tape in ("C", "O") else "T", -4),
            status("Q", -4),
            status("?", -3),
            status(resume, -1, "META"),
        ):
            sc.observe_trading_status(ev, received=NOW)
            assert sweep(sc)[0]["halt_latched"]
        sc.observe_trading_status(status(resume, 1), received=NOW + timedelta(seconds=2))
        sc.observe_trading_status(status(stop, -10), received=NOW + timedelta(seconds=2))
        snapshots["NVDA"] = snapshot(NOW + timedelta(seconds=2))
        rec, _ = sweep(sc)
        assert not rec["halt_latched"] and rec["quote_reject_reason"] is None
        assert rec["status_observed"] and rec["status_action"] == "resume"
        assert sweep(sc)[1]["quote_exception_counts"]["LULD_HALTED"] == 0


def test_delayed_chunks_and_measured_zeros(
    monkeypatch: pytest.MonkeyPatch, snapshots: dict[str, Snapshot]
) -> None:
    from types import SimpleNamespace

    symbols = ["NVDA", *(f"S{i}" for i in range(999)), "TQQQ"]
    later = NOW + timedelta(seconds=30)
    clocks = iter([NOW, later])
    monkeypatch.setattr(
        ExtremeMoverScanner, "_load_nms_universe", lambda *_: dict.fromkeys(symbols, "NASDAQ")
    )

    def response(req: Any) -> dict[str, Snapshot]:
        key = req.symbol_or_symbols[0]
        return {key: snapshot(NOW if key == "NVDA" else later, symbol=key)}

    sc = ExtremeMoverScanner(
        data_client=SimpleNamespace(get_stock_snapshot=response),
        snapshot_clock=lambda: next(clocks),
    )
    full, _, _, meta = sc._sweep_full_market_movers(
        NOW, "RTH", DataFeed.SIP, max_workers=1, persist_all_market_parquets=False
    )
    assert {r["symbol"] for r in full} == {"NVDA", "TQQQ"}
    assert meta["NVDA"]["received_at_utc"] == NOW.isoformat()
    assert meta["TQQQ"]["received_at_utc"] == later.isoformat()
    monkeypatch.setattr(ExtremeMoverScanner, "_load_nms_universe", lambda *_: {"NVDA": "NASDAQ"})
    sc = scanner(snapshots)
    rec, summary = sweep(sc)
    assert summary["quote_exception_counts"] == {"STALE_QUOTE": 0, "STALE_TRADE": 0}
    assert rec["status_action"] == "unknown" and rec["status_gap_age_seconds"] is None


def test_all_rejected_keeps_observations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tier0_sota.tv.tickets import build_half_auto_tickets, build_tv_order_presets

    sc, now = _make_stub_scanner()
    assert sc.data_client
    original = sc.data_client.get_stock_snapshot

    def response(req: Any) -> dict[str, Any]:
        return {sym: snapshot(now, "L", sym) for sym in original(req)}

    monkeypatch.setattr(sc.data_client, "get_stock_snapshot", response)
    doc = sc.scan(now_utc=now, output_path=tmp_path / "live_whole_market_movers_manifest.json")
    summary = doc["full_market_sweep_summary"]
    assert summary["quote_exception_counts"] == {"CLOSED_QUOTE": 6}
    assert (
        summary["universe_scanned"]
        == summary["pure_signed_pct_movers"]["universe_with_price_count"]
        == 6
    )
    assert (
        summary["qualifying_movers_count"]
        == doc["grand_market_ranking"]["summary"]["total_candidates"]
        == 0
    )
    assert not _paper_scanner_rows(doc, {})
    tickets = build_half_auto_tickets(doc, now_utc=now, venue="ALPACA")
    assert not tickets["tickets"]
    pack = build_tv_order_presets(tickets, full_market_sweep_summary=summary)
    assert pack["full_market_sweep_summary"] == summary
    assert not pack["symbol_order_cards"]


def test_pair_order_and_replay(
    monkeypatch: pytest.MonkeyPatch, snapshots: dict[str, Snapshot]
) -> None:
    from itertools import permutations, product
    from types import SimpleNamespace

    def tick(sym: str, change: int, trade: int, quote: int) -> Snapshot:
        s = snapshot(NOW, symbol=sym)
        assert s.latest_trade and s.latest_quote and s.previous_daily_bar
        s.latest_trade.price = 100 + change
        s.previous_daily_bar.close = 100
        s.latest_trade.timestamp += timedelta(seconds=trade)
        s.latest_quote.timestamp += timedelta(seconds=quote)
        return s

    for sign, split in product((1, -1), (False, True)):
        symbols = ["AAAA", "BBBB", *([f"S{i}" for i in range(999)] if split else [])]
        monkeypatch.setattr(
            ExtremeMoverScanner,
            "_load_nms_universe",
            lambda *_, syms=symbols: dict.fromkeys(syms, "NASDAQ"),
        )
        first = ("aaaa", tick("aaaa", 4 * sign, -2, 0))
        cross = ("AAAA", tick("AAAA", 6 * sign, 0, -2))
        equal = ("AAAA", tick("AAAA", 6 * sign, -2, 0))
        fresh = ("AaAa", tick("AAAA", 7 * sign, 1, 1))
        for obs, expected in (
            ([first, cross], None),
            ([first, equal], None),
            ([first, ("AAAA", tick("AAAA", 4 * sign, -2, 0))], 4),
            ([first, fresh], 7),
            ([cross, fresh], 7),
            ([first, cross, fresh], 7),
            ([first, equal, fresh], 7),
            ([first, cross, ("AaAa", tick("AAAA", 3 * sign, -3, -3))], None),
        ):
            for order in permutations(obs):
                parts = [dict(order)]
                if split:
                    parts = [dict(order[:1]), dict(order[1:])]
                parts[0]["BBBB"] = tick("BBBB", 5 * sign, 0, 0)
                client = SimpleNamespace(get_stock_snapshot=lambda _, p=parts: p.pop(0))
                sc = ExtremeMoverScanner(
                    data_client=client, snapshot_clock=lambda: NOW + timedelta(seconds=1)
                )
                full, _, summary, meta = sc._sweep_full_market_movers(
                    NOW, "RTH", DataFeed.SIP, max_workers=1
                )
                signed = summary["pure_signed_pct_movers"][
                    "top_gainers" if sign > 0 else "top_losers"
                ]
                assert signed[0]["symbol"] == ("AAAA" if expected == 7 else "BBBB")
                assert all(row["order_eligible"] is False for row in signed)
                assert len(summary["duplicate_observations"]["AAAA"]) == len(obs)
                if expected is None:
                    assert meta["AAAA"]["last_price"] is None
                    assert meta["AAAA"]["quote_reject_reason"] == "DUPLICATE_CONFLICT"
                    assert summary["quote_exception_counts"] == {"DUPLICATE_CONFLICT": 1}
                    assert {row["symbol"] for row in full + signed} == {"BBBB"}
                else:
                    assert meta["AAAA"]["last_price"] == 100 + expected * sign
                    assert meta["AAAA"]["quote_reject_reason"] is None
                    assert {row["symbol"] for row in full} == {"AAAA", "BBBB"}


def test_conflict_needs_two_newer_clocks(snapshots: dict[str, Snapshot]) -> None:
    second = snapshot(NOW)
    assert second.latest_trade
    second.latest_trade.price = 158
    snapshots["nvda"] = second
    sc = scanner(snapshots, NOW + timedelta(seconds=2))
    assert sweep(sc)[0]["quote_reject_reason"] == "DUPLICATE_CONFLICT"
    del snapshots["nvda"]
    # A replay and a quote-only update cannot select a price from the conflict.
    assert sweep(sc)[0]["quote_reject_reason"] == "DUPLICATE_CONFLICT"
    follow = snapshots["NVDA"]
    assert follow.latest_quote and follow.latest_trade
    follow.latest_quote.timestamp += timedelta(seconds=1)
    assert sweep(sc)[0]["quote_reject_reason"] == "DUPLICATE_CONFLICT"
    follow.latest_quote.timestamp += timedelta(seconds=1)
    follow.latest_trade.timestamp += timedelta(seconds=1)
    assert sweep(sc)[0]["quote_reject_reason"] is None


def test_rest_precision_and_sdk_resolution(
    monkeypatch: pytest.MonkeyPatch, snapshots: dict[str, Snapshot]
) -> None:
    from itertools import product

    from alpaca.data.historical.stock import StockHistoricalDataClient

    def wire(price: int, trade: int, quote: int) -> dict[str, Any]:
        def stamp(offset: int) -> str:
            sec, ns = divmod(offset, 1_000_000_000)
            return (NOW + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%S") + f".{ns:09d}Z"

        data = _snapshot_payload(NOW)
        data["latestTrade"].update(p=price, t=stamp(trade))
        data["latestQuote"]["t"] = stamp(quote)
        data["prevDailyBar"]["c"] = 100
        return data

    response: dict[str, Any] = {}

    def transport(**_: Any) -> dict[str, Any]:
        return response

    for raw in (True, False):
        client = StockHistoricalDataClient("offline", "offline", raw_data=raw)
        monkeypatch.setattr(client, "_get_marketdata", transport)

        def observe(
            receipt: datetime, client: StockHistoricalDataClient = client
        ) -> dict[str, Any]:
            sc = ExtremeMoverScanner(data_client=client, snapshot_clock=lambda: receipt)
            _, _, _, meta = sc._sweep_full_market_movers(NOW, "RTH", DataFeed.SIP)
            return meta["NVDA"]

        for ns, (trade, quote) in product((-1, 0, 1, 999, 1000, 1001), ((1, 0), (0, 1), (1, 1))):
            response = {"NVDA": wire(106, trade * ns, quote * ns)}
            row = observe(NOW)
            expected = "FUTURE_QUOTE" if quote else "FUTURE_TRADE"
            assert row["quote_reject_reason"] == (expected if ns >= (1 if raw else 1000) else None)
            if raw and ns in (1, 999, 1001):
                key = "latest_quote_timestamp_utc" if quote else "latest_trade_timestamp_utc"
                assert row[key].endswith(f".{ns:09d}+00:00")
        for ns, sign, reverse in product((1, 999, 1000, 1001), (1, -1), (True, False)):
            pair = [("nvda", wire(100 + 4 * sign, 0, 0)), ("NVDA", wire(100 + 6 * sign, ns, ns))]
            response = dict(reversed(pair) if reverse else pair)
            row = observe(NOW + timedelta(microseconds=2))
            if raw or ns >= 1000:
                assert row["last_price"] == 100 + 6 * sign and row["quote_reject_reason"] is None
            else:
                assert (
                    row["last_price"] is None and row["quote_reject_reason"] == "DUPLICATE_CONFLICT"
                )
        response = {"NVDA": wire(106, -60_000_000_000, -10_000_000_000)}
        assert observe(NOW)["quote_reject_reason"] is None
        for trade, quote, reason in (
            (-60_000_000_001, 0, "STALE_TRADE"),
            (0, -10_000_000_001, "STALE_QUOTE"),
        ):
            response = {"NVDA": wire(106, trade, quote)}
            assert observe(NOW)["quote_reject_reason"] == reason


def test_rejected_duplicate_display(
    monkeypatch: pytest.MonkeyPatch, snapshots: dict[str, Snapshot]
) -> None:
    from itertools import product
    from types import SimpleNamespace

    def tick(sym: str, move: int, reason: str | None, seconds: int = 0) -> Snapshot:
        cond = {"CLOSED_QUOTE": "L", "NON_FIRM": "N"}.get(reason or "", "R")
        row = snapshot(NOW + timedelta(seconds=seconds), cond, sym)
        assert row.latest_trade and row.latest_quote and row.previous_daily_bar
        row.previous_daily_bar.close = 100
        row.latest_trade.price = 100 + move
        row.latest_trade.timestamp -= timedelta(seconds=61 if reason == "STALE_TRADE" else 2)
        if reason == "STALE_QUOTE":
            row.latest_quote.timestamp -= timedelta(seconds=11)
        if reason == "UNDATED_QUOTE":
            row.latest_quote = row.latest_quote.model_copy(update={"timestamp": None})
        return row

    for sign, split in product((1, -1), (False, True)):
        universe = ["AAAA", "BBBB", *([f"S{i}" for i in range(999)] if split else [])]
        monkeypatch.setattr(
            ExtremeMoverScanner,
            "_load_nms_universe",
            lambda *_, u=universe: dict.fromkeys(u, "NASDAQ"),
        )
        closed = "CLOSED_QUOTE"
        for left, right, move, seconds in (
            (closed, closed, 6, 0),
            ("STALE_QUOTE", "STALE_QUOTE", 6, 0),
            ("STALE_TRADE", "STALE_TRADE", 6, 0),
            (closed, "NON_FIRM", 6, 0),
            (closed, None, 6, 0),
            ("UNDATED_QUOTE", closed, 6, 0),
            ("UNDATED_QUOTE", "UNDATED_QUOTE", 6, 0),
            (closed, closed, 4, 0),
            (closed, closed, 6, 3),
            (closed, None, 6, 3),
        ):
            pair = [
                ("aaaa", tick("aaaa", 4 * sign, left)),
                ("AAAA", tick("AAAA", move * sign, right, seconds)),
            ]
            results = []
            for order in (pair, pair[::-1]):
                parts = [dict(order[:1]), dict(order[1:])] if split else [dict(order)]
                parts[0]["BBBB"] = tick("BBBB", 5 * sign, None)
                sc = ExtremeMoverScanner(
                    data_client=SimpleNamespace(get_stock_snapshot=lambda _, p=parts: p.pop(0)),
                    snapshot_clock=lambda: NOW + timedelta(seconds=3),
                )
                full, _, summary, meta = sc._sweep_full_market_movers(
                    NOW, "RTH", DataFeed.SIP, max_workers=1
                )
                signed = summary["pure_signed_pct_movers"][
                    "top_gainers" if sign > 0 else "top_losers"
                ]
                evidence = summary["duplicate_observations"]["AAAA"]
                reason = meta["AAAA"]["quote_reject_reason"]
                results.append((signed, evidence, reason, summary["quote_exception_counts"]))
                assert len(evidence) == 2 and {r["quote_reject_reason"] for r in evidence} == {
                    left,
                    right,
                }
                assert all(r["order_eligible"] is False for r in signed + evidence)
                assert {r["source"]["latest_trade"]["price"] for r in evidence} == {
                    100 + 4 * sign,
                    100 + move * sign,
                }
                if not seconds and move != 4:
                    assert [r["symbol"] for r in signed] == ["BBBB"]
                    assert reason == "DUPLICATE_CONFLICT" and meta["AAAA"]["last_price"] is None
                else:
                    assert signed[0]["symbol"] == ("AAAA" if seconds else "BBBB")
                    assert len(signed) == 2 and reason == right
                assert ("AAAA" in {r["symbol"] for r in full}) == (right is None and seconds == 3)
            assert results[0] == results[1]
