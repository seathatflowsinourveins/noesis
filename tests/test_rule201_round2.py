"""Offline regressions for the final Rule 201 review."""

import asyncio
import json
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from tests import test_live_automation as automation
from tests import test_live_tiers as tiers
from tests import test_rule201 as rule
from tests import test_scanner_feedback_policy_snapshot as fixtures

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as farm
from tier0_sota.live import scanner as scan

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
START = datetime(2026, 9, 24, 14, 30, 5, tzinfo=UTC)


def _scanner(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scan, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    return replace(
        fixtures._offline_scanner(tmp_path, START, twin=True), enable_full_market_sweep=True
    )


@pytest.mark.parametrize("confirmation", ["none", "closed", "open"])
def test_trade_needs_bar_to_carry(tmp_path, monkeypatch, confirmation):
    scanner = _scanner(tmp_path, monkeypatch)
    data = scanner.data_client
    snapshots = data.get_stock_snapshot
    history = data.get_stock_bars
    path = tmp_path / tiers._SCAN_MANIFEST
    state = tmp_path / scan.DEFAULT_SSR_STATE_FILENAME

    def receive(req):
        snaps = snapshots(req)
        if stock := snaps.get("CBRS"):
            price = 112 * (0.88 if down else 0.95)
            stock.latest_trade = SimpleNamespace(timestamp=now, price=price)
            stock.latest_quote = SimpleNamespace(
                timestamp=now, bid_price=price - 0.01, ask_price=price + 0.01
            )
            stock.minute_bar = SimpleNamespace(
                timestamp=now.replace(second=0),
                low=112 * (0.88 if confirmed and confirmation == "open" else 0.95),
                close=112 * (0.88 if confirmed and confirmation == "open" else 0.95),
                volume=100,
            )
        return snaps

    def bars(req):
        if req.adjustment != scan.Adjustment.SPLIT or req.start.date() < START.date() - timedelta(
            days=2
        ):
            return history(req)
        stamp = req.start.replace(tzinfo=UTC)
        fell = confirmed and confirmation == "closed" and stamp.date() == now.date()
        bar = SimpleNamespace(timestamp=stamp, low=112 * (0.88 if fell else 0.95), close=112)
        return {s: [bar] for s in req.symbol_or_symbols}

    monkeypatch.setattr(data, "get_stock_bars", bars)
    monkeypatch.setattr(data, "get_stock_snapshot", receive)
    for i in range(4):
        now = START + timedelta(seconds=i)
        down = i == 0 or confirmation != "none" and i < 3
        confirmed = i == 2 and confirmation != "none"
        saved = i >= 2 and confirmation != "none"
        expected = "active" if down or saved else "clear"
        scanner.scan(output_path=path, now_utc=now)
        doc = json.loads(path.read_text())
        row = doc["ssr_by_symbol"]["CBRS"]
        assert row["ssr_status"] == expected and row["ssr_active"] == (expected == "active")
        assert farm.resolve_ssr_status("CBRS", root=tmp_path, now=now) == expected
        assert ("CBRS" in scan.load_persisted_ssr_active_map(state)) == saved
        assert ("CBRS" in doc["ssr_active_symbols"]) == saved
        assert row["ssr_active_until_date"] == ("2026-09-25" if saved else None)


def test_trade_only_expires_on_refresh(tmp_path, monkeypatch):
    now = rule.NOW
    first, symbol, _ = tiers._scan_with_one_mover(
        "RTH", "SHORT", now_utc=now - timedelta(seconds=1)
    )
    first["entries"][0].update(
        ssr_active=True, ssr_status="active", ssr_source="estimate", ssr_active_until_date=None
    )
    first["ssr_by_symbol"][symbol] = first["entries"][0]
    second = tiers._scan_with_one_mover("RTH", "SHORT", now_utc=now)[0]
    generations = []
    collect = ex._collect_manifest_ssr_active_symbols

    def inspect(doc, *, persisted_ssr_map):
        generations.append((doc["generated_at_utc"], dict(persisted_ssr_map)))
        return collect(doc, persisted_ssr_map=persisted_ssr_map)

    def publish(ctx):
        (tmp_path / "manifests" / tiers._SCAN_MANIFEST).write_text(json.dumps(second))

    monkeypatch.setattr(ex, "_collect_manifest_ssr_active_symbols", inspect)
    run = tiers._run_p3_supervisor(
        tmp_path,
        tiers._paper_sims(),
        session="RTH",
        ticks=5,
        scan_doc=first,
        script={3: publish},
        now_utc=now,
    )
    assert generations == [(first["generated_at_utc"], {}), (second["generated_at_utc"], {})]
    assert run.status["rule_201_short_blocks_total"] == 1


def test_selected_names_get_first_history_pages(tmp_path, monkeypatch):
    scanner = _scanner(tmp_path, monkeypatch)
    data = scanner.data_client
    history = data.get_stock_bars
    requests = []
    rest = [f"QAA{chr(65 + i)}" for i in range(25)]

    def candidates(self, raw, priority):
        return {s: dict(raw["CBRS"]) for s in [*rest, "TWIN", "CBRS"]}

    def bars(req):
        if req.adjustment != scan.Adjustment.SPLIT or req.start.date() < START.date() - timedelta(
            days=2
        ):
            return history(req)
        batch = list(req.symbol_or_symbols)
        requests.append((str(req.timeframe), batch))
        # Only the first full minute batch for each window beats the deadline.
        if str(req.timeframe) == "1Min" and len(batch) < 25:
            raise TimeoutError("deadline")
        bar = SimpleNamespace(timestamp=req.start.replace(tzinfo=UTC), low=110, close=112)
        return dict.fromkeys(batch, [bar])

    monkeypatch.setattr(scan.ExtremeMoverScanner, "_bound_enrichment_candidates", candidates)
    monkeypatch.setattr(
        scan.ExtremeMoverScanner,
        "_fetch_prev_closes",
        lambda self, syms, *args: dict.fromkeys(syms, 112.0),
    )
    monkeypatch.setattr(data, "get_stock_bars", bars)
    doc = scanner.scan(output_path=tmp_path / tiers._SCAN_MANIFEST, now_utc=START, top_k=2)
    entries = [row["symbol"] for row in doc["entries"]]
    assert set(entries) == {"CBRS", "TWIN"}
    assert all(doc["ssr_by_symbol"][sym]["ssr_status"] == "clear" for sym in entries + rest[:-2])
    assert all(doc["ssr_by_symbol"][sym]["ssr_status"] == "unknown" for sym in rest[-2:])
    assert len(requests) == 5
    assert [batch for frame, batch in requests if frame == "1Day"] == [entries + rest]
    assert [batch for frame, batch in requests if frame == "1Min" and len(batch) == 25] == [
        (entries + rest)[:25]
    ] * 2


def test_live_preset_own_restriction(tmp_path, monkeypatch):
    now = rule.NOW
    shared, own = tmp_path / "shared", tmp_path / "live"
    shared.mkdir()
    staged = automation._stage_sample_tv_preset(
        shared,
        staged_at=now,
        symbol="NVDA",
        side="SELL",
        session="RTH",
        trigger_price=100,
        stop_price=101.5,
        natr_pct=0.015,
        trailing_schedule="tight_near_lossless",
        order_type="STOP_MARKET",
        limit_collar_bps=0,
        shortable=True,
        easy_to_borrow=True,
        venue_profile=tiers.LIVE_TIERED_VENUE_ID,
    )
    (shared / tiers._SCAN_MANIFEST).write_text(json.dumps(tiers._clear_ssr(now)))
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    sim = tiers._live_sim(session="RTH", start=now)
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    live, _ = tiers._live_farm(own, sim)
    monkeypatch.setattr(ex.runner, "verify_live_environment", lambda: False)

    def preview():
        return ex.submit_confirmed_tv_preset_live(
            shared,
            alert_id=str(staged["alert_id"]),
            live_manifest_dir=own,
            now_utc=now,
            farm=live,
            data_client=tiers._FreshQuotes(now),
            dry_run=True,
        )

    assert preview()["entry_limit"] <= 100
    active = {"NVDA": now.date() + timedelta(days=1)}
    scan.save_persisted_ssr_active_map(
        own / scan.DEFAULT_SSR_STATE_FILENAME, active, as_of_date=now.date(), official=active
    )
    with pytest.raises(PermissionError, match="REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB"):
        preview()
    assert not sim.calls("submit_order")


def test_official_status_does_not_block_loop(tmp_path, monkeypatch):
    now = rule.NOW
    inside = threading.Event()
    released = threading.Event()
    beats = []
    refreshes = []
    on_trade = ex.LiveMTFSyncBuffer.on_trade
    collect = ex._collect_manifest_ssr_active_symbols

    def slow(self, *args, **kwargs):
        # process() owns the supervisor lock throughout on_trade.
        if not inside.is_set():
            inside.set()
            released.wait(2)
            released.set()
        return on_trade(self, *args, **kwargs)

    def inspect(doc, *, persisted_ssr_map):
        refreshes.append(dict(persisted_ssr_map))
        return collect(doc, persisted_ssr_map=persisted_ssr_map)

    class Stream(tiers._ScriptedTradeStream):
        def subscribe_trading_statuses(self, cb, *symbols):
            self.status = cb
            self._handlers = {}

        def unsubscribe_trading_statuses(self, *symbols):
            pass

        async def deliver(self):
            assert self.callback
            trade = SimpleNamespace(symbol="NVDA", price=100, timestamp=now)
            working = asyncio.create_task(self.callback(trade))
            assert await asyncio.to_thread(inside.wait, 5)
            loop = asyncio.get_running_loop()
            loop.call_later(0.1, lambda: beats.append(not released.is_set()))
            for symbol in ("NVDA", "NVDS"):
                await self.status(
                    SimpleNamespace(
                        symbol=symbol,
                        tape="A",
                        status_code="E",
                        status_message="Short Sale Restriction",
                        reason_code="",
                        reason_message="",
                        timestamp=now,
                    )
                )
            await working

    class Drive(tiers._SupervisorDrive):
        def wait(self, *args, **kwargs):
            if not self.loop_ticks and not inside.is_set():
                stream = self.streams[self.feed]
                assert isinstance(stream, Stream)
                asyncio.run(stream.deliver())
            return super().wait(*args, **kwargs)

    monkeypatch.setattr(tiers, "_ScriptedTradeStream", Stream)
    monkeypatch.setattr(tiers, "_SupervisorDrive", Drive)
    monkeypatch.setattr(ex.LiveMTFSyncBuffer, "on_trade", slow)
    monkeypatch.setattr(ex, "_collect_manifest_ssr_active_symbols", inspect)
    expected = dict.fromkeys(["NVDA", "NVDS"], now.date() + timedelta(days=1))
    for _ in range(2):
        run = tiers._drive_live_supervisor(tmp_path, opt_in=False, now_utc=now)
        tiers._assert_live_supervisor_held_quietly(run)
        assert (
            scan.load_persisted_ssr_active_map(run.live_dir / scan.DEFAULT_SSR_STATE_FILENAME)
            == expected
        )
    assert refreshes == [expected, expected]
    assert beats == [True]
