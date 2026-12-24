"""Item 785 Wave 2A regression & invariant tests (PAPER early-entry unblock, 100% offline)."""

from __future__ import annotations

import hashlib
import inspect
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderStatus

from tier0_sota import conviction, discovery
from tier0_sota.live import compounding_feedback as cf
from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import ranking_contract as rc
from tier0_sota.live import scanner as sc
from tier0_sota.live import terminal_feed_store as tfs

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fake_paper_lane(tmp_path: Path, *, max_rpm: int = 200) -> Any:
    return SimpleNamespace(
        account="ALPACA_PA1",
        environment="PAPER",
        venue_profile="ALPACA_PAPER_200",
        paper_only=True,
        live_execution_enabled=False,
        manifest_dir=tmp_path,
        duckdb_path=tmp_path / "alpaca_pa1.duckdb",
        profile=dict(pf.ALPACA_LANE_PROFILES["ALPACA_PA1"]),
        counters={},
        stop_faults={},
        _paper_pacing_headers=(None, None),
        order_remaining_low=False,
        start_equity=Decimal("100000"),
        rate_budget=execution.risk.ProtectiveExitRateBudget(
            max_rpm=max_rpm, exit_reserve_fraction=Decimal("0.10")
        ),
        _budget_lock=execution.threading.Lock(),
        trading_client=SimpleNamespace(),
        assert_integrity=lambda: None,
        record_rpm_activity=lambda *_a, **_kw: None,
    )


def _closed_slot(
    symbol: str, interval: str, close_iso: str, vote: int | None, scan_id: str
) -> dict[str, Any]:
    if interval == "1D":
        if vote is None:
            return {
                "interval": "1D",
                "prior_bar_state": rc.BAR_STATE_UNAVAILABLE,
                "current_bar_state": rc.BAR_STATE_UNAVAILABLE,
                "reason": rc.SOURCE_PRIOR_SESSION_NOT_PUBLISHED,
            }
        prior_close = "2026-12-08T21:00:00+00:00"
        return {
            "interval": "1D",
            "vote": vote,
            "prior_bar_state": rc.BAR_STATE_CLOSED,
            "prior_session_date": "2026-12-08",
            "prior_close_utc": prior_close,
            "current_bar_state": rc.BAR_STATE_PENDING,
            "current_session_date": "2026-12-09",
            "current_session_1m_bar_close_utc": close_iso,
            "source_ref": f"sip:daily:{symbol}:2026-12-08",
            "producer_finality": {
                "attested": True,
                "finality_source": "exchange_session_close",
                "symbol": symbol,
                "interval": "1D",
                "prior_close_utc": prior_close,
                "scan_id": scan_id,
            },
        }
    if vote is None:
        return {
            "interval": interval,
            "bar_state": rc.BAR_STATE_UNAVAILABLE,
            "reason": rc.SOURCE_BAR_CLOSE_NOT_PUBLISHED,
        }
    return {
        "interval": interval,
        "bar_state": rc.BAR_STATE_CLOSED,
        "bar_complete": True,
        "bar_close_utc": close_iso,
        "vote": vote,
        "source_ref": f"sip:bars:{symbol}:{interval}:{close_iso}",
        "producer_finality": {
            "attested": True,
            "finality_source": "alpaca_historical_bars_closed",
            "symbol": symbol,
            "interval": interval,
            "bar_close_utc": close_iso,
            "scan_id": scan_id,
        },
    }


# ---------------------------------------------------------------------------
# 1. Hard safety invariants (risk.py SHA-256, LIVE_EXECUTION_ENABLED=false)
# ---------------------------------------------------------------------------


def test_risk_kernel_sha256_and_systemd_safety_invariants() -> None:
    risk_bytes = (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    assert hashlib.sha256(risk_bytes).hexdigest() == EXPECTED_RISK_SHA256
    unit_text = (REPO_ROOT / "docker" / "systemd" / "tier0-paper-farm-execution.service").read_text(
        encoding="utf-8"
    )
    assert "LIVE_EXECUTION_ENABLED=false" in unit_text
    assert EXPECTED_RISK_SHA256 in unit_text
    assert "TIER0_ALPACA_RPM=200" in unit_text
    assert "TIER0_IBKR_NATIVE_SUBMITTER_ENABLED=true" not in unit_text
    assert "TIER0_PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENABLED=true" in unit_text
    assert "PAPER_MODE1_EARLY_MOMENTUM" in unit_text
    assert "PAPER_MODE4_CONSEC_CONCESSION_VOL_BUYIN" in unit_text


# ---------------------------------------------------------------------------
# 2. Blocker 1: attempts.add ordering after _has_live_external_farm_owner
# ---------------------------------------------------------------------------


def test_attempts_add_is_placed_after_external_farm_check_and_before_submit() -> None:
    src = inspect.getsource(execution.run_execution)
    # In the Alpaca candidate admission path, _has_live_external_farm_owner must precede
    # attempts.add(sym), and attempts.add(sym) must immediately precede supervised submission.
    marker_rapid = 'is_rapid_reentry = reentry_reason == "RAPID_REENTRY_READY"'
    idx_rapid = src.index(marker_rapid)
    idx_ext = src.index(
        "ext_active, ext_owner = _has_live_external_farm_owner(farm, now)", idx_rapid
    )
    idx_attempts = src.index("attempts.add(sym)", idx_rapid)
    idx_submit = src.index("res, parent = _submit_supervised_entry(", idx_rapid)
    handoff = inspect.getsource(execution._submit_supervised_entry)
    assert handoff.count("lane.submit_guarded_entry(") == 1
    assert idx_rapid < idx_ext < idx_attempts < idx_submit
    # Ensure no premature attempts.add(sym) sits between rapid-reentry and external-farm check.
    assert "attempts.add(sym)" not in src[idx_rapid:idx_ext]


# ---------------------------------------------------------------------------
# 3. Blocker 2: PAPER WS <15s / scanner <90s bar & print freshness vs LIVE
# ---------------------------------------------------------------------------


def test_entry_bar_freshness_paper_ws_and_scanner_vs_live_fail_closed() -> None:
    now = datetime(2026, 12, 9, 16, 0, 0, tzinfo=UTC)
    buf = execution.LiveMTFSyncBuffer()
    # Feed a closed 1s trade bar at 15:59:50Z (close = 15:59:51Z, 9s old < 15s).
    buf.on_trade(
        {"symbol": "NVDA", "price": 140.0, "size": 100, "timestamp": now - timedelta(seconds=10)},
        feed=DataFeed.SIP,
    )
    stale_rest_row = {"symbol": "NVDA", "bar_close_utc": (now - timedelta(seconds=75)).isoformat()}
    # PAPER: accepts fresh WS bar (< 15s) even when REST bar is 75s old.
    ok_ws, close_ws = execution.resolve_entry_bar_freshness(
        stale_rest_row, now_utc=now, is_live=False, mtf_sync_buffer=buf, symbol="NVDA"
    )
    assert ok_ws is True and close_ws is not None
    # PAPER: without WS bar, accepts scanner REST bar up to < 90s (e.g. 75s), rejects >= 90s.
    ok_75, _ = execution.resolve_entry_bar_freshness(stale_rest_row, now_utc=now, is_live=False)
    assert ok_75 is True
    ok_91, _ = execution.resolve_entry_bar_freshness(
        {"symbol": "NVDA", "bar_close_utc": (now - timedelta(seconds=91)).isoformat()},
        now_utc=now,
        is_live=False,
    )
    assert ok_91 is False
    # LIVE: stays strictly < 60s REST bar fail-closed (never uses WS relaxation).
    ok_live_75, _ = execution.resolve_entry_bar_freshness(
        stale_rest_row, now_utc=now, is_live=True, mtf_sync_buffer=buf, symbol="NVDA"
    )
    assert ok_live_75 is False
    ok_live_30, _ = execution.resolve_entry_bar_freshness(
        {"symbol": "NVDA", "bar_close_utc": (now - timedelta(seconds=30)).isoformat()},
        now_utc=now,
        is_live=True,
    )
    assert ok_live_30 is True


def test_entry_print_freshness_paper_ws_backed_vs_live() -> None:
    now = datetime(2026, 12, 9, 16, 0, 0, tzinfo=UTC)
    buf = execution.LiveMTFSyncBuffer()
    buf.on_quote(
        {
            "symbol": "MOD",
            "bid_price": 100.0,
            "ask_price": 100.02,
            "timestamp": now - timedelta(seconds=2),
        },
        feed=DataFeed.SIP,
    )
    ts_8s = now - timedelta(seconds=8)
    ts_20s = now - timedelta(seconds=20)
    # PAPER accepts 8s print when live WS activity is fresh (<= 15s), rejects 20s stale print.
    assert (
        execution.is_entry_print_fresh(
            ts_8s, now_utc=now, is_live=False, mtf_sync_buffer=buf, symbol="MOD"
        )
        is True
    )
    assert (
        execution.is_entry_print_fresh(
            ts_20s, now_utc=now, is_live=False, mtf_sync_buffer=buf, symbol="MOD"
        )
        is False
    )
    # LIVE strictly rejects > 5.0s print even with fresh WS quote.
    assert (
        execution.is_entry_print_fresh(
            ts_8s, now_utc=now, is_live=True, mtf_sync_buffer=buf, symbol="MOD"
        )
        is False
    )


# ---------------------------------------------------------------------------
# 4. Blocker 3: environment="PAPER" feedback quarantine record-only
# ---------------------------------------------------------------------------


def test_feedback_gate_paper_record_only_vs_live_fail_closed(tmp_path: Path) -> None:
    policy = {
        "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
        "generated_at_utc": "2026-12-09T15:00:00+00:00",
        "symbol_rules": {
            "NVDA": {
                "status": "QUARANTINED",
                "allowed": False,
                "notional_multiplier": "0",
                "auto_leverage_allowed": False,
                "disarm_reason": "COMPOUNDING_BLEED_QUARANTINE",
                "reasons": ["TEST_BLEED"],
            }
        },
    }
    paper_gate = cf.evaluate_symbol_feedback_gate(
        tmp_path, "NVDA", lane_account="ALPACA_PA1", policy_override=policy, environment="PAPER"
    )
    assert paper_gate["allowed"] is True
    assert paper_gate["observational_only"] is True
    assert paper_gate["would_block"] is True
    assert Decimal(str(paper_gate["notional_multiplier"])) == Decimal("1")

    live_gate = cf.evaluate_symbol_feedback_gate(
        tmp_path, "NVDA", lane_account="ALPACA_LIVE", policy_override=policy, environment="LIVE"
    )
    assert live_gate["allowed"] is False
    assert live_gate["observational_only"] is False
    assert live_gate["would_block"] is True

    # Verify execution.py automated entry & reverse call sites pass environment=.
    calls_checked = 0
    for fn in (execution.admit_pending_reverse_on_tick, execution.run_execution):
        fn_src = inspect.getsource(fn)
        call_idx = 0
        while True:
            pos = fn_src.find("evaluate_symbol_feedback_gate(", call_idx)
            if pos == -1:
                break
            snippet = fn_src[pos : pos + 220]
            assert "environment=" in snippet, f"Missing environment= in {fn.__name__}: {snippet!r}"
            calls_checked += 1
            call_idx = pos + 1
    assert calls_checked == 4


# ---------------------------------------------------------------------------
# 5. Blocker 5 & 6: evict_unsubscribed, revising eviction, 1s throttle,
#    TradingStatus halt+cooldown, Lee-Ready buy/sell volume, bounded WS <=120
# ---------------------------------------------------------------------------


def test_mtf_sync_buffer_evict_revising_and_trading_status_cooldown() -> None:
    buf = execution.LiveMTFSyncBuffer()
    t0 = datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)
    for sym in ("NVDA", "MOD", "OLD1", "OLD2"):
        buf.on_trade({"symbol": sym, "price": 50.0, "size": 10, "timestamp": t0}, feed=DataFeed.SIP)
        buf.on_bar(
            {
                "symbol": sym,
                "open": 50,
                "high": 51,
                "low": 49,
                "close": 50.5,
                "volume": 100,
                "timestamp": t0,
            },
            interval="1m",
            feed=DataFeed.SIP,
            is_updated=True,
        )
    # Advance NVDA by 5 minutes: stale revising bucket at t0 must be evicted.
    buf.on_bar(
        {
            "symbol": "NVDA",
            "open": 51,
            "high": 52,
            "low": 50.5,
            "close": 51.5,
            "volume": 200,
            "timestamp": t0 + timedelta(minutes=5),
        },
        interval="1m",
        feed=DataFeed.SIP,
        is_updated=False,
    )
    assert ("NVDA", "1m") not in buf._revising_slots
    assert all(k[0] != "NVDA" for k in buf._revising_buckets)

    # Evict unsubscribed OLD1 & OLD2; keep NVDA & MOD.
    evicted_n = buf.evict_unsubscribed(["NVDA", "MOD"])
    assert evicted_n == 2
    assert buf.snapshot_summary()["symbols_count"] == 2
    assert all(k[0] in {"NVDA", "MOD"} for k in buf._bars)
    assert all(k[0] in {"NVDA", "MOD"} for k in buf._provider_bars)

    # TradingStatus halt + 60s resume cooldown.
    buf.on_trading_status({"symbol": "MOD", "status_code": "H", "timestamp": t0})
    halted, reason = buf.is_symbol_halted_or_cooling("MOD", now_ns=int(t0.timestamp() * 1e9))
    assert (halted, reason) == (True, "TRADING_STATUS_HALTED")

    resume_dt = t0 + timedelta(seconds=30)
    buf.on_trading_status({"symbol": "MOD", "status_code": "T", "timestamp": resume_dt})
    cooling, cd_reason = buf.is_symbol_halted_or_cooling(
        "MOD", now_ns=int((resume_dt + timedelta(seconds=45)).timestamp() * 1e9)
    )
    assert (cooling, cd_reason) == (True, "TRADING_STATUS_RESUME_COOLDOWN")
    clear, clr_reason = buf.is_symbol_halted_or_cooling(
        "MOD", now_ns=int((resume_dt + timedelta(seconds=61)).timestamp() * 1e9)
    )
    assert (clear, clr_reason) == (False, None)


def test_terminal_feed_emit_throttle_and_compact_json(tmp_path: Path) -> None:
    assert execution.TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS >= 1.0
    assert execution.should_emit_terminal_feed(10.0, 0.0) is True
    assert execution.should_emit_terminal_feed(10.5, 10.0) is False
    assert execution.should_emit_terminal_feed(10.99, 10.0) is False
    assert execution.should_emit_terminal_feed(11.0, 10.0) is True
    assert execution.should_emit_terminal_feed(10.1, 10.0, force=True) is True

    out_path = tmp_path / "compact.json"
    tfs._atomic_write_json_ordered(out_path, {"b": [1, 2, 3], "a": {"x": 1}})
    raw = out_path.read_text(encoding="utf-8")
    assert "\n  " not in raw
    assert raw.strip() == '{"a":{"x":1},"b":[1,2,3]}'


def test_lee_ready_quote_and_tick_rule_buy_sell_volume_and_trf_iso() -> None:
    buf = execution.LiveMTFSyncBuffer()
    t0 = datetime(2026, 12, 9, 15, 30, 0, tzinfo=UTC)
    # Causal NBBO at t0: bid=100.00, ask=100.10, mid=100.05.
    buf.on_quote(
        {"symbol": "PLTR", "bid_price": 100.00, "ask_price": 100.10, "timestamp": t0},
        feed=DataFeed.SIP,
    )
    # Trade at ask (100.10) with ISO condition 'F' -> buy_volume=300, iso_volume=300.
    buf.on_trade(
        {
            "symbol": "PLTR",
            "price": 100.10,
            "size": 300,
            "exchange": "Q",
            "conditions": ["F"],
            "timestamp": t0 + timedelta(milliseconds=100),
        },
        feed=DataFeed.SIP,
    )
    # Trade at bid (100.00) on Exchange 'D' TRF -> sell_volume=100, trf_volume=100.
    buf.on_trade(
        {
            "symbol": "PLTR",
            "price": 100.00,
            "size": 100,
            "exchange": "D",
            "conditions": ["@"],
            "timestamp": t0 + timedelta(milliseconds=200),
        },
        feed=DataFeed.SIP,
    )
    # Stale quote (>5s later): falls back to tick rule (100.20 > 100.00 -> buy_volume=+200).
    buf.on_trade(
        {
            "symbol": "PLTR",
            "price": 100.20,
            "size": 200,
            "timestamp": t0 + timedelta(seconds=7),
        },
        feed=DataFeed.SIP,
    )
    # Default get_mtf_frame preserves exact MTF_SYNC_SCHEMA.
    plain_df = buf.get_mtf_frame(symbols=["PLTR"], intervals=["1m"])
    assert list(plain_df.columns) == list(execution.MTF_SYNC_SCHEMA.keys())

    of_df = buf.get_mtf_frame(symbols=["PLTR"], intervals=["1m"], include_orderflow=True)
    assert of_df.height == 1
    row = of_df.to_dicts()[0]
    assert row["buy_volume"] == pytest.approx(500.0)
    assert row["sell_volume"] == pytest.approx(100.0)
    assert row["trf_volume"] == pytest.approx(100.0)
    assert row["iso_volume"] == pytest.approx(300.0)
    assert row["buy_vol_source"] == "LEE_READY_QUOTE"


def test_bounded_ws_channel_split_preserves_guards_and_never_subscribes_lulds() -> None:
    rows = {
        f"SYM{i:03d}": {"symbol": f"SYM{i:03d}", "potential_priority_score": float(i % 100)}
        for i in range(200)
    }
    pinned = {"NVDA", "MOD", "SPY", "QQQ"}
    selected = execution.select_bounded_ws_symbols(
        pinned_symbols=pinned, candidate_rows=rows, max_symbols=120
    )
    assert len(selected) == 120
    assert pinned.issubset(selected)
    assert "SYM099" in selected

    calls: list[tuple[str, tuple[str, ...]]] = []

    class _FakeStream:
        def __init__(self) -> None:
            self._handlers: dict[str, dict[str, Any]] = {
                "trades": {},
                "bars": {},
                "updatedBars": {},
                "quotes": {},
                "statuses": {},
            }

        def subscribe_trades(self, cb: Any, *syms: str) -> None:
            calls.append(("trades", syms))
            for s in syms:
                self._handlers["trades"][s] = cb

        def subscribe_bars(self, cb: Any, *syms: str) -> None:
            calls.append(("bars", syms))
            for s in syms:
                self._handlers["bars"][s] = cb

        def subscribe_updated_bars(self, cb: Any, *syms: str) -> None:
            calls.append(("updatedBars", syms))
            for s in syms:
                self._handlers["updatedBars"][s] = cb

        def subscribe_quotes(self, cb: Any, *syms: str) -> None:
            calls.append(("quotes", syms))
            for s in syms:
                self._handlers["quotes"][s] = cb

        def subscribe_trading_statuses(self, cb: Any, *syms: str) -> None:
            calls.append(("statuses", syms))
            for s in syms:
                self._handlers["statuses"][s] = cb

        def subscribe_lulds(self, *_a: Any, **_kw: Any) -> None:
            raise AssertionError("LULDs must never be subscribed")

    fake = _FakeStream()
    cb = {DataFeed.SIP: lambda _x: None}
    watching: set[str] = set()
    execution.sync_market_data_streams(
        {DataFeed.SIP: fake},
        desired={"NVDA", "MOD"},
        watching=watching,
        trade_callbacks=cb,
        bar_callbacks=cb,
        updated_bar_callbacks=cb,
        quote_callbacks=cb,
        status_callbacks=cb,
        wildcard=True,
        per_channel_split=True,
    )
    assert set(fake._handlers["bars"]) == {"*"}
    assert set(fake._handlers["statuses"]) == {"*"}
    assert set(fake._handlers["trades"]) == {"NVDA", "MOD"}
    assert set(fake._handlers["quotes"]) == {"NVDA", "MOD"}
    assert set(fake._handlers["updatedBars"]) == {"NVDA", "MOD"}


# ---------------------------------------------------------------------------
# 6. Ranking contract: causal four_of_five_actionable vs 5/5 unanimous
# ---------------------------------------------------------------------------


def test_ranking_contract_four_of_five_actionable_requires_1d_and_at_least_4() -> None:
    close_iso = "2026-12-09T15:00:00+00:00"
    scan_id = rc.build_scan_id(close_iso, "ab" * 32)

    def _eval(votes: tuple[int | None, ...]) -> dict[str, Any]:
        slots = {
            iv: _closed_slot("NVDA", iv, close_iso, v, scan_id)
            for iv, v in zip(rc.MTF_TIMEFRAME_SLOTS, votes, strict=True)
        }
        return rc.evaluate_mtf_bar_inventory(
            slots, symbol="NVDA", scan_id=scan_id, as_of_utc=close_iso
        )

    # 4/5 with 1D aligned -> four_of_five_actionable=True, mega_trend_unanimous=False
    inv_4_aligned = _eval((1, 0, 1, 1, 1))
    assert inv_4_aligned["four_of_five_actionable"] is True
    assert inv_4_aligned["four_of_five_observed"] is True
    assert inv_4_aligned["mega_trend_unanimous"] is False
    assert inv_4_aligned["can_emit_unanimity_entry"] is False

    # 4 attested bars (1h unavailable) with 1D aligned -> four_of_five_actionable=True
    inv_4_sub = _eval((1, 1, 1, None, 1))
    assert inv_4_sub["substantiated_count"] == 4
    assert inv_4_sub["four_of_five_actionable"] is True
    assert inv_4_sub["mega_trend_unanimous"] is False

    # 4/5 with 1D opposing -> fail-closed False
    inv_1d_opp = _eval((1, 1, 1, 1, -1))
    assert inv_1d_opp["four_of_five_actionable"] is False

    # < 4 substantiated -> fail-closed False
    inv_3 = _eval((1, 1, None, None, 1))
    assert inv_3["four_of_five_actionable"] is False

    # 5/5 unanimous -> both True
    inv_5 = _eval((1, 1, 1, 1, 1))
    assert inv_5["mega_trend_unanimous"] is True
    assert inv_5["can_emit_unanimity_entry"] is True
    assert inv_5["four_of_five_actionable"] is True


# ---------------------------------------------------------------------------
# 7. Asset cache + borrow_status allowlist + ibkr_ready + RPM + H130
# ---------------------------------------------------------------------------


def test_cached_asset_eligibility_and_borrow_status_allowlist() -> None:
    calls = {"n": 0}
    assets: dict[str, Any] = {
        "ETB1": SimpleNamespace(
            symbol="ETB1",
            tradable=True,
            shortable=True,
            easy_to_borrow=True,
            borrow_status="EASY_TO_BORROW",
            attributes=["overnight_tradable"],
        ),
        "HTB1": SimpleNamespace(
            symbol="HTB1",
            tradable=True,
            shortable=True,
            easy_to_borrow=True,
            borrow_status="HARD_TO_BORROW",
            attributes=[],
        ),
        "NOSHORT": SimpleNamespace(
            symbol="NOSHORT",
            tradable=True,
            shortable=False,
            easy_to_borrow=True,
            borrow_status="ETB",
            attributes=[],
        ),
        "UNTRAD": SimpleNamespace(
            symbol="UNTRAD",
            tradable=False,
            shortable=True,
            easy_to_borrow=True,
            borrow_status="ETB",
            attributes=[],
        ),
    }

    class _Broker:
        def get_asset(self, sym: str) -> Any:
            calls["n"] += 1
            return assets[sym]

    cache: dict[tuple[str, str], tuple[float, Any]] = {}
    broker = _Broker()
    # First call fetches; second call within 15m TTL reuses cache (0 extra broker calls).
    ok1, _, ovn1, err1 = execution.resolve_cached_asset_entry_eligibility(
        broker, "ETB1", side="SHORT", session="RTH", cache=cache, account="PA1", now_mono=100.0
    )
    ok2, _, _, _ = execution.resolve_cached_asset_entry_eligibility(
        broker, "ETB1", side="SHORT", session="RTH", cache=cache, account="PA1", now_mono=500.0
    )
    assert (ok1, ovn1, err1, ok2, calls["n"]) == (True, True, None, True, 1)

    # HARD_TO_BORROW fails closed even if easy_to_borrow=True (strict allowlist).
    ok_htb, _, _, err_htb = execution.resolve_cached_asset_entry_eligibility(
        broker, "HTB1", side="SHORT", session="RTH", cache=cache, account="PA1", now_mono=100.0
    )
    assert (ok_htb, err_htb) == (False, "SHORT_OVERNIGHT_OR_NOT_ETB")

    # shortable=False fails closed on SHORT.
    ok_ns, _, _, err_ns = execution.resolve_cached_asset_entry_eligibility(
        broker, "NOSHORT", side="SHORT", session="RTH", cache=cache, account="PA1", now_mono=100.0
    )
    assert (ok_ns, err_ns) == (False, "SHORT_OVERNIGHT_OR_NOT_ETB")

    # OVERNIGHT SHORT fails closed even on ETB1.
    ok_ovn, _, _, err_ovn = execution.resolve_cached_asset_entry_eligibility(
        broker,
        "ETB1",
        side="SHORT",
        session="OVERNIGHT",
        cache=cache,
        account="PA1",
        now_mono=100.0,
    )
    assert (ok_ovn, err_ovn) == (False, "SHORT_OVERNIGHT_OR_NOT_ETB")

    # tradable=False fails closed on LONG.
    ok_un, _, _, err_un = execution.resolve_cached_asset_entry_eligibility(
        broker, "UNTRAD", side="LONG", session="RTH", cache=cache, account="PA1", now_mono=100.0
    )
    assert (ok_un, err_un) == (False, "ASSET_UNTRADABLE_OR_NOT_OVERNIGHT")


def test_ibkr_ready_headroom_rpm_admission_and_h130_fire_cap(tmp_path: Path) -> None:
    lane = _fake_paper_lane(tmp_path, max_rpm=200)
    # 20% of 180 entry budget = 36 RPM (instead of impossible 200 RPM).
    assert execution.effective_passive_entry_repeg_min_headroom_rpm(lane) == 36
    assert execution.evaluate_paper_rpm_admission(80, potential_priority_score=55.0) == (
        True,
        True,
        None,
    )
    assert execution.evaluate_paper_rpm_admission(40, potential_priority_score=75.0) == (
        True,
        False,
        None,
    )
    assert execution.evaluate_paper_rpm_admission(40, potential_priority_score=60.0)[0] is False
    assert execution.evaluate_paper_rpm_admission(24, potential_priority_score=99.0) == (
        False,
        False,
        "RPM_RATCHET_BUFFER_PRESERVED",
    )

    # PAPER_NEVER_GATED: abundant headroom (>= 50% of max_rpm unused) never sheds a
    # sub-50 potential_priority_score; the score only orders the queue there.
    assert execution.evaluate_paper_rpm_admission(
        995, max_rpm=1000, potential_priority_score=10.0
    ) == (True, True, None)
    assert execution.evaluate_paper_rpm_admission(
        500, max_rpm=1000, potential_priority_score=49.9
    ) == (True, True, None)
    assert execution.evaluate_paper_rpm_admission(
        100, max_rpm=200, potential_priority_score=0.0
    ) == (True, True, None)
    # Constrained RPM-pressure band (< 50% unused) still sheds sub-50 entries.
    assert execution.evaluate_paper_rpm_admission(
        499, max_rpm=1000, potential_priority_score=49.9
    ) == (False, True, "RPM_PRIORITY_SCORE_BELOW_50")
    assert execution.evaluate_paper_rpm_admission(
        80, max_rpm=200, potential_priority_score=10.0
    ) == (False, True, "RPM_PRIORITY_SCORE_BELOW_50")
    assert execution.evaluate_paper_rpm_admission(
        300, max_rpm=1000, potential_priority_score=50.0
    ) == (True, True, None)
    # The 25 RPM ratchet buffer and the < 60 RPM >= 75 band stay sacred at any max_rpm.
    assert execution.evaluate_paper_rpm_admission(
        24, max_rpm=1000, potential_priority_score=99.0
    ) == (False, False, "RPM_RATCHET_BUFFER_PRESERVED")
    assert execution.evaluate_paper_rpm_admission(
        40, max_rpm=1000, potential_priority_score=60.0
    ) == (False, False, "RPM_PRIORITY_SCORE_BELOW_75")

    # Canonical H130 <= 2 same-session fire cap (0-based prior fires), exempting AUTO_REVERSE.
    assert execution.should_veto_h130_same_session_fire(0, origin="EARLY_MOMENTUM") is False
    assert execution.should_veto_h130_same_session_fire(1, origin="EARLY_MOMENTUM") is False
    assert execution.should_veto_h130_same_session_fire(2, origin="EARLY_MOMENTUM") is True
    assert (
        execution.should_veto_h130_same_session_fire(2, origin="PEAK_CLIMAX_AUTO_REVERSE") is False
    )
    assert execution.should_veto_h130_same_session_fire(3, is_climax_reverse=True) is False

    # IBKR routing readiness: EARLY needs an armed submitter (no gateway-only plan_only trap),
    # OVERNIGHT keeps the gateway-ready contract, Alpaca sessions and LIVE never route to IBKR.
    now = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)

    def _ibkr(*, gateway: bool, submitter: bool) -> Any:
        return SimpleNamespace(
            is_gateway_ready=lambda *, now_utc: gateway,
            is_submitter_ready=lambda *, now_utc: submitter,
        )

    gw_only = _ibkr(gateway=True, submitter=False)
    armed = _ibkr(gateway=True, submitter=True)
    resolve = execution._resolve_ibkr_routing_ready
    for sess in ("RTH", "PRE_MARKET", "AFTER_HOURS"):
        assert resolve(armed, is_live=False, session=sess, now_utc=now) is False
    assert resolve(gw_only, is_live=False, session="EARLY", now_utc=now) is False
    assert resolve(armed, is_live=False, session="EARLY", now_utc=now) is True
    assert resolve(gw_only, is_live=False, session="OVERNIGHT", now_utc=now) is True
    assert (
        resolve(
            _ibkr(gateway=False, submitter=True), is_live=False, session="OVERNIGHT", now_utc=now
        )
        is False
    )
    assert resolve(armed, is_live=True, session="OVERNIGHT", now_utc=now) is False
    assert resolve(armed, is_live=True, session="EARLY", now_utc=now) is False
    src = inspect.getsource(execution.run_execution)
    assert src.count("_resolve_ibkr_routing_ready(") == 2


def test_resolve_ibkr_routing_ready_fails_closed_without_ibkr() -> None:
    """R3 Bucket 1: LIVE coordinators without ``.ibkr`` never crash IBKR routing readiness."""
    now = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    resolve = execution._resolve_ibkr_routing_ready
    live_coord = SimpleNamespace(lanes={})  # e.g. AlpacaLiveVenueCoordinator: no ``.ibkr``
    no_probe_ibkr = SimpleNamespace()  # an IBKR handle exposing no readiness probes
    for is_live in (True, False):
        for sess in ("EARLY", "OVERNIGHT", "RTH"):
            assert resolve(None, is_live=is_live, session=sess, now_utc=now) is False
            assert (
                resolve(
                    getattr(live_coord, "ibkr", None), is_live=is_live, session=sess, now_utc=now
                )
                is False
            )
            assert resolve(no_probe_ibkr, is_live=is_live, session=sess, now_utc=now) is False

    # LIVE never touches the IBKR handle at all (probes would raise if called).
    def _boom(*, now_utc: datetime) -> bool:
        raise AssertionError("LIVE must never probe IBKR readiness")

    exploding = SimpleNamespace(is_gateway_ready=_boom, is_submitter_ready=_boom)
    for sess in ("EARLY", "OVERNIGHT"):
        assert resolve(exploding, is_live=True, session=sess, now_utc=now) is False

    # Both run_execution call sites read ``farm.ibkr`` lazily and LIVE passes ``None``.
    src = inspect.getsource(execution.run_execution)
    assert src.count('getattr(farm, "ibkr", None)') == 2
    assert 'None if is_live else getattr(farm, "ibkr", None)' in src
    assert "_resolve_ibkr_routing_ready(\n            farm.ibkr" not in src
    assert "_resolve_ibkr_routing_ready(\n                farm.ibkr" not in src


def test_session_fee_buffer_memoized_on_manifest_stat_keys_and_paper_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 Shard-3 timeout: per-print fee buffer no longer re-reads/retry-sleeps manifests."""
    calls: list[tuple[Any, ...]] = []
    real_resolve = execution.resolve_session_be_plus_fee_bps

    def _counting(*args: Any, **kwargs: Any) -> Decimal:
        calls.append(args)
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(execution, "resolve_session_be_plus_fee_bps", _counting)
    execution._SESSION_FEE_BUFFER_CACHE.clear()
    for _ in range(50):
        assert execution._session_fee_buffer_pct(tmp_path, "RTH") == Decimal("0.0010")
    assert len(calls) == 1
    # Rewriting a source manifest changes its stat key and re-resolves immediately.
    (tmp_path / cf.TCA_PARITY_MANIFEST_FILENAME).write_text(
        '{"recommendations":{"recommended_be_plus_fee_bps_by_session":{"RTH":25}}}',
        encoding="utf-8",
    )
    assert execution._session_fee_buffer_pct(tmp_path, "RTH") == Decimal("0.0025")
    assert execution._session_fee_buffer_pct(tmp_path, "RTH") == Decimal("0.0025")
    assert len(calls) == 2
    assert execution._session_fee_buffer_pct(None, "OVERNIGHT") == Decimal("0.0020")
    assert len(calls) == 2
    # LIVE Guard.on_price never resolves the PAPER fee buffer (no per-print manifest I/O).
    src = inspect.getsource(execution.Guard.on_price)
    assert (
        "_session_fee_buffer_pct(guard_manifest_dir, session)\n            if is_paper_lane" in src
    )


def test_paper_fast_sell_cap_applies_only_without_explicit_policy(tmp_path: Path) -> None:
    """R3 Bucket 2: no feedback policy keeps the PAPER 0.40% fast-sell default."""
    lane = _fake_paper_lane(tmp_path)
    assert not (tmp_path / "compounding_feedback_policy.json").exists()
    parent = SimpleNamespace(
        id="p-nofb",
        status=OrderStatus.FILLED,
        filled_qty="10",
        qty="10",
        filled_avg_price="100.00",
        filled_at=datetime.now(UTC) - timedelta(seconds=30),
        legs=[],
    )
    guard = execution.Guard(
        lane=lane,
        client_id="noesis-nofb-1",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.00"),
        stop=Decimal("98.00"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
    )
    guard.save = lambda *, reverse_intent=None: None  # type: ignore[method-assign]
    guard.fetch = lambda: None  # type: ignore[method-assign]
    lane.broker_replace = lambda _oid, req: SimpleNamespace(
        id="child-nofb",
        status=OrderStatus.NEW,
        stop_price=str(getattr(req, "stop_price", "98.00")),
        client_order_id="stop-nofb",
        qty="10",
        filled_qty="0",
    )
    # +0.50% clears the 0.40% PAPER default (no explicit policy -> PAPER clamp applies).
    guard.on_price(Decimal("100.50"), "RTH")
    assert guard.fast_sell_armed is True
    assert Decimal("0.0040") == execution.PAPER_FAST_SELL_GAIN_PROTECT_MAX_PCT


def test_quality_confidence_auto_leverage_sub35_fundamental_guard_sec_advisory() -> None:
    """R2 [P2]: sub-35 fundamental derate is lifted by the arg OR the opportunity flag."""
    fq = conviction.compute_fundamental_quality_profile(
        filer_category="Non-accelerated Filer",
        public_float_usd=400_000_000,
        shares_outstanding=50_000_000,
        market_cap_usd=900_000_000,
        ref_price=18,
        sec_pit_filings_count=4,
        recent_filing_forms=["10-Q"],
        dilution_risk_flag=False,
        as_of_ns=int(datetime(2026, 9, 15, 15, 0, tzinfo=UTC).timestamp() * 1e9),
    ).model_copy(update={"fundamental_quality_score": Decimal("20")})
    pb = conviction.SymbolPlaybackQualityInput(
        symbol="SMID",
        side="LONG",
        session="RTH",
        n_ignition_events=12,
        n_reconcile_events=12,
        ignition_1r_hit_rate=Decimal("0.65"),
        ignition_stop_survival_rate=Decimal("0.70"),
        research_conviction_score=Decimal("80"),
        fundamental_quality=fq,
    )
    opp = conviction.evaluate_symbol_opportunity_confidence(pb, sec_advisory_only=False)
    assert opp.fundamental_score < Decimal("35")
    assert opp.dilution_risk_flag is False
    assert opp.sec_advisory_only is False
    assert opp.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    signal = conviction.ConvictionSignalInput(
        symbol="SMID",
        as_of_ns=int(datetime(2026, 9, 15, 15, 0, tzinfo=UTC).timestamp() * 1e9),
        entry_price=Decimal("18.00"),
        research_conviction_score=Decimal("80"),
        realized_vol_annual=Decimal("0.25"),
        target_vol_annual=Decimal("0.30"),
        session="RTH",
        natr_pct=Decimal("0.015"),
    )
    live_dec = conviction.resolve_quality_confidence_auto_leverage(
        signal, opp, prefer_etf_proxy=False
    )
    arg_dec = conviction.resolve_quality_confidence_auto_leverage(
        signal, opp, prefer_etf_proxy=False, sec_advisory_only=True
    )
    flag_dec = conviction.resolve_quality_confidence_auto_leverage(
        signal,
        opp.model_copy(update={"sec_advisory_only": True}),
        prefer_etf_proxy=False,
    )
    # LIVE default keeps the sub-35 fundamental derate (scarce_cap x 0.35).
    assert live_dec.single_tranche_notional_pct < arg_dec.single_tranche_notional_pct
    # PAPER advisory-only lifts it identically via the arg or the opportunity flag.
    assert arg_dec.single_tranche_notional_pct == flag_dec.single_tranche_notional_pct
    assert arg_dec.single_tranche_notional_pct == Decimal("0.1000")


# ---------------------------------------------------------------------------
# 8. Lossless auto-gain PAPER fixes (exit reserve, hysteresis, partial fills)
# ---------------------------------------------------------------------------


def test_paper_stop_ratchet_uses_entry_pool_and_15bps_hysteresis(tmp_path: Path) -> None:
    lane = _fake_paper_lane(tmp_path, max_rpm=200)
    replaces: list[Any] = []

    def _fake_replace(order_id: Any, req: Any) -> Any:
        replaces.append((order_id, req.stop_price))
        return SimpleNamespace(
            id="child-2",
            status=OrderStatus.NEW,
            stop_price=str(req.stop_price),
            client_order_id=getattr(req, "client_order_id", "stop-2"),
            qty="10",
            filled_qty="0",
        )

    lane.broker_replace = _fake_replace
    # Drain the 180 entry/modify RPM pool completely while keeping all 20 exit-reserve slots intact.
    now_s = time.time()
    for _ in range(180):
        assert lane.rate_budget.try_consume(now_s, is_exit=False) is True

    parent = SimpleNamespace(
        id="parent-1",
        status=OrderStatus.FILLED,
        filled_qty="10",
        qty="10",
        filled_avg_price="100.00",
        filled_at=datetime.now(UTC) - timedelta(seconds=30),
    )
    child = SimpleNamespace(
        id="child-1",
        status=OrderStatus.NEW,
        stop_price="98.50",
        client_order_id="stop-1",
        qty="10",
        filled_qty="0",
    )
    guard = execution.Guard(
        lane=lane,
        client_id="noesis-test-1",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
        child=child,
    )
    guard.save = lambda *, reverse_intent=None: None  # type: ignore[method-assign]
    # Price rallies to 103.00: ratchet must NOT touch the 20 RPM exit reserve when entry pool full.
    guard.on_price(Decimal("103.00"), "RTH")
    assert replaces == []
    # Confirm all 20 exit-reserve slots remain untouched and consumable by real exits.
    for _ in range(20):
        assert lane.rate_budget.try_consume(now_s, is_exit=True) is True


def test_partial_fill_first_fill_utc_fallback_and_ttl_cancel_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TIER0_PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENABLED", "true")
    lane = _fake_paper_lane(tmp_path)
    t_fill = datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)
    parent = SimpleNamespace(
        id="p-partial",
        status=OrderStatus.PARTIALLY_FILLED,
        filled_qty="4",
        qty="10",
        filled_avg_price="100.00",
        filled_at=None,
        updated_at=t_fill,
    )
    guard = execution.Guard(
        lane=lane,
        client_id="noesis-partial-1",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
    )
    assert guard.first_fill_utc == t_fill
    guard.last_trade_ts = t_fill + timedelta(seconds=6)
    assert guard._early_below_entry_elapsed_secs() == Decimal("6.0")
    assert (
        guard._evaluate_adverse_below_entry_cut(
            Decimal("99.50"), Decimal("100.00"), eff_lock_tier=0, filled=Decimal("4"), session="RTH"
        )
        is True
    )

    # 4.0s TTL cancel on partially filled vs unfilled PendingEntryRepeg.
    canceled_ids: list[str] = []
    lane.broker_cancel = lambda oid: canceled_ids.append(str(oid))
    lane.trading_client = SimpleNamespace(
        get_order_by_id=lambda oid: SimpleNamespace(
            id=oid, status=OrderStatus.PARTIALLY_FILLED, filled_qty="3", qty="10"
        )
    )
    rp_partial = execution.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        client_order_id="cid-p",
        broker_order_id="ord-p",
        session="RTH",
        initial_limit_price=Decimal("100.00"),
        current_limit_price=Decimal("100.00"),
        hard_limit_price=Decimal("100.10"),
        qty=10,
        max_repegs=1,
        cadence_secs=1.5,
        last_repeg_mono=10.0,
        submitted_mono=10.0,
        ttl_secs=4.0,
        is_priority_fast_fill=True,
    )
    res_p = execution.reconcile_pending_entry_repeg(
        rp_partial, data=None, feed=DataFeed.SIP, now_mono=14.1, now_s=1000.0
    )
    assert res_p == "CANCEL_OUTCOME_UNKNOWN"
    assert not rp_partial.completed and rp_partial.filled_qty == 3
    assert canceled_ids == ["ord-p"]

    lane.trading_client = SimpleNamespace(
        get_order_by_id=lambda oid: SimpleNamespace(
            id=oid, status=OrderStatus.NEW, filled_qty="0", qty="10"
        )
    )
    rp_unfilled = execution.PendingEntryRepeg(
        lane=lane,
        symbol="MOD",
        side="LONG",
        client_order_id="cid-u",
        broker_order_id="ord-u",
        session="RTH",
        initial_limit_price=Decimal("100.00"),
        current_limit_price=Decimal("100.00"),
        hard_limit_price=Decimal("100.10"),
        qty=10,
        max_repegs=1,
        cadence_secs=1.5,
        last_repeg_mono=10.0,
        submitted_mono=10.0,
        ttl_secs=4.0,
        is_priority_fast_fill=True,
    )
    res_u = execution.reconcile_pending_entry_repeg(
        rp_unfilled, data=None, feed=DataFeed.SIP, now_mono=14.5, now_s=1000.0
    )
    assert res_u == "CANCEL_PENDING"
    assert not rp_unfilled.completed
    assert canceled_ids == ["ord-p", "ord-u"]


def test_sec_advisory_only_paper_vs_live_and_mode4_priority_score() -> None:
    pb = conviction.SymbolPlaybackQualityInput(
        symbol="NVDA",
        side="LONG",
        session="RTH",
        n_ignition_events=12,
        n_reconcile_events=12,
        ignition_1r_hit_rate=Decimal("0.65"),
        ignition_stop_survival_rate=Decimal("0.70"),
        fundamental_quality=conviction.FundamentalQualityProfile(
            as_of_ns=int(datetime(2026, 9, 15, 15, 0, tzinfo=UTC).timestamp() * 1e9),
            enforce_prewall=True,
            dilution_risk_flag=True,
            fundamental_quality_score=Decimal("50"),
        ),
    )
    live_opp = conviction.evaluate_symbol_opportunity_confidence(pb, sec_advisory_only=False)
    paper_opp = conviction.evaluate_symbol_opportunity_confidence(pb, sec_advisory_only=True)
    assert live_opp.sec_advisory_only is False and live_opp.sec_flags_order_eligible is True
    assert paper_opp.sec_advisory_only is True and paper_opp.sec_flags_order_eligible is False

    score = discovery.compute_potential_priority_score(
        vel_15s_per_min=1.2,
        vel_5m_per_min=0.4,
        consec_buyin_bars=4,
        buyin_vol_ratio=3.0,
        mode4_triggered=True,
        mtf_alignment_count=5,
        choppiness_index=42.0,
        tsmom_20d_aligned=True,
        macro_aligned=True,
        quality_tier="TIER_1",
        spread_bps=4.0,
        nbbo_age_s=1.0,
        anti_climax_state="CALM_NON_CHASED_ADMIT",
        upper_wick_frac=0.15,
        fire_num=0,
    )
    assert score == pytest.approx(100.0)


def test_paper_fb_policy_does_not_skip_lossless_stop_and_qty_resize_not_throttled(
    tmp_path: Path,
) -> None:
    # Write a compounding feedback policy file (legacy keys: inert, see below).
    policy_path = tmp_path / "compounding_feedback_policy.json"
    policy_path.write_text(
        '{"schema_version":"tier0.compounding-feedback-policy.v1",'
        '"generated_at_utc":"2026-12-09T15:00:00+00:00",'
        '"be_activation_r_multiple":1.2,"session_be_plus_fee_bps":{"RTH":10},"symbols":{}}',
        encoding="utf-8",
    )
    lane = _fake_paper_lane(tmp_path)
    replaces: list[Any] = []

    def _fake_replace(order_id: Any, req: Any) -> Any:
        replaces.append((order_id, getattr(req, "stop_price", None), getattr(req, "qty", None)))
        return SimpleNamespace(
            id="child-2",
            status=OrderStatus.NEW,
            stop_price=str(getattr(req, "stop_price", "100.15")),
            client_order_id=getattr(req, "client_order_id", "stop-2"),
            qty=str(getattr(req, "qty", "10")),
            filled_qty="0",
        )

    lane.broker_replace = _fake_replace
    parent = SimpleNamespace(
        id="p-fb",
        status=OrderStatus.FILLED,
        filled_qty="10",
        qty="10",
        filled_avg_price="100.00",
        filled_at=datetime.now(UTC) - timedelta(seconds=30),
    )
    child = SimpleNamespace(
        id="c-fb",
        symbol="NVDA",
        type="stop",
        side="sell",
        status=OrderStatus.NEW,
        stop_price="98.50",
        client_order_id="stop-fb-1",
        qty="10",
        filled_qty="0",
    )
    lane.trading_client.get_order_by_id = lambda _oid: child
    guard = execution.Guard(
        lane=lane,
        client_id="noesis-fb-1",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.50"),
        stop=Decimal("98.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=parent,
        child=child,
    )
    guard.save = lambda *, reverse_intent=None: None  # type: ignore[method-assign]
    guard.fetch = lambda: None  # type: ignore[method-assign]
    # This legacy-keyed payload never validates, so fb_policy_active stays False and the
    # PAPER 45/40 bps default applies (an explicit valid policy is honored verbatim; see
    # test_execution_closed_loop_gates). Gain +50 bps (> 45 bps PAPER cap) must tighten.
    assert cf.load_compounding_feedback_policy(tmp_path) is None
    guard.on_price(Decimal("100.50"), "RTH")
    assert guard.stop > Decimal("98.50")
    assert len(replaces) == 1

    # Partial-fill qty growth resize on PAPER must NOT be deferred by REPLACE_THROTTLED.
    guard.child = None
    guard.last_stop_replace_mono = time.monotonic()  # within cadence window
    open_stop = SimpleNamespace(
        id="c-fb",
        symbol="NVDA",
        side="sell",
        type="stop",
        order_type="stop",
        status=OrderStatus.NEW,
        stop_price="100.15",
        client_order_id="stop-fb-1",
        qty="4",
        filled_qty="0",
        time_in_force="gtc",
    )
    lane.trading_client.get_order_by_id = lambda _oid: open_stop
    actions = execution._ensure_guard_stop_coverage(
        lane,
        guard,
        position_qty=Decimal("10"),
        qty_available=Decimal("6"),
        current_price=Decimal("100.50"),
        open_orders=[open_stop],
        session="RTH",
        now_utc=datetime.now(UTC),
    )
    assert all("REPLACE_THROTTLED" not in a for a in actions)
    assert "ALPACA_PA1:NVDA:STOP_RESIZED" in actions
    assert any(qty == 10 for _, _, qty in replaces)

    # Also exercise Mode 4 Lee-Ready polars frame: 6 quiet base bars -> 3 green buy-in bars.
    t0_ns = int(datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    bars_df = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "timestamp_ns": t0_ns + i * 60_000_000_000,
                "t_close_ns": t0_ns + (i + 1) * 60_000_000_000,
                "open": 100.0 if i < 6 else 100.0 + (i - 5) * 0.2,
                "high": 100.1 if i < 6 else 100.25 + (i - 5) * 0.2,
                "low": 99.9 if i < 6 else 99.95 + (i - 5) * 0.2,
                "close": 100.0 if i < 6 else 100.20 + (i - 5) * 0.2,
                "volume": 5000.0 if i < 6 else 15000.0,
                "buy_volume": 2500.0 if i < 6 else 12000.0,
                "sell_volume": 2500.0 if i < 6 else 3000.0,
                "trade_count": 20,
            }
            for i in range(9)
        ]
    )
    m4 = discovery.detect_consec_concession_volume_buyin(
        bars_df, symbol="NVDA", interval="1m", buy_vol_source="LEE_READY_QUOTE"
    )
    assert m4["triggered"] is True
    assert m4["mode4_subpattern"] == "CONSEC_BUYIN_WAVE"
    assert m4["buy_vol_source"] == "LEE_READY_QUOTE"


def test_wildcard_bar_gating_eviction_and_entry_clock_env_wiring() -> None:
    """Audit P1 fixes: wildcard bars('*') never flood buffer; entry sites pass now_s & env."""
    keep_set = {"NVDA", "MOD", "SPY", "QQQ"}
    t0 = datetime(2026, 12, 9, 15, 0, 0, tzinfo=UTC)
    buf = execution.LiveMTFSyncBuffer()
    # Simulate 300 wildcard bars arriving while split_wildcard_active=True on PAPER.
    for idx in range(300):
        sym = "NVDA" if idx == 0 else f"WILD{idx:03d}"
        bar = {
            "symbol": sym,
            "open": 10.0,
            "high": 10.2,
            "low": 9.9,
            "close": 10.1,
            "volume": 1000.0,
            "timestamp": t0,
        }
        if execution.should_buffer_stream_bar(
            bar, active_symbols=keep_set, split_wildcard_active=True
        ):
            buf.on_bar(bar, interval="1m", feed=DataFeed.SIP, is_updated=False)
    assert buf.snapshot_summary()["symbols_count"] == 1
    snap = buf.snapshot_symbol_clocks_and_closed_bars(
        as_of_utc=(t0 + timedelta(minutes=2)).isoformat(),
        subscribed_symbols=sorted(keep_set),
    )
    assert set(snap["symbols"].keys()) <= keep_set

    # When split_wildcard_active=False, non-split bars still buffer normally.
    assert (
        execution.should_buffer_stream_bar(
            {"symbol": "OTHER"}, active_symbols=keep_set, split_wildcard_active=False
        )
        is True
    )

    # Verify run_execution wires:
    # 1. should_buffer_stream_bar in process_bar and unconditional PAPER evict_unsubscribed.
    # 2. now_s=now.timestamp() on both farm.route_situations and lane.submit_guarded_entry.
    # 3. environment context into evaluate_mtf_decisive_entry.
    src = inspect.getsource(execution.run_execution)
    assert "should_buffer_stream_bar(" in src
    assert "if not is_live or applied_removed:" in src
    assert 'dict(row, environment="LIVE" if is_live else "PAPER")' in src
    idx_route2 = src.index("entry_plan = farm.route_situations(")
    assert "now_s=now.timestamp()" in src[idx_route2 : idx_route2 + 650]
    idx_submit = src.index("res, parent = _submit_supervised_entry(")
    handoff = inspect.getsource(execution._submit_supervised_entry)
    assert "lane.submit_guarded_entry(handoff_pending=True, **params)" in handoff
    idx_submit_end = src.index("except APIError as exc:", idx_submit)
    assert "now_s=now.timestamp()" in src[idx_submit:idx_submit_end]


# ---------------------------------------------------------------------------
# 9. R2 fix pass: R1 P1-1..P1-5 + CI-regression helpers (offline, behavioral)
# ---------------------------------------------------------------------------


def _feed_bars(sym: str, iv: str, count: int) -> dict[int, dict[str, Any]]:
    iv_ns = tfs.INTRADAY_INTERVAL_SECONDS[iv] * 1_000_000_000
    t0_ns = int(datetime(2026, 12, 7, 14, 30, tzinfo=UTC).timestamp() * 1e9)
    return {
        t0_ns + i * iv_ns: {
            "open": 10.0,
            "high": 10.2,
            "low": 9.9,
            "close": 10.1,
            "volume": 1000.0,
            "_pv": 10_100.0,
            "trade_count": 25,
            "feed": "sip",
            "finality_source": "alpaca_stream_closed_bar",
        }
        for i in range(count)
    }


def _feed_snapshot(max_emitted_bars: Any = None) -> dict[str, Any]:
    bars = {("NVDA", iv): _feed_bars("NVDA", iv, 150) for iv in tfs.INTRADAY_TIMEFRAME_SLOTS}
    kwargs: dict[str, Any] = {}
    if max_emitted_bars is not None:
        kwargs["max_emitted_bars"] = max_emitted_bars
    return tfs.build_symbol_clocks_and_closed_bars_snapshot(
        bars=bars,
        quotes={},
        last_feed_event={},
        last_trade_utc={},
        last_quote_utc={},
        last_bar_utc={},
        symbol_feed={"NVDA": "sip"},
        revising_slots={},
        interval_ns_map={
            iv: secs * 1_000_000_000 for iv, secs in tfs.INTRADAY_INTERVAL_SECONDS.items()
        },
        **kwargs,
    )


def _closed_counts(snap: dict[str, Any]) -> dict[str, int]:
    closed = snap["symbols"]["NVDA"]["closed_bars"]
    return {iv: len(closed.get(iv, ())) for iv in tfs.INTRADAY_TIMEFRAME_SLOTS}


def test_p1_1_terminal_feed_keeps_120_closed_1m_bars_for_closed_1h_rollup() -> None:
    # Default: 1m keeps 120 bars (two full CLOSED hours of 1m), coarser intervals stay bounded.
    assert _closed_counts(_feed_snapshot()) == {"1m": 120, "5m": 48, "15m": 32, "1h": 30}
    closed_1m = _feed_snapshot()["symbols"]["NVDA"]["closed_bars"]["1m"]
    # The most recent bars survive and >= 60 contiguous 1m bars cover a full CLOSED 1h.
    assert closed_1m[-1]["bucket_start_ns"] - closed_1m[-60]["bucket_start_ns"] == 59 * 60 * 10**9
    # A scalar cap still applies to every interval; a mapping overrides only listed intervals.
    assert _closed_counts(_feed_snapshot(7)) == {"1m": 7, "5m": 7, "15m": 7, "1h": 7}
    assert _closed_counts(_feed_snapshot({"1h": 5})) == {"1m": 120, "5m": 48, "15m": 32, "1h": 5}
    for bad in (0, -1, {"1m": 0}, {"5m": True}):
        with pytest.raises(ValueError, match="max_emitted_bars"):
            _feed_snapshot(bad)


def _mode4b_frame(
    *, vol_scale: float = 1.0, reclaim_tc: int = 40, with_tc: bool = True
) -> pl.DataFrame:
    t0 = int(datetime(2026, 12, 9, 15, 0, tzinfo=UTC).timestamp() * 1e9)
    rows: list[tuple[float, float, float, float, float, int]] = []
    px = 100.0
    for i in range(20):  # impulse leg: alternating up/down, net higher
        o = px
        if i % 2 == 0:
            px += 0.35
            rows.append((o, px + 0.02, o - 0.02, px, 10_000.0, 40))
        else:
            px -= 0.15
            rows.append((o, o + 0.02, px - 0.02, px, 9_000.0, 40))
    for _ in range(2):  # controlled concession on contracting volume
        o = px
        px -= 0.20
        rows.append((o, o + 0.02, px - 0.02, px, 4_000.0, 40))
    for _ in range(3):  # reclaim bars closing near their highs
        o = px
        px += 0.30
        rows.append((o, px + 0.01, o - 0.01, px, 12_000.0, reclaim_tc))
    data: list[dict[str, Any]] = []
    for i, (o, h, lo, c, v, tc) in enumerate(rows):
        rec: dict[str, Any] = {
            "timestamp_ns": t0 + i * 60_000_000_000,
            "t_close_ns": t0 + (i + 1) * 60_000_000_000,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": v * vol_scale,
        }
        if with_tc:
            rec["trade_count"] = tc
        data.append(rec)
    return pl.DataFrame(data)


def test_p1_2_mode4b_requires_min_trade_count_and_reclaim_dollar_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate the 4B structural gates under test from the OBV/ADOSC/CMF/MFI flow confirmations.
    monkeypatch.setattr(
        discovery,
        "compute_high_technical_leader_indicators",
        lambda *_a, **_kw: {"obv_slope_3": 1.0, "adosc": 1.0, "cmf_20": 0.2, "mfi": 60.0},
    )
    ok = discovery.detect_consec_concession_volume_buyin(_mode4b_frame(), interval="1m")
    assert ok["triggered"] is True
    assert ok["mode4_subpattern"] == "CONCESSION_ABSORPTION_BUYIN"
    assert ok["reclaim_dollar_vol"] >= 250_000.0

    # Same geometry at 5% of the volume: reclaim dollar volume < $250k fails closed.
    thin = discovery.detect_consec_concession_volume_buyin(
        _mode4b_frame(vol_scale=0.05), interval="1m"
    )
    assert thin["triggered"] is False
    assert 0.0 < thin["reclaim_dollar_vol"] < 250_000.0
    assert "MODE4B_NOT_MET" in thin["reasons"]

    # Reclaim bars below the 1m min trade count (10) never count as reclaim bars.
    low_tc = discovery.detect_consec_concession_volume_buyin(
        _mode4b_frame(reclaim_tc=5), interval="1m"
    )
    assert low_tc["triggered"] is False
    assert low_tc["reasons"][-1] == "MODE4B_NOT_MET"
    assert "reclaim_dollar_vol" not in low_tc

    # Missing trade_count fails closed instead of being fabricated.
    no_tc = discovery.detect_consec_concession_volume_buyin(
        _mode4b_frame(with_tc=False), interval="1m"
    )
    assert no_tc["triggered"] is False
    assert no_tc["reasons"] == ["TRADE_COUNT_UNAVAILABLE"]

    # The scanner radar only forwards trade_count when every closed bar attests a valid one.
    src = inspect.getsource(sc.ExtremeMoverScanner)
    assert '"trade_count": [int(_f(_ga(b, "trade_count"), 0.0)) for b in closed]' not in src
    assert 'frame_cols["trade_count"]' in src


def test_p1_3_true_avwap_upgrade_propagates_and_merge_never_downgrades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sc,
        "compute_closed_bar_true_avwap",
        lambda bars, **_kw: 100.0 if bars else None,
    )
    snap_meta: dict[str, dict[str, Any]] = {
        "NVDA": {"last_price": 102.0, "prev_close": 95.0, "daily_change_pct": 7.4},
        "AMD": {"last_price": 50.0, "prev_close": 48.0, "daily_change_pct": 4.2},
    }
    full_top = [
        {"symbol": "NVDA", "is_true_anchored_vwap": False, "avwap_price": 99.0},
        {"symbol": "AMD", "is_true_anchored_vwap": False, "avwap_price": 49.0},
    ]
    early_top = [{"symbol": "NVDA", "is_true_anchored_vwap": False}]
    sc._apply_closed_bar_true_avwap_upgrades(
        snap_meta, {"NVDA": [object()], "AMD": []}, (full_top, early_top)
    )
    expected = {
        "is_true_anchored_vwap": True,
        "vwap_anchor_kind": "SWING_EXTREME_AVWAP_CLOSED_1M",
        "avwap_trigger_price": 100.0,
        "avwap_price": 100.0,
        "avwap_dist_pct": 2.0,
    }
    for row in (snap_meta["NVDA"], full_top[0], early_top[0]):
        assert {k: row[k] for k in expected} == expected
    # No attested bars: the honest dvwap fallback stays untouched everywhere.
    assert "vwap_anchor_kind" not in snap_meta["AMD"]
    assert full_top[1] == {"symbol": "AMD", "is_true_anchored_vwap": False, "avwap_price": 49.0}

    # A later daily-VWAP hint row never downgrades the true AVWAP fields; others still merge.
    merged = sc._merge_first_hint_rows(
        [
            {
                "symbol": "nvda",
                "is_true_anchored_vwap": False,
                "vwap_anchor_kind": "DAILY_VWAP_PROXY",
                "avwap_price": 99.0,
                "avwap_dist_pct": 3.0,
                "score": 88.0,
            }
        ],
        snap_meta,
    )
    assert {k: merged["NVDA"][k] for k in expected} == expected
    assert merged["NVDA"]["score"] == 88.0
    # A hint that is itself a true AVWAP may refresh the fields.
    refreshed = sc._merge_first_hint_rows(
        [{"symbol": "NVDA", "is_true_anchored_vwap": True, "avwap_price": 100.5}], snap_meta
    )
    assert refreshed["NVDA"]["avwap_price"] == 100.5


def test_p1_4_short_velocity_accelerating_is_side_aware() -> None:
    # SHORT: signed velocities are negative while falling; a faster 15s drop accelerates.
    assert discovery._velocity_accelerating(-3.0, -1.0, is_long=False) is True
    assert discovery._velocity_accelerating(-0.5, -1.0, is_long=False) is False
    # LONG is unchanged.
    assert discovery._velocity_accelerating(3.0, 1.0, is_long=True) is True
    assert discovery._velocity_accelerating(0.5, 1.0, is_long=True) is False
    src = inspect.getsource(discovery.detect_early_second_breaking_points)
    assert "velocity_accelerating=_velocity_accelerating(vel_15s, vel_5m, is_long=is_long)" in src


def test_p1_5_sec_advisory_only_preserves_smid_conviction_while_live_demotes() -> None:
    fq = conviction.compute_fundamental_quality_profile(
        filer_category="Non-accelerated Filer",
        public_float_usd=400_000_000,
        shares_outstanding=50_000_000,
        market_cap_usd=900_000_000,
        ref_price=18,
        sec_pit_filings_count=4,
        recent_filing_forms=["S-1", "424B3"],
        dilution_risk_flag=True,
        as_of_ns=int(datetime(2026, 9, 15, 15, 0, tzinfo=UTC).timestamp() * 1e9),
    )
    assert fq.dilution_risk_flag is True
    pb = conviction.SymbolPlaybackQualityInput(
        symbol="SMID",
        side="LONG",
        session="RTH",
        n_ignition_events=12,
        n_reconcile_events=12,
        ignition_1r_hit_rate=Decimal("0.65"),
        ignition_stop_survival_rate=Decimal("0.70"),
        research_conviction_score=Decimal("80"),
        fundamental_quality=fq,
    )
    live_opp = conviction.evaluate_symbol_opportunity_confidence(pb, sec_advisory_only=False)
    paper_opp = conviction.evaluate_symbol_opportunity_confidence(pb, sec_advisory_only=True)
    # LIVE keeps the SEC-penalized fundamental score and demotes to the scarce tier.
    assert live_opp.fundamental_score == fq.fundamental_quality_score
    assert live_opp.fundamental_score < Decimal("80")
    assert live_opp.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    # PAPER advisory-only: dilution hygiene never leaks into fundamental_score / confidence.
    assert paper_opp.fundamental_score == Decimal("80.0000")
    assert paper_opp.leverage_tier != "SCARCE_OR_LOW_CONFIDENCE"
    assert paper_opp.confidence_score > live_opp.confidence_score
    assert paper_opp.symbol_quality_score > live_opp.symbol_quality_score

    # A sub-35 fundamental profile still demotes LIVE but not PAPER advisory-only.
    low_fq = pb.model_copy(
        update={
            "fundamental_quality": fq.model_copy(
                update={"fundamental_quality_score": Decimal("20")}
            )
        }
    )
    live_low = conviction.evaluate_symbol_opportunity_confidence(low_fq, sec_advisory_only=False)
    paper_low = conviction.evaluate_symbol_opportunity_confidence(low_fq, sec_advisory_only=True)
    assert live_low.fundamental_score == Decimal("20")
    assert live_low.confidence_score <= Decimal("0.42")
    assert paper_low.fundamental_score == Decimal("80.0000")
    assert paper_low.confidence_score == paper_opp.confidence_score


def test_check_clock_honors_substituted_broker_clock_skew_probe() -> None:
    # The default probe reads skew and the market-open flag in one broker call.
    assert execution._DEFAULT_MEASURE_BROKER_CLOCK_SKEW is execution._measure_broker_clock_skew
    clock = SimpleNamespace(timestamp=datetime.now(UTC), is_open=True)
    broker = SimpleNamespace(get_clock=lambda: clock)
    skew, is_open = execution._measure_broker_clock_skew_and_open(broker)
    assert is_open is True and skew is not None and abs(skew) < Decimal("1")
    assert execution._measure_broker_clock_skew(broker) is not None
    # check_clock() dispatches to a monkeypatched module-level probe instead of bypassing it.
    src = inspect.getsource(execution.run_execution)
    idx = src.index("def check_clock()")
    body = src[idx : src.index("def _file_stat_sig", idx)]
    assert "if _measure_broker_clock_skew is _DEFAULT_MEASURE_BROKER_CLOCK_SKEW:" in body
    assert "skew = _measure_broker_clock_skew(lane.trading_client)" in body
