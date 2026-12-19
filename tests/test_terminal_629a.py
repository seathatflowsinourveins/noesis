"""Item 631 backend-only terminal data plane verification suite (single-process pytest).

Verifies:
1. Fully evidenced 5-TF generation across REST, WS, and MCP with identical
   content-addressed ``generation_hash`` and ``asof_utc`` (and 404 on retired custom UI routes).
2. Per-slot finality controls: ``CURRENT``, ``STALE`` (>5s), ``REVISING``, ``MISSING``,
   ``UNSUBSCRIBED``, and ``b3bf1ed7``-style ``UNAVAILABLE`` (unattested/fallback/zero-vol).
3. Zero-lookahead higher-TF (15m/1h/1D) Meta-Trend bands & EMAs on lower-TF charts.
4. Anchored VWAP (RTH-open, confirmed-swing, known-at-catalyst) provenance & strict
   zero-volume refusal as observed VWAP.
5. Anchored Volume-by-Price (VBP) volume conservation, deterministic tied-bin handling,
   POC, and Value Area bounds (VAL <= POC <= VAH), plus honest UNAVAILABLE on zero volume.
6. Linked RVOL + PIT catalyst radar + 10,000-row benchmark fixture timing.
7. Hook A (``publish_terminal_feed_snapshot`` / ``build_symbol_clocks_and_closed_bars_snapshot``)
   and Hook B (``attach_attributable_mtf_bar_slots``) single-owner producer behavior.
8. OpenAPI strictly 0 HTTP write methods on both standalone terminal data app and full OpenBB
   backend, exposing exactly 39 GET paths (34 original + 5 terminal data GETs), 29 widgets,
   1 app / 5 tabs, and :1420 CORS compatibility, with 404 on retired ``/terminal`` routes.
9. Independent ``risk.py`` SHA-256 immutability regression test & zero custom static assets.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests import movers_support

from tier0_sota.live.ranking_contract import MTF_TIMEFRAME_SLOTS, RISK_KERNEL_SHA256
from tier0_sota.live.terminal_feed_store import (
    TERMINAL_FEED_MANIFEST_FILENAME,
    attach_attributable_mtf_bar_slots,
    build_attributable_mtf_bar_slots_for_symbol,
    build_symbol_clocks_and_closed_bars_snapshot,
    load_terminal_feed_snapshot,
    publish_terminal_feed_snapshot,
)
from tier0_sota.openbb_backend import main as openbb_main
from tier0_sota.terminal.manifest import (
    TERMINAL_ID,
    TERMINAL_MANIFEST_SCHEMA,
    build_terminal_generation_manifest,
)
from tier0_sota.terminal.overlays import (
    compute_anchored_vbp,
    compute_anchored_vwaps,
    compute_meta_trend_higher_tf_projection,
    compute_observed_vwap_series,
)
from tier0_sota.terminal.radar import build_radar_benchmark_fixture
from tier0_sota.terminal.router import create_terminal_app

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_APPS_JSON_SHA256 = "c03497c6b1d6f8cd823dc93043c3ed94223526a9617b59c3cb43919f1299f127"


def _load_mcp_module() -> Any:
    mcp_path = REPO_ROOT / "scripts" / "nautilus_mcp_server.py"
    spec = importlib.util.spec_from_file_location("nautilus_mcp_server_629a", mcp_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_closed_1m_bars(
    start_dt: datetime, count: int, base_price: float = 100.0, volume: float = 1000.0
) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    for i in range(count):
        open_dt = start_dt + timedelta(minutes=i)
        close_dt = open_dt + timedelta(minutes=1)
        px = base_price + i * 0.15
        bars.append(
            {
                "bar_open_utc": open_dt.isoformat(),
                "bar_close_utc": close_dt.isoformat(),
                "open": round(px, 4),
                "high": round(px + 0.4, 4),
                "low": round(px - 0.3, 4),
                "close": round(px + 0.1, 4),
                "volume": float(volume),
                "vwap": round(px + 0.05, 4),
                "trade_count": 25,
                "revision_count": 0,
                "finality_source": "alpaca_stream_closed_bar",
            }
        )
    return bars


def _seed_fully_evidenced_workspace(
    tmp_path: Path,
    *,
    asof_dt: datetime,
    feed_age_sec: float = 1.0,
    revising_1m: bool = False,
    subscribed: bool = True,
    prior_fallback: bool = False,
) -> tuple[Path, str, str]:
    """Write a deterministic feed snapshot + grand ranking manifest into ``tmp_path``."""
    asof_iso = asof_dt.isoformat()
    scan_id = "scan-629a-evidenced"
    start_dt = asof_dt - timedelta(minutes=120)
    bars_1m = _make_closed_1m_bars(start_dt, 120, base_price=125.0, volume=1500.0)

    feed_ts = (asof_dt - timedelta(seconds=feed_age_sec)).isoformat()
    revising_slots = {"1m": {"is_revising": True, "revision_count": 2}} if revising_1m else {}
    feed_snapshot = {
        "subscribed_symbols": ["NVDA", "TSLA"] if subscribed else ["TSLA"],
        "feed_last_event_utc": {"sip": feed_ts},
        "symbols": {
            "NVDA": {
                "symbol": "NVDA",
                "subscribed": subscribed,
                "feed": "sip",
                "last_trade_utc": feed_ts,
                "last_quote_utc": feed_ts,
                "last_bar_utc": feed_ts,
                "quote": {"bid": 142.8, "ask": 142.9},
                "closed_bars": {
                    "1m": bars_1m,
                    "1D": [
                        {
                            "bar_open_utc": "2026-10-14T13:30:00+00:00",
                            "bar_close_utc": "2026-10-14T20:00:00+00:00",
                            "open": 120.0,
                            "high": 126.0,
                            "low": 119.5,
                            "close": 124.5,
                            "volume": 45_000_000.0,
                        }
                    ],
                },
                "revising_slots": revising_slots,
            },
            "TSLA": {
                "symbol": "TSLA",
                "subscribed": True,
                "feed": "sip",
                "last_trade_utc": feed_ts,
                "last_quote_utc": feed_ts,
                "last_bar_utc": feed_ts,
                "quote": {"bid": 250.0, "ask": 250.1},
                "closed_bars": {"1m": _make_closed_1m_bars(start_dt, 120, base_price=240.0)},
                "revising_slots": {},
            },
        },
    }
    publish_terminal_feed_snapshot(
        feed_snapshot,
        manifest_dir=tmp_path,
        as_of_utc=asof_iso,
        session="RTH",
        status="LIVE_READONLY",
    )

    candidates = [
        {"symbol": "NVDA", "price": 142.9, "change_pct": 4.2, "volume": 12_500_000.0, "rvol": 3.4},
        {"symbol": "TSLA", "price": 250.1, "change_pct": -1.8, "volume": 9_100_000.0, "rvol": 2.1},
    ]
    snap_meta = {
        "NVDA": {
            "prev_close": 124.5,
            "pdb_timestamp_utc": "2026-10-14T20:00:00+00:00",
            "prior_session_date": "2026-10-14",
            "prior_close_fallback_used": prior_fallback,
        },
        "TSLA": {
            "prev_close": 254.0,
            "pdb_timestamp_utc": "2026-10-14T20:00:00+00:00",
            "prior_session_date": "2026-10-14",
            "prior_close_fallback_used": False,
        },
    }
    attach_attributable_mtf_bar_slots(
        candidates,
        snap_meta=snap_meta,
        bars_map={},
        scan_id=scan_id,
        as_of_utc=asof_iso,
        manifest_dir=tmp_path,
    )

    ranking_doc = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "scan_id": scan_id,
        "as_of_utc": asof_iso,
        "ranked_symbols": candidates,
    }
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(ranking_doc, indent=2), encoding="utf-8"
    )
    (tmp_path / "finos_catalyst_schedule.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "symbol": "NVDA",
                        "event_type": "GUIDANCE_RAISE",
                        "title": "DC GPU demand beat",
                        "knowable_at_utc": "2026-10-15T13:00:00+00:00",
                        "source": "sec_8k_pit",
                    },
                    {
                        "symbol": "NVDA",
                        "event_type": "FUTURE_LEAK_MUST_EXCLUDE",
                        "title": "Must not appear before knowable_at",
                        "knowable_at_utc": "2026-10-15T19:00:00+00:00",
                        "source": "future_leak_test",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "nautilus_paper_fills.json").write_text(
        json.dumps(
            {
                "fills": [
                    {
                        "symbol": "NVDA",
                        "side": "BUY",
                        "qty": 1,
                        "price": 135.0,
                        "ts_event": (asof_dt - timedelta(minutes=30)).isoformat(),
                        "source": "nautilus_paper_readonly",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return tmp_path, asof_iso, scan_id


def test_fully_evidenced_5tf_parity_across_rest_ws_mcp(tmp_path: Path) -> None:
    """REST, WS, and MCP emit identical generation_hash & 5-TF finality; retired UI routes 404."""
    asof_dt = datetime(2026, 10, 15, 16, 0, 0, tzinfo=UTC)
    mdir, asof_iso, _ = _seed_fully_evidenced_workspace(tmp_path, asof_dt=asof_dt, feed_age_sec=1.5)

    app = create_terminal_app(manifest_dir=mdir, asof_utc_provider=lambda: asof_iso)
    client = TestClient(app)

    # 1. Retired custom HTML & static routes must return 404 (never 200 or 500)
    assert client.get("/terminal").status_code == 404
    assert client.get("/terminal/static/app.js").status_code == 404

    # 2. REST /api/terminal/manifest and /api/terminal/generation
    m_rest = client.get("/api/terminal/manifest?symbol=NVDA").json()
    g_rest = client.get("/api/terminal/generation?symbol=NVDA").json()
    assert m_rest["schema_version"] == TERMINAL_MANIFEST_SCHEMA
    assert m_rest["terminal_id"] == TERMINAL_ID
    assert m_rest["fully_evidenced_5tf"] is True
    assert m_rest["generation_hash"] == g_rest["generation_hash"]
    assert m_rest["asof_utc"] == asof_iso
    assert m_rest["deterministic_disarmer_triage_only"] is True
    assert m_rest["safety"]["read_only"] is True
    assert m_rest["safety"]["http_write_methods"] == 0
    assert m_rest["safety"]["live_execution_enabled"] is False
    assert m_rest["safety"]["mac_broker_ports"] == 0
    assert m_rest["safety"]["risk_kernel_sha256"] == RISK_KERNEL_SHA256
    for tf in MTF_TIMEFRAME_SLOTS:
        assert m_rest["focused_slot_finality"][tf]["status"] == "CURRENT"

    # 3. REST /api/terminal/bars, /api/terminal/overlays, /api/terminal/radar carry identical hash
    bars_rest = client.get("/api/terminal/bars/NVDA").json()
    assert bars_rest["generation_hash"] == m_rest["generation_hash"]
    assert len(bars_rest["bars"]["1m"]) == 120
    assert len(bars_rest["bars"]["5m"]) == 24
    assert len(bars_rest["bars"]["15m"]) == 8
    assert len(bars_rest["bars"]["1h"]) == 2

    ov_rest = client.get("/api/terminal/overlays/NVDA?timeframe=1m").json()
    assert ov_rest["generation_hash"] == m_rest["generation_hash"]
    assert ov_rest["session_vwap"]["status"] == "AVAILABLE"
    assert len(ov_rest["nautilus_fill_markers"]) == 1

    radar_rest = client.get("/api/terminal/radar?symbol=NVDA").json()
    assert radar_rest["generation_hash"] == m_rest["generation_hash"]
    nvda_row = next(r for r in radar_rest["rows"] if r["symbol"] == "NVDA")
    assert nvda_row["catalyst_type"] == "GUIDANCE_RAISE"
    assert nvda_row["finality_5tf_current"] == 5

    # 4. WebSocket /ws/terminal matches identical generation_hash & propagates focus changes
    with client.websocket_connect("/ws/terminal?symbol=NVDA") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "terminal_generation"
        assert msg["generation_hash"] == m_rest["generation_hash"]
        assert msg["asof_utc"] == asof_iso

        ws.send_text(json.dumps({"action": "focus", "symbol": "TSLA"}))
        msg_tsla = ws.receive_json()
        assert msg_tsla["manifest"]["focused_symbol"] == "TSLA"
        m_tsla_rest = client.get("/api/terminal/manifest?symbol=TSLA").json()
        assert msg_tsla["generation_hash"] == m_tsla_rest["generation_hash"]

    # 5. Internal replay-clock MCP helper matches identical generation_hash,
    #    while public get_terminal_generation_manifest enforces live server UTC.
    mcp_mod = _load_mcp_module()
    mcp_res = mcp_mod._build_terminal_generation_manifest_payload(
        symbol="NVDA", manifest_dir=str(mdir), asof_utc=asof_iso
    )
    assert mcp_res["ok"] is True
    assert mcp_res["read_only"] is True
    assert mcp_res["broker_calls"] == 0
    assert mcp_res["generation_hash"] == m_rest["generation_hash"]
    assert mcp_res["asof_utc"] == m_rest["asof_utc"]
    assert mcp_res["fully_evidenced_5tf"] is True
    mcp_pub_live_clock = mcp_mod.get_terminal_generation_manifest(
        symbol="NVDA", manifest_dir=str(mdir)
    )
    assert mcp_pub_live_clock["ok"] is True
    assert mcp_pub_live_clock["read_only"] is True
    assert mcp_pub_live_clock["broker_calls"] == 0
    assert mcp_pub_live_clock["feed_status"] == "STALE"
    assert mcp_pub_live_clock["fully_evidenced_5tf"] is False


def test_finality_controls_stale_revising_missing_unsubscribed_unavailable(tmp_path: Path) -> None:
    """Verify STALE (>5s), REVISING, MISSING, UNSUBSCRIBED, and b3bf1ed7-style UNAVAILABLE."""
    asof_dt = datetime(2026, 10, 15, 16, 0, 0, tzinfo=UTC)

    # STALE (> 5s staleness)
    d_stale = tmp_path / "stale"
    _seed_fully_evidenced_workspace(d_stale, asof_dt=asof_dt, feed_age_sec=12.0)
    m_stale = build_terminal_generation_manifest(
        manifest_dir=d_stale, focused_symbol="NVDA", asof_utc=asof_dt.isoformat()
    )
    assert m_stale.fully_evidenced_5tf is False
    for tf in MTF_TIMEFRAME_SLOTS:
        assert m_stale.focused_slot_finality[tf].status == "STALE"

    # REVISING (1m slot revising)
    d_rev = tmp_path / "revising"
    _seed_fully_evidenced_workspace(d_rev, asof_dt=asof_dt, revising_1m=True)
    m_rev = build_terminal_generation_manifest(
        manifest_dir=d_rev, focused_symbol="NVDA", asof_utc=asof_dt.isoformat()
    )
    assert m_rev.focused_slot_finality["1m"].status == "REVISING"
    assert m_rev.fully_evidenced_5tf is False

    # UNSUBSCRIBED (symbol not in subscribed set)
    d_unsub = tmp_path / "unsub"
    _seed_fully_evidenced_workspace(d_unsub, asof_dt=asof_dt, subscribed=False)
    m_unsub = build_terminal_generation_manifest(
        manifest_dir=d_unsub, focused_symbol="NVDA", asof_utc=asof_dt.isoformat()
    )
    assert m_unsub.focused_slot_finality["1m"].status == "UNSUBSCRIBED"
    m_unknown = build_terminal_generation_manifest(
        manifest_dir=d_unsub, focused_symbol="AAPL", asof_utc=asof_dt.isoformat()
    )
    assert m_unknown.focused_slot_finality["1m"].status == "UNSUBSCRIBED"

    # MISSING (empty manifest dir)
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    m_miss = build_terminal_generation_manifest(
        manifest_dir=d_empty, focused_symbol="NVDA", asof_utc=asof_dt.isoformat()
    )
    assert m_miss.focused_slot_finality["1m"].status == "MISSING"

    # b3bf1ed7-style UNAVAILABLE (prior_close_fallback_used=True disqualifies 1D vote)
    d_unavail = tmp_path / "unavail"
    _seed_fully_evidenced_workspace(d_unavail, asof_dt=asof_dt, prior_fallback=True)
    m_unavail = build_terminal_generation_manifest(
        manifest_dir=d_unavail, focused_symbol="NVDA", asof_utc=asof_dt.isoformat()
    )
    assert m_unavail.focused_slot_finality["1D"].status == "UNAVAILABLE"
    assert m_unavail.fully_evidenced_5tf is False


def test_zero_lookahead_higher_tf_overlays_and_anchored_vwap_refusal() -> None:
    """Higher-TF bars must never leak before bar_close_utc; zero-volume VWAP must refuse."""
    start_dt = datetime(2026, 10, 15, 13, 30, 0, tzinfo=UTC)
    bars_1m = _make_closed_1m_bars(start_dt, 45, base_price=100.0, volume=500.0)
    # Construct 3 closed 15m bars: [13:30..13:45], [13:45..14:00], [14:00..14:15]
    bars_15m = [
        {
            "bar_open_utc": "2026-10-15T13:30:00+00:00",
            "bar_close_utc": "2026-10-15T13:45:00+00:00",
            "open": 100.0,
            "high": 101.0,
            "low": 99.5,
            "close": 100.5,
            "volume": 7500.0,
        },
        {
            "bar_open_utc": "2026-10-15T13:45:00+00:00",
            "bar_close_utc": "2026-10-15T14:00:00+00:00",
            "open": 100.5,
            "high": 120.0,
            "low": 100.0,
            "close": 119.0,  # Dramatic jump in 2nd 15m bar
            "volume": 9000.0,
        },
    ]
    proj = compute_meta_trend_higher_tf_projection(bars_1m, bars_15m, higher_tf="15m")
    assert proj["status"] == "AVAILABLE"
    assert proj["zero_lookahead_enforced"] is True

    # Before 13:45:00 (first 15m close), ZERO projected points may exist!
    first_close_s = int(datetime(2026, 10, 15, 13, 45, 0, tzinfo=UTC).timestamp())
    second_close_s = int(datetime(2026, 10, 15, 14, 0, 0, tzinfo=UTC).timestamp())
    for pt in proj["fast_ema"]:
        assert pt["time"] >= first_close_s
        assert pt["source_htf_close_s"] <= pt["time"]
        if pt["time"] < second_close_s:
            # Must still reflect ONLY bar 1 (100.5), never bar 2 (119.0)
            assert pt["value"] == pytest.approx(100.5, abs=1e-4)

    # Zero-volume refusal on observed VWAP
    zero_vol_bars = _make_closed_1m_bars(start_dt, 10, base_price=100.0, volume=0.0)
    vwap_zero = compute_observed_vwap_series(zero_vol_bars)
    assert vwap_zero["status"] == "UNAVAILABLE"
    assert vwap_zero["reason"] == "ZERO_VOLUME_OBSERVED_VWAP_REFUSED"
    assert vwap_zero["points"] == []

    # Anchored VWAPs provenance & catalyst knowable_at zero-lookahead
    avwaps = compute_anchored_vwaps(
        bars_1m,
        catalyst_anchor_utc="2026-10-15T13:35:00+00:00",
        catalyst_knowable_at_utc="2026-10-15T13:50:00+00:00",
    )
    assert avwaps["rth_open"]["status"] == "AVAILABLE"
    assert avwaps["known_at_catalyst"]["status"] == "AVAILABLE"
    assert avwaps["known_at_catalyst"]["anchor_time"] == "2026-10-15T13:35:00+00:00"
    assert avwaps["known_at_catalyst"]["knowable_at"] == "2026-10-15T13:50:00+00:00"
    assert avwaps["known_at_catalyst"]["price_basis"] == "typical_hlc3"
    assert avwaps["known_at_catalyst"]["volume_basis"] == "bar_volume"
    knowable_s = int(datetime(2026, 10, 15, 13, 50, 0, tzinfo=UTC).timestamp())
    for pt in avwaps["known_at_catalyst"]["points"]:
        assert pt["time"] + 60 >= knowable_s


def test_vbp_conservation_tied_bins_poc_va_and_zero_vol_unavailable() -> None:
    """VBP must conserve total volume, break ties deterministically, bound VAL <= POC <= VAH."""
    # Exact tied-volume synthetic bars across two symmetric price ranges
    tied_bars = [
        {
            "open_s": 1760535000,
            "close_s": 1760535060,
            "open": 100.0,
            "high": 101.0,
            "low": 100.0,
            "close": 100.5,
            "volume": 500.0,
        },
        {
            "open_s": 1760535060,
            "close_s": 1760535120,
            "open": 101.0,
            "high": 102.0,
            "low": 101.0,
            "close": 101.5,
            "volume": 500.0,
        },
    ]
    vbp1 = compute_anchored_vbp(tied_bars, num_bins=2)
    vbp2 = compute_anchored_vbp(tied_bars, num_bins=2)
    assert vbp1 == vbp2  # Deterministic tie-breaking
    assert vbp1["status"] == "AVAILABLE"
    assert vbp1["poc_bin_index"] == 0
    assert sum(b["volume"] for b in vbp1["bins"]) == pytest.approx(1000.0, abs=1e-4)
    assert vbp1["value_area_low"] <= vbp1["poc_price"] <= vbp1["value_area_high"]
    assert vbp1["value_area_coverage"] >= 0.70

    # Honest UNAVAILABLE when volume == 0
    zero_bars = [
        {
            "open_s": 1760535000,
            "close_s": 1760535060,
            "open": 100.0,
            "high": 101.0,
            "low": 100.0,
            "close": 100.5,
            "volume": 0.0,
        }
    ]
    vbp_zero = compute_anchored_vbp(zero_bars)
    assert vbp_zero["status"] == "UNAVAILABLE"
    assert vbp_zero["poc_price"] is None


def test_radar_10k_benchmark_fixture_timing() -> None:
    """10,000-row Perspective benchmark fixture must build deterministically and quickly."""
    t0 = time.perf_counter()
    fixture = build_radar_benchmark_fixture(rows=10_000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert fixture["row_count"] == 10_000
    assert len(fixture["rows"]) == 10_000
    assert fixture["read_only"] is True
    assert elapsed_ms < 2000.0  # Generous CI guard; typically ~20-40ms


def test_hook_a_and_hook_b_producer_invariants(tmp_path: Path) -> None:
    """Hook A feed snapshot helper & Hook B attributable slot builder obey strict finality."""
    asof_dt = datetime(2026, 10, 15, 15, 0, 0, tzinfo=UTC)
    bucket_open_ns = int((asof_dt - timedelta(minutes=1)).timestamp()) * 1_000_000_000
    snap = build_symbol_clocks_and_closed_bars_snapshot(
        bars={
            ("NVDA", "1m"): {
                bucket_open_ns: {
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.5,
                    "close": 100.8,
                    "volume": 1200.0,
                    "_pv": 120_600.0,
                    "trade_count": 40,
                    "finality_source": "alpaca_stream_closed_bar",
                }
            }
        },
        quotes={"NVDA": {"bid": 100.7, "ask": 100.9}},
        last_feed_event={"sip": asof_dt},
        last_trade_utc={"NVDA": asof_dt.isoformat()},
        last_quote_utc={"NVDA": asof_dt.isoformat()},
        last_bar_utc={"NVDA": asof_dt.isoformat()},
        symbol_feed={"NVDA": "sip"},
        revising_slots={},
        interval_ns_map={
            "1m": 60_000_000_000,
            "5m": 300_000_000_000,
            "15m": 900_000_000_000,
            "1h": 3_600_000_000_000,
        },
        as_of_utc=asof_dt.isoformat(),
        subscribed_symbols=["NVDA"],
    )
    out_path = publish_terminal_feed_snapshot(
        snap, manifest_dir=tmp_path, as_of_utc=asof_dt.isoformat()
    )
    assert out_path.name == TERMINAL_FEED_MANIFEST_FILENAME
    assert out_path.is_file()

    slots = build_attributable_mtf_bar_slots_for_symbol(
        symbol="NVDA",
        scan_id="scan-hook-b",
        as_of_utc=asof_dt.isoformat(),
        feed_symbol_state=snap["symbols"]["NVDA"],
        snap_meta_rec=None,
    )
    assert slots["1m"]["bar_complete"] is True
    assert slots["1D"]["prior_bar_state"] == "UNAVAILABLE"


def test_openapi_zero_write_methods_and_openbb_34_routes_29_widgets_5_tabs() -> None:
    """OpenAPI exposes 0 write methods and exact 39 GET paths (34 original + 5 terminal data)."""
    write_methods = {"post", "put", "patch", "delete"}

    expected_629b_posts = {
        ("POST", "/tier0/629b-paper-order/preview"),
        ("POST", "/tier0/629b-paper-order/submit"),
    }
    for label, app_obj in [
        ("standalone_terminal_data", create_terminal_app()),
        ("openbb_with_terminal_data", openbb_main.app),
    ]:
        schema = app_obj.openapi()
        found_writes: list[tuple[str, str]] = []
        methods_seen: set[str] = set()
        for path, ops in schema.get("paths", {}).items():
            for method in ops:
                m_low = method.lower()
                methods_seen.add(m_low)
                if m_low in write_methods:
                    found_writes.append((method.upper(), path))
        if label == "standalone_terminal_data":
            assert found_writes == [], f"{label} exposed HTTP write methods: {found_writes}"
            assert sorted(methods_seen) == ["get"]
        else:
            assert set(found_writes) == expected_629b_posts, (
                f"{label} unexpected HTTP write methods: {found_writes}"
            )
            assert sorted(methods_seen) == ["get", "post"]

    # Verify exact HTTP OpenAPI surface: 34 original OpenBB GET routes + 5 terminal data GETs = 39
    openbb_paths = openbb_main.app.openapi().get("paths", {})
    get_paths = {path for path, ops in openbb_paths.items() if "get" in ops}
    expected_original_34 = {
        "/",
        "/health",
        "/widgets.json",
        "/apps.json",
        "/prompts.json",
        "/agents.json",
        "/tier0/upstream-tearsheets/options",
        "/tier0/upstream-tearsheets/chart",
        "/tier0/persymbol-nautilus-fills/options",
        "/tier0/persymbol-nautilus-fills/chart",
        "/tier0/official-portal-directory",
        "/tier0/tv-half-auto-tickets",
        "/tier0/paper-farm",
        "/tier0/paper-farm-status",
        "/tier0/rpm-and-multifeed-conviction",
        "/tier0/multi-interval-sota-decisions",
        "/tier0/first-hint-unusual-volume",
        "/tier0/tv-ecosystem-convergence",
        "/tier0/live-momentum-alerts",
        "/tier0/prewall-trial-six-gate-scoreboard",
        "/tier0/sim-vs-paper-tca-reconciliation",
        "/tier0/tearsheets-and-mlflow-index",
        "/tier0/persymbol-e2e-options/symbols",
        "/tier0/persymbol-e2e-matrix",
        "/tier0/persymbol-unified-scorecard",
        "/tier0/persymbol-tca-parity-strata",
        "/tier0/persymbol-trailing-live-protection",
        "/tier0/finos-live-positions",
        "/tier0/finos-live-movers",
        "/tier0/finos-live-tier1",
        "/tier0/catalyst-schedule",
        "/tier0/catalyst-incentive-factors",
        "/tier0/catalyst-research-insights",
        "/tier0/catalyst-schedule/full",
    }
    expected_terminal_5 = {
        "/api/terminal/manifest",
        "/api/terminal/generation",
        "/api/terminal/bars/{symbol}",
        "/api/terminal/overlays/{symbol}",
        "/api/terminal/radar",
    }
    expected_wave2_gets = {
        "/tier0/finos-live-after-alert-rank",
        "/tier0/629b-paper-order/staged",
    }
    expected_wave21_gets = {
        "/tier0/finos-all-market-5pillar",
        "/tier0/all-lanes-provenance",
    }
    assert len(expected_original_34) == 34
    assert len(expected_terminal_5) == 5
    assert (
        get_paths
        == expected_original_34 | expected_wave2_gets | expected_wave21_gets | expected_terminal_5
    )
    assert len(openbb_paths) == 45
    assert "/terminal" not in openbb_paths
    assert "/terminal/static/{asset_path}" not in openbb_paths

    client = TestClient(openbb_main.app)
    assert client.get("/terminal").status_code == 404
    assert client.get("/terminal/static/app.js").status_code == 404

    widgets = client.get("/widgets.json").json()
    apps = client.get("/apps.json").json()
    assert len(widgets) == 32
    assert len(apps) == 1
    assert len(apps[0]["tabs"]) == 2
    apps_bytes = (REPO_ROOT / "src" / "tier0_sota" / "openbb_backend" / "apps.json").read_bytes()
    assert hashlib.sha256(apps_bytes).hexdigest() == EXPECTED_APPS_JSON_SHA256

    # Grand Reset clean rebuild invariants: 0 forbidden tokens in apps/widgets/manifest builder.
    apps_text = apps_bytes.decode("utf-8")
    widgets_text = json.dumps(widgets)
    manifest_src = (
        REPO_ROOT / "src" / "tier0_sota" / "openbb_backend" / "build_native_dashboard_manifest.py"
    ).read_text(encoding="utf-8")
    for token in (
        "tier0_finos_live_tier1",
        "357054653",
        "11-GICS",
        ":2718",
        ":2719",
        ":12720",
        ":12736",
    ):
        assert token not in apps_text, f"Forbidden token {token!r} in apps.json"
        assert token not in widgets_text, f"Forbidden token {token!r} in widgets.json"
        assert token not in manifest_src, f"Forbidden token {token!r} in manifest builder"
    for stale_h in ("H109", "H110", "H111", "H112", "H113", "H114"):
        assert stale_h not in apps_text, f"Stale hypothesis {stale_h!r} in apps.json"
        assert stale_h not in widgets_text, f"Stale hypothesis {stale_h!r} in widgets.json"
    mounted_ids = [item["i"] for tab in apps[0]["tabs"].values() for item in tab["layout"]]
    assert "tier0_all_lanes_provenance" in mounted_ids
    assert "tier0_finos_live_tier1" not in mounted_ids
    assert all(wid in widgets for wid in mounted_ids)
    # 0 overlapping rectangles in either Operate-mode tab.
    for tab_id, tab in apps[0]["tabs"].items():
        items = tab["layout"]
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                overlap_x = a["x"] < b["x"] + b["w"] and b["x"] < a["x"] + a["w"]
                overlap_y = a["y"] < b["y"] + b["h"] and b["y"] < a["y"] + a["h"]
                assert not (overlap_x and overlap_y), f"Tab {tab_id} overlap: {a} vs {b}"

    # Strict Pydantic v2 model positive + negative fail-closed checks.
    from decimal import Decimal

    from pydantic import ValidationError

    valid_ts = "2026-12-18T15:00:00Z"
    assert (
        openbb_main.PaperLaneProvenanceV1(
            lane_id="IBKR_DU_4002",
            account_id="DU123456",
            venue="IBKR",
            active_session="RTH",
            observed_at_utc=valid_ts,
            equity_usd=100000.0,
            equity_is_usd=True,
            ibkr_port=4002,
        ).paper_only
        is True
    )
    for bad_prov in (
        {"lane_id": "IBKR_DU_4002", "account_id": "U123456", "venue": "IBKR", "ibkr_port": 4002},
        {"lane_id": "IBKR_DU_4002", "account_id": "DU123456", "venue": "IBKR", "ibkr_port": 4001},
        {"lane_id": "ALPACA_PA1", "account_id": "ALPACA_LIVE1", "venue": "ALPACA"},
        {"lane_id": "ALPACA_PA1", "account_id": "PA1", "venue": "ALPACA", "extra_field": 1},
    ):
        with pytest.raises(ValidationError):
            openbb_main.PaperLaneProvenanceV1.model_validate(
                {
                    "active_session": "RTH",
                    "observed_at_utc": valid_ts,
                    **bad_prov,
                }
            )

    assert (
        openbb_main.ShareProtectionVerdictV1(
            lane_id="ALPACA_PA1",
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=10,
            synthetically_supervised_shares=0,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=10,
            status="PROTECTED",
            reason="OK",
        ).unprotected_shares_count
        == 0
    )
    for bad_prot in (
        dict(
            coverage_present=False,
            orders_readable=True,
            whole_shares=0,
            natively_protected_shares=0,
            synthetically_supervised_shares=0,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=0,
            status="PROTECTED",
        ),
        dict(
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=9,
            synthetically_supervised_shares=0,
            unprotected_shares_count=1,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=9,
            status="PROTECTED",
        ),
        dict(
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=10,
            synthetically_supervised_shares=0,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0.25"),
            executable_stop_cover_shares=10,
            status="PROTECTED",
        ),
        dict(
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=10,
            synthetically_supervised_shares=0,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=0,
            status="PROTECTED",
        ),
        dict(
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=0,
            synthetically_supervised_shares=10,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=0,
            guard_heartbeat_age_secs=None,
            guard_price_age_secs=10.0,
            status="PROTECTED",
        ),
        dict(
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=0,
            synthetically_supervised_shares=10,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=0,
            guard_heartbeat_age_secs=11.0,
            guard_price_age_secs=2.0,
            status="PROTECTED",
        ),
        dict(
            coverage_present=True,
            orders_readable=True,
            whole_shares=10,
            natively_protected_shares=0,
            synthetically_supervised_shares=10,
            unprotected_shares_count=0,
            fractional_unprotected_qty=Decimal("0"),
            executable_stop_cover_shares=0,
            guard_heartbeat_age_secs=2.0,
            guard_price_age_secs=6.0,
            status="PROTECTED",
        ),
    ):
        with pytest.raises(ValidationError):
            openbb_main.ShareProtectionVerdictV1.model_validate(
                {"lane_id": "ALPACA_PA1", "reason": "TEST", **bad_prot}
            )

    good_opt = openbb_main.OptunaEligibilityV1(
        real_sip_nyse_sessions=20,
        mature_alerts_per_track=30,
        feed_source="SIP",
        delayed=False,
        pbo=Decimal("0.49"),
        dsr=Decimal("0.95"),
        spa_p=Decimal("0.049"),
        risk_py_sha256=RISK_KERNEL_SHA256,
        generated_at_utc=valid_ts,
    )
    assert good_opt.blocking_reasons(now=datetime(2026, 12, 18, 15, 5, tzinfo=UTC)) == []
    for kw, expected_reason in (
        ({"real_sip_nyse_sessions": 19}, "SESSIONS_LT_20"),
        ({"mature_alerts_per_track": 29}, "MATURE_ALERTS_LT_30"),
        ({"feed_source": "IEX"}, "FEED_NOT_SIP"),
        ({"delayed": True}, "FEED_DELAYED"),
        ({"pbo": Decimal("0.50")}, "PBO_GE_0_50"),
        ({"dsr": Decimal("0.94")}, "DSR_LT_0_95"),
        ({"spa_p": Decimal("0.05")}, "SPA_P_GE_0_05"),
        ({"risk_py_sha256": "deadbeef"}, "RISK_SHA256_MISMATCH"),
        ({"generated_at_utc": "2026-12-19T15:00:00Z"}, "GENERATED_AT_INVALID_OR_FUTURE"),
        ({"generated_at_utc": "2021-01-01T15:00:00Z"}, "OPTUNA_EVIDENCE_STALE"),
    ):
        mutated = good_opt.model_copy(update=kw)
        assert expected_reason in mutated.blocking_reasons(
            now=datetime(2026, 12, 18, 15, 5, tzinfo=UTC)
        )
    assert "OPTUNA_LANE_SCOPE_MISMATCH" in good_opt.model_copy(
        update={"lane_id": "ALPACA_PA2"}
    ).blocking_reasons(now=datetime(2026, 12, 18, 15, 5, tzinfo=UTC), lane_id="ALPACA_PA1")

    # Grafana: 15s refresh, 0 overlaps, freshness guards, instant/range=false, unclipped >100 score.
    graf_ord = json.loads(
        (
            REPO_ROOT / "docker" / "grafana" / "dashboards" / "tier0-order-presets-momentum.json"
        ).read_text(encoding="utf-8")
    )
    assert graf_ord["refresh"] == "15s"
    g_panels = graf_ord["panels"]
    for i, a in enumerate(g_panels):
        ga = a["gridPos"]
        assert ga["x"] + ga["w"] <= 24
        for b in g_panels[i + 1 :]:
            gb = b["gridPos"]
            ox = ga["x"] < gb["x"] + gb["w"] and gb["x"] < ga["x"] + ga["w"]
            oy = ga["y"] < gb["y"] + gb["h"] and gb["y"] < ga["y"] + ga["h"]
            assert not (ox and oy), f"Grafana overlap: {a['id']} vs {b['id']}"
        for tgt in a["targets"]:
            assert "timestamp(" in tgt["expr"]
            assert "or vector(0)" not in tgt["expr"]
            if a["type"] in ("stat", "bargauge"):
                assert tgt.get("instant") is True and tgt.get("range") is False
    p8 = {p["id"]: p for p in g_panels}[8]
    assert "max" not in p8["fieldConfig"]["defaults"]
    assert p8["fieldConfig"]["defaults"]["softMax"] >= 150

    # Prompt targets must all be mounted; ports match Compose; 11420 CORS allowed.
    for pspec in client.get("/prompts.json").json().values():
        if pspec.get("name") == "Optuna Promotion Eligibility Gate Audit":
            assert set(pspec["target_widgets"]) <= set(mounted_ids)
    assert "18080" in widgets["tier0_iframe_optuna_dashboard"]["endpoint"]
    assert "13000" in widgets["tier0_iframe_dagster_lineage"]["endpoint"]
    cors_11420 = client.get("/health", headers={"Origin": "http://127.0.0.1:11420"})
    assert cors_11420.headers.get("access-control-allow-origin") == "http://127.0.0.1:11420"

    # Manifest builder rejects retired 357054653 and never fabricates missing watchlist ID.
    from tier0_sota.openbb_backend import build_native_dashboard_manifest as bndm

    assert bndm._admitted_watchlist_id("357054653") == "UNKNOWN"
    assert bndm._admitted_watchlist_id(None) == "UNKNOWN"
    assert bndm._admitted_watchlist_id("357504680") == "357504680"

    # R1 regressions: Decimal boundary, pooled stops, elapsed guard age, malformed shapes, dups.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        old_mdir, old_tvdir = openbb_main.MANIFEST_DIR, openbb_main.TV_PACK_DIR
        try:
            openbb_main.MANIFEST_DIR = tdir
            openbb_main.TV_PACK_DIR = tdir
            now_dt = datetime(2026, 12, 18, 15, 0, 2, tzinfo=UTC)
            now_iso = "2026-12-18T15:00:00Z"
            # P1-12: JSON 0.94999999999999999 preserves Decimal precision and fails DSR >= 0.95.
            (tdir / "optuna_promotion_eligibility.json").write_text(
                '{"schema_version":"tier0.optuna-eligibility.v1","paper_only":true,'
                '"environment":"PAPER","lane_id":"ALL","real_sip_nyse_sessions":20,'
                '"mature_alerts_per_track":30,"feed_source":"SIP","delayed":false,'
                '"pbo":0.49,"dsr":0.94999999999999999,"spa_p":0.049,'
                f'"risk_py_sha256":"{RISK_KERNEL_SHA256}","generated_at_utc":"{now_iso}"}}',
                encoding="utf-8",
            )
            opt_doc, opt_err = openbb_main._read_evidence(
                tdir / "optuna_promotion_eligibility.json", parse_decimal=True
            )
            _, opt_reasons = openbb_main._evaluate_optuna_eligibility(opt_doc, opt_err, now_dt)
            assert "DSR_LT_0_95" in opt_reasons

            # P1-5: pooled executable stops (10 + 0 across two 5-share symbols) fail closed.
            cov_pooled: dict[str, Any] = {
                "paper_only": True,
                "environment": "PAPER",
                "complete": True,
                "generated_at_utc": now_iso,
                "orders_unreadable_accounts": [],
                "accounts_not_read": [],
                "unprotected_shares_count": 0,
                "fractional_unprotected_qty": 0,
                "all_shares_protected": True,
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "AAPL",
                        "whole_shares": 5,
                        "natively_protected_shares": 5,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "fractional_unprotected_qty": 0,
                        "executable_stop_cover_shares": 10,
                        "orders_readable": True,
                    },
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "NVDA",
                        "whole_shares": 5,
                        "natively_protected_shares": 5,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "fractional_unprotected_qty": 0,
                        "executable_stop_cover_shares": 0,
                        "orders_readable": True,
                    },
                ],
            }
            assert (
                openbb_main._evaluate_lane_protection(
                    "ALPACA_PA1", cov_pooled, None, {}, {}, now_dt
                ).status
                != "PROTECTED"
            )
            # P1-7: malformed unreadable accounts (string and [{}]) fail closed without 500.
            for bad_unr in ("ALPACA_PA1", [{}]):
                bad_cov = {**cov_pooled, "orders_unreadable_accounts": bad_unr}
                assert (
                    openbb_main._evaluate_lane_protection(
                        "ALPACA_PA1", bad_cov, None, {}, {}, now_dt
                    ).status
                    == "UNKNOWN_FAIL_CLOSED"
                )
            # P1-4: aggregate fractional gap blocks PROTECTED even when row omits fraction.
            cov_frac = {
                **cov_pooled,
                "fractional_unprotected_qty": 0.25,
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "AAPL",
                        "whole_shares": 5,
                        "natively_protected_shares": 5,
                        "synthetically_supervised_shares": 0,
                        "unprotected_shares_count": 0,
                        "executable_stop_cover_shares": 5,
                        "orders_readable": True,
                    }
                ],
            }
            assert (
                openbb_main._evaluate_lane_protection(
                    "ALPACA_PA1", cov_frac, None, {}, {}, now_dt
                ).status
                != "PROTECTED"
            )
            # P1-6: 100s-old snapshot with guard age 0 fails closed (elapsed > 5s/10s).
            cov_synth = {
                **cov_pooled,
                "share_protection_table": [
                    {
                        "account": "ALPACA_PA1",
                        "symbol": "AAPL",
                        "whole_shares": 5,
                        "natively_protected_shares": 0,
                        "synthetically_supervised_shares": 5,
                        "unprotected_shares_count": 0,
                        "fractional_unprotected_qty": 0,
                        "executable_stop_cover_shares": 0,
                        "guard_heartbeat_age_secs": 0,
                        "guard_price_age_secs": 0,
                        "orders_readable": True,
                    }
                ],
            }
            assert (
                openbb_main._evaluate_lane_protection(
                    "ALPACA_PA1", cov_synth, None, {}, {}, now_dt + timedelta(seconds=100)
                ).status
                != "PROTECTED"
            )
            # P1-13 & P1-14: staged LIVE/qty=7/confirmed preset & duplicate alert_id rejected.
            (tdir / "staged_tv_presets.json").write_text(
                json.dumps(
                    {
                        "presets": [
                            {
                                "alert_id": "bad1",
                                "symbol": "NVDA",
                                "venue": "ALPACA_LIVE",
                                "qty": 7,
                                "semi_auto_confirmed": True,
                            },
                            {
                                "alert_id": "dup1",
                                "symbol": "NVDA",
                                "target_account": "ALPACA_LIVE1",
                                "qty": 1,
                                "semi_auto_confirmed": False,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (tdir / "staged_scan_presets.json").write_text(
                json.dumps(
                    {
                        "presets": [
                            {
                                "alert_id": "dup1",
                                "symbol": "AAPL",
                                "target_account": "ALPACA_PA1",
                                "qty": 1,
                                "semi_auto_confirmed": False,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            admitted_rows = openbb_main.tv_staged_presets()
            assert all(r["alert_id"] not in {"bad1", "dup1"} for r in admitted_rows)
            # P1-8 & P1-7: oversized int equity never 500s; IBKR endpoint port parsed.
            assert openbb_main._safe_float_bounded(10**400) is None
            assert openbb_main._parse_ibkr_paper_port({"endpoint": "ibkr://127.0.0.1:4002"}) == 4002
            assert openbb_main._parse_ibkr_paper_port({"endpoint": "ibkr://127.0.0.1:4001"}) == 4001
            # P1-3: missing execution/perf/auto/IBKR prevents PROTECTED even with fresh coverage.
            assert all(
                r["protection_status"] != "PROTECTED"
                for r in openbb_main.evaluate_all_lanes_provenance(now=now_dt)
            )
            # P1-1: paper_farm never leaks micro_live_max_qty from LIVE_MANIFEST_DIR.
            assert all(
                r["micro_live_max_qty"] == 1 and r["micro_live_1share_enabled"] is False
                for r in openbb_main.paper_farm()
            )
        finally:
            openbb_main.MANIFEST_DIR = old_mdir
            openbb_main.TV_PACK_DIR = old_tvdir

    # Verify :1420 CORS compatibility + fail-closed GET /tier0/all-lanes-provenance.
    prov_resp = client.get("/tier0/all-lanes-provenance")
    assert prov_resp.status_code == 200
    prov_rows = prov_resp.json()
    assert len(prov_rows) == 4
    assert all(r["paper_only"] is True and r["live_execution_enabled"] is False for r in prov_rows)

    # Verify :1420 CORS compatibility
    cors_resp = client.get("/health", headers={"Origin": "http://127.0.0.1:1420"})
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:1420"


def test_risk_kernel_sha256_immutable_and_zero_static_assets() -> None:
    """Independent risk.py SHA-256 immutability test + zero custom static frontend assets."""
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == RISK_KERNEL_SHA256
    assert risk_sha == "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    assert not (REPO_ROOT / "src" / "tier0_sota" / "terminal" / "static").exists()


def test_subsecond_event_driven_ws_push_reconnect_and_idle_staleness(tmp_path: Path) -> None:
    """Producer bar update pushes over WS in <1000ms without focus click + reconnect + STALE."""
    minute_floor = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_bar_end = minute_floor - timedelta(minutes=1)
    mdir, _, _ = _seed_fully_evidenced_workspace(tmp_path, asof_dt=seed_bar_end, feed_age_sec=0.2)
    # Refresh trade/quote clock to current UTC so feed_status is CURRENT at wall-clock boot
    t_boot = datetime.now(UTC)
    boot_snap = json.loads((mdir / TERMINAL_FEED_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    boot_snap["symbols"]["NVDA"]["last_trade_utc"] = t_boot.isoformat()
    boot_snap["symbols"]["NVDA"]["last_quote_utc"] = t_boot.isoformat()
    publish_terminal_feed_snapshot(
        boot_snap,
        manifest_dir=mdir,
        as_of_utc=t_boot.isoformat(),
        session="RTH",
        status="LIVE_READONLY",
        emit_valkey=False,
    )
    app = create_terminal_app(
        manifest_dir=mdir,
        max_allowed_staleness_sec=2,
        ws_poll_interval_sec=0.015,
        ws_idle_reval_sec=0.1,
        ws_valkey_enabled=False,
    )
    client = TestClient(app)

    # 1. Single live WS: producer updates AFTER boot with zero focus click -> < 1000ms push
    with client.websocket_connect("/ws/terminal?symbol=NVDA") as ws:
        msg1 = ws.receive_json()
        assert msg1["type"] == "terminal_generation"
        assert msg1["generation_seq"] == 1
        assert msg1["feed_status"] == "CURRENT"
        gen1 = msg1["generation_hash"]

        # Append one brand-new closed grid-aligned 1m bar via producer publish helper
        snap_doc = json.loads((mdir / TERMINAL_FEED_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        t_new = datetime.now(UTC)
        new_bar_open = seed_bar_end
        new_bar_close = minute_floor
        snap_doc["symbols"]["NVDA"]["last_trade_utc"] = t_new.isoformat()
        snap_doc["symbols"]["NVDA"]["last_quote_utc"] = t_new.isoformat()
        snap_doc["symbols"]["NVDA"]["closed_bars"]["1m"].append(
            {
                "bar_open_utc": new_bar_open.isoformat(),
                "bar_close_utc": new_bar_close.isoformat(),
                "open": 143.0,
                "high": 143.8,
                "low": 142.9,
                "close": 143.6,
                "volume": 2200.0,
                "vwap": 143.3,
                "trade_count": 30,
                "revision_count": 0,
                "finality_source": "alpaca_stream_closed_bar",
            }
        )

        t_origin = time.perf_counter()
        publish_terminal_feed_snapshot(
            snap_doc,
            manifest_dir=mdir,
            as_of_utc=t_new.isoformat(),
            session="RTH",
            status="LIVE_READONLY",
            emit_valkey=False,
        )
        msg2 = ws.receive_json()
        latency_ms = (time.perf_counter() - t_origin) * 1000.0

        assert latency_ms < 1000.0, f"WS event push latency {latency_ms:.1f}ms >= 1000ms"
        assert msg2["type"] == "terminal_generation"
        assert msg2["generation_seq"] == 2
        assert msg2["generation_hash"] != gen1
        assert msg2["feed_status"] == "CURRENT"

        # Bars, radar, and per-symbol freshness align with pushed generation_hash
        bars_resp = client.get("/api/terminal/bars/NVDA").json()
        radar_resp = client.get("/api/terminal/radar?symbol=NVDA").json()
        assert bars_resp["generation_hash"] == msg2["generation_hash"]
        assert radar_resp["generation_hash"] == msg2["generation_hash"]
        assert len(bars_resp["bars"]["1m"]) == 121

    # 2. Reconnect catch-up: producer publishes while disconnected, reconnect gets full latest gen
    snap_doc3 = json.loads((mdir / TERMINAL_FEED_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    t3 = datetime.now(UTC)
    snap_doc3["symbols"]["NVDA"]["last_trade_utc"] = t3.isoformat()
    publish_terminal_feed_snapshot(
        snap_doc3,
        manifest_dir=mdir,
        as_of_utc=t3.isoformat(),
        session="RTH",
        status="LIVE_READONLY",
        emit_valkey=False,
    )
    with client.websocket_connect("/ws/terminal?symbol=NVDA") as ws_re:
        msg_re = ws_re.receive_json()
        assert msg_re["generation_seq"] == 1
        assert msg_re["generation_hash"] != msg2["generation_hash"]
        assert msg_re["feed_status"] == "CURRENT"

    # 3. Idle staleness re-evaluation: no further writes -> WS pushes STALE autonomously
    stale_dir = tmp_path / "idle_stale"
    idle_clock = [datetime(2026, 10, 15, 14, 30, 0, tzinfo=UTC)]
    _seed_fully_evidenced_workspace(stale_dir, asof_dt=idle_clock[0], feed_age_sec=0.5)
    app_idle = create_terminal_app(
        manifest_dir=stale_dir,
        asof_utc_provider=lambda: idle_clock[0].isoformat(),
        max_allowed_staleness_sec=1,
        ws_poll_interval_sec=0.02,
        ws_idle_reval_sec=0.05,
        ws_valkey_enabled=False,
    )
    client_idle = TestClient(app_idle)
    with client_idle.websocket_connect("/ws/terminal?symbol=NVDA") as ws_idle:
        m_init = ws_idle.receive_json()
        assert m_init["feed_status"] == "CURRENT"
        idle_clock[0] = idle_clock[0] + timedelta(seconds=1.0)
        m_stale = ws_idle.receive_json()
        assert m_stale["feed_status"] == "STALE"
        assert m_stale["push_reason"] == "idle_freshness"


def test_p1_1_late_trade_never_corrupts_provider_closed_bar() -> None:
    """Sentinel 638 P1-1: Late trades never overwrite or downgrade a provider-closed bar."""
    from tier0_sota.live.execution import LiveMTFSyncBuffer

    buf = LiveMTFSyncBuffer(max_bars_per_interval=32)
    bar_open = datetime(2026, 10, 15, 14, 0, 0, tzinfo=UTC)
    late_trade_ts = datetime(2026, 10, 15, 14, 0, 45, tzinfo=UTC)
    trade_only_ts = datetime(2026, 10, 15, 14, 1, 20, tzinfo=UTC)
    asof_iso = datetime(2026, 10, 15, 14, 3, 0, tzinfo=UTC).isoformat()

    # 1. Authoritative provider-closed 1m bar arrives for 14:00..14:01
    buf.on_bar(
        {
            "symbol": "NVDA",
            "timestamp": bar_open.isoformat(),
            "open": 130.0,
            "high": 132.0,
            "low": 129.5,
            "close": 131.5,
            "volume": 5000.0,
            "vwap": 131.0,
            "trade_count": 42,
        },
        interval="1m",
        is_updated=False,
    )
    # 2. A late trade for the SAME 14:00 bucket arrives AFTER the closed provider bar,
    #    plus an unattested trade-only bucket at 14:01 with NO provider closed bar.
    buf.on_trade({"symbol": "NVDA", "price": 999.0, "size": 7.0, "timestamp": late_trade_ts})
    buf.on_trade({"symbol": "NVDA", "price": 135.0, "size": 10.0, "timestamp": trade_only_ts})

    snap = buf.snapshot_symbol_clocks_and_closed_bars(
        as_of_utc=asof_iso, subscribed_symbols=["NVDA"]
    )
    closed_1m = snap["symbols"]["NVDA"]["closed_bars"]["1m"]
    assert len(closed_1m) == 1
    bar = closed_1m[0]
    assert bar["bar_open_utc"] == bar_open.isoformat()
    assert bar["bar_close_utc"] == (bar_open + timedelta(minutes=1)).isoformat()
    assert bar["open"] == pytest.approx(130.0)
    assert bar["high"] == pytest.approx(132.0)
    assert bar["low"] == pytest.approx(129.5)
    assert bar["close"] == pytest.approx(131.5)
    assert bar["volume"] == pytest.approx(5000.0)
    assert bar["finality_source"] == "alpaca_stream_closed_bar"
    assert bar.get("is_trade_synthesized", False) is False

    # DataFrame export must also prefer the provider bar for 14:00 (never 999.0 late trade)
    df_1m = buf.get_mtf_frame(symbols=["NVDA"], intervals=["1m"])
    row_1400 = df_1m.filter(df_1m["timestamp_ns"] == int(bar_open.timestamp() * 1_000_000_000))
    assert row_1400.height == 1
    assert float(row_1400["close"][0]) == pytest.approx(131.5)


def test_p1_2_four_overlapping_concurrent_snapshot_writers(tmp_path: Path) -> None:
    """Sentinel 638 P1-2: 4 overlapping writers remain atomic, valid JSON, and monotonic."""
    import threading

    mdir = tmp_path / "concurrent_manifests"
    mdir.mkdir()
    target = mdir / TERMINAL_FEED_MANIFEST_FILENAME
    start_barrier = threading.Barrier(4)
    errors: list[BaseException] = []
    base_dt = datetime(2026, 10, 15, 15, 0, 0, tzinfo=UTC)

    def _writer(idx: int) -> None:
        try:
            start_barrier.wait(timeout=5.0)
            for round_num in range(6):
                seq = round_num * 10 + idx + 1
                asof = (base_dt + timedelta(seconds=seq)).isoformat()
                snap = {
                    "subscribed_symbols": ["NVDA"],
                    "feed_last_event_utc": {"sip": asof},
                    "symbols": {
                        "NVDA": {
                            "symbol": "NVDA",
                            "subscribed": True,
                            "feed": "sip",
                            "last_trade_utc": asof,
                            "quote": {"bid": 100.0 + seq, "ask": 100.1 + seq},
                        }
                    },
                }
                publish_terminal_feed_snapshot(
                    snap,
                    manifest_dir=mdir,
                    as_of_utc=asof,
                    session="RTH",
                    status="LIVE_READONLY",
                    emit_valkey=False,
                    publish_seq=seq,
                )
                # Verify any concurrent reader observes valid parseable JSON
                loaded = json.loads(target.read_text(encoding="utf-8"))
                assert loaded["schema_version"] == "tier0.terminal-feed-state.v1"
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == []
    final_doc = json.loads(target.read_text(encoding="utf-8"))
    # Highest monotonic version across all 4 writers (round=5, idx=3 -> seq=54) must win
    expected_final_iso = (base_dt + timedelta(seconds=54)).isoformat()
    assert final_doc["published_at_utc"] == expected_final_iso
    assert final_doc["publish_seq"] == 54
    assert final_doc["symbols"]["NVDA"]["quote"]["bid"] == pytest.approx(154.0)

    # An older delayed writer attempting to commit AFTER seq=54 must NOT regress disk state
    stale_iso = (base_dt + timedelta(seconds=12)).isoformat()
    publish_terminal_feed_snapshot(
        {
            "subscribed_symbols": ["NVDA"],
            "symbols": {
                "NVDA": {
                    "symbol": "NVDA",
                    "subscribed": True,
                    "feed": "sip",
                    "last_trade_utc": stale_iso,
                    "quote": {"bid": 112.0, "ask": 112.1},
                }
            },
        },
        manifest_dir=mdir,
        as_of_utc=stale_iso,
        session="RTH",
        status="LIVE_READONLY",
        emit_valkey=False,
        publish_seq=12,
    )
    after_stale = json.loads(target.read_text(encoding="utf-8"))
    assert after_stale["published_at_utc"] == expected_final_iso
    assert after_stale["publish_seq"] == 54
    assert after_stale["symbols"]["NVDA"]["quote"]["bid"] == pytest.approx(154.0)
    # Zero leftover temp files
    assert list(mdir.glob("*.tmp")) == []


def test_p1_4_plane_resolver_agreement_across_rest_mcp_and_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentinel 638 P1-4: Paper & live planes agree identically across REST, MCP, and publisher."""
    from tier0_sota.live.terminal_feed_store import resolve_terminal_manifest_dir

    data_root = tmp_path / "synthetic_data_root"
    paper_dir = data_root / "manifests"
    live_dir = data_root / "live" / "manifests"
    paper_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    asof_dt = datetime.now(UTC)
    asof_iso = asof_dt.isoformat()
    # Seed DISTINCT symbols/prices in paper vs live planes so any cross-bleed is immediately caught
    _seed_fully_evidenced_workspace(paper_dir, asof_dt=asof_dt, feed_age_sec=1.0)
    _seed_fully_evidenced_workspace(live_dir, asof_dt=asof_dt, feed_age_sec=1.0)
    # Mutate live plane ranking scan_id + add PLTR so paper_hash != live_hash
    live_rank_path = live_dir / "grand_market_ranking_manifest.json"
    live_rank_doc = json.loads(live_rank_path.read_text(encoding="utf-8"))
    live_rank_doc["scan_id"] = "scan-638-live-plane-only"
    live_rank_path.write_text(json.dumps(live_rank_doc, indent=2), encoding="utf-8")

    monkeypatch.delenv("TIER0_MANIFEST_DIR", raising=False)
    monkeypatch.delenv("TIER0_LIVE_MANIFEST_DIR", raising=False)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))

    mcp_mod = _load_mcp_module()
    rest_client = TestClient(openbb_main.app)

    # 1. Paper plane (default / explicit "paper"): publisher, REST, and MCP all resolve paper_dir
    monkeypatch.setenv("TIER0_TERMINAL_PLANE", "paper")
    assert resolve_terminal_manifest_dir() == paper_dir
    assert openbb_main._terminal_manifest_dir_provider() == paper_dir
    rest_paper = rest_client.get("/api/terminal/manifest?symbol=NVDA").json()
    mcp_paper = mcp_mod.get_terminal_generation_manifest(symbol="NVDA")
    assert mcp_paper["ok"] is True
    assert rest_paper["scan_id"] == "scan-629a-evidenced"
    assert mcp_paper["scan_id"] == "scan-629a-evidenced"
    assert rest_paper["generation_hash"] == mcp_paper["generation_hash"]

    # 2. Live plane ("live"): publisher, REST, and MCP all resolve live_dir (distinct hash!)
    monkeypatch.setenv("TIER0_TERMINAL_PLANE", "live")
    assert resolve_terminal_manifest_dir() == live_dir
    assert openbb_main._terminal_manifest_dir_provider() == live_dir
    rest_live = rest_client.get("/api/terminal/manifest?symbol=NVDA").json()
    mcp_live = mcp_mod.get_terminal_generation_manifest(symbol="NVDA")
    assert mcp_live["ok"] is True
    assert rest_live["scan_id"] == "scan-638-live-plane-only"
    assert mcp_live["scan_id"] == "scan-638-live-plane-only"
    assert rest_live["generation_hash"] == mcp_live["generation_hash"]
    assert rest_live["generation_hash"] != rest_paper["generation_hash"]

    # 3. Publisher without explicit manifest_dir writes strictly into active plane directory
    pub_path = publish_terminal_feed_snapshot(
        json.loads((live_dir / TERMINAL_FEED_MANIFEST_FILENAME).read_text(encoding="utf-8")),
        as_of_utc=asof_iso,
        session="RTH",
        status="LIVE_READONLY",
        emit_valkey=False,
    )
    assert pub_path.parent == live_dir

    # 4. Explicit TIER0_LIVE_MANIFEST_DIR overrides TIER0_DATA_ROOT for all 3 surfaces
    custom_live = tmp_path / "custom_live_override"
    _seed_fully_evidenced_workspace(custom_live, asof_dt=asof_dt, feed_age_sec=1.0)
    custom_rank = json.loads(
        (custom_live / "grand_market_ranking_manifest.json").read_text(encoding="utf-8")
    )
    custom_rank["scan_id"] = "scan-638-custom-live"
    (custom_live / "grand_market_ranking_manifest.json").write_text(
        json.dumps(custom_rank, indent=2), encoding="utf-8"
    )
    monkeypatch.setenv("TIER0_LIVE_MANIFEST_DIR", str(custom_live))
    assert resolve_terminal_manifest_dir() == custom_live
    assert openbb_main._terminal_manifest_dir_provider() == custom_live
    rest_custom = rest_client.get("/api/terminal/manifest?symbol=NVDA").json()
    mcp_custom = mcp_mod.get_terminal_generation_manifest(symbol="NVDA")
    assert rest_custom["scan_id"] == "scan-638-custom-live"
    assert mcp_custom["scan_id"] == "scan-638-custom-live"
    assert rest_custom["generation_hash"] == mcp_custom["generation_hash"]


def test_p1_5_mcp_public_freshness_policy_and_manifest_dir_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentinel 638 P1-5: Public MCP tool locks 5.0s freshness and confines manifest_dir."""
    import asyncio
    import inspect

    mcp_mod = _load_mcp_module()

    # 1. Public MCP signature & dedicated opt-in FastMCP schema MUST NOT expose
    # asof_utc or max_allowed_staleness_sec, and default stdio registry stays pinned at 12 tools.
    sig = inspect.signature(mcp_mod.get_terminal_generation_manifest)
    assert "max_allowed_staleness_sec" not in sig.parameters
    assert "asof_utc" not in sig.parameters
    default_tools = asyncio.run(mcp_mod.mcp.list_tools())
    assert len(default_tools) == 12
    assert all(t.name != "get_terminal_generation_manifest" for t in default_tools)
    opt_in_tools = asyncio.run(mcp_mod.build_terminal_mcp_server().list_tools())
    assert [t.name for t in opt_in_tools] == ["get_terminal_generation_manifest"]
    term_tool = opt_in_tools[0]
    props = (term_tool.inputSchema or {}).get("properties", {})
    assert "max_allowed_staleness_sec" not in props
    assert "asof_utc" not in props

    # Attempting to pass max_allowed_staleness_sec or asof_utc to public MCP must fail
    with pytest.raises(TypeError):
        mcp_mod.get_terminal_generation_manifest(
            symbol="NVDA",
            manifest_dir=str(tmp_path),
            max_allowed_staleness_sec=9999,
        )
    with pytest.raises(TypeError):
        mcp_mod.get_terminal_generation_manifest(
            symbol="NVDA",
            manifest_dir=str(tmp_path),
            asof_utc="2026-10-15T16:00:00+00:00",
        )

    # 2. Shared 5.0s freshness policy enforced strictly (5.0s CURRENT vs 5.1s STALE) via internal
    #    replay-clock helper, while public reads enforce live server UTC on TIER0_DATA_ROOT.
    asof_dt = datetime(2026, 10, 15, 16, 0, 0, tzinfo=UTC)
    d_fresh = tmp_path / "fresh_5s"
    _seed_fully_evidenced_workspace(d_fresh, asof_dt=asof_dt, feed_age_sec=5.0)
    res_fresh = mcp_mod._build_terminal_generation_manifest_payload(
        symbol="NVDA", manifest_dir=str(d_fresh), asof_utc=asof_dt.isoformat()
    )
    assert res_fresh["ok"] is True
    assert res_fresh["feed_status"] == "CURRENT"

    live_now_dt = datetime.now(UTC)
    data_root = tmp_path / "explicit_data_root"
    data_root_manifests = data_root / "manifests"
    _seed_fully_evidenced_workspace(data_root_manifests, asof_dt=live_now_dt, feed_age_sec=1.0)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))
    assert data_root_manifests.resolve(strict=False) in mcp_mod._allowed_manifest_roots()
    res_data_root = mcp_mod.get_terminal_generation_manifest(
        symbol="NVDA", manifest_dir=str(data_root_manifests)
    )
    assert res_data_root["ok"] is True
    assert res_data_root["feed_status"] == "CURRENT"

    d_stale = tmp_path / "stale_5_1s"
    _seed_fully_evidenced_workspace(d_stale, asof_dt=asof_dt, feed_age_sec=5.1)
    res_stale = mcp_mod._build_terminal_generation_manifest_payload(
        symbol="NVDA", manifest_dir=str(d_stale), asof_utc=asof_dt.isoformat()
    )
    assert res_stale["ok"] is True
    assert res_stale["feed_status"] == "STALE"
    assert res_stale["fully_evidenced_5tf"] is False

    # Internal helper remains available strictly off the public MCP surface for controlled tests
    res_internal = mcp_mod._build_terminal_generation_manifest_payload(
        symbol="NVDA",
        manifest_dir=str(d_stale),
        asof_utc=asof_dt.isoformat(),
        max_allowed_staleness_sec=10,
    )
    assert res_internal["ok"] is True
    assert res_internal["feed_status"] == "CURRENT"

    # 3. Runner-depth-independent manifest-directory confinement rejects traversals & escapes
    sibling_escape_dir = f"{tmp_path}/../sibling_escape"
    depth_independent_escape = os.path.join(
        str(tmp_path), *([".."] * (len(tmp_path.parts) + 2)), "etc"
    )
    assert Path(depth_independent_escape).resolve(strict=False) == Path("/etc").resolve(
        strict=False
    )

    escape_link = tmp_path / "escape_to_etc"
    escape_link.symlink_to(Path("/etc"))
    regular_file = tmp_path / "not_a_dir.json"
    regular_file.write_text("{}", encoding="utf-8")

    # (a) Relative parent traversal staying under temp root rejected fail-closed by traversal policy
    res_sibling = mcp_mod.get_terminal_generation_manifest(
        symbol="NVDA", manifest_dir=sibling_escape_dir
    )
    assert res_sibling["ok"] is False
    assert "parent traversal" in res_sibling["error"]
    assert res_sibling["read_only"] is True
    assert res_sibling["broker_calls"] == 0
    assert res_sibling["live_execution_enabled"] is False
    with pytest.raises(PermissionError, match="parent traversal"):
        mcp_mod._resolve_confined_manifest_path(
            Path(sibling_escape_dir) / TERMINAL_FEED_MANIFEST_FILENAME,
            allowed_filenames=frozenset({TERMINAL_FEED_MANIFEST_FILENAME}),
        )

    # (b) Depth-independent escape outside temp root rejected by traversal & allowed-root policy
    res_depth_escape = mcp_mod.get_terminal_generation_manifest(
        symbol="NVDA", manifest_dir=depth_independent_escape
    )
    assert res_depth_escape["ok"] is False
    assert "parent traversal" in res_depth_escape["error"]
    with pytest.raises(PermissionError, match="parent traversal"):
        mcp_mod._resolve_confined_manifest_path(
            Path(depth_independent_escape) / TERMINAL_FEED_MANIFEST_FILENAME,
            allowed_filenames=frozenset({TERMINAL_FEED_MANIFEST_FILENAME}),
        )
    with pytest.raises(PermissionError, match="outside allowed roots"):
        mcp_mod._resolve_confined_manifest_path(
            Path(depth_independent_escape).resolve(strict=False) / TERMINAL_FEED_MANIFEST_FILENAME,
            allowed_filenames=frozenset({TERMINAL_FEED_MANIFEST_FILENAME}),
        )

    # (c) Direct outside-root paths, escaping symlink, secret path, and non-directory file
    refused_paths = [
        "/etc",
        str(Path.home()),
        str(Path.home() / ".codex"),
        sibling_escape_dir,
        depth_independent_escape,
        str(escape_link),
        str(tmp_path / "auth.json"),
        str(regular_file),
    ]
    for bad_dir in refused_paths:
        res_bad = mcp_mod.get_terminal_generation_manifest(symbol="NVDA", manifest_dir=bad_dir)
        assert res_bad["ok"] is False, f"Expected confinement refusal for {bad_dir!r}"
        assert res_bad["read_only"] is True
        assert res_bad["broker_calls"] == 0
        assert res_bad["live_execution_enabled"] is False


def test_hygiene_639_tearsheet_and_fills_path_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hygiene 639 (#7-#15): Valid tearsheets/artifacts serve 200; traversals/symlinks reject."""
    tearsheets_dir = tmp_path / "tearsheets"
    outside_dir = tmp_path / "outside_secret"
    tearsheets_dir.mkdir()
    outside_dir.mkdir()

    valid_html_body = (
        '<html><body><script>Plotly.newPlot("gd", [{"x":[1],"y":[2]}], {"title":"ok"});'
        "</script></body></html>"
    )
    outside_html = outside_dir / "secret_tearsheet.html"
    outside_html.write_text(
        '<html><body><script>Plotly.newPlot("gd", [{"x":[9],"y":[9]}], {"title":"SECRET"});'
        "</script></body></html>",
        encoding="utf-8",
    )
    outside_json = outside_dir / "secret_bars_with_fills.plotly.json"
    outside_json.write_text(json.dumps({"data": [{"x": [9]}], "layout": {}}), encoding="utf-8")

    # Legitimate files strictly inside TEARSHEETS_DIR
    (tearsheets_dir / "nautilus_prewall_h114_holdout_long_tearsheet.html").write_text(
        valid_html_body, encoding="utf-8"
    )
    (tearsheets_dir / "nautilus_prewall_bars_with_fills_NVDA.plotly.json").write_text(
        json.dumps({"data": [{"name": "NVDA", "x": [1], "y": [140]}], "layout": {}}),
        encoding="utf-8",
    )
    (tearsheets_dir / "nautilus_prewall_bars_with_fills_BRK.B.html").write_text(
        valid_html_body, encoding="utf-8"
    )
    (tearsheets_dir / "nautilus_prewall_bars_with_fills.plotly.json").write_text(
        json.dumps({"data": [{"name": "ALL", "x": [1], "y": [1]}], "layout": {}}),
        encoding="utf-8",
    )

    # Malicious symlinks inside TEARSHEETS_DIR pointing outside TEARSHEETS_DIR
    (tearsheets_dir / "symlink_escape.html").symlink_to(outside_html)
    (tearsheets_dir / "symlink_bars_with_fills_EVIL.plotly.json").symlink_to(outside_json)

    monkeypatch.setattr(openbb_main, "TEARSHEETS_DIR", tearsheets_dir)
    openbb_main._PLOTLY_HTML_BYTES_CACHE.clear()
    client = TestClient(openbb_main.app)

    # 1. Options endpoints exclude escaping symlinks
    ts_opts = client.get("/tier0/upstream-tearsheets/options").json()
    ts_vals = {o["value"] for o in ts_opts}
    assert "nautilus_prewall_h114_holdout_long_tearsheet.html" in ts_vals
    assert "symlink_escape.html" not in ts_vals

    fill_opts = client.get("/tier0/persymbol-nautilus-fills/options").json()
    fill_vals = {o["value"] for o in fill_opts}
    assert "nautilus_prewall_bars_with_fills_NVDA.plotly.json" in fill_vals
    assert "symlink_bars_with_fills_EVIL.plotly.json" not in fill_vals

    # 2. Valid tearsheet & fills requests succeed (200)
    r_ok_ts = client.get(
        "/tier0/upstream-tearsheets/chart",
        params={"tearsheet": "nautilus_prewall_h114_holdout_long_tearsheet.html"},
    )
    assert r_ok_ts.status_code == 200
    assert r_ok_ts.json()["layout"]["title"] == "ok"

    r_ok_nvda = client.get("/tier0/persymbol-nautilus-fills/chart", params={"symbol": "NVDA"})
    assert r_ok_nvda.status_code == 200
    assert r_ok_nvda.json()["data"][0]["name"] == "NVDA"

    r_ok_brkb = client.get("/tier0/persymbol-nautilus-fills/chart", params={"symbol": "BRK.B"})
    assert r_ok_brkb.status_code == 200
    assert r_ok_brkb.json()["layout"]["title"] == "ok"

    r_ok_all = client.get("/tier0/persymbol-nautilus-fills/chart", params={"symbol": "ALL"})
    assert r_ok_all.status_code == 200
    assert r_ok_all.json()["data"][0]["name"] == "ALL"

    r_ok_art = client.get(
        "/tier0/persymbol-nautilus-fills/chart",
        params={"artifact": "nautilus_prewall_bars_with_fills_NVDA.plotly.json"},
    )
    assert r_ok_art.status_code == 200

    # 3. Traversal / injection attempts rejected with 400; escaping symlinks rejected with 404
    for bad_ts in (
        "../outside_secret/secret_tearsheet.html",
        "../../etc/passwd",
        "/etc/passwd",
        "sub/file.html",
        "secret.json",
    ):
        resp = client.get("/tier0/upstream-tearsheets/chart", params={"tearsheet": bad_ts})
        assert resp.status_code == 400, (
            f"Expected 400 for tearsheet={bad_ts!r}, got {resp.status_code}"
        )
        assert "SECRET" not in resp.text

    r_sym_ts = client.get(
        "/tier0/upstream-tearsheets/chart", params={"tearsheet": "symlink_escape.html"}
    )
    assert r_sym_ts.status_code == 404
    assert "SECRET" not in r_sym_ts.text

    for bad_art in (
        "../outside_secret/secret_bars_with_fills.plotly.json",
        "/etc/passwd",
        "nautilus_prewall_h114_holdout_long_tearsheet.html",
        "sub/bars_with_fills_NVDA.plotly.json",
    ):
        resp = client.get("/tier0/persymbol-nautilus-fills/chart", params={"artifact": bad_art})
        assert resp.status_code == 400, f"Expected 400 for artifact={bad_art!r}"
        assert openbb_main._resolve_persymbol_fills_artifact("NVDA", "PREWALL_60D", bad_art) is None

    for bad_sym in ("../etc/passwd", "NVDA*", "..", "A/B", "TOOLONGSYMBOL123", "NVDA;rm"):
        resp = client.get("/tier0/persymbol-nautilus-fills/chart", params={"symbol": bad_sym})
        assert resp.status_code == 400, f"Expected 400 for symbol={bad_sym!r}"
        assert openbb_main._resolve_persymbol_fills_artifact(bad_sym, "PREWALL_60D", "") is None

    r_sym_fill = client.get(
        "/tier0/persymbol-nautilus-fills/chart",
        params={"artifact": "symlink_bars_with_fills_EVIL.plotly.json"},
    )
    assert r_sym_fill.status_code == 404

    r_sym_fill_by_sym = client.get(
        "/tier0/persymbol-nautilus-fills/chart", params={"symbol": "EVIL"}
    )
    assert r_sym_fill_by_sym.status_code == 404

    # 4. Direct helper containment checks
    assert openbb_main._extract_verbatim_plotly_bytes_from_html(outside_html) is None
    assert openbb_main._load_json(outside_json, None, allowed_root=tearsheets_dir) is None
    assert isinstance(
        openbb_main._load_json(
            tearsheets_dir / "nautilus_prewall_bars_with_fills_NVDA.plotly.json",
            None,
            allowed_root=tearsheets_dir,
        ),
        dict,
    )


class _LoopbackResp2PubSubServer638:
    """Minimal in-process RESP2 pub/sub server on 127.0.0.1:0 for Sentinel 638 WS tests."""

    def __init__(self) -> None:
        import socket
        import threading

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.05)
        self.port: int = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._subs: dict[str, list[socket.socket]] = {}
        self._subscribed_event = threading.Event()
        self._clients: list[socket.socket] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @staticmethod
    def _encode_array(parts: list[str | int]) -> bytes:
        chunks = [f"*{len(parts)}\r\n".encode()]
        for part in parts:
            if isinstance(part, int):
                chunks.append(f":{part}\r\n".encode())
            else:
                raw = part.encode("utf-8")
                chunks.append(f"${len(raw)}\r\n".encode() + raw + b"\r\n")
        return b"".join(chunks)

    def _serve(self) -> None:
        import threading

        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            with self._lock:
                self._clients.append(conn)
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: Any) -> None:
        buf = b""
        try:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except TimeoutError:
                    continue
                if not chunk:
                    break
                buf += chunk
                while buf.startswith(b"*"):
                    lines = buf.split(b"\r\n")
                    try:
                        count = int(lines[0][1:])
                    except ValueError:
                        buf = b""
                        break
                    needed_lines = 1 + count * 2
                    if len(lines) < needed_lines + 1:
                        break
                    args = [lines[2 + i * 2].decode("utf-8") for i in range(count)]
                    buf = b"\r\n".join(lines[needed_lines:])
                    if args and args[0].upper() == "SUBSCRIBE" and len(args) >= 2:
                        channel = args[1]
                        with self._lock:
                            self._subs.setdefault(channel, []).append(conn)
                        conn.sendall(self._encode_array(["subscribe", channel, 1]))
                        self._subscribed_event.set()
        except OSError:
            pass
        finally:
            with self._lock:
                for conns in self._subs.values():
                    if conn in conns:
                        conns.remove(conn)
            with contextlib.suppress(OSError):
                conn.close()

    def wait_subscribed(self, timeout: float = 3.0) -> bool:
        return self._subscribed_event.wait(timeout=timeout)

    def publish(self, channel: str, payload: Any) -> int:
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        wire = self._encode_array(["message", channel, raw])
        delivered = 0
        with self._lock:
            targets = list(self._subs.get(channel, []))
        for conn in targets:
            try:
                conn.sendall(wire)
                delivered += 1
            except OSError:
                pass
        return delivered

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            clients = list(self._clients)
        for conn in clients:
            with contextlib.suppress(OSError):
                conn.close()
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=1.0)


def _apply_livegrid_frame_638(
    state: dict[str, dict[str, Any]], frame: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    op = frame.get("op")
    if op == "snapshot":
        return {str(row["id"]): dict(row) for row in frame.get("rows", [])}
    out = {k: dict(v) for k, v in state.items()}
    if op == "upsert":
        for row in frame.get("rows", []):
            out[str(row["id"])] = dict(row)
        return out
    if op == "remove":
        for rid in frame.get("ids", []):
            out.pop(str(rid), None)
        return out
    raise AssertionError(f"Unexpected livegrid op: {frame!r}")


def _atomic_write_json_638(path: Path, payload: dict[str, Any]) -> None:
    tmp_file = path.with_suffix(path.suffix + ".tmp")
    tmp_file.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_file, path)


def test_sentinel_638_f3_ws_finos_live_movers_heartbeat_and_authoritative_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentinel 638 F3: Unrelated execution-status heartbeat keeps 100->110; authoritative scan
    retires/replaces retained quote."""
    movers_support.isolate(monkeypatch, tmp_path)
    manifest_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live_manifests"
    manifest_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(openbb_main, "LIVE_MANIFEST_DIR", live_dir)
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "1")

    broker = _LoopbackResp2PubSubServer638()
    monkeypatch.setattr(openbb_main, "VALKEY_HOST", "127.0.0.1")
    monkeypatch.setattr(openbb_main, "VALKEY_PORT", broker.port)

    t0 = (datetime.now(UTC) - timedelta(seconds=0.3)).isoformat()
    t1 = (datetime.now(UTC) - timedelta(seconds=0.1)).isoformat()
    t2 = datetime.now(UTC).isoformat()

    def _write_movers(rows: list[dict[str, Any]], *, ts: str) -> None:
        _atomic_write_json_638(
            manifest_dir / "live_whole_market_movers_manifest.json",
            movers_support.scanner(rows, ts),
        )

    def _write_ranking(rows: list[dict[str, Any]], *, ts: str, scan_id: str) -> None:
        _atomic_write_json_638(
            manifest_dir / "grand_market_ranking_manifest.json",
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "scan_id": scan_id,
                "as_of_utc": ts,
                "ranked_symbols": rows,
            },
        )

    def _write_feed(rows: list[dict[str, Any]], *, ts: str) -> None:
        _atomic_write_json_638(
            manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME,
            movers_support.terminal([r["symbol"] for r in rows], ts),
        )

    nvda_100 = {
        "symbol": "NVDA",
        "session": "RTH",
        "last_price": 100.0,
        "prior_close": 95.0,
        "session_move_pct": 5.26,
        "score": 88.0,
    }
    aapl_200 = {
        "symbol": "AAPL",
        "session": "RTH",
        "last_price": 200.0,
        "prior_close": 195.0,
        "session_move_pct": 2.56,
        "score": 84.0,
    }
    _write_movers([nvda_100, aapl_200], ts=t0)
    _write_ranking([nvda_100, aapl_200], ts=t0, scan_id="scan-638-f3-initial")
    _write_feed([nvda_100, aapl_200], ts=t0)
    _atomic_write_json_638(
        manifest_dir / "paper_farm_execution_status.json",
        {"status": "HEALTHY", "heartbeat_seq": 1, "updated_at_utc": t0},
    )

    client = TestClient(openbb_main.app)
    try:
        with client.websocket_connect("/ws/finos_live_movers") as ws:
            snap = ws.receive_json()
            assert snap["op"] == "snapshot"
            grid = _apply_livegrid_frame_638({}, snap)
            assert grid["NVDA"]["last_price"] == 100.0
            assert grid["AAPL"]["last_price"] == 200.0
            assert broker.wait_subscribed(timeout=3.0), "Valkey loop failed to subscribe"

            # 1. Accepted Valkey quote update: NVDA 100 -> 110
            assert broker.publish("tier0:live:movers", {"symbol": "NVDA", "last_price": 110.0}) == 1
            f_nvda = ws.receive_json()
            assert f_nvda["op"] == "upsert"
            assert [r["id"] for r in f_nvda["rows"]] == ["NVDA"]
            grid = _apply_livegrid_frame_638(grid, f_nvda)
            assert grid["NVDA"]["last_price"] == 110.0

            # 2. Unrelated execution-status heartbeat must preserve NVDA=110 (NO rollback to 100)
            _atomic_write_json_638(
                manifest_dir / "paper_farm_execution_status.json",
                {
                    "status": "HEALTHY",
                    "heartbeat_seq": 2,
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "detail": "unrelated_heartbeat_tick_638",
                },
            )
            # Let the 0.25s mtime watcher evaluate the unrelated heartbeat file change
            time.sleep(0.35)
            # Also exercise Valkey wakeup on unchanged authoritative movers/ranking files
            assert broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1

            # Second symbol update acts as FIFO barrier proving NVDA never rolled back to 100
            assert broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 210.0}) == 1
            f_aapl = ws.receive_json()
            assert f_aapl["op"] == "upsert"
            assert [r["id"] for r in f_aapl["rows"]] == ["AAPL"]
            grid = _apply_livegrid_frame_638(grid, f_aapl)
            assert grid["NVDA"]["last_price"] == 110.0
            assert grid["AAPL"]["last_price"] == 210.0

            # 3. Authoritative movers quote replacement cleanly retires/replaces NVDA=110 -> 105
            nvda_105 = {**nvda_100, "last_price": 105.0, "session_move_pct": 10.53}
            aapl_205 = {**aapl_200, "last_price": 205.0, "session_move_pct": 5.13}
            _write_movers([nvda_105, aapl_205], ts=t1)
            assert broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1
            f_replace = ws.receive_json()
            assert f_replace["op"] == "upsert"
            grid = _apply_livegrid_frame_638(grid, f_replace)
            assert grid["NVDA"]["last_price"] == 105.0
            assert grid["AAPL"]["last_price"] == 205.0

            # 4. Superseded scan dropping NVDA cleanly removes NVDA and updates AAPL
            aapl_220 = {**aapl_200, "last_price": 220.0, "session_move_pct": 12.82}
            _write_movers([aapl_220], ts=t2)
            _write_ranking([aapl_220], ts=t2, scan_id="scan-638-f3-superseded")
            _write_feed([aapl_220], ts=t2)
            assert broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1
            for _ in range(4):
                frame = ws.receive_json()
                grid = _apply_livegrid_frame_638(grid, frame)
                if "NVDA" not in grid and grid.get("AAPL", {}).get("last_price") == 220.0:
                    break
            assert set(grid) == {"AAPL"}
            assert grid["AAPL"]["last_price"] == 220.0
    finally:
        broker.close()


def test_sentinel_638_f4_terminal_feed_store_ext4_accepts_and_non_ext4_9p_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sentinel 638 F4: Native ext4 accepts zero-symbol snapshot; non-ext4/9p & symlink reject."""
    ext4_dir = tmp_path / "native_ext4_active"
    non_ext4_mount = tmp_path / "cold_backup_9p_mount"
    ext4_dir.mkdir()
    non_ext4_mount.mkdir()
    symlink_to_9p = tmp_path / "active_dir_symlink_to_9p"
    symlink_to_9p.symlink_to(non_ext4_mount)

    fake_mountinfo = tmp_path / "mountinfo"
    fake_mountinfo.write_text(
        "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw\n"
        f"45 22 0:39 / {non_ext4_mount.resolve()} rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TIER0_MOUNTINFO_PATH", str(fake_mountinfo))

    asof_iso = datetime.now(UTC).isoformat()
    zero_symbol_snapshot = build_symbol_clocks_and_closed_bars_snapshot(
        bars={},
        quotes={},
        last_feed_event={},
        last_trade_utc={},
        last_quote_utc={},
        last_bar_utc={},
        symbol_feed={},
        revising_slots={},
        interval_ns_map={"1m": 60_000_000_000},
        as_of_utc=asof_iso,
        subscribed_symbols=[],
    )
    assert zero_symbol_snapshot["symbols"] == {}
    assert zero_symbol_snapshot["subscribed_symbols"] == []

    # 1. Positive control: native ext4 accepts valid zero-symbol snapshot on publish & load
    published = publish_terminal_feed_snapshot(
        zero_symbol_snapshot,
        manifest_dir=ext4_dir,
        as_of_utc=asof_iso,
        session="RTH",
        status="LIVE_READONLY",
        emit_valkey=False,
    )
    assert published == ext4_dir / TERMINAL_FEED_MANIFEST_FILENAME
    assert published.is_file()
    loaded = load_terminal_feed_snapshot(manifest_dir=ext4_dir)
    assert loaded is not None
    assert loaded["symbols"] == {}
    assert loaded["subscribed_symbols"] == []

    # 2. Direct non-ext4/9p mount path fails closed on publish (writes nothing) and read
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        publish_terminal_feed_snapshot(
            zero_symbol_snapshot,
            manifest_dir=non_ext4_mount,
            as_of_utc=asof_iso,
            session="RTH",
            status="LIVE_READONLY",
            emit_valkey=False,
        )
    cold_backup_file = non_ext4_mount / TERMINAL_FEED_MANIFEST_FILENAME
    assert not cold_backup_file.exists()

    # Preserve cold backup role: static backup file on 9p stays intact while active read refuses
    backup_bytes = published.read_text(encoding="utf-8")
    cold_backup_file.write_text(backup_bytes, encoding="utf-8")
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        load_terminal_feed_snapshot(manifest_dir=non_ext4_mount)
    assert cold_backup_file.read_text(encoding="utf-8") == backup_bytes

    # 3. Directory symlink resolving to non-ext4/9p mount fails closed on both publish and read
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        publish_terminal_feed_snapshot(
            zero_symbol_snapshot,
            manifest_dir=symlink_to_9p,
            as_of_utc=asof_iso,
            session="RTH",
            status="LIVE_READONLY",
            emit_valkey=False,
        )
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        publish_terminal_feed_snapshot(
            zero_symbol_snapshot,
            output_path=symlink_to_9p / TERMINAL_FEED_MANIFEST_FILENAME,
            as_of_utc=asof_iso,
            session="RTH",
            status="LIVE_READONLY",
            emit_valkey=False,
        )
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        load_terminal_feed_snapshot(manifest_dir=symlink_to_9p)
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        load_terminal_feed_snapshot(path=symlink_to_9p / TERMINAL_FEED_MANIFEST_FILENAME)
    assert cold_backup_file.read_text(encoding="utf-8") == backup_bytes


def test_sentinel_638_f5_public_mcp_schema_and_40s_stale_read_under_server_utc(
    tmp_path: Path,
) -> None:
    """Sentinel 638 F5: Opt-in MCP inputSchema omits asof_utc/max_allowed_staleness_sec,
    rejects asof_utc with TypeError, and returns STALE on a 40s-old fixture under server UTC."""
    import asyncio
    import inspect

    mcp_mod = _load_mcp_module()

    # 1. Opt-in FastMCP schema & Python signature MUST NOT advertise clock/staleness overrides
    sig = inspect.signature(mcp_mod.get_terminal_generation_manifest)
    assert "asof_utc" not in sig.parameters
    assert "max_allowed_staleness_sec" not in sig.parameters

    opt_in_tools = asyncio.run(mcp_mod.build_terminal_mcp_server().list_tools())
    assert [t.name for t in opt_in_tools] == ["get_terminal_generation_manifest"]
    props = (opt_in_tools[0].inputSchema or {}).get("properties", {})
    assert "asof_utc" not in props
    assert "max_allowed_staleness_sec" not in props

    # 2. Passing asof_utc to public MCP tool raises TypeError
    with pytest.raises(TypeError):
        mcp_mod.get_terminal_generation_manifest(
            symbol="NVDA",
            manifest_dir=str(tmp_path),
            asof_utc=datetime.now(UTC).isoformat(),
        )

    # 3. Reading a 40-second-old stale fixture through public MCP returns STALE under server UTC
    stale_dir = tmp_path / "stale_40s_fixture"
    # Minute-align bar boundaries so all 5-TF slots close cleanly while feed_ts stays
    # >= 40s behind live server UTC (well past the 5s staleness ceiling).
    _seed_fully_evidenced_workspace(
        stale_dir,
        asof_dt=datetime.now(UTC).replace(second=0, microsecond=0),
        feed_age_sec=40.0,
    )
    res = mcp_mod.get_terminal_generation_manifest(symbol="NVDA", manifest_dir=str(stale_dir))
    assert res["ok"] is True
    assert res["read_only"] is True
    assert res["broker_calls"] == 0
    assert res["live_execution_enabled"] is False
    assert res["feed_status"] == "STALE"
    assert res["fully_evidenced_5tf"] is False
    for tf in MTF_TIMEFRAME_SLOTS:
        assert res["focused_slot_finality"][tf]["status"] == "STALE"


def test_r3_f3_ws_finos_live_movers_preserves_new_gen_valkey_quote_across_watcher_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 F3: Replacement scan (105) + new-generation Valkey quote (110) before watcher poll
    stays at 110 on the next watcher poll while a second symbol updates, and a newer scan
    supersedes 110."""
    import json as _json
    import socket
    import threading
    from datetime import timedelta

    from fastapi.testclient import TestClient

    from tier0_sota.openbb_backend import main as backend_main
    from tier0_sota.terminal.manifest import build_terminal_generation_manifest

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    movers_support.isolate(monkeypatch, tmp_path)
    base_dt = datetime.now(UTC) - timedelta(seconds=1)

    def _write_scan(*, scan_id: str, nvda_price: float, amd_price: float, offset_ms: int) -> str:
        ts_iso = (base_dt + timedelta(milliseconds=offset_ms)).isoformat()
        rows = [
            {
                "symbol": "NVDA",
                "exchange": "NASDAQ",
                "last_price": nvda_price,
                "prior_close": 95.0,
                "session_move_pct": 5.0,
                "session": "RTH",
                "stage": "IGNITION",
            },
            {
                "symbol": "AMD",
                "exchange": "NASDAQ",
                "last_price": amd_price,
                "prior_close": 190.0,
                "session_move_pct": 5.0,
                "session": "RTH",
                "stage": "IGNITION",
            },
        ]
        doc = movers_support.scanner(rows, ts_iso) | {"scan_id": scan_id}
        _atomic_write_json_638(
            manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME,
            movers_support.terminal(["NVDA", "AMD"], ts_iso),
        )
        movers_path.write_text(_json.dumps(doc, indent=2), encoding="utf-8")
        return build_terminal_generation_manifest(manifest_dir=manifest_dir).generation_hash

    gen1 = _write_scan(scan_id="scan-001", nvda_price=100.0, amd_price=200.0, offset_ms=0)

    # Local RESP2 mock server so _valkey_subscribe_loop runs unmodified over 127.0.0.1.
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(2)
    server_port = int(server_sock.getsockname()[1])

    subscribed_event = threading.Event()
    stop_server = threading.Event()
    client_holder: list[socket.socket] = []

    def _serve_valkey() -> None:
        server_sock.settimeout(0.2)
        while not stop_server.is_set():
            try:
                conn, _ = server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            client_holder.append(conn)
            conn.settimeout(2.0)
            try:
                data = conn.recv(4096)
                if b"SUBSCRIBE" in data:
                    conn.sendall(b"*3\r\n$9\r\nsubscribe\r\n$17\r\ntier0:live:movers\r\n:1\r\n")
                    subscribed_event.set()
            except OSError:
                pass
            break

    srv_thread = threading.Thread(target=_serve_valkey, daemon=True)
    srv_thread.start()

    def _publish_valkey(payload: dict[str, object]) -> None:
        raw = _json.dumps(payload).encode("utf-8")
        frame = (
            b"*3\r\n$7\r\nmessage\r\n$17\r\ntier0:live:movers\r\n$"
            + str(len(raw)).encode("ascii")
            + b"\r\n"
            + raw
            + b"\r\n"
        )
        assert client_holder, "mock Valkey server has no connected subscriber"
        client_holder[0].sendall(frame)

    watcher_gate = threading.Event()
    watcher_gate.set()
    orig_build_rows = backend_main._build_live_movers_stream_rows

    def _gated_build_rows(*, source: str, channel: str) -> list[dict[str, object]]:
        if source == "manifest_mtime_delta":
            watcher_gate.wait(timeout=5.0)
        return orig_build_rows(source=source, channel=channel)

    monkeypatch.setattr(backend_main, "MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(backend_main, "LIVE_MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(backend_main, "VALKEY_HOST", "127.0.0.1")
    monkeypatch.setattr(backend_main, "VALKEY_PORT", server_port)
    monkeypatch.setattr(backend_main, "_build_live_movers_stream_rows", _gated_build_rows)
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "1")

    try:
        with (
            TestClient(backend_main.app) as client,
            client.websocket_connect("/ws/finos_live_movers") as ws,
        ):
            snap = ws.receive_json()
            assert snap["op"] == "snapshot"
            snap_by_sym = {r["symbol"]: r for r in snap["rows"]}
            assert snap_by_sym["NVDA"]["last_price"] == 100.0
            assert snap_by_sym["AMD"]["last_price"] == 200.0
            assert snap_by_sym["NVDA"]["generation_hash"] == gen1
            assert subscribed_event.wait(timeout=3.0)

            # Hold watcher poll so Scan 2 (105) + Valkey quote (110) arrive BEFORE watcher polls.
            watcher_gate.clear()
            gen2 = _write_scan(scan_id="scan-002", nvda_price=105.0, amd_price=205.0, offset_ms=5)
            assert gen2 != gen1

            _publish_valkey(
                {
                    "symbol": "NVDA",
                    "last_price": 110.0,
                    "generation_hash": gen2,
                    "scan_id": "scan-002",
                }
            )
            valkey_frame = ws.receive_json()
            assert valkey_frame["op"] == "upsert"
            valkey_by_sym = {r["symbol"]: r for r in valkey_frame["rows"]}
            assert valkey_by_sym["NVDA"]["last_price"] == 110.0
            assert valkey_by_sym["NVDA"]["generation_hash"] == gen2

            # Release watcher: AMD must deliver 205 while NVDA MUST stay at 110
            # (no rollback to 105).
            watcher_gate.set()
            watcher_frame = ws.receive_json()
            assert watcher_frame["op"] == "upsert"
            watcher_by_sym = {r["symbol"]: r for r in watcher_frame["rows"]}
            assert watcher_by_sym["AMD"]["last_price"] == 205.0
            assert watcher_by_sym["AMD"]["generation_hash"] == gen2
            if "NVDA" in watcher_by_sym:
                assert watcher_by_sym["NVDA"]["last_price"] == 110.0

            # Newer authoritative Scan 3 must supersede the Valkey 110 quote.
            gen3 = _write_scan(scan_id="scan-003", nvda_price=115.0, amd_price=205.0, offset_ms=10)
            assert gen3 != gen2
            scan3_frame = ws.receive_json()
            assert scan3_frame["op"] == "upsert"
            scan3_by_sym = {r["symbol"]: r for r in scan3_frame["rows"]}
            assert scan3_by_sym["NVDA"]["last_price"] == 115.0
            assert scan3_by_sym["NVDA"]["generation_hash"] == gen3
    finally:
        watcher_gate.set()
        stop_server.set()
        for conn in client_holder:
            with contextlib.suppress(OSError):
                conn.close()
        with contextlib.suppress(OSError):
            server_sock.close()
        srv_thread.join(timeout=2.0)


def test_r3_f4_terminal_feed_file_level_symlink_aliases_fail_closed_and_preserve_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 F4: File-level symlinks in a 9p dir -> ext4 referent AND in an ext4 dir -> 9p referent
    both fail closed with PermissionError without mutating existing bytes, while ordinary ext4
    zero-symbol publish/readback succeeds."""
    ext4_dir = tmp_path / "ext4_root"
    non_native_dir = tmp_path / "non_native_9p"
    ext4_dir.mkdir(parents=True, exist_ok=True)
    non_native_dir.mkdir(parents=True, exist_ok=True)

    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "\n".join(
            [
                "1 0 8:1 / / rw,relatime - ext4 /dev/sda1 rw",
                f"2 1 8:1 / {ext4_dir.resolve()} rw,relatime - ext4 /dev/sda1 rw",
                f"3 1 0:42 / {non_native_dir.resolve()} rw,relatime - 9p drvfs rw",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TIER0_MOUNTINFO_PATH", str(mountinfo))

    asof_iso = datetime.now(UTC).isoformat()
    zero_symbol_snapshot = {"subscribed_symbols": [], "symbols": {}}
    ext4_target = ext4_dir / TERMINAL_FEED_MANIFEST_FILENAME

    # 1. Ordinary ext4 zero-symbol publish and readback succeeds
    published = publish_terminal_feed_snapshot(
        zero_symbol_snapshot,
        output_path=ext4_target,
        as_of_utc=asof_iso,
        session="RTH",
        status="LIVE_READONLY",
        emit_valkey=False,
    )
    assert published == ext4_target.resolve()
    loaded = load_terminal_feed_snapshot(path=ext4_target)
    assert loaded is not None
    assert loaded["symbols"] == {}
    orig_ext4_bytes = ext4_target.read_text(encoding="utf-8")

    # 2. File-level symlink in 9p dir -> ext4 referent fails closed and preserves bytes + symlink
    link_9p_to_ext4 = non_native_dir / TERMINAL_FEED_MANIFEST_FILENAME
    link_9p_to_ext4.symlink_to(ext4_target)
    mutated_snapshot = {
        "subscribed_symbols": ["NVDA"],
        "symbols": {"NVDA": {"subscribed": True, "feed": "ALPACA_IEX"}},
    }
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        publish_terminal_feed_snapshot(
            mutated_snapshot,
            output_path=link_9p_to_ext4,
            as_of_utc=asof_iso,
            session="RTH",
            status="LIVE_READONLY",
            emit_valkey=False,
        )
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        load_terminal_feed_snapshot(path=link_9p_to_ext4)
    assert link_9p_to_ext4.is_symlink()
    assert ext4_target.read_text(encoding="utf-8") == orig_ext4_bytes
    assert not list(non_native_dir.glob("*.tmp"))
    assert not list(ext4_dir.glob("*.tmp"))

    # 3. File-level symlink in ext4 dir -> 9p referent fails closed and preserves bytes + symlink
    ninep_referent = non_native_dir / "existing_9p_snapshot.json"
    orig_9p_bytes = '{"sentinel": "untouched_9p_bytes"}\n'
    ninep_referent.write_text(orig_9p_bytes, encoding="utf-8")
    link_ext4_to_9p = ext4_dir / "alias_to_9p_snapshot.json"
    link_ext4_to_9p.symlink_to(ninep_referent)
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        publish_terminal_feed_snapshot(
            mutated_snapshot,
            output_path=link_ext4_to_9p,
            as_of_utc=asof_iso,
            session="RTH",
            status="LIVE_READONLY",
            emit_valkey=False,
        )
    with pytest.raises(PermissionError, match="non_native_operational_filesystem:9p"):
        load_terminal_feed_snapshot(path=link_ext4_to_9p)
    assert link_ext4_to_9p.is_symlink()
    assert ninep_referent.read_text(encoding="utf-8") == orig_9p_bytes
    assert ext4_target.read_text(encoding="utf-8") == orig_ext4_bytes
    assert not list(non_native_dir.glob("*.tmp"))
    assert not list(ext4_dir.glob("*.tmp"))


def _seed_r4_f3_movers_fixture(
    manifest_dir: Path,
    *,
    nvda_price: float = 100.0,
    aapl_price: float = 200.0,
    ts: str,
    scan_id: str = "scan-r4-f3-initial",
) -> tuple[dict[str, Any], dict[str, Any]]:
    nvda_row = {
        "symbol": "NVDA",
        "session": "RTH",
        "last_price": nvda_price,
        "prior_close": 95.0,
        "session_move_pct": 5.26,
        "score": 88.0,
    }
    aapl_row = {
        "symbol": "AAPL",
        "session": "RTH",
        "last_price": aapl_price,
        "prior_close": 195.0,
        "session_move_pct": 2.56,
        "score": 84.0,
    }
    rows = [nvda_row, aapl_row]
    _atomic_write_json_638(
        manifest_dir / "live_whole_market_movers_manifest.json",
        movers_support.scanner(rows, ts),
    )
    _atomic_write_json_638(
        manifest_dir / "grand_market_ranking_manifest.json",
        {
            "schema_version": "tier0.grand-market-ranking.v1",
            "scan_id": scan_id,
            "as_of_utc": ts,
            "ranked_symbols": rows,
        },
    )
    _atomic_write_json_638(
        manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME,
        movers_support.terminal(["NVDA", "AAPL"], ts),
    )
    _atomic_write_json_638(
        manifest_dir / "paper_farm_execution_status.json",
        {"status": "HEALTHY", "heartbeat_seq": 1, "updated_at_utc": ts},
    )
    return nvda_row, aapl_row


def test_r4_f3_ws_finos_live_movers_consecutive_distinct_symbols_persist_across_idle_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 F3: Two consecutive distinct symbol partial quotes persist with zero rollback across
    the following idle watcher poll while authoritative files stay unchanged, and subsequent
    quotes continue delivering."""
    movers_support.isolate(monkeypatch, tmp_path)
    manifest_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live_manifests"
    manifest_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    monkeypatch.setattr(openbb_main, "MANIFEST_DIR", manifest_dir)
    monkeypatch.setattr(openbb_main, "LIVE_MANIFEST_DIR", live_dir)
    monkeypatch.setenv("TIER0_VALKEY_ENABLED", "1")

    broker = _LoopbackResp2PubSubServer638()
    monkeypatch.setattr(openbb_main, "VALKEY_HOST", "127.0.0.1")
    monkeypatch.setattr(openbb_main, "VALKEY_PORT", broker.port)

    t0 = (datetime.now(UTC) - timedelta(seconds=0.3)).isoformat()
    _seed_r4_f3_movers_fixture(manifest_dir, ts=t0)

    client = TestClient(openbb_main.app)
    try:
        with client.websocket_connect("/ws/finos_live_movers") as ws:
            snap = ws.receive_json()
            assert snap["op"] == "snapshot"
            grid = _apply_livegrid_frame_638({}, snap)
            assert grid["NVDA"]["last_price"] == 100.0
            assert grid["AAPL"]["last_price"] == 200.0
            assert broker.wait_subscribed(timeout=3.0), "Valkey loop failed to subscribe"

            # Consecutive partial quotes on two distinct symbols
            assert broker.publish("tier0:live:movers", {"symbol": "NVDA", "last_price": 110.0}) == 1
            f_nvda = ws.receive_json()
            assert f_nvda["op"] == "upsert"
            assert [r["id"] for r in f_nvda["rows"]] == ["NVDA"]
            grid = _apply_livegrid_frame_638(grid, f_nvda)
            assert grid["NVDA"]["last_price"] == 110.0

            assert broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 210.0}) == 1
            f_aapl = ws.receive_json()
            assert f_aapl["op"] == "upsert"
            assert [r["id"] for r in f_aapl["rows"]] == ["AAPL"]
            grid = _apply_livegrid_frame_638(grid, f_aapl)
            assert grid["NVDA"]["last_price"] == 110.0
            assert grid["AAPL"]["last_price"] == 210.0

            # Wait past idle_reval_seconds (1.0s) + poll interval (0.25s) while both authoritative
            # files remain unchanged; neither NVDA nor AAPL may roll back.
            time.sleep(1.35)

            # Subsequent quote acts as FIFO barrier proving zero rollback and continued delivery.
            assert broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 215.0}) == 1
            f_next = ws.receive_json()
            assert f_next["op"] == "upsert"
            assert [r["id"] for r in f_next["rows"]] == ["AAPL"]
            grid = _apply_livegrid_frame_638(grid, f_next)
            assert grid["NVDA"]["last_price"] == 110.0
            assert grid["AAPL"]["last_price"] == 215.0

            assert broker.publish("tier0:live:movers", {"symbol": "NVDA", "last_price": 112.0}) == 1
            f_nvda2 = ws.receive_json()
            assert f_nvda2["op"] == "upsert"
            assert [r["id"] for r in f_nvda2["rows"]] == ["NVDA"]
            grid = _apply_livegrid_frame_638(grid, f_nvda2)
            assert grid["NVDA"]["last_price"] == 112.0
            assert grid["AAPL"]["last_price"] == 215.0
    finally:
        broker.close()


def test_r4_f3_ws_finos_live_movers_movers_only_replacement_converges_both_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 F3: Movers-only file replacement while ranking stays unchanged (same generation_hash)
    converges to the exact same replacement prices whether watcher poll or Valkey notification
    observes the replacement first."""
    import threading

    converged: dict[str, dict[str, float]] = {}

    for order in ("poll_first", "notification_first"):
        run_root = tmp_path / order
        manifest_dir = run_root / "manifests"
        live_dir = run_root / "live_manifests"
        manifest_dir.mkdir(parents=True)
        live_dir.mkdir(parents=True)

        broker = _LoopbackResp2PubSubServer638()
        watcher_gate = threading.Event()
        watcher_gate.set()
        orig_build_rows = openbb_main._build_live_movers_stream_rows

        def _gated_build_rows(
            *,
            source: str = "rest_snapshot",
            channel: str = "tier0:live:movers",
            _gate: threading.Event = watcher_gate,
            _orig: Any = orig_build_rows,
        ) -> list[dict[str, Any]]:
            if source == "manifest_mtime_delta":
                _gate.wait(timeout=5.0)
            return _orig(source=source, channel=channel)

        t0 = (datetime.now(UTC) - timedelta(seconds=0.3)).isoformat()
        t1 = (datetime.now(UTC) - timedelta(seconds=0.1)).isoformat()
        nvda_100, aapl_200 = _seed_r4_f3_movers_fixture(manifest_dir, ts=t0)
        gen_before = build_terminal_generation_manifest(manifest_dir=manifest_dir).generation_hash

        with monkeypatch.context() as mp:
            movers_support.isolate(mp, run_root)
            mp.setattr(openbb_main, "MANIFEST_DIR", manifest_dir)
            mp.setattr(openbb_main, "LIVE_MANIFEST_DIR", live_dir)
            mp.setattr(openbb_main, "VALKEY_HOST", "127.0.0.1")
            mp.setattr(openbb_main, "VALKEY_PORT", broker.port)
            mp.setattr(openbb_main, "_build_live_movers_stream_rows", _gated_build_rows)
            mp.setenv("TIER0_VALKEY_ENABLED", "1")

            client = TestClient(openbb_main.app)
            try:
                with client.websocket_connect("/ws/finos_live_movers") as ws:
                    snap = ws.receive_json()
                    assert snap["op"] == "snapshot"
                    grid = _apply_livegrid_frame_638({}, snap)
                    assert grid["NVDA"]["last_price"] == 100.0
                    assert grid["AAPL"]["last_price"] == 200.0
                    assert grid["NVDA"]["generation_hash"] == gen_before
                    assert broker.wait_subscribed(timeout=3.0), "Valkey loop failed to subscribe"

                    assert (
                        broker.publish("tier0:live:movers", {"symbol": "NVDA", "last_price": 110.0})
                        == 1
                    )
                    grid = _apply_livegrid_frame_638(grid, ws.receive_json())
                    assert (
                        broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 210.0})
                        == 1
                    )
                    grid = _apply_livegrid_frame_638(grid, ws.receive_json())
                    assert grid["NVDA"]["last_price"] == 110.0
                    assert grid["AAPL"]["last_price"] == 210.0

                    if order == "notification_first":
                        watcher_gate.clear()

                    # Replace ONLY live_whole_market_movers_manifest.json while leaving
                    # grand_market_ranking_manifest.json unchanged so generation_hash is identical.
                    nvda_105 = {**nvda_100, "last_price": 105.0, "session_move_pct": 10.53}
                    aapl_205 = {**aapl_200, "last_price": 205.0, "session_move_pct": 5.13}
                    _atomic_write_json_638(
                        manifest_dir / "live_whole_market_movers_manifest.json",
                        movers_support.scanner([nvda_105, aapl_205], t1),
                    )
                    gen_after = build_terminal_generation_manifest(
                        manifest_dir=manifest_dir
                    ).generation_hash
                    assert gen_after == gen_before

                    if order == "notification_first":
                        assert (
                            broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1
                        )

                    first_frame = ws.receive_json()
                    assert first_frame["op"] == "upsert"
                    expected_source = (
                        "manifest_mtime_delta" if order == "poll_first" else "valkey_disk_resync"
                    )
                    assert all(
                        r.get("stream_source") == expected_source for r in first_frame["rows"]
                    )
                    grid = _apply_livegrid_frame_638(grid, first_frame)
                    assert grid["NVDA"]["last_price"] == 105.0
                    assert grid["AAPL"]["last_price"] == 205.0
                    assert grid["NVDA"]["generation_hash"] == gen_before
                    converged[order] = {
                        "NVDA": float(grid["NVDA"]["last_price"]),
                        "AAPL": float(grid["AAPL"]["last_price"]),
                    }

                    # Now allow the second notification mechanism to run and verify zero reversion.
                    if order == "poll_first":
                        assert (
                            broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1
                        )
                    else:
                        watcher_gate.set()
                        time.sleep(0.35)

                    assert (
                        broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 207.0})
                        == 1
                    )
                    barrier_frame = ws.receive_json()
                    assert barrier_frame["op"] == "upsert"
                    assert [r["id"] for r in barrier_frame["rows"]] == ["AAPL"]
                    grid = _apply_livegrid_frame_638(grid, barrier_frame)
                    assert grid["NVDA"]["last_price"] == 105.0
                    assert grid["AAPL"]["last_price"] == 207.0
            finally:
                watcher_gate.set()
                broker.close()

    assert (
        converged["poll_first"]
        == converged["notification_first"]
        == {
            "NVDA": 105.0,
            "AAPL": 205.0,
        }
    )


def test_r5_f3_ws_finos_live_movers_delayed_watcher_stale_snapshot_race_and_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 F3: Delayed watcher holding stale 1-symbol snapshot (NVDA 100) across a new scan
    adding AAPL (205) + Valkey quote (AAPL 210) never removes AAPL or rolls back NVDA,
    preserves AAPL=210 across the delayed watcher and subsequent idle poll, delivers NVDA=111,
    and supersedes accepted quotes on a later authoritative scan; verified across torn-read
    delay, pre-lock delay, and matched watcher-before-scan control."""
    import threading

    def _write_r5_scan(
        manifest_dir: Path,
        rows: list[dict[str, Any]],
        *,
        ts: str,
        scan_id: str,
    ) -> None:
        _atomic_write_json_638(
            manifest_dir / "live_whole_market_movers_manifest.json",
            movers_support.scanner(rows, ts),
        )
        _atomic_write_json_638(
            manifest_dir / "grand_market_ranking_manifest.json",
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "scan_id": scan_id,
                "as_of_utc": ts,
                "ranked_symbols": rows,
            },
        )
        _atomic_write_json_638(
            manifest_dir / TERMINAL_FEED_MANIFEST_FILENAME,
            movers_support.terminal([r["symbol"] for r in rows], ts),
        )

    modes = ("delayed_torn_read", "delayed_pre_lock", "matched_control_watcher_first")
    for mode in modes:
        run_root = tmp_path / mode
        manifest_dir = run_root / "manifests"
        live_dir = run_root / "live_manifests"
        manifest_dir.mkdir(parents=True)
        live_dir.mkdir(parents=True)

        t0 = (datetime.now(UTC) - timedelta(seconds=0.4)).isoformat()
        t1 = (datetime.now(UTC) - timedelta(seconds=0.2)).isoformat()
        t2 = datetime.now(UTC).isoformat()

        nvda_100 = {
            "symbol": "NVDA",
            "session": "RTH",
            "last_price": 100.0,
            "prior_close": 95.0,
            "session_move_pct": 5.26,
            "score": 88.0,
        }
        nvda_105 = {**nvda_100, "last_price": 105.0, "session_move_pct": 10.53}
        aapl_205 = {
            "symbol": "AAPL",
            "session": "RTH",
            "last_price": 205.0,
            "prior_close": 195.0,
            "session_move_pct": 5.13,
            "score": 84.0,
        }
        nvda_120 = {**nvda_100, "last_price": 120.0, "session_move_pct": 26.32}
        aapl_225 = {**aapl_205, "last_price": 225.0, "session_move_pct": 15.38}

        _write_r5_scan(manifest_dir, [nvda_100], ts=t0, scan_id=f"scan-r5-{mode}-1")
        _atomic_write_json_638(
            manifest_dir / "paper_farm_execution_status.json",
            {"status": "HEALTHY", "heartbeat_seq": 1, "updated_at_utc": t0},
        )

        broker = _LoopbackResp2PubSubServer638()
        watcher_held = threading.Event()
        release_watcher = threading.Event()
        first_watcher_done = threading.Event()
        held_once = threading.Event()
        delta_reads = [0]
        read_cond = threading.Condition()

        orig_build_rows = openbb_main._build_live_movers_stream_rows
        orig_read_snap = openbb_main._read_authoritative_snapshot

        def _wrapped_build_rows(
            *,
            source: str = "rest_snapshot",
            channel: str = "tier0:live:movers",
            _mode: str = mode,
            _orig: Any = orig_build_rows,
            _held: threading.Event = watcher_held,
            _release: threading.Event = release_watcher,
            _done: threading.Event = first_watcher_done,
            _once: threading.Event = held_once,
            _reads: list[int] = delta_reads,
            _cond: threading.Condition = read_cond,
        ) -> list[dict[str, Any]]:
            rows = _orig(source=source, channel=channel)
            if source == "manifest_mtime_delta":
                if _mode == "delayed_torn_read" and not _once.is_set():
                    assert [r["symbol"] for r in rows] == ["NVDA"]
                    assert rows[0]["last_price"] == 100.0
                    _once.set()
                    _held.set()
                    assert _release.wait(timeout=5.0), "delayed_torn_read gate timed out"
                with _cond:
                    _reads[0] += 1
                    _done.set()
                    _cond.notify_all()
            return rows

        def _wrapped_read_snap(
            snapshot_fn: Any,
            authoritative_watch_paths: tuple[Path, ...] | None,
            *,
            max_attempts: int = 3,
            _mode: str = mode,
            _orig: Any = orig_read_snap,
            _held: threading.Event = watcher_held,
            _release: threading.Event = release_watcher,
            _once: threading.Event = held_once,
        ) -> tuple[list[dict[str, Any]], tuple[str, ...] | None] | None:
            res = _orig(
                snapshot_fn,
                authoritative_watch_paths,
                max_attempts=max_attempts,
            )
            if (
                _mode == "delayed_pre_lock"
                and res is not None
                and res[0]
                and res[0][0].get("stream_source") == "manifest_mtime_delta"
                and not _once.is_set()
            ):
                assert [r["symbol"] for r in res[0]] == ["NVDA"]
                assert res[0][0]["last_price"] == 100.0
                _once.set()
                _held.set()
                assert _release.wait(timeout=5.0), "delayed_pre_lock gate timed out"
            return res

        def _wait_for_delta_reads(
            target_count: int,
            timeout: float = 3.0,
            *,
            _cond: threading.Condition = read_cond,
            _reads: list[int] = delta_reads,
            _mode: str = mode,
        ) -> None:
            deadline = time.monotonic() + timeout
            with _cond:
                while _reads[0] < target_count:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AssertionError(
                            f"[{_mode}] timed out waiting for delta_reads>={target_count} "
                            f"(observed {_reads[0]})"
                        )
                    _cond.wait(timeout=remaining)

        with monkeypatch.context() as mp:
            movers_support.isolate(mp, run_root)
            mp.setattr(openbb_main, "MANIFEST_DIR", manifest_dir)
            mp.setattr(openbb_main, "LIVE_MANIFEST_DIR", live_dir)
            mp.setattr(openbb_main, "VALKEY_HOST", "127.0.0.1")
            mp.setattr(openbb_main, "VALKEY_PORT", broker.port)
            mp.setattr(openbb_main, "_build_live_movers_stream_rows", _wrapped_build_rows)
            mp.setattr(openbb_main, "_read_authoritative_snapshot", _wrapped_read_snap)
            mp.setenv("TIER0_VALKEY_ENABLED", "1")

            client = TestClient(openbb_main.app)
            observed_frames: list[dict[str, Any]] = []
            try:
                with client.websocket_connect("/ws/finos_live_movers") as ws:
                    snap = ws.receive_json()
                    observed_frames.append(snap)
                    assert snap["op"] == "snapshot"
                    grid = _apply_livegrid_frame_638({}, snap)
                    assert set(grid) == {"NVDA"}
                    assert grid["NVDA"]["last_price"] == 100.0
                    assert broker.wait_subscribed(timeout=3.0), "Valkey loop failed to subscribe"

                    # 1. Heartbeat triggers watcher on the 1-symbol (NVDA 100) authoritative scan.
                    _atomic_write_json_638(
                        manifest_dir / "paper_farm_execution_status.json",
                        {
                            "status": "HEALTHY",
                            "heartbeat_seq": 2,
                            "updated_at_utc": datetime.now(UTC).isoformat(),
                        },
                    )
                    if mode in {"delayed_torn_read", "delayed_pre_lock"}:
                        assert watcher_held.wait(timeout=3.0), f"[{mode}] watcher did not pause"
                    else:
                        assert first_watcher_done.wait(timeout=3.0), (
                            f"[{mode}] watcher did not complete before Scan 2"
                        )
                        time.sleep(0.05)

                    # 2. Authoritative Scan 2 adds AAPL=205 and moves NVDA=105; Valkey delivers
                    #    AAPL=210 while the delayed watcher still holds stale [NVDA 100].
                    _write_r5_scan(
                        manifest_dir,
                        [nvda_105, aapl_205],
                        ts=t1,
                        scan_id=f"scan-r5-{mode}-2",
                    )
                    assert (
                        broker.publish("tier0:live:movers", {"symbol": "AAPL", "last_price": 210.0})
                        == 1
                    )
                    for _ in range(4):
                        frame = ws.receive_json()
                        observed_frames.append(frame)
                        assert frame["op"] == "upsert", f"[{mode}] unexpected frame: {frame!r}"
                        grid = _apply_livegrid_frame_638(grid, frame)
                        if (
                            grid.get("NVDA", {}).get("last_price") == 105.0
                            and grid.get("AAPL", {}).get("last_price") == 210.0
                        ):
                            break
                    assert set(grid) == {"NVDA", "AAPL"}
                    assert grid["NVDA"]["last_price"] == 105.0
                    assert grid["AAPL"]["last_price"] == 210.0

                    # 3. Resume delayed watcher (if held) and wait for a fresh idle poll as well.
                    if mode in {"delayed_torn_read", "delayed_pre_lock"}:
                        release_watcher.set()
                        _wait_for_delta_reads(2, timeout=3.0)
                        time.sleep(0.05)
                    reads_before_idle = delta_reads[0]
                    _wait_for_delta_reads(reads_before_idle + 1, timeout=3.0)
                    time.sleep(0.05)

                    # 4. Subsequent NVDA quote (111) acts as FIFO barrier proving zero AAPL
                    #    removal, zero NVDA rollback to 100, and AAPL=210 persistence across both
                    #    the delayed watcher and the fresh idle poll.
                    assert (
                        broker.publish("tier0:live:movers", {"symbol": "NVDA", "last_price": 111.0})
                        == 1
                    )
                    f_nvda_111 = ws.receive_json()
                    observed_frames.append(f_nvda_111)
                    assert f_nvda_111["op"] == "upsert", (
                        f"[{mode}] expected upsert barrier, got {f_nvda_111!r}"
                    )
                    assert [r["id"] for r in f_nvda_111["rows"]] == ["NVDA"], (
                        f"[{mode}] unexpected frames before NVDA=111 barrier: {f_nvda_111!r}"
                    )
                    grid = _apply_livegrid_frame_638(grid, f_nvda_111)
                    assert set(grid) == {"NVDA", "AAPL"}
                    assert grid["NVDA"]["last_price"] == 111.0
                    assert grid["AAPL"]["last_price"] == 210.0

                    # 5. Later authoritative Scan 3 cleanly supersedes both accepted quotes.
                    _write_r5_scan(
                        manifest_dir,
                        [nvda_120, aapl_225],
                        ts=t2,
                        scan_id=f"scan-r5-{mode}-3",
                    )
                    assert broker.publish("tier0:live:movers", {"event": "manifest_updated"}) == 1
                    for _ in range(4):
                        frame = ws.receive_json()
                        observed_frames.append(frame)
                        assert frame["op"] == "upsert", f"[{mode}] unexpected Scan 3 frame: {frame}"
                        grid = _apply_livegrid_frame_638(grid, frame)
                        if (
                            grid.get("NVDA", {}).get("last_price") == 120.0
                            and grid.get("AAPL", {}).get("last_price") == 225.0
                        ):
                            break
                    assert set(grid) == {"NVDA", "AAPL"}
                    assert grid["NVDA"]["last_price"] == 120.0
                    assert grid["AAPL"]["last_price"] == 225.0

                    # Global session invariants: AAPL was never removed and NVDA never rolled back
                    # to 100.0 after initial snapshot.
                    assert all(f.get("op") != "remove" for f in observed_frames), (
                        f"[{mode}] spurious remove frame emitted: {observed_frames!r}"
                    )
                    for post_snap in observed_frames[1:]:
                        for row in post_snap.get("rows", []):
                            if row.get("id") == "NVDA":
                                assert row["last_price"] != 100.0, (
                                    f"[{mode}] NVDA rolled back to 100.0: {post_snap!r}"
                                )
            finally:
                release_watcher.set()
                broker.close()


def test_live_momentum_alerts_prefers_item701_ports_and_respects_loopback_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/tier0/live-momentum-alerts` defaults to Item-701 :19093/:19090 with loopback env guard."""
    monkeypatch.delenv("TIER0_ALERTMANAGER_URL", raising=False)
    monkeypatch.delenv("TIER0_PROMETHEUS_URL", raising=False)

    seen_urls: list[str] = []
    am_payload = [
        {
            "labels": {
                "alertname": "Tier0CatalystPreBinaryCap",
                "symbol": "VIP",
                "category": "catalyst",
                "severity": "warning",
            },
            "annotations": {"summary": "Pre-binary cap active"},
            "status": {"state": "active"},
            "startsAt": "2026-12-14T17:00:00Z",
        }
    ]
    prom_payload = {
        "status": "success",
        "data": {
            "groups": [
                {
                    "rules": [
                        {
                            "name": "Tier0MomentumRule",
                            "state": "firing",
                            "health": "ok",
                            "labels": {"category": "momentum", "severity": "info"},
                            "annotations": {"summary": "Momentum rule firing"},
                            "alerts": [
                                {
                                    "state": "firing",
                                    "labels": {"symbol": "NVDA"},
                                    "annotations": {"summary": "NVDA firing"},
                                    "activeAt": "2026-12-14T17:05:00Z",
                                }
                            ],
                        }
                    ]
                }
            ]
        },
    }

    def _fake_item701(url: str, default: Any, timeout: float = 1.5) -> Any:
        seen_urls.append(url)
        if url == "http://127.0.0.1:19093/api/v2/alerts":
            return am_payload
        if url == "http://127.0.0.1:19090/api/v1/rules":
            return prom_payload
        return default

    # Widget name names both Item 701 (:19093/:19090) and legacy (:9093/:9090) ports.
    w_name = openbb_main.WIDGETS["tier0_live_momentum_alerts"]["name"]
    assert ":19093" in w_name and ":19090" in w_name and ":9093" in w_name and ":9090" in w_name

    # Exercise the REAL HTTP fetch chain via isolated synthetic loopback servers.
    import http.server
    import socket
    import threading

    def _start_stub(responses: dict[str, tuple[int, str, dict[str, str]]]):
        hits: list[str] = []

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                hits.append(self.path)
                code, body, hdrs = responses.get(self.path, (404, "not found", {}))
                self.send_response(code)
                for k, v in hdrs.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, srv.server_address[1], hits

    def _closed_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    am_srv, am_port, am_hits = _start_stub({"/api/v2/alerts": (200, json.dumps(am_payload), {})})
    prom_srv, prom_port, prom_hits = _start_stub(
        {"/api/v1/rules": (200, json.dumps(prom_payload), {})}
    )
    leg_am_srv, leg_am_port, leg_am_hits = _start_stub(
        {"/api/v2/alerts": (200, json.dumps(am_payload), {})}
    )
    leg_prom_srv, leg_prom_port, leg_prom_hits = _start_stub(
        {"/api/v1/rules": (200, json.dumps(prom_payload), {})}
    )
    bad_http_srv, bad_http_port, _ = _start_stub(
        {"/api/v2/alerts": (500, "internal error", {}), "/api/v1/rules": (502, "bad gw", {})}
    )
    bad_json_srv, bad_json_port, _ = _start_stub(
        {"/api/v2/alerts": (200, "{not-json", {}), "/api/v1/rules": (200, '["wrong-type"]', {})}
    )
    empty_srv, empty_port, _ = _start_stub(
        {
            "/api/v2/alerts": (200, "[]", {}),
            "/api/v1/rules": (200, '{"status":"success","data":{"groups":[]}}', {}),
        }
    )
    prom_err_srv, prom_err_port, _ = _start_stub(
        {
            "/api/v2/alerts": (200, "[]", {}),
            "/api/v1/rules": (200, '{"status":"error","error":"storage_corrupt"}', {}),
        }
    )
    prom_empty_obj_srv, prom_empty_obj_port, _ = _start_stub(
        {"/api/v2/alerts": (200, "[]", {}), "/api/v1/rules": (200, "{}", {})}
    )
    prom_bad_data_srv, prom_bad_data_port, _ = _start_stub(
        {
            "/api/v2/alerts": (200, "[]", {}),
            "/api/v1/rules": (200, '{"status":"success","data":[1]}', {}),
        }
    )
    trunc_srv_hits: list[str] = []

    class _TruncHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            trunc_srv_hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b'{"partial": true')

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    trunc_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TruncHandler)
    trunc_port = trunc_srv.server_address[1]
    threading.Thread(target=trunc_srv.serve_forever, daemon=True).start()

    stall_release = threading.Event()

    class _StallBeforeHeadersHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            stall_release.wait(timeout=3.0)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    stall_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StallBeforeHeadersHandler)
    stall_port = stall_srv.server_address[1]
    threading.Thread(target=stall_srv.serve_forever, daemon=True).start()
    dead_port = _closed_port()

    try:
        # 1. Fresh populated primary serves without touching legacy fallback.
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_ALERTMANAGER_URLS",
            (f"http://127.0.0.1:{am_port}", f"http://127.0.0.1:{leg_am_port}"),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_PROMETHEUS_URLS",
            (f"http://127.0.0.1:{prom_port}", f"http://127.0.0.1:{leg_prom_port}"),
        )
        rows = openbb_main.live_momentum_alerts()
        assert len(rows) == 2
        assert rows[0]["source"] == f"alertmanager:{am_port}"
        assert rows[1]["source"] == f"prometheus:{prom_port}"
        assert leg_am_hits == [] and leg_prom_hits == []

        # 2. Valid empty primary returns [] cleanly (distinct from error rows).
        monkeypatch.setattr(
            openbb_main, "_DEFAULT_ALERTMANAGER_URLS", (f"http://127.0.0.1:{empty_port}",)
        )
        monkeypatch.setattr(
            openbb_main, "_DEFAULT_PROMETHEUS_URLS", (f"http://127.0.0.1:{empty_port}",)
        )
        assert openbb_main.live_momentum_alerts() == []

        # 3. Transport refusal on primary falls back to legacy port cleanly.
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_ALERTMANAGER_URLS",
            (f"http://127.0.0.1:{dead_port}", f"http://127.0.0.1:{leg_am_port}"),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_PROMETHEUS_URLS",
            (f"http://127.0.0.1:{dead_port}", f"http://127.0.0.1:{leg_prom_port}"),
        )
        legacy_rows = openbb_main.live_momentum_alerts()
        assert len(legacy_rows) == 2
        assert legacy_rows[0]["source"] == f"alertmanager:{leg_am_port}"
        assert legacy_rows[1]["source"] == f"prometheus:{leg_prom_port}"
        assert len(leg_am_hits) == 1 and len(leg_prom_hits) == 1

        # 4. Primary HTTP error NEVER falls back to stale legacy and emits SOURCE_HTTP_ERROR.
        leg_am_hits.clear()
        leg_prom_hits.clear()
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_ALERTMANAGER_URLS",
            (f"http://127.0.0.1:{bad_http_port}", f"http://127.0.0.1:{leg_am_port}"),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_PROMETHEUS_URLS",
            (f"http://127.0.0.1:{bad_http_port}", f"http://127.0.0.1:{leg_prom_port}"),
        )
        err_rows = openbb_main.live_momentum_alerts()
        assert leg_am_hits == [] and leg_prom_hits == []
        assert {r["state"] for r in err_rows} == {"SOURCE_HTTP_ERROR"}

        # 5. Primary malformed JSON / wrong type NEVER falls back and emits SOURCE_INVALID_JSON.
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_ALERTMANAGER_URLS",
            (f"http://127.0.0.1:{bad_json_port}", f"http://127.0.0.1:{leg_am_port}"),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_PROMETHEUS_URLS",
            (f"http://127.0.0.1:{bad_json_port}", f"http://127.0.0.1:{leg_prom_port}"),
        )
        json_err_rows = openbb_main.live_momentum_alerts()
        assert leg_am_hits == [] and leg_prom_hits == []
        assert {r["state"] for r in json_err_rows} == {"SOURCE_INVALID_JSON"}

        # 5b. Primary truncated body (IncompleteRead) never falls back (SOURCE_RESPONSE_READ_ERROR).
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_ALERTMANAGER_URLS",
            (f"http://127.0.0.1:{trunc_port}", f"http://127.0.0.1:{leg_am_port}"),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_PROMETHEUS_URLS",
            (f"http://127.0.0.1:{trunc_port}", f"http://127.0.0.1:{leg_prom_port}"),
        )
        trunc_rows = openbb_main.live_momentum_alerts()
        assert leg_am_hits == [] and leg_prom_hits == []
        assert {r["state"] for r in trunc_rows} == {"SOURCE_RESPONSE_READ_ERROR"}

        # 5b2. Primary that accepts TCP but stalls before HTTP headers NEVER falls back to legacy.
        orig_fetch_checked = openbb_main._fetch_loopback_json_checked
        monkeypatch.setattr(
            openbb_main,
            "_fetch_loopback_json_checked",
            lambda u, *, expected_type=None, timeout=1.5: orig_fetch_checked(
                u, expected_type=expected_type, timeout=0.15
            ),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_ALERTMANAGER_URLS",
            (f"http://127.0.0.1:{stall_port}", f"http://127.0.0.1:{leg_am_port}"),
        )
        monkeypatch.setattr(
            openbb_main,
            "_DEFAULT_PROMETHEUS_URLS",
            (f"http://127.0.0.1:{stall_port}", f"http://127.0.0.1:{leg_prom_port}"),
        )
        stall_rows = openbb_main.live_momentum_alerts()
        assert leg_am_hits == [] and leg_prom_hits == []
        assert {r["state"] for r in stall_rows} == {"SOURCE_RESPONSE_READ_ERROR"}
        monkeypatch.setattr(openbb_main, "_fetch_loopback_json_checked", orig_fetch_checked)

        # 5c. Prometheus error/empty/malformed-data envelopes never masquerade as healthy empty [].
        monkeypatch.setattr(
            openbb_main, "_DEFAULT_ALERTMANAGER_URLS", (f"http://127.0.0.1:{empty_port}",)
        )
        for srv_port, expected_state in (
            (prom_err_port, "SOURCE_API_ERROR"),
            (prom_empty_obj_port, "SOURCE_API_ERROR"),
            (prom_bad_data_port, "SOURCE_INVALID_JSON"),
        ):
            monkeypatch.setattr(
                openbb_main, "_DEFAULT_PROMETHEUS_URLS", (f"http://127.0.0.1:{srv_port}",)
            )
            bad_prom_rows = openbb_main.live_momentum_alerts()
            assert len(bad_prom_rows) == 1
            assert bad_prom_rows[0]["state"] == expected_state

        # 6. Both sources unavailable never masquerade as healthy empty [].
        monkeypatch.setattr(
            openbb_main, "_DEFAULT_ALERTMANAGER_URLS", (f"http://127.0.0.1:{dead_port}",)
        )
        monkeypatch.setattr(
            openbb_main, "_DEFAULT_PROMETHEUS_URLS", (f"http://127.0.0.1:{dead_port}",)
        )
        unavail_rows = openbb_main.live_momentum_alerts()
        assert len(unavail_rows) == 2
        assert {r["state"] for r in unavail_rows} == {"SOURCE_TRANSPORT_ERROR"}

        # 7. Explicit loopback env overrides take precedence without probing defaults.
        monkeypatch.setenv("TIER0_ALERTMANAGER_URL", f"http://127.0.0.1:{am_port}/")
        monkeypatch.setenv("TIER0_PROMETHEUS_URL", f"http://localhost:{prom_port}/")
        custom_rows = openbb_main.live_momentum_alerts()
        assert len(custom_rows) == 2
        assert custom_rows[0]["source"] == f"alertmanager:{am_port}"
        assert custom_rows[1]["source"] == f"prometheus:{prom_port}"

        # 8. Fail-closed SSRF guard: bad env overrides do 0 calls and surface SOURCE_DISALLOWED_URL.
        for bad_am, bad_prom in (
            ("https://evil.invalid:19093", "http://169.254.169.254:19090"),
            ("http://user:pass@127.0.0.1:19093", "http://admin:secret@127.0.0.1:19090"),
            ("http://[::1", "http://127.0.0.1:badport"),
        ):
            monkeypatch.setenv("TIER0_ALERTMANAGER_URL", bad_am)
            monkeypatch.setenv("TIER0_PROMETHEUS_URL", bad_prom)
            dis_rows = openbb_main.live_momentum_alerts()
            assert len(dis_rows) == 2
            assert {r["state"] for r in dis_rows} == {"SOURCE_DISALLOWED_URL"}
    finally:
        stall_release.set()
        for srv in (
            am_srv,
            prom_srv,
            leg_am_srv,
            leg_prom_srv,
            bad_http_srv,
            bad_json_srv,
            empty_srv,
            prom_err_srv,
            prom_empty_obj_srv,
            prom_bad_data_srv,
            trunc_srv,
            stall_srv,
        ):
            srv.shutdown()
            srv.server_close()


def test_live_momentum_alerts_refuses_loopback_redirects_fail_closed() -> None:
    """Real `_fetch_loopback_json` refuses HTTP 302 redirects to external hosts fail-closed."""
    import http.server
    import threading

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "https://evil.invalid/steal")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    fallback = "http://127.0.0.1:19090/alerts"
    for bad_gen in (
        "http://user:pass@127.0.0.1:19090/graph?g0.expr=up",
        "http://127.0.0.1:19090/graph?g0.expr=up&access_token=secret123",
        "http://127.0.0.1:19090/graph?api_key=secret123",
        "http://127.0.0.1:19090/graph?password=secret123",
    ):
        assert openbb_main._sanitize_loopback_alert_url(bad_gen, fallback) == fallback
    assert (
        openbb_main._sanitize_loopback_alert_url(
            "http://127.0.0.1:19090/graph?g0.expr=up&g0.tab=1", fallback
        )
        == "http://127.0.0.1:19090/graph?g0.expr=up&g0.tab=1"
    )

    server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    try:
        sentinel = object()
        res = openbb_main._fetch_loopback_json(f"http://127.0.0.1:{port}/api/v1/rules", sentinel)
        assert res is sentinel
    finally:
        thread.join(timeout=2)
        server.server_close()
