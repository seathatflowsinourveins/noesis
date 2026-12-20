"""20:00 ET operator replay (no quotes, confirmations, clipboard or cloud calls).

Do not stage a Sunday opening alert at 19:59:59 (CLOSED) or 20:00:00 (no
completed overnight bar). At 20:01 a confirmed 20:00–20:01 bar can stage one
unconfirmed paper preset. A weeknight AFTER_HOURS bar ending at 20:00 is not
overnight either. Use strict intake for current bars; local replay is not a
freshness check or authorization to execute.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pytest
from tests.tv_pack_fixtures import refresh_with_payload, scan_json

from tier0_sota.live.execution import RapidReentryCooldown, resolve_reverse_candidate_for_session
from tier0_sota.tv import bridge
from tier0_sota.tv.tickets import current_et_session, refresh_tickets_from_paths

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_BELL = datetime(2026, 11, 29, 20, tzinfo=ZoneInfo("America/New_York"))
_FIRST_CLOSE = _BELL + timedelta(minutes=1)
_CONSOLE = Path(__file__).resolve().parents[1] / "scripts" / "tv_console.sh"


def _at(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    monkeypatch.setattr(bridge.time, "time_ns", lambda: int(now.timestamp()) * 10**9)


def _alert(close: datetime = _FIRST_CLOSE, **fields: Any) -> dict[str, Any]:
    return {
        "schema_version": "tier0.tv-alert.v1",
        "strategy_id": "SignalExecutionStrategy",
        "data_source": "tradingview_pine_v6",
        "symbol": "SOXX",
        "ts_utc_ms": int(round(close.timestamp() * 1000)),
        "bar_confirmed": True,
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "side": "BUY",
        "session": "OVERNIGHT",
        "order_type": "STOP_LIMIT",
        "trigger_price": "100.01",
        "stop_price": "99.01",  # 99.0099 rounded inward to the cent
        "limit_collar_bps": 50,
        "natr_pct": "0.012",
        "trailing_schedule": "tight_near_lossless",
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "qty": 1,
        "semi_auto_confirmed": False,
        **fields,
    }


@pytest.mark.parametrize(
    ("bell", "prior_session"),
    [(_BELL, "CLOSED"), (_BELL + timedelta(days=1), "AFTER_HOURS")],
    ids=["sunday-reopen", "monday-handoff"],
)
def test_first_completed_overnight_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bell: datetime, prior_session: str
) -> None:
    staged = tmp_path / "staged_tv_presets.json"
    audit = tmp_path / "tv_half_auto_audit.duckdb"

    def stage(close: datetime) -> dict[str, Any]:
        return bridge.stage_tv_alert_preset(
            _alert(close, data_source="alpaca_boats"),
            expected_source="alpaca_boats",
            origin=bridge.PresetOrigin.SCAN,
            staged_path=staged,
            watchlist_path=tmp_path / "watchlist.json",
            venue="ALPACA",
            live_intake=True,
        )

    before = bell - timedelta(seconds=1)
    _at(monkeypatch, before)
    assert current_et_session(before) == prior_session
    with pytest.raises(ValueError, match="XNYS bar close"):
        stage(bell - timedelta(minutes=1))

    _at(monkeypatch, bell)
    assert current_et_session(bell) == "OVERNIGHT"
    with pytest.raises(ValueError, match="minute began"):
        stage(bell)
    with pytest.raises(ValueError, match="recent confirmed whole-minute bar close"):
        stage(bell + timedelta(minutes=1))
    assert not staged.exists() and not audit.exists()

    first_close = bell + timedelta(minutes=1)
    _at(monkeypatch, first_close)
    row = stage(first_close)
    bundle = json.loads(staged.read_text())
    assert bundle["paper_only"] is True and bundle["live_execution_enabled"] is False
    assert bundle["presets"] == [row]
    assert row["symbol"] == "SOXX" and row["side"] == "BUY" and row["session"] == "OVERNIGHT"
    assert row["qty"] == 1 and row["semi_auto_confirmed"] is False
    assert row["stop_price"] == 99.01 and row["limit_collar_bps"] == 50
    assert row["order_type"] == "STOP_LIMIT"
    on = row["session_order_presets"]["OVERNIGHT"]
    assert on["outside_rth"] is True and on["collar_bps"] == 50
    assert on["order_mode"] == "STOP_LIMIT"
    assert on["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"
    for preset in row["session_order_presets"].values():
        entry = Decimal(str(preset["entry_limit_price"]))
        stop = Decimal(str(preset["initial_stop_price"]))
        assert stop % Decimal("0.01") == 0 and 0 < (entry - stop) / entry <= Decimal("0.02")
    with duckdb.connect(str(audit), read_only=True) as conn:
        assert conn.sql(
            "SELECT alert_id, session, order_type, limit_collar_bps, qty, semi_auto_confirmed, "
            "status FROM tv_staged_presets"
        ).fetchall() == [
            (row["alert_id"], "OVERNIGHT", "STOP_LIMIT", 50, 1, False, "ACTIVE_STAGED")
        ]


@pytest.mark.parametrize(("underlying", "inverse"), [("SOXX", "SOXS"), ("QQQ", "SQQQ")])
def test_peak_reverse_routes_a_separate_inverse_long_or_etb_short(
    monkeypatch: pytest.MonkeyPatch, underlying: str, inverse: str
) -> None:
    _at(monkeypatch, _FIRST_CLOSE)
    peak = _alert(
        symbol=underlying,
        side="SELL",
        stop_price="101.01",
        setup_archetype="PEAK_REVERSAL",
        peak_confirmed=True,
        pair_symbol=inverse,
        auto_reverse_policy="FLATTEN_FIRST_PEAK_CLIMAX_REVERSE",
    )
    with pytest.raises(
        ValueError, match="ALPACA_OVERNIGHT_SHORT_UNSUPPORTED_ROUTE_IBKR_OR_INVERSE"
    ):
        bridge.validate_tv_alert_payload(peak, venue="ALPACA", live_intake=True)

    target, side, origin = resolve_reverse_candidate_for_session(
        {"source_symbol": underlying, "source_side": "LONG"},
        session="OVERNIGHT",
        venue_profile="ALPACA_PAPER_1000",
        borrow_etb=True,
    )
    assert (target, side, origin) == (inverse, "LONG", f"INVERSE_HEDGE_{inverse}")
    hedge = bridge.validate_tv_alert_payload(
        _alert(symbol=target), venue="ALPACA", live_intake=True
    )
    assert (hedge["symbol"], hedge["side"], hedge["venue_profile"]) == (
        inverse,
        "BUY",
        "ALPACA_PAPER_1000",
    )

    direct = {**peak, "venue": "IBKR", "venue_profile": "IBKR_PAPER_4002"}
    borrow = {
        "symbol": underlying,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "ibkr_paper_4002",
        "borrow_as_of_utc": _BELL.isoformat(),
    }
    for entry, error in [
        ({}, "affirmative IBKR"),
        ({**borrow, "easy_to_borrow": False}, "watchlist borrow gate"),
        ({**borrow, "borrow_source": "alpaca_paper_asset"}, "affirmative IBKR"),
        ({**borrow, "borrow_as_of_utc": (_BELL - timedelta(minutes=16)).isoformat()}, "Stale"),
    ]:
        with pytest.raises(ValueError, match=error):
            bridge.validate_tv_alert_payload(
                direct, venue="IBKR", watchlist_manifest={"entries": [entry]}, live_intake=True
            )
    row = bridge.validate_tv_alert_payload(
        direct, venue="IBKR", watchlist_manifest={"entries": [borrow]}, live_intake=True
    )
    assert (row["symbol"], row["side"], row["venue_profile"]) == (
        underlying,
        "SELL",
        "IBKR_PAPER_4002",
    )
    assert row["stop_price"] == 101.01
    assert row["peak_confirmed"] is True and row["setup_archetype"] == "PEAK_REVERSAL"
    assert row["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
    assert row["auto_reverse"] is True and row["auto_reentry"] is True
    assert row["reentry_cooldown_secs"] == 60
    assert row["qty"] == 1 and row["semi_auto_confirmed"] is False


def test_same_side_reentry_waits_a_full_minute_after_flatten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _at(monkeypatch, _FIRST_CLOSE)
    row = bridge.validate_tv_alert_payload(_alert(), venue="ALPACA", live_intake=True)
    assert row["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
    # Model the close acknowledgment, not a fill or confirmation from a broker.
    flat_at = _FIRST_CLOSE.astimezone(UTC)
    cooldown = RapidReentryCooldown(
        symbol=row["symbol"],
        closed_side="LONG",
        closed_at_utc=flat_at.isoformat(),
        reentry_eligible_after_utc=(
            flat_at + timedelta(seconds=row["reentry_cooldown_secs"])
        ).isoformat(),
        source_client_id=row["alert_id"],
        account=row["venue_profile"],
    )
    assert not cooldown.is_ready(flat_at + timedelta(milliseconds=59_999))
    assert cooldown.is_ready(flat_at + timedelta(seconds=60))


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"bar_confirmed": False}, "bar_confirmed"),
        ({"limit_collar_bps": 35}, "collar"),
        ({"order_type": "STOP_MARKET"}, "requires STOP_LIMIT"),
        ({"stop_price": "98.00"}, "Stop distance"),
        ({"stop_price": "99.0099"}, "Rule-612 initial stop"),
        ({"qty": 2}, "qty"),
        ({"semi_auto_confirmed": True}, "semi_auto_confirmed"),
        ({"reentry_cooldown_secs": 59}, "reentry_cooldown_secs"),
        ({"auto_reentry": False}, "auto-reverse settings invalid"),
    ],
)
def test_first_bar_does_not_relax_staging_guards(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], error: str
) -> None:
    _at(monkeypatch, _FIRST_CLOSE)
    with pytest.raises(ValueError, match=error):
        bridge.validate_tv_alert_payload(_alert(**fields), venue="ALPACA", live_intake=True)


@pytest.mark.skipif(os.name == "nt", reason="WSL/Linux operator console")
def test_console_shellcheck() -> None:
    shellcheck = shutil.which("shellcheck")
    assert shellcheck is not None, "ShellCheck is required for the overnight readiness check"
    subprocess.run([shellcheck, str(_CONSOLE)], check=True)


@pytest.mark.skipif(os.name == "nt", reason="WSL/Linux operator console")
def test_console_replays_into_isolated_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bash = shutil.which("bash")
    assert bash is not None
    # No inherited manifest/pack overrides, credentials, shell init or clipboard.
    env = {
        "HOME": str(tmp_path),
        "PATH": os.defpath,
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
        "TIER0_DATA_ROOT": str(tmp_path / "data"),
    }
    cmd = [bash, str(_CONSOLE), "ingest", "-", "ALPACA"]
    # Replay skips wall-clock freshness, not whole-minute alignment or bell boundaries.
    mon_bell = _BELL + timedelta(days=1)
    for close, expected_msg in (
        (_BELL - timedelta(minutes=1), "closed"),
        (_BELL, "closed"),
        (mon_bell, "after_hours"),
        (_FIRST_CLOSE + timedelta(milliseconds=500), "whole-minute"),
    ):
        rejected = subprocess.run(
            cmd, input=json.dumps(_alert(close)), text=True, capture_output=True, env=env
        )
        assert rejected.returncode != 0 and expected_msg in rejected.stderr.lower()
    # Strict intake also rejects a Monday 19:59 ET AFTER_HOURS close labeled OVERNIGHT.
    _at(monkeypatch, mon_bell - timedelta(minutes=1))
    with pytest.raises(ValueError, match="XNYS bar close"):
        bridge.validate_tv_alert_payload(
            _alert(mon_bell - timedelta(minutes=1)), venue="ALPACA", live_intake=True
        )
    assert not (tmp_path / "data" / "manifests" / "tv_sota_pack").exists()
    result = subprocess.run(
        cmd, input=json.dumps(_alert()), text=True, capture_output=True, check=True, env=env
    )
    pack = tmp_path / "data" / "manifests" / "tv_sota_pack"
    assert not (pack / "staged_tv_presets.json").exists()
    assert json.loads(result.stdout)["staged_count"] == 0
    (row,) = json.loads(result.stdout)["display_alerts"]
    assert (row["ts_utc_ms"], row["symbol"]) == (_alert()["ts_utc_ms"], "SOXX")
    assert row["qty"] == 1 and row["semi_auto_confirmed"] is False
    result = subprocess.run(
        [bash, str(_CONSOLE), "audit"], env=env, capture_output=True, text=True, check=True
    )
    audit = json.loads(result.stdout)
    assert audit["audit_rows"] == 0 and audit["by_status"] == {}

    # Refresh at the replay timestamp cannot promote a display alert.
    manifests = pack.parent
    movers = {"entries": [], "generated_at_utc": _FIRST_CLOSE.astimezone(UTC).isoformat()}
    movers_path = manifests / "live_whole_market_movers_manifest.json"
    movers_path.write_text(scan_json(movers))
    bundle_path = manifests / "live_lane_order_preset_bundle.json"
    bundle_path.write_text(json.dumps({"presets": []}))
    refresh_tickets_from_paths(
        movers_path=movers_path,
        bundle_path=bundle_path,
        out_dir=pack,
        venue="ALPACA",
        now_utc=_FIRST_CLOSE.astimezone(UTC),
    )
    assert not (pack / "staged_tv_presets.json").exists()
    refreshed_audit = json.loads(
        subprocess.run(
            [bash, str(_CONSOLE), "audit"], env=env, capture_output=True, text=True, check=True
        ).stdout
    )
    assert refreshed_audit["by_status"] == {}

    # Exercise the operator E2E without the authenticated scan or recursion into pytest.
    movers["generated_at_utc"] = datetime.now(UTC).isoformat()
    movers_path.write_text(scan_json(movers))
    incomplete = subprocess.run(
        [bash, str(_CONSOLE), "e2e", "--skip-live-scan", "--skip-tests"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert incomplete.returncode != 0 and "[VERDICT: PASS]" not in incomplete.stdout
    assert "INCOMPLETE" in incomplete.stdout and "Alpaca RPM=1000" in incomplete.stdout
    assert not (pack / "tv_watchlist_sync_payload.json").exists()
    assert not (pack / "tier0_sota_tv_watchlists_live.txt").exists()
    tickets = json.loads((pack / "live_half_auto_tickets.json").read_bytes())
    assert tickets["movers_generated_at_utc"] == movers["generated_at_utc"]
    assert tickets["charter_guards"]["live_execution_enabled"] is False
    layout = json.loads((pack / "tv_layout_blueprints.json").read_bytes())
    assert layout["zero_cdp_policy"] is True


def test_preset_setup_filters_illiquid_spreads_sub10_and_non_overnight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.tv.tickets import run_preset_setup_automation

    now = datetime(2026, 11, 30, 1, 2, 10, tzinfo=UTC)  # 20:02:10 ET OVERNIGHT
    close_iso = "2026-11-30T01:01:00Z"
    rows = [
        {
            "symbol": "AEHL",
            "last_price": 13.05,
            "spread_bps": 85.0,
            "side": "BUY",
            "bar_close_utc": close_iso,
            "extreme_mover_eligible": True,
            "overnight_tradable": True,
        },
        {
            "symbol": "TINY",
            "last_price": 8.50,
            "spread_bps": 5.0,
            "side": "BUY",
            "bar_close_utc": close_iso,
            "extreme_mover_eligible": True,
            "overnight_tradable": True,
        },
        {
            "symbol": "DAYONLY",
            "last_price": 42.00,
            "spread_bps": 4.0,
            "side": "BUY",
            "bar_close_utc": close_iso,
            "extreme_mover_eligible": True,
            "overnight_tradable": False,
        },
        {
            "symbol": "SOXL",
            "last_price": 39.25,
            "spread_bps": 4.0,
            "side": "BUY",
            "rvol": 3.0,
            "mtf_aligned_count": 5,
            "vol_buildup_ratio": 2.0,
            "dollar_vol": 500_000_000,
            "vwap_extension_pct": 1.0,
            "bar_close_utc": close_iso,
            "overnight_tradable": True,
        },
    ]
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now.isoformat(),
                "status": "AVAILABLE",
                "ranked_count": len(rows),
                "feed_sources": ["alpaca_boats"],
                "entries": rows,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(bridge.time, "time_ns", lambda: int(now.timestamp()) * 10**9)
    summary = run_preset_setup_automation(
        manifest_dir=tmp_path,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        max_stage=3,
        now_utc=now,
        live_intake=True,
    )
    assert summary["newly_staged_symbols"] == ["SOXL"]
    assert summary["active_staged_symbols"] == ["SOXL"]


def test_justfile_paper_recipes_default_to_1000rpm() -> None:
    import re

    just_txt = (Path(__file__).resolve().parents[1] / "justfile").read_text(encoding="utf-8")
    tv_blocks = dict(
        re.findall(
            r"(?ms)^\[(unix|windows)\]\ntv-confirm-paper alert_id \*args:\n((?:    [^\n]*\n?)+)",
            just_txt,
        )
    )
    assert set(tv_blocks.keys()) == {"unix", "windows"}
    assert 'TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"' in tv_blocks["unix"]
    assert "TIER0_ALPACA_RPM" in tv_blocks["windows"] and "'1000'" in tv_blocks["windows"]

    pf_unix = re.search(
        r"(?ms)^\[unix\]\npaper-farm \*args:\n((?:    [^\n]*\n?)+)",
        just_txt,
    )
    assert pf_unix is not None
    assert 'TIER0_ALPACA_RPM="${TIER0_ALPACA_RPM:-1000}"' in pf_unix.group(1)


def test_overnight_boats_zero_manual_price_stage_and_sip_delta(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from alpaca.data.enums import DataFeed

    now_utc = (_FIRST_CLOSE + timedelta(hours=2)).astimezone(UTC)
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_utc.isoformat(),
                "entries": [
                    {
                        "symbol": "SOXL",
                        "side": "LONG",
                        "natr_pct": 0.014,
                        "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
                        "pair_symbol": "SOXS",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _FakeQuoteClient:
        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            syms = getattr(req, "symbol_or_symbols", None)
            sym = syms[0] if isinstance(syms, list) else str(syms)
            if req.feed == DataFeed.BOATS:
                return {
                    sym: SimpleNamespace(
                        bid_price=38.30, ask_price=38.32, timestamp=now_utc - timedelta(seconds=2)
                    )
                }
            return {
                sym: SimpleNamespace(
                    bid_price=35.85, ask_price=35.87, timestamp=now_utc - timedelta(hours=52)
                )
            }

    client = _FakeQuoteClient()
    staged_path = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    first = bridge.resolve_or_stage_symbol_alert(
        "SOXL",
        staged_path=staged_path,
        watchlist_path=movers_path,
        venue="ALPACA",
        data_client=client,
        now_utc=now_utc,
    )
    assert first["ok"] is True and first["reused"] is False
    assert first["feed"] == "boats"
    assert first["quote"]["entry_ref"] == 38.32
    assert first["quote"]["sip_reference_price"] == 35.86
    assert first["quote"]["boats_vs_sip_delta_usd"] == 2.46
    assert first["quote"]["boats_vs_sip_delta_bps"] == 686.0
    preset = first["preset"]
    assert preset["trigger_price"] == 38.32
    assert preset["order_type"] == "STOP_LIMIT" and preset["limit_collar_bps"] == 50.0
    assert preset["qty"] == 1 and preset["semi_auto_confirmed"] is False
    assert preset["data_source"] == "alpaca_boats"
    assert preset["stop_distance_pct"] <= 0.02

    reused = bridge.resolve_or_stage_symbol_alert(
        "SOXL",
        staged_path=staged_path,
        watchlist_path=movers_path,
        venue="ALPACA",
        data_client=client,
        now_utc=now_utc,
    )
    assert reused["reused"] is True and reused["alert_id"] == first["alert_id"]

    # Bell minute (20:00:xx ET) and ALPACA overnight SHORT both fail closed.
    with pytest.raises(ValueError, match="closed"):
        bridge.fetch_live_quote_stage_inputs(
            "SOXL",
            venue="ALPACA",
            watchlist_path=movers_path,
            data_client=client,
            now_utc=(_BELL + timedelta(seconds=10)).astimezone(UTC),
        )
    with pytest.raises(
        ValueError, match="ALPACA_OVERNIGHT_SHORT_UNSUPPORTED_ROUTE_IBKR_OR_INVERSE"
    ):
        bridge.fetch_live_quote_stage_inputs(
            "SOXL",
            side="SELL",
            venue="ALPACA",
            watchlist_path=movers_path,
            data_client=client,
            now_utc=now_utc,
        )


@pytest.mark.skipif(os.name == "nt", reason="WSL/Linux operator console")
def test_tv_console_sh_symbol_direct_confirm_and_omni_hud_clarity(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    assert bash is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_key = tmp_path / "age.txt"
    fake_key.write_text("dummy-test-placeholder\n", encoding="utf-8")
    calls_log = tmp_path / "calls.log"
    fake_id = "1234567890abcdef1234567890abcdef"

    fnox_stub = bin_dir / "fnox"
    fnox_stub.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'echo "fnox:$*" >> {json.dumps(str(calls_log))}\n'
        "while [[ $# -gt 0 ]]; do\n"
        '  if [[ "$1" == "--" ]]; then shift; break; fi\n'
        "  shift\n"
        "done\n"
        'if [[ "$*" == *"tier0_sota.tv.bridge"* ]]; then\n'
        f"  echo {fake_id}\n"
        "else\n"
        '  echo \'{"ok":true,"stub":true}\'\n'
        "fi\n",
        encoding="utf-8",
    )
    fnox_stub.chmod(0o755)

    just_stub = bin_dir / "just"
    just_stub.write_text(
        f'#!/usr/bin/env bash\necho "just:$*" >> {json.dumps(str(calls_log))}\n',
        encoding="utf-8",
    )
    just_stub.chmod(0o755)

    env = {
        "HOME": str(tmp_path),
        "PATH": f"{bin_dir}:{os.defpath}",
        "FNOX_AGE_KEY_FILE": str(fake_key),
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
        "TIER0_DATA_ROOT": str(tmp_path / "data"),
    }
    # An identifier ending in a newline must never become valid via shell substitution.
    rejected = subprocess.run(
        [bash, str(_CONSOLE), "quote", "soxl\n"], env=env, capture_output=True, check=False
    )
    assert rejected.returncode == 2
    assert not calls_log.exists()
    subprocess.run(
        [bash, str(_CONSOLE), "quote", "sOxL", "seLL", "ibKr", "--venue-profile=MixedCase"],
        env=env,
        check=True,
        capture_output=True,
    )
    quote = calls_log.read_text(encoding="utf-8")
    assert "--quote-symbol SOXL --side SELL --venue IBKR" in quote
    assert "--venue-profile MixedCase" in quote
    subprocess.run(
        [bash, str(_CONSOLE), "confirm-paper", "soxl", "--dry-run", "--qty", "1"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [bash, str(_CONSOLE), "confirm-live", "soxl", "--dry-run", "--qty", "1"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    logged = calls_log.read_text(encoding="utf-8").splitlines()
    assert any("--resolve-symbol SOXL" in line and "--print-alert-id" in line for line in logged)
    assert any(f"--confirm-tv-alert {fake_id} --tv-qty 1 --dry-run" in line for line in logged)
    assert any(f"just:tv-confirm-live {fake_id} --tv-qty 1 --dry-run" == line for line in logged)

    pure_src = (
        Path(__file__).resolve().parents[1]
        / "pine"
        / "pure_upstream"
        / "tier0_pure_upstream_sota_24x5.pine"
    ).read_text(encoding="utf-8")
    for tok in (
        "i_show_card",
        "sess_label",
        "sess_exec_mech",
        "PRE_MARKET",
        "RTH",
        "AFTER_HOURS",
        "OVERNIGHT_24X5",
        "TV_NATIVE_STOP_MARKET",
        "TV_NATIVE_STOP_LIMIT_35BP",
        "TV_NATIVE_STOP_LIMIT_50BP",
        "paper_only=True",
        "mtf_delays_ignition=false",
    ):
        assert tok in pure_src


def test_tickets_and_tv_sota_pack_surface_oversold_avwap_parabolic_triggers_and_min_trail(
    tmp_path: Path,
) -> None:
    """Tickets + TvAlertV1 + tv_sota_pack expose AVWAP/reversal triggers & tight min_trailing."""

    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    bar_iso = "2026-10-15T14:30:00+00:00"
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_utc.isoformat(),
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "pin_symbols": ["SOXL", "SOXS"],
                "entries": [
                    {
                        "symbol": "OVSD",
                        "rank": 1,
                        "side": "BUY",
                        "last_price": 73.95,
                        "prior_close": 80.00,
                        "session_move_pct": -7.56,
                        "rvol_normalized": 3.4,
                        "dollar_vol": 28_000_000.0,
                        "natr_pct": 0.014,
                        "min_trailing_pct": 0.0035,
                        "potential_category": "OVERSOLD_CLIMAX_REVERSAL",
                        "setup_signal": "OVERSOLD_CLIMAX_REVERSAL",
                        "liquidity_tier": "LARGE_CAP_LIQUID",
                        "oversold_climax_confirmed": True,
                        "avwap_price": 75.10,
                        "avwap_dist_pct": -1.531,
                        "entry_trigger_price": 73.95,
                        "avwap_trigger_price": 75.10,
                        "reversal_trigger_price": 73.40,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": bar_iso,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "technicals": {"vwap": 75.10, "avwap": 75.10, "avwap_dist_pct": -1.531},
                    },
                    {
                        "symbol": "AVWP",
                        "rank": 2,
                        "side": "BUY",
                        "last_price": 103.80,
                        "prior_close": 100.50,
                        "session_move_pct": 3.28,
                        "rvol_normalized": 2.4,
                        "dollar_vol": 45_000_000.0,
                        "natr_pct": 0.011,
                        "min_trailing_pct": 0.0028,
                        "potential_category": "AVWAP_RECLAIM_PULLBACK",
                        "setup_signal": "AVWAP_RECLAIM_PULLBACK",
                        "liquidity_tier": "LARGE_CAP_LIQUID",
                        "avwap_reclaim": True,
                        "avwap_price": 102.45,
                        "avwap_dist_pct": 1.318,
                        "entry_trigger_price": 103.80,
                        "avwap_trigger_price": 102.45,
                        "reversal_trigger_price": 102.16,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": bar_iso,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "technicals": {"vwap": 102.45, "avwap": 102.45, "avwap_dist_pct": 1.318},
                    },
                    {
                        "symbol": "PEAK",
                        "rank": 3,
                        "side": "SELL",
                        "last_price": 53.65,
                        "prior_close": 50.00,
                        "session_move_pct": 7.30,
                        "rvol_normalized": 4.2,
                        "dollar_vol": 32_000_000.0,
                        "natr_pct": 0.016,
                        "min_trailing_pct": 0.0040,
                        "potential_category": "PARABOLIC_PEAK_REVERSAL",
                        "setup_signal": "PARABOLIC_PEAK_REVERSAL",
                        "liquidity_tier": "LARGE_CAP_LIQUID",
                        "peak_confirmed": True,
                        "avwap_price": 52.10,
                        "avwap_dist_pct": 2.975,
                        "entry_trigger_price": 53.65,
                        "avwap_trigger_price": 52.10,
                        "reversal_trigger_price": 53.90,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": bar_iso,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "technicals": {"vwap": 52.10, "avwap": 52.10, "avwap_dist_pct": 2.975},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "tv_sota_pack"
    doc, pack = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=now_utc,
    )
    by_sym = {t["symbol"]: t for t in doc["tickets"]}

    assert by_sym["OVSD"]["side"] == "BUY"
    assert by_sym["OVSD"]["archetype"] == "EXHAUSTION_HAMMER"
    assert by_sym["OVSD"]["oversold_climax_confirmed"] is True
    assert by_sym["OVSD"]["avwap_price"] == pytest.approx(75.10)
    assert by_sym["OVSD"]["reversal_trigger_price"] == pytest.approx(73.40)
    assert by_sym["OVSD"]["min_trailing_pct"] == pytest.approx(0.0035)
    assert by_sym["OVSD"]["tv_alert_preset"]["qty"] == 1
    assert by_sym["OVSD"]["tv_alert_preset"]["semi_auto_confirmed"] is False

    assert by_sym["AVWP"]["side"] == "BUY"
    assert by_sym["AVWP"]["archetype"] == "VCP_BREAKOUT"
    assert by_sym["AVWP"]["avwap_reclaim"] is True
    assert by_sym["AVWP"]["avwap_trigger_price"] == pytest.approx(102.45)
    assert by_sym["AVWP"]["min_trailing_pct"] == pytest.approx(0.0028)

    assert by_sym["PEAK"]["side"] == "SELL"
    assert by_sym["PEAK"]["archetype"] == "PEAK_REVERSAL"
    assert by_sym["PEAK"]["peak_confirmed"] is True
    assert by_sym["PEAK"]["reversal_trigger_price"] == pytest.approx(53.90)
    assert by_sym["PEAK"]["min_trailing_pct"] == pytest.approx(0.0040)
    cats = {r["symbol"]: r for r in pack["categorized_symbols"]}
    assert cats["OVSD"]["setup_signal"] == "OVERSOLD_CLIMAX_REVERSAL"
    assert cats["AVWP"]["setup_signal"] == "AVWAP_RECLAIM_PULLBACK"
    assert cats["PEAK"]["setup_signal"] == "PARABOLIC_PEAK_REVERSAL"
    assert cats["AVWP"]["avwap_trigger_price"] == pytest.approx(102.45)
    assert cats["PEAK"]["min_trailing_pct"] == pytest.approx(0.0040)


def test_tickets_expose_multifeed_signals_summary_with_semi_auto_false(tmp_path: Path) -> None:
    """tickets.py propagates multifeed_conviction_boost & summary while preserving qty=1 safety."""

    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    mf_summary = {
        "multifeed_conviction_boost": 14.25,
        "feeds_confirming_count": 3,
        "active_feeds": ["finra_trf", "opra_uoa_gex", "sec_edgar_pit"],
        "pit_safe": True,
    }
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_utc.isoformat(),
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d", "alpaca_opra_options"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "pin_symbols": ["TQQQ"],
                "entries": [
                    {
                        "symbol": "TQQQ",
                        "rank": 1,
                        "side": "BUY",
                        "last_price": 75.50,
                        "prior_close": 69.98,
                        "session_move_pct": 7.89,
                        "rvol_normalized": 3.2,
                        "dollar_vol": 95_000_000.0,
                        "natr_pct": 0.015,
                        "min_trailing_pct": 0.0045,
                        "liquidity_tier": "FLAGSHIP_LIQUID",
                        "extreme_mover_eligible": True,
                        "bar_close_utc": "2026-10-15T14:30:00+00:00",
                        "multifeed_conviction_boost": 14.25,
                        "multifeed_signals_summary": mf_summary,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "tv_sota_pack"
    doc, pack = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=now_utc,
    )
    t = doc["tickets"][0]
    assert t["symbol"] == "TQQQ"
    assert doc["charter_guards"]["qty"] == 1
    assert doc["charter_guards"]["semi_auto_confirmed"] is False
    assert t["tv_alert_preset"]["qty"] == 1
    assert t["tv_alert_preset"]["semi_auto_confirmed"] is False
    assert t["multifeed_conviction_boost"] == pytest.approx(14.25)
    assert t["multifeed_signals_summary"]["feeds_confirming_count"] == 3
    assert t["tv_alert_preset"]["semi_auto_confirmed"] is False
    assert t["tv_alert_preset"]["momentum_trigger_reason"]["multifeed_conviction_boost"] == 14.25
    tqqq_cat = next(r for r in pack["categorized_symbols"] if r["symbol"] == "TQQQ")
    assert tqqq_cat["multifeed_conviction_boost"] == pytest.approx(14.25)
    assert tqqq_cat["multifeed_signals_summary"]["active_feeds"] == [
        "finra_trf",
        "opra_uoa_gex",
        "sec_edgar_pit",
    ]


def test_tickets_and_watchlist_sync_propagate_mtf_and_historical_bridge_safely(
    tmp_path: Path,
) -> None:
    """Wave 10 MTF + pre-wall historical bridge flow through tickets & pack with qty=1."""

    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    mtf_sync = {
        "schema_version": "tier0.market-indicator-mtf-sync.v1",
        "long_bias_score": 84.5,
        "short_bias_score": 0.0,
        "mtf_sync_state": "PULLBACK_LONG_DIP",
    }
    hist_prov = {
        "prewall_cutoff_iso": "2026-10-15",
        "pit_safe": True,
        "calibration_loaded": True,
        "symbols_enriched_count": 2,
    }
    mtf_summary = {
        "mtf_alignment_score": 81.25,
        "mtf_sync_state": "PULLBACK_LONG_DIP",
        "intervals_aligned_long": 4,
        "intervals_aligned_short": 1,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "per_interval_votes": {"1m": -1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
        "recommended_side": "LONG",
    }
    hist_ctx = {
        "prewall_cutoff_iso": "2026-10-15",
        "historical_sharpe": 1.85,
        "historical_win_rate": 0.62,
        "historical_profit_factor": 2.1,
        "calibrated_category": "EP_MOMENTUM_BURST",
        "calibrated_min_trailing_pct": 0.0055,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_utc.isoformat(),
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "market_indicator_mtf_sync": mtf_sync,
                "historical_manifest_provenance": hist_prov,
                "pin_symbols": ["NVDA"],
                "entries": [
                    {
                        "symbol": "NVDA",
                        "rank": 1,
                        "side": "BUY",
                        "last_price": 134.5,
                        "prior_close": 125.0,
                        "session_move_pct": 7.6,
                        "rvol_normalized": 3.4,
                        "dollar_vol": 250_000_000.0,
                        "natr_pct": 0.015,
                        "min_trailing_pct": 0.0055,
                        "liquidity_tier": "LARGE_CAP_LIQUID",
                        "extreme_mover_eligible": True,
                        "bar_close_utc": "2026-10-15T14:30:00+00:00",
                        "mtf_summary": mtf_summary,
                        "historical_context": hist_ctx,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "tv_sota_pack"
    doc, pack = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=now_utc,
    )
    assert doc["charter_guards"]["qty"] == 1
    assert doc["charter_guards"]["semi_auto_confirmed"] is False
    assert doc["charter_guards"]["live_execution_enabled"] is False
    assert doc["market_indicator_mtf_sync"]["mtf_sync_state"] == "PULLBACK_LONG_DIP"
    assert doc["historical_manifest_provenance"]["prewall_cutoff_iso"] == "2026-10-15"

    t = doc["tickets"][0]
    assert t["mtf_summary"]["mtf_sync_state"] == "PULLBACK_LONG_DIP"
    assert t["mtf_summary"]["intervals_aligned_long"] == 4
    assert t["historical_context"]["historical_profit_factor"] == pytest.approx(2.1)
    assert t["tv_alert_preset"]["qty"] == 1
    assert t["tv_alert_preset"]["semi_auto_confirmed"] is False
    assert (
        t["tv_alert_preset"]["momentum_trigger_reason"]["mtf_summary"]["recommended_side"] == "LONG"
    )
    assert (
        t["tv_alert_preset"]["momentum_trigger_reason"]["historical_context"][
            "historical_edge_tier"
        ]
        == "PROVEN_POSITIVE_EDGE"
    )

    cards_doc = json.loads((out_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    nvda_card = next(c for c in cards_doc["symbol_order_cards"] if c["symbol"] == "NVDA")
    assert nvda_card["mtf_summary"]["mtf_alignment_score"] == pytest.approx(81.25)
    assert nvda_card["historical_context"]["historical_sharpe"] == pytest.approx(1.85)
    assert pack["qty"] == 1
    assert pack["semi_auto_confirmed"] is False
    assert pack["market_indicator_mtf_sync"]["mtf_sync_state"] == "PULLBACK_LONG_DIP"
    assert pack["historical_manifest_provenance"]["prewall_cutoff_iso"] == "2026-10-15"
    nvda_cat = next(r for r in pack["categorized_symbols"] if r["symbol"] == "NVDA")
    assert nvda_cat["mtf_summary"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert nvda_cat["historical_context"]["calibrated_min_trailing_pct"] == pytest.approx(0.0055)


def test_overnight_alert_blueprints_and_convergence_preserve_safety_guards(tmp_path: Path) -> None:
    """Overnight 24/5 alert blueprints safely route SHORT via IBKR with 50bp collar."""
    from tier0_sota.tv.bridge import validate_tv_alert_payload
    from tier0_sota.tv.tickets import (
        build_tv_alert_and_screener_blueprints,
        build_tv_grand_rank_alerts_document,
        render_tv_alerts_and_screener_playbook_markdown,
    )

    candidate = {"symbol": "NVDA", "last_price": 136.0, "spread_bps": 11.0}
    afternoon = _BELL.replace(hour=14, minute=50)
    reopened = _BELL + timedelta(seconds=1)
    for now_et, raw, reported, template in (
        (afternoon, current_et_session(afternoon), "CLOSED", "RTH"),
        (reopened, current_et_session(reopened), "OVERNIGHT", "OVERNIGHT"),
        (reopened, "unknown", "OVERNIGHT", "OVERNIGHT"),
        (reopened, " closed ", "CLOSED", "RTH"),
    ):
        bp = build_tv_alert_and_screener_blueprints(
            {"active_session": raw},
            grand_ranking={"top_candidates": [candidate]},
            now_utc=now_et.astimezone(UTC),
        )
        grand = build_tv_grand_rank_alerts_document(bp)
        assert bp["active_session"] == grand["active_session"] == reported
        assert f"**Session:** `{reported}`" in render_tv_alerts_and_screener_playbook_markdown(bp)
        assert {
            bridge.TvAlertV1.model_validate(t["payload"]).session
            for t in bp["tv_alert_v1_templates"]
        } == {template}
        assert {a["payload"]["session"] for a in grand["alerts"]} == {template}

    # 2026-11-30T01:30:00Z = Sunday 20:30 ET (OVERNIGHT session).
    now_utc = datetime(2026, 11, 30, 1, 30, 0, tzinfo=UTC)
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_utc.isoformat(),
                "feed_sources": ["alpaca_boats", "finra_trf_exchange_d"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "pin_symbols": ["NVDA"],
                "first_hint_unusual_volume_movers": [
                    {
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 136.0,
                        "daily_change_pct": 2.4,
                        "dollar_vol": 180_000_000.0,
                        "spread_bps": 11.0,
                        "tod_rvol": 2.9,
                    }
                ],
                "entries": [
                    {
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "exchange": "NASDAQ",
                        "rank": 1,
                        "side": "BUY",
                        "last_price": 136.0,
                        "prior_close": 132.8,
                        "session_move_pct": 2.4,
                        "rvol_normalized": 2.9,
                        "dollar_vol": 180_000_000.0,
                        "spread_bps": 11.0,
                        "natr_pct": 0.015,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": "2026-11-30T01:29:00+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "tv_sota_pack"
    refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_utc,
    )
    abp = json.loads(
        (out_dir / "tv_alert_and_screener_blueprints.json").read_text(encoding="utf-8")
    )
    assert abp["active_session"] == "OVERNIGHT"
    peak_tpl = next(
        t for t in abp["tv_alert_v1_templates"] if t["template_id"] == "PEAK_HIT_AUTO_REVERSE"
    )
    p = peak_tpl["payload"]
    assert p["side"] == "SELL"
    assert p["session"] == "OVERNIGHT"
    assert p["venue"] == "IBKR"
    assert p["venue_profile"] == "IBKR_PAPER_4002"
    assert p["order_type"] == "STOP_LIMIT"
    assert p["limit_collar_bps"] == 50.0
    assert p["semi_auto_confirmed"] is False
    assert p["qty"] == 1
    validated = validate_tv_alert_payload(p, venue=p["venue"], live_intake=False)
    assert validated["semi_auto_confirmed"] is False

    conv = json.loads(
        (out_dir / "tv_upstream_sota_convergence_manifest.json").read_text(encoding="utf-8")
    )
    assert conv["guardrails"]["live_execution_enabled"] is False
    assert conv["guardrails"]["semi_auto_confirmed"] is False
    assert conv["guardrails"]["qty"] == 1
    assert conv["guardrails"]["zero_cdp_policy"] is True
