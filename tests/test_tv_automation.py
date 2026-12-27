"""Offline unit & contract tests for Pine v6, TV alert bridge, Half-Auto tickets & console."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE
from tests.tv_pack_fixtures import complete_pack, refresh_with_payload, scan_json

from tier0_sota.tv import (
    MULTI_SITUATION_SETUP_PLAYBOOK,
    TvAlertV1,
    build_half_auto_tickets,
    build_tv_compounding_manifest,
    build_tv_layout_blueprints,
    build_tv_order_presets,
    build_tv_watchlist_sync_payload,
    build_venue_order_handles,
    build_venue_order_handles_matrix,
    classify_multi_situation_setup,
    current_et_session,
    filter_extreme_movers,
    ingest_alerts_file,
    load_tv_audit_summary,
    prune_and_archive_staged_presets,
    publisher,
    refresh_tickets_from_paths,
    refuse_live_endpoints,
    render_tickets_markdown,
    resolve_non_noise_min_trail_spec,
    resolve_tv_exchange_symbol,
    resolve_venue_order_handle,
    resolve_venue_profile,
    run_preset_setup_automation,
    stage_tv_alert_preset,
    validate_tv_alert_payload,
)
from tier0_sota.tv.bridge import PresetOrigin

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_PINE_COLORS = frozenset(
    {
        "aqua",
        "black",
        "blue",
        "fuchsia",
        "gray",
        "green",
        "lime",
        "maroon",
        "navy",
        "olive",
        "orange",
        "purple",
        "red",
        "silver",
        "teal",
        "white",
        "yellow",
        "new",
        "rgb",
    }
)


def _valid_alert(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "NVDA",
        "ts_utc_ms": 1_792_098_000_000,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "venue": "IBKR",
        "session": "PRE_MARKET",
        "order_type": "STOP_LIMIT",
        "trigger_price": 140.0,
        "stop_price": 138.25,
        "limit_collar_bps": 35.0,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.012,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
        "macro_regime": 1,
        "rvol": 3.4,
        "is_leveraged_or_inverse": False,
        "data_source": "tradingview_pine_v6",
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "pine_name",
    [
        "pure_upstream/tier0_pure_upstream_sota_24x5.pine",
    ],
)
def test_pine_v6_non_repainting_balance_and_colors(pine_name: str) -> None:
    for legacy_name in (
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
        "tier0_market_regime.pine",
        "tier0_darkpool_uv_buildup.pine",
    ):
        assert not (REPO_ROOT / "pine" / legacy_name).exists(), legacy_name
    src = (REPO_ROOT / "pine" / pine_name).read_text(encoding="utf-8")
    assert src.startswith("//@version=6")
    # Tier-0 Zero Self-Invention: every Pine v6 script MUST import a verified official
    # TradingView/* or PineCoders/* library and be mapped in upstream-map.toml.
    assert re.search(
        r"^import\s+(?:TradingView|PineCoders)/[A-Za-z0-9_]+/\d+\s+as\s+[A-Za-z_][A-Za-z0-9_]*\s*$",
        src,
        re.MULTILINE,
    ), f"{pine_name} must import an official TradingView/* or PineCoders/* library"
    upstream_map_txt = (REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8")
    assert f'[files."pine/{pine_name}"]' in upstream_map_txt, (
        f"pine/{pine_name} missing provenance mapping in upstream-map.toml"
    )
    assert "barmerge.lookahead_on" not in src
    assert "barmerge.lookahead_off" in src
    assert "barmerge.gaps_off" in src
    assert "9223" not in src and "CDP" not in src

    found_colors = set(re.findall(r"\bcolor\.([A-Za-z_][A-Za-z0-9_]*)\b", src))
    assert found_colors and found_colors.issubset(VALID_PINE_COLORS)

    stripped_lines = [
        re.sub(r'"(?:\\.|[^"\\])*"', '""', re.sub(r"//.*", "", line)) for line in src.splitlines()
    ]
    cleaned = "\n".join(stripped_lines)
    for op, cl in [("(", ")"), ("[", "]"), ("{", "}")]:
        assert cleaned.count(op) == cleaned.count(cl), f"{pine_name} unbalanced {op}{cl}"


def test_pine_omni_4tier_rlock_climax_reverse_and_60s_reentry() -> None:
    """Pure-upstream companion purges legacy archetypes/stop math and delegates R-lock to engine."""
    from tier0_sota.engine import BREATHING_R_LOCK_TIERS, DEFAULT_R_LOCK_TIERS

    src = (REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine").read_text(
        encoding="utf-8"
    )
    for token in (
        "barstate.isconfirmed",
        "import TradingView/ta/14 as tvta",
        "import TradingView/TechnicalRating/3 as tvtr",
        "import TradingView/RelativeValue/3 as tvrv",
        "import PineCoders/Time/5 as pctime",
        "AUTO_BY_LIQUIDITY",
        "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
        "TRACK_2_SMALL_CAP_EARLY_EXTREME",
        "mtf_delays_ignition=false",
        r"\"semi_auto_confirmed\":false",
        r"\"order_eligible\":false",
        r"\"paper_only\":true",
        r"\"qty\":1",
        r"\"tier0.tv-display-alert.v1\"",
        '"0.####"',
        "<=2.00% via risk.py",
    ):
        assert token in src
    for retired in (
        "LOSSLESS_TIGHT_SCALP",
        "long_tight_scalp",
        "MINERVINI_VCP_BREAKOUT",
        "STOCKBEE_EP_MOMENTUM_BURST",
        "hard_stop(",
        '"#.####"',
        '"#.######"',
    ):
        assert retired not in src
    assert len(BREATHING_R_LOCK_TIERS) == 3 and len(DEFAULT_R_LOCK_TIERS) == 3


@pytest.mark.parametrize(
    "pine_name",
    ["pure_upstream/tier0_pure_upstream_sota_24x5.pine"],
)
def test_pine_v6_breathing_compound_and_default_tight_engine_parity(pine_name: str) -> None:
    """Engine owns breathing_compound/default_tight R-lock tiers; Pine stays pure display-only."""
    from tier0_sota.engine import BREATHING_R_LOCK_TIERS, DEFAULT_R_LOCK_TIERS

    src = (REPO_ROOT / "pine" / pine_name).read_text(encoding="utf-8")
    assert len(BREATHING_R_LOCK_TIERS) == 3
    assert len(DEFAULT_R_LOCK_TIERS) == 3
    assert BREATHING_R_LOCK_TIERS[0][0] >= Decimal("1.0")
    assert DEFAULT_R_LOCK_TIERS[0][0] >= Decimal("0.5")
    # Pure-upstream companion delegates all Rule-612 stop/R-lock execution to engine.py & risk.py.
    assert "strategy.risk.max_intraday_loss(" not in src
    assert "hard_stop(" not in src and "size_by_risk(" not in src
    assert r"\"qty\":1" in src
    assert r"\"semi_auto_confirmed\":false" in src
    assert r"\"paper_only\":true" in src
    assert r"\"order_eligible\":false" in src
    assert 'str.format_time(time, "HH:mm", "America/New_York")' in src


def test_bridge_validates_all_sessions_rule612_and_refuses_violations() -> None:
    rth = validate_tv_alert_payload(
        _valid_alert(session="RTH", order_type="STOP_MARKET", limit_collar_bps=0.0)
    )
    assert rth["semi_auto_confirmed"] is False
    assert rth["qty"] == 1
    assert len(rth["alert_id"]) == 16

    sub_dollar = validate_tv_alert_payload(
        _valid_alert(
            symbol="PENNY",
            session="OVERNIGHT",
            trigger_price=0.80,
            stop_price=0.792,
            limit_collar_bps=50.0,
        )
    )
    assert sub_dollar["stop_price"] == pytest.approx(0.792)

    with pytest.raises(ValueError, match="exceeds"):
        validate_tv_alert_payload(_valid_alert(trigger_price=100.0, stop_price=97.99))

    with pytest.raises(ValueError, match="STOP_LIMIT|Off-hours"):
        validate_tv_alert_payload(
            _valid_alert(session="AFTER_HOURS", order_type="STOP_MARKET", limit_collar_bps=0.0)
        )

    with pytest.raises(ValueError, match="ALPACA overnight SHORT"):
        validate_tv_alert_payload(
            _valid_alert(
                side="SELL",
                venue="ALPACA",
                session="OVERNIGHT",
                trigger_price=100.0,
                stop_price=101.0,
                limit_collar_bps=50.0,
            ),
            venue="ALPACA",
        )

    with pytest.raises(ValueError, match="non-ETB"):
        validate_tv_alert_payload(
            _valid_alert(
                side="SELL",
                trigger_price=100.0,
                stop_price=101.0,
                shortable=False,
                easy_to_borrow=False,
            )
        )
    with pytest.raises(ValueError, match="borrow gate"):
        validate_tv_alert_payload(
            _valid_alert(side="SELL", trigger_price=100.0, stop_price=101.0),
            watchlist_manifest={"entries": [{"symbol": "NVDA", "shortable": False}]},
        )

    with pytest.raises(ValueError, match="live broker endpoint"):
        refuse_live_endpoints({"url": "https://api.alpaca.markets/v2/orders"})
    with pytest.raises(ValueError, match="live broker endpoint"):
        refuse_live_endpoints({"port": 4001})


def test_bridge_stage_and_ingest_atomic_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    subtests: pytest.Subtests,
) -> None:
    import io
    import sys

    import duckdb

    from tier0_sota.live.execution import _load_staged_tv_preset
    from tier0_sota.tv import bridge, tickets

    wire = _valid_alert()
    raw = json.dumps(wire)
    alert_file = tmp_path / "alerts.json"
    staged = tmp_path / "staged_tv_presets.json"
    wl = tmp_path / "missing"
    db = tmp_path / "tv_half_auto_audit.duckdb"
    args = ["--staged-path", str(staged), "--watchlist-path", str(wl)]

    for bad in (
        "[]",
        json.dumps([wire, {}]),
        '{"qty":999,' + raw[1:],
        '{"symbol":"OLD",' + raw[1:],
        json.dumps({**wire, "momentum_trigger_reason": {"1": "first", 1: "second"}}),
        json.dumps({**wire, "origin": "scan"}),
        json.dumps({**wire, "momentum_trigger_reason": {"origin": "scan"}}),
    ):
        for route in ("api", "file", "stdin"):
            with subtests.test(route=route, bad=bad[:25]):
                alert_file.write_text(bad)
                monkeypatch.setattr(sys, "stdin", io.StringIO(bad))
                with pytest.raises(ValueError):
                    if route == "api":
                        ingest_alerts_file(alert_file, staged_path=staged, watchlist_path=wl)
                    else:
                        bridge.main(
                            [
                                *(
                                    ["--ingest-file", str(alert_file)]
                                    if route == "file"
                                    else ["--ingest-stdin"]
                                ),
                                *args,
                            ]
                        )
                assert not staged.exists() and not db.exists()
    with subtests.test("removed flags"):
        for flag in ("--no-stage", "--live-intake"):
            with pytest.raises(SystemExit) as exc:
                bridge.main(["--ingest-file", str(alert_file), *args, flag])
            assert exc.value.code == 2
    capsys.readouterr()
    with subtests.test("exact decimal IDs and batch audit"):
        alert_file.write_text("[" + raw + "," + raw.replace("140.0", "140.00000000000000001") + "]")
        first, second = ingest_alerts_file(alert_file, staged_path=staged, watchlist_path=wl)
        assert first["alert_id"] == "8acd7f77a1305146"  # Stable ID at 0f752019 for this price.
        assert first["alert_id"] != second["alert_id"]
        assert second["trigger_price"] == "140.00000000000000001"
        assert not staged.exists()
        with duckdb.connect(str(db), read_only=True) as conn:
            assert conn.execute(
                "select count(*) from tv_display_alerts where status='DISPLAY_ONLY'"
            ).fetchone() == (2,)
    bp = tickets.build_tv_alert_and_screener_blueprints(
        {
            "active_session": "RTH",
            "venue": "IBKR",
            "venue_profile": "IBKR_PAPER_4002",
            "macro_regime": {"regime": 1},
        },
        layout_bp={"primary_focus_symbol": "NASDAQ:NVDA"},
        movers={"entries": [{"symbol": "NVDA", "last_price": 100}]},
        now_utc=datetime(2026, 2, 4, 15, tzinfo=UTC),
    )
    template = next(
        t["payload"] for t in bp["tv_alert_v1_templates"] if t["template_id"] == "VCP_EP_BREAKOUT"
    )
    matrix = []
    for original in (wire, template):
        for source in (
            "alpaca_sip",
            "alpaca_boats",
            "alpaca_screener",
            "tradingview_pine_v6",
            None,
        ):
            payload = dict(original)
            if source:
                payload["data_source"] = source
            else:
                payload.pop("data_source")
            matrix.append(payload)
            for route in ("file", "stdin", "direct", "legacy"):
                with subtests.test(route=route, source=source, template=original is template):
                    staged.unlink(missing_ok=True)
                    if route == "direct":
                        with pytest.raises(TypeError, match="origin"):
                            stage_tv_alert_preset(payload, staged_path=staged, watchlist_path=wl)  # ty: ignore[missing-argument]
                        for origin in ("unknown", "tradingview", "scan", "manual_scan", None):
                            with pytest.raises(ValueError, match="origin"):
                                stage_tv_alert_preset(
                                    payload,
                                    origin=origin,  # ty: ignore[invalid-argument-type]
                                    staged_path=staged,
                                    watchlist_path=wl,
                                )
                        assert not staged.exists()
                        continue
                    if route == "legacy":
                        row = validate_tv_alert_payload(payload)
                        staged.write_text(json.dumps({"presets": [row]}))
                        with pytest.raises(PermissionError):
                            _load_staged_tv_preset(tmp_path, row["alert_id"], for_confirmation=True)
                        continue
                    alert_file.write_text(json.dumps(payload))
                    monkeypatch.setattr(sys, "stdin", io.StringIO(alert_file.read_text()))
                    bridge.main(
                        [
                            *(
                                ["--ingest-file", str(alert_file)]
                                if route == "file"
                                else ["--ingest-stdin"]
                            ),
                            *args,
                        ]
                    )
                    out = json.loads(capsys.readouterr().out)
                    assert not staged.exists() and out["staged_count"] == 0
                    assert "nothing was staged" in out["message"].lower()
                    with pytest.raises(ValueError, match="not found"):
                        _load_staged_tv_preset(
                            tmp_path, out["display_alerts"][0]["alert_id"], for_confirmation=True
                        )

    staged.unlink(missing_ok=True)
    _check_display_consoles(tmp_path, matrix)
    _check_staged_rewrites(tmp_path, monkeypatch, subtests, capsys)
    if os.name == "posix":
        _check_publication_interrupts(tmp_path, subtests)


def _check_display_consoles(tmp_path: Path, matrix: list[dict[str, Any]]) -> None:
    import sys

    from tier0_sota.live.execution import _load_staged_tv_preset

    wire_file = tmp_path / "alerts.json"
    wire_file.write_text(json.dumps(matrix))
    console = REPO_ROOT / "scripts" / "tv_console.sh"
    pack = tmp_path / "tv_sota_pack"
    bash = shutil.which("bash")
    assert bash
    for command in (
        'tv_ingest "$2"',
        "tv_ingest -",
        "tv_ingest_clip",
        "tv_show NVDA BUY 140 138.25",
    ):
        proc = subprocess.run(
            [
                bash,
                "-c",
                """
source "$1"
_tier0_read_clipboard(){ cat "$wire_file"; }
_tier0_python(){ echo frozen; }
frozen(){
    if [[ $2 == -c ]]; then
        py="$UV_PROJECT_ENVIRONMENT/bin/python"
        "$py" -B -c "import time; time.time=lambda:1770210000; $3" "${@:4}"
    else
        "$UV_PROJECT_ENVIRONMENT/bin/python" "$@"
    fi
}
"""
                + command,
                "console",
                str(console),
                str(wire_file),
            ],
            input=wire_file.read_text(),
            text=True,
            check=True,
            capture_output=True,
            env={
                **os.environ,
                "HOME": str(tmp_path),
                "wire_file": str(wire_file),
                "TIER0_DATA_ROOT": str(tmp_path),
                "TIER0_PACK_DIR": str(pack),
                "TIER0_MANIFEST_DIR": str(tmp_path),
                "UV_PROJECT_ENVIRONMENT": sys.prefix,
            },
        )
        result = json.loads(proc.stdout)
        assert result["display_alert_count"] == (
            1 if command.startswith("tv_show") else len(matrix)
        )
        assert result["staged_count"] == 0 and not (pack / "staged_tv_presets.json").exists()
        for item in result["display_alerts"]:
            with pytest.raises(ValueError, match="not found"):
                _load_staged_tv_preset(tmp_path, item["alert_id"], for_confirmation=True)


def _check_staged_rewrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subtests: pytest.Subtests,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tier0_sota.live.execution import _load_staged_tv_preset
    from tier0_sota.tv import bridge

    staged = tmp_path / "staged_tv_presets.json"
    wl = tmp_path / "missing"
    db = tmp_path / "tv_sota_pack" / "tv_half_auto_audit.duckdb"

    def stage(data: dict[str, Any], path: Path = staged) -> dict[str, Any]:
        return stage_tv_alert_preset(
            data, origin=PresetOrigin.SCAN, staged_path=path, watchlist_path=wl
        )

    scan = _valid_alert(data_source="alpaca_sip")
    for mount in ("9p", "drvfs"):
        cold = tmp_path / mount
        cold.mkdir()
        link = tmp_path / f"alias-{mount}"
        link.symlink_to(cold, target_is_directory=True)
        info = tmp_path / "mountinfo"
        info.write_text(
            f"1 0 8:1 / / rw - ext4 synthetic rw\n2 1 0:9 / {cold} rw - {mount} synthetic rw\n"
        )
        with monkeypatch.context() as m:
            m.setenv("TIER0_MOUNTINFO_PATH", str(info))
            for dest in (cold, link):
                with subtests.test(dest=dest), pytest.raises(ValueError, match="filesystem"):
                    stage(scan, dest / "staged.json")

    staged.unlink(missing_ok=True)
    now = datetime(2026, 2, 11, 13, tzinfo=UTC)
    monkeypatch.setattr(bridge.time, "time_ns", lambda: int(now.timestamp() * 1e9))
    quote = {
        "payload": scan,
        "feed": "sip",
        "quote": {"entry_ref": 140.0},
        "observed_data_source": "alpaca_sip",
        "observed_data_ts_utc_ms": scan["ts_utc_ms"],
    }
    from types import SimpleNamespace

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Clock:
            return cls.fromtimestamp(now.timestamp(), tz)

    tick = SimpleNamespace(bid_price=139.95, ask_price=140.0, timestamp=Clock.now(UTC))
    client = SimpleNamespace(get_stock_latest_quote=lambda req: {"NVDA": tick})
    valid = scan_json(
        {"entries": [{"symbol": "NVDA", "side": "BUY"}], "generated_at_utc": now.isoformat()}
    )
    with monkeypatch.context() as m:
        m.setattr(bridge, "datetime", Clock)
        m.setattr(bridge, "_build_alpaca_paper_data_client", lambda: client)
        for damaged in ("{broken", "[1,2]", '{"entries":[],' + valid[1:], '{"entries":null}'):
            wl.write_text(damaged)
            for option in ("--stage-symbol", "--resolve-symbol"):
                with subtests.test(damaged=damaged[:24], option=option):
                    with pytest.raises(SystemExit) as exc:
                        bridge.main(
                            [
                                option,
                                "NVDA",
                                "--watchlist-path",
                                str(wl),
                                "--staged-path",
                                str(staged),
                            ]
                        )
                    assert exc.value.code == 1 and not staged.exists()
                    refusal = json.loads(capsys.readouterr().out)
                    assert not refusal["ok"] and refusal["quote"]["ask"] == 140
                    assert "Nothing was staged" in refusal["message"]
        wl.unlink()

    monkeypatch.setattr(bridge, "fetch_live_quote_stage_inputs", lambda *a, **kw: quote)
    for option in ("--stage-symbol", "--resolve-symbol"):
        with subtests.test(missing_scan=option):
            with pytest.raises(SystemExit) as exc:
                bridge.main(
                    [option, "NVDA", "--watchlist-path", str(wl), "--staged-path", str(staged)]
                )
            assert exc.value.code == 1 and not staged.exists()
            refusal = json.loads(capsys.readouterr().out)
            assert refusal["quote"] == quote["quote"] and not refusal["ok"]

    with subtests.test("unknown ID"):
        assert not bridge.resolve_or_stage_symbol_alert(
            "abcdef0123456789", staged_path=staged, now_utc=now
        )["ok"]
    for age, side, symbol in (
        (2, "BUY", "NVDA"),
        (0, "SELL", "NVDA"),
        (0, "BUY", "AMD"),
        (0, "BUY", "NVDA"),
    ):
        with subtests.test(age=age, side=side, symbol=symbol):
            wl.write_text(
                scan_json(
                    {
                        "generated_at_utc": (now - timedelta(days=age)).isoformat(),
                        "entries": [{"symbol": symbol, "side": side}],
                    }
                )
            )
            result = bridge.stage_symbol_from_live_quote(
                "NVDA", staged_path=staged, watchlist_path=wl, venue="IBKR", now_utc=now
            )
            assert result["quote"] == quote["quote"]
            if age or symbol != "NVDA" or side != "BUY":
                assert not result["ok"] and not staged.exists()
            else:
                row, _ = _load_staged_tv_preset(tmp_path, result["alert_id"], for_confirmation=True)
                assert row == result["preset"]
                assert (
                    json.loads(staged.read_text())["preset_contracts_by_alert_id"][
                        result["alert_id"]
                    ]["origin"]
                    == "manual_scan"
                )
    wl.unlink()
    with subtests.test("same ID in the display and staging stores"):
        raw_doc = json.loads(staged.read_text())
        row = raw_doc["presets"][0]
        replay = tmp_path / "replay"
        replay.write_text(json.dumps(scan))
        assert (
            ingest_alerts_file(replay, staged_path=staged, watchlist_path=wl)[0]["alert_id"]
            == row["alert_id"]
        )
        record = bridge.load_tv_staged_preset_audit_record(db, row["alert_id"])
        assert (
            record
            and record["status"] == "ACTIVE_STAGED"
            and record["contract"]["origin"] == "manual_scan"
        )
        for key in (row["symbol"], row["alert_id"]):
            assert bridge.resolve_or_stage_symbol_alert(
                key, staged_path=staged, watchlist_path=wl, venue="IBKR", now_utc=now
            )["reused"]
        staged.write_text(json.dumps({"presets": [row]}))
        for key in (row["symbol"], row["alert_id"]):
            assert not bridge.resolve_or_stage_symbol_alert(
                key, staged_path=staged, watchlist_path=wl, venue="IBKR", now_utc=now
            )["ok"]
        staged.write_text(json.dumps(raw_doc))

    with subtests.test("unrounded JSON number"):
        edited = json.dumps(raw_doc).replace(
            '"trigger_price": 140.0', '"trigger_price": 140.00000000000000001', 1
        )
        staged.write_text(edited)
        with pytest.raises(PermissionError):
            _load_staged_tv_preset(tmp_path, row["alert_id"], for_confirmation=True)
    with subtests.test("retained ID absent from audit store"):
        dest = tmp_path / "absent" / "staged_tv_presets.json"
        audit = dest.with_suffix(".duckdb")
        restored = bridge.persist_tv_presets_duckdb(audit, [], publication=(dest, raw_doc))
        assert restored == [row["alert_id"]]
        restored_row = bridge.load_tv_staged_preset_audit_record(audit, row["alert_id"])
        assert (
            restored_row
            and restored_row["contract"] == raw_doc["preset_contracts_by_alert_id"][row["alert_id"]]
        )
        assert restored_row["source"] == "restored_from_staged_file"
        assert json.loads(dest.read_text()) == raw_doc
        audit.unlink()
        bad = {**row, "alert_id": "bad-retained-id"}
        dest.write_text(json.dumps({**raw_doc, "presets": [row, bad]}))
        report = prune_and_archive_staged_presets(staged_path=dest, duckdb_path=audit, now_utc=now)
        assert report["restored_alert_ids"] == [row["alert_id"]]
        assert [r["alert_id"] for r in report["refused_records"]] == [bad["alert_id"]]
        assert bridge.load_tv_staged_preset_audit_record(audit, bad["alert_id"]) is None

    for edit in (
        {"trigger_price": "140.00000000000000001"},
        {"stop_price": "138.25000000000000001"},
        {"ts_utc_ms": row["ts_utc_ms"] + 60_000},
        {"qty": 0},
        {"min_trailing_pct": 0.19},
        {"stop_distance_pct": 0.014},
        {"semi_auto_confirmed": True},
        {"staged_at_utc": "2099-01-01T00:00:00+00:00"},
    ):
        with subtests.test(edit=edit):
            staged.write_text(json.dumps({**raw_doc, "presets": [{**row, **edit}]}))
            with pytest.raises(PermissionError):
                _load_staged_tv_preset(tmp_path, row["alert_id"], for_confirmation=True)
            for key in (row["symbol"], row["alert_id"]):
                assert not bridge.resolve_or_stage_symbol_alert(
                    key, staged_path=staged, watchlist_path=wl, venue="IBKR", now_utc=now
                )["ok"]
            pruned = prune_and_archive_staged_presets(staged_path=staged, now_utc=now)
            assert pruned["kept_count"] == 0 and pruned["refused_count"] == 1
    staged.write_text(json.dumps(raw_doc))
    with subtests.test("separate publication directory"):
        path = tmp_path / "new" / "pack" / "staged_scan_presets.json"
        bridge.persist_tv_presets_duckdb(db, [row], publication=(path, raw_doc))
        assert json.loads(path.read_text()) == raw_doc

    with subtests.test("stale symbols and IDs"):
        doc = json.loads(staged.read_text())
        doc["presets"][0]["staged_at_utc"] = (now - timedelta(days=7)).isoformat()
        doc["preset_contracts_by_alert_id"][row["alert_id"]] = bridge.staged_contract(
            doc["presets"][0], origin=PresetOrigin.MANUAL_SCAN
        )
        staged.write_text(json.dumps(doc))
        for key in ("NVDA", doc["presets"][0]["alert_id"]):
            refused = bridge.resolve_or_stage_symbol_alert(
                key, staged_path=staged, watchlist_path=wl, venue="IBKR", now_utc=now
            )
            assert not refused["ok"] and not refused["reused"]
        result = prune_and_archive_staged_presets(staged_path=staged, now_utc=now)
        assert result["pruned_counts"]["EXPIRED_SESSION"] == 1
        archived = bridge.load_tv_staged_preset_audit_record(db, doc["presets"][0]["alert_id"])
        assert archived and archived["contract"]["origin"] == "manual_scan"
    for bad_row in (
        {"qty": 999},
        {"semi_auto_confirmed": True},
        {"trigger_price": "NaN"},
        {"trigger_price": float("nan")},
    ):
        with subtests.test(bad_row=bad_row):
            staged.unlink(missing_ok=True)
            first = stage(scan)
            doc = json.loads(staged.read_text())
            doc["presets"][0].update(bad_row)
            staged.write_text(json.dumps(doc))
            other = stage({**scan, "symbol": "AMD"})
            doc = json.loads(staged.read_text())
            assert doc["presets"] == [other]
            assert doc["refused_records"][0]["reason"]
            assert doc["refused_records"][0]["alert_id"] == first["alert_id"]
            record = bridge.load_tv_staged_preset_audit_record(db, first["alert_id"])
            assert record and record["status"] != "ACTIVE_STAGED"

    for fail_at in (1, 2):
        with subtests.test(full_disk=fail_at), monkeypatch.context() as m:
            before = staged.read_bytes()
            parquet = db.with_name("tv_staged_presets.parquet")
            snapshot = parquet.read_bytes()
            new = {**scan, "symbol": "MSFT"}
            aid = validate_tv_alert_payload(new)["alert_id"]
            from unittest.mock import Mock

            m.setattr(
                os, "fsync", Mock(side_effect=[None] * (fail_at - 1) + [OSError("disk full")])
            )
            with pytest.raises(OSError, match="disk full"):
                stage(new)
            assert staged.read_bytes() == before and snapshot == parquet.read_bytes()
            assert bridge.load_tv_staged_preset_audit_record(db, aid) is None


def _interrupt_publication(staged: Path, step: int, sig: int) -> None:
    """Child process. Signal only after a real flush, commit or rename returns."""
    from contextlib import contextmanager
    from unittest.mock import Mock, patch

    from tier0_sota.live import paper_farm

    def after(fn: Any, label: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            nonlocal step
            result = fn(*args, **kwargs)
            if label != "commit" or args[0] == "COMMIT":
                print(label, flush=True)
                step -= 1
                if step == 0:
                    os.kill(os.getpid(), sig)
            return result

        return call

    connect = paper_farm.open_bounded_duckdb

    @contextmanager
    def observed(path: Path) -> Any:
        with connect(path) as conn:
            yield Mock(wraps=conn, execute=after(conn.execute, "commit"))

    with (
        patch.object(paper_farm, "open_bounded_duckdb", observed),
        patch.object(os, "fsync", after(os.fsync, "fsync")),
        patch.object(os, "replace", after(os.replace, "rename")),
    ):
        stage_tv_alert_preset(
            _valid_alert(symbol="AMD", data_source="alpaca_sip"),
            origin=PresetOrigin.SCAN,
            staged_path=staged,
            watchlist_path=staged.parent / "missing",
        )


def _check_publication_interrupts(tmp_path: Path, subtests: pytest.Subtests) -> None:
    import signal
    import sys
    from unittest.mock import patch

    from scripts.build_persymbol_e2e_manifest import load_per_symbol_tv_staged

    from tier0_sota.live.execution import _load_staged_tv_preset
    from tier0_sota.tv import bridge

    sequence = ["fsync", "fsync", "commit", "rename", "rename"]
    new = validate_tv_alert_payload(_valid_alert(symbol="AMD", data_source="alpaca_sip"))
    aid = new["alert_id"]
    now = datetime(2026, 2, 11, 13, tzinfo=UTC)
    with subtests.test("audit-only snapshot"):
        root = tmp_path / "audit"
        db = root / "manifests" / "tv_sota_pack" / "tv_half_auto_audit.duckdb"
        bridge.persist_tv_presets_duckdb(db, [new])
        complete_pack(db.parent)
        state, counts = load_per_symbol_tv_staged(root)
        assert state["available"]
        assert "AMD" not in counts

    for sig in (signal.SIGTERM, signal.SIGKILL):
        for step in range(1, 6):
            with subtests.test(sig=sig, step=step):
                root = tmp_path / f"kill-{sig}-{step}"
                manifests = root / "manifests"
                pack = manifests / "tv_sota_pack"
                staged = pack / "staged_tv_presets.json"
                db = pack / "tv_half_auto_audit.duckdb"
                prior = stage_tv_alert_preset(
                    _valid_alert(data_source="alpaca_sip"),
                    origin=PresetOrigin.SCAN,
                    staged_path=staged,
                    watchlist_path=root / "missing",
                )
                # Remove the prior audit entry. Its restoration and the new
                # preset must commit together even if the writer is killed.
                db.unlink()
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys; from pathlib import Path; "
                        "from tests.test_tv_automation import _interrupt_publication; "
                        "_interrupt_publication(Path(sys.argv[1]), *map(int, sys.argv[2:]))",
                        str(staged),
                        str(step),
                        str(sig),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
                assert proc.returncode == -sig, proc.stderr
                ids = {p["alert_id"] for p in json.loads(staged.read_text())["presets"]}
                assert prior["alert_id"] in ids
                audited = bridge.load_tv_staged_preset_audit_record(db, aid)
                assert aid not in ids or audited is not None
                assert proc.stdout.splitlines() == sequence[:step]
                assert (audited is not None) == (step >= 3)
                restored = bridge.load_tv_staged_preset_audit_record(db, prior["alert_id"])
                assert (restored is not None) == (step >= 3)
                if restored:
                    assert restored["source"] == "restored_from_staged_file"
                    assert restored["contract"]["origin"] == "scan"
                assert (aid in ids) == (step == 5)
                if aid in ids:
                    assert (
                        _load_staged_tv_preset(manifests, aid, for_confirmation=True)[0]["symbol"]
                        == "AMD"
                    )
                    continue
                with pytest.raises(ValueError, match="not found"):
                    _load_staged_tv_preset(manifests, aid, for_confirmation=True)
                with patch.object(
                    bridge, "stage_symbol_from_live_quote", return_value={"reused": False}
                ):
                    for key in (aid, "AMD"):
                        assert not bridge.resolve_or_stage_symbol_alert(
                            key, staged_path=staged, venue="IBKR", now_utc=now
                        )["reused"]
                # Even an audit snapshot rebuilt from the committed store cannot add a ticket.
                assert bridge.sync_tv_audit_duckdb_snapshot(db)
                complete_pack(pack)
                state, counts = load_per_symbol_tv_staged(root)
                assert state["available"]
                assert counts["NVDA"]["staged_presets_count"] == 1 and "AMD" not in counts


def test_bridge_live_intake_xnys_and_borrow_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    # 2026-10-14 14:35:00 UTC = 10:35 ET (XNYS RTH Wednesday)
    ts_dt = datetime(2026, 10, 14, 14, 35, tzinfo=UTC)
    ts_ms = int(ts_dt.timestamp() * 1000)
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (ts_ms + 5_000) * 1_000_000)

    ok_buy = validate_tv_alert_payload(
        _valid_alert(
            ts_utc_ms=ts_ms,
            session="RTH",
            order_type="STOP_MARKET",
            trigger_price=100.0,
            stop_price=98.5,
            limit_collar_bps=0.0,
        ),
        live_intake=True,
    )
    assert ok_buy["stop_price"] == pytest.approx(98.5)

    sell_alert = _valid_alert(
        ts_utc_ms=ts_ms,
        side="SELL",
        session="RTH",
        order_type="STOP_MARKET",
        trigger_price=100.0,
        stop_price=101.5,
        limit_collar_bps=0.0,
        shortable=True,
        easy_to_borrow=True,
    )
    with pytest.raises(ValueError, match="borrow evidence"):
        validate_tv_alert_payload(sell_alert, watchlist_manifest={"entries": []}, live_intake=True)

    wl = {
        "entries": [
            {
                "symbol": "NVDA",
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "ibkr_paper_4002",
                "borrow_as_of_utc": ts_dt.isoformat(),
            }
        ]
    }
    ok_sell = validate_tv_alert_payload(sell_alert, watchlist_manifest=wl, live_intake=True)
    assert ok_sell["side"] == "SELL" and ok_sell["semi_auto_confirmed"] is False


def test_tickets_strict_extreme_filter_rungs_and_short_routing() -> None:
    movers = {
        "generated_at_utc": "2026-11-25T14:35:00Z",
        "feed_sources": ["alpaca_screener", "alpaca_sip"],
        "macro_regime": {"regime": -1, "regime_label": "CRASH_DEFENSIVE"},
        "entries": [
            {
                "symbol": "AAPL",
                "last_price": 228.0,
                "session_move_pct": -0.2,
                "rvol_normalized": 0.9,
                "extreme_mover_hold_reason": "LOW_MOVE_NOT_EXTREME",
            },
            {
                "symbol": "NVDA",
                "last_price": 146.85,
                "session_move_pct": -3.4,
                "rvol_normalized": 3.2,
                "natr_pct": 0.012,
                "shortable": True,
                "easy_to_borrow": True,
            },
            {
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "MEME",
                "exchange": "NYSE",
                "last_price": 18.50,
                "session_move_pct": -6.1,
                "rvol_normalized": 5.8,
                "natr_pct": 0.042,
                "shortable": False,
                "easy_to_borrow": False,
            },
            {
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "SOXS",
                "last_price": 24.10,
                "session_move_pct": 4.2,
                "rvol_normalized": 2.9,
                "natr_pct": 0.035,
                "extreme_mover_hold_reason": "LOW_RVOL_NOT_EXTREME",
            },
        ],
    }

    filtered = filter_extreme_movers(movers["entries"], regime_int=-1)
    assert [x["symbol"] for x in filtered] == ["NVDA", "MEME", "SOXS"]

    rth_ts = datetime(2026, 11, 25, 14, 35, tzinfo=UTC)
    doc = build_half_auto_tickets(movers, now_utc=rth_ts)

    assert doc["schema_validated_count"] == 3
    assert doc["charter_guards"]["live_execution_enabled"] is False
    assert doc["charter_guards"]["semi_auto_confirmed"] is False

    by_sym = {t["symbol"]: t for t in doc["tickets"]}
    nvda = by_sym["NVDA"]
    assert nvda["side"] == "SELL"
    assert nvda["reverse_short_mode"] == "DIRECT_SHORT_ETB"
    assert nvda["lock_at_1r"] < nvda["live_price"]
    assert nvda["lock_at_2r"] < nvda["lock_at_1r"]
    assert nvda["lock_at_3r"] < nvda["lock_at_2r"]
    assert nvda["fast_sell_rev_trigger"] > nvda["live_price"]

    meme = by_sym["MEME"]
    assert meme["side"] == "SELL"
    assert meme["reverse_short_mode"] == "INVERSE_HEDGE_SOXS_SQQQ"
    assert meme["action_gate"] == "USE_INVERSE_ETF_OR_VERIFY_BORROW"

    soxs = by_sym["SOXS"]
    assert soxs["side"] == "BUY"
    assert soxs["action_gate"] == "READY_HALF_AUTO_HEDGE"
    assert soxs["lock_at_3r"] > soxs["lock_at_2r"] > soxs["lock_at_1r"] > soxs["live_price"]

    md = render_tickets_markdown(doc)
    # The governed formatter accepts qualified rows from the matching evaluation.
    rows = [
        {
            "symbol": row["symbol"],
            "tv_symbol": row["tv_symbol"],
            "grand_rank": row["rank"],
            "eligible": True,
        }
        for row in doc["tickets"]
    ]
    wl = publisher.build_sections(rows, [], disarmed=set(), source_available=True).local[2]
    assert "DIRECT_SHORT_ETB" in md and "INVERSE_HEDGE_SOXS_SQQQ" in md
    assert "NASDAQ:NVDA" in wl and all(sym.split(":")[-1] != "AAPL" for sym in wl)
    assert "NYSE:MEME" in wl

    built = build_half_auto_tickets(movers, now_utc=datetime(2026, 11, 25, 15, 0, tzinfo=UTC))
    assert built["active_session"] == "RTH"


def test_tv_console_ps1_parses_cleanly_with_zero_cdp(tmp_path: Path) -> None:
    import sys

    ps1 = REPO_ROOT / "scripts" / "tv_console.ps1"
    src = ps1.read_text(encoding="utf-8")
    assert "9223" not in src
    assert "semi_auto_confirmed" in src
    assert "classify_us_equity_session_et" in src
    assert "select_pooled_trailing_schedule" in src
    assert "get_session_protection_profile" in src
    assert "570 <= hm < 960" not in src
    assert "http://localhost:11420/" in src
    assert "http://127.0.0.1:11420/" not in src
    assert "verify both receipts before import" in src
    assert "function tv-land" in src
    assert "1. Pine Editor Ctrl+V -> Save" in src
    assert (
        "2. Institutional 2-Pane: Pane 0 (VWAP, Right SVP<=20%, Vol) + Pane 1 (Volume delta ONLY"
        in src
    )
    assert "3. Obtain the private governed display pair" in src
    assert "Loaded: tv-land |" in src
    for forbidden in ("api.alpaca.markets", "4001", "7496", "8798", "8796"):
        assert forbidden not in src

    pwsh_exe = shutil.which("pwsh")
    if os.name == "nt":
        assert pwsh_exe is not None
    if pwsh_exe is not None:
        cmd = (
            "$t=$null; $e=$null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1}', "
            "[ref]$t, [ref]$e); "
            "Write-Output $e.Count"
        )
        proc = subprocess.run(
            [pwsh_exe, "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "0"

        if os.name == "nt" or shutil.which("uv"):
            manifests = tmp_path / "manifests"
            manifests.mkdir()
            (manifests / "live_whole_market_movers_manifest.json").write_text(
                scan_json({"generated_at_utc": datetime.now(UTC).isoformat(), "entries": []}),
                encoding="utf-8",
            )
            skipped = subprocess.run(
                [
                    pwsh_exe,
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    ". ./scripts/tv_console.ps1; "
                    "tv-e2e -VenueProfile ALPACA_PAPER_200 -SkipLiveScan -SkipTests",
                ],
                cwd=REPO_ROOT,
                env=os.environ
                | {
                    "TIER0_DATA_ROOT": str(tmp_path),
                    "UV_PROJECT_ENVIRONMENT": sys.prefix,
                    "UV_OFFLINE": "true",
                },
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert "[VERDICT: PASS]" not in skipped.stdout
            assert "[VERDICT: INCOMPLETE]" in skipped.stderr
            assert skipped.returncode != 0
            guide = (manifests / "tv_sota_pack" / "TV_LAYOUT_AND_PRESET_QUICKSTART.md").read_text(
                encoding="utf-8"
            )
            assert "0/0 verified" not in guide
            assert "Cloud compile unverified" in guide
            assert "Combined Alpaca and IBKR" in guide
            assert "ALPACA_PAPER_200" in guide and "ALPACA_PAPER_1000" not in guide
            assert "No focus symbol" in guide
            assert "Ineligible as an Alpaca extended-hours order" in guide


def test_live_scan_stages_only_fresh_completed_mover_bars(tmp_path: Path) -> None:
    movers_path = tmp_path / "movers.json"
    out = tmp_path / "tv_sota_pack"
    mover = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "last_price": 100,
        "extreme_mover_eligible": True,
        "bar_close_utc": "2026-11-25T15:00:00Z",
    }
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-25T15:00:03Z",
                "macro_regime": {"regime": 1},
                "entries": [mover, {**mover, "symbol": "SOXL", "extreme_mover_eligible": False}],
            }
        )
    )

    def refresh(now: datetime) -> list[dict[str, Any]]:
        refresh_tickets_from_paths(
            movers_path=movers_path, out_dir=out, venue="ALPACA", now_utc=now
        )
        return json.loads((out / "staged_scan_presets.json").read_text())["presets"]

    ts = datetime(2026, 11, 25, 15, 0, 10, tzinfo=UTC)
    (first,) = refresh(ts)
    assert first["symbol"] == "NVDA" and first["qty"] == 1 and first["semi_auto_confirmed"] is False
    assert first["data_source"] == "alpaca_sip" and refresh(ts)[0]["alert_id"] == first["alert_id"]
    assert refresh(ts.replace(minute=1)) == []
    stale = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=out, venue="ALPACA", now_utc=ts.replace(day=26)
    )
    assert stale["error"] == "STALE_MOVERS_TIMESTAMP"


def test_tv_half_auto_feedback_duckdb_finos_prometheus_and_otel(tmp_path: Path) -> None:
    import duckdb

    from tier0_sota.live.performance import (
        aggregate_paper_farm_performance,
        record_paper_farm_telemetry,
    )

    pack_dir = tmp_path / "tv_sota_pack"
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-25T15:00:03Z",
                "feed_sources": ["alpaca_sip"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "NVDA",
                        "last_price": 146.85,
                        "session_move_pct": 4.2,
                        "rvol_normalized": 3.5,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": "2026-11-25T15:00:00Z",
                        "shortable": True,
                        "easy_to_borrow": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ts = datetime(2026, 11, 25, 15, 0, 10, tzinfo=UTC)
    doc = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=pack_dir, venue="ALPACA", now_utc=ts
    )
    assert doc["staged_count"] == 1
    from tier0_sota.live.execution import _load_staged_tv_preset

    scan_doc = json.loads((pack_dir / "staged_scan_presets.json").read_text())
    row = scan_doc["presets"][0]
    assert scan_doc["preset_contracts_by_alert_id"][row["alert_id"]]["origin"] == "scan"
    assert _load_staged_tv_preset(tmp_path, row["alert_id"], for_confirmation=True)[0] == row

    stage_tv_alert_preset(
        _valid_alert(data_source="alpaca_sip", symbol="AMD"),
        origin=PresetOrigin.SCAN,
        staged_path=pack_dir / "staged_tv_presets.json",
        watchlist_path=movers_path,
    )
    audit_db = pack_dir / "tv_half_auto_audit.duckdb"
    assert audit_db.is_file()
    with duckdb.connect(str(audit_db), read_only=True) as conn:
        rows = conn.execute(
            "SELECT symbol, qty, semi_auto_confirmed, source FROM tv_staged_presets ORDER BY symbol"
        ).fetchall()
    assert len(rows) == 2
    assert all(r[1] == 1 and r[2] is False for r in rows)

    manifest = aggregate_paper_farm_performance(tmp_path, now_utc=ts)
    tv_meta = manifest["tv_half_auto"]
    assert tv_meta["semi_auto_confirmed"] is False
    assert tv_meta["live_execution_enabled"] is False
    assert tv_meta["tickets_count"] == 1
    assert tv_meta["staged_presets_total"] == 2
    assert tv_meta["duckdb_audit_rows"] == 2

    finos = json.loads((tmp_path / "finos_paper_farm_performance.json").read_text(encoding="utf-8"))
    assert finos["tv_half_auto"]["duckdb_audit_rows"] == 2

    from tier0_sota.tv.bridge import persist_tv_preset_duckdb

    with pytest.raises(ValueError, match="qty=1"):
        persist_tv_preset_duckdb(
            audit_db,
            {**_valid_alert(symbol="META"), "alert_id": "0" * 16, "qty": True},
        )
    with pytest.raises(ValueError, match="live broker endpoint"):
        persist_tv_preset_duckdb(
            audit_db,
            {**_valid_alert(symbol="META"), "alert_id": "1" * 16, "endpoint": "127.0.0.1:4001"},
        )

    # Staging at manifest_dir/staged_tv_presets.json routes audit rows into tv_sota_pack DuckDB.
    stage_tv_alert_preset(
        _valid_alert(data_source="alpaca_sip", symbol="SOXL"),
        origin=PresetOrigin.SCAN,
        staged_path=tmp_path / "staged_tv_presets.json",
        watchlist_path=movers_path,
    )
    manifest2 = aggregate_paper_farm_performance(tmp_path, now_utc=ts)
    assert manifest2["tv_half_auto"]["duckdb_audit_rows"] == 3

    telemetry = record_paper_farm_telemetry(manifest)
    for prom_m in (
        "tier0_tv_half_auto_tickets_count",
        "tier0_tv_half_auto_staged_presets_count",
        "tier0_tv_half_auto_schema_validated_count",
        "tier0_tv_half_auto_duckdb_audit_rows",
    ):
        assert prom_m in telemetry["prometheus_text"]
    assert {
        "tier0.tv_half_auto.tickets_count",
        "tier0.tv_half_auto.staged_presets_count",
        "tier0.tv_half_auto.schema_validated_count",
        "tier0.tv_half_auto.duckdb_audit_rows",
    } <= set(telemetry["otel_metric_names"])


def test_xnys_holiday_early_close_and_overnight_alpaca_short_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    from zoneinfo import ZoneInfo

    from tier0_sota.live import execution
    from tier0_sota.tv import bridge

    path = tmp_path / "staged_tv_presets.json"
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda *_: False)
    monkeypatch.setattr(
        execution,
        "PaperFarmCoordinator",
        lambda *_a, **_kw: pytest.fail("expired preset reached farm"),
    )
    for session, start, end, valid in (
        ("RTH", "2026-02-04T20:55Z", "2026-02-05T14:35Z", False),
        ("OVERNIGHT", "2026-02-04T08:45Z", "2026-02-05T01:05Z", False),
        ("OVERNIGHT", "2026-02-05T01:05Z", "2026-02-05T08:45Z", True),
        ("RTH", "2026-11-27T17:59Z", "2026-11-27T18:00Z", False),
        ("RTH", "2026-02-04T20:55Z", "2026-02-04T20:54Z", False),
    ):
        staged = datetime.fromisoformat(start)
        current = datetime.fromisoformat(end)
        regular = session == "RTH"
        row = validate_tv_alert_payload(
            _valid_alert(
                ts_utc_ms=int(staged.timestamp() * 1000),
                session=session,
                venue="ALPACA",
                order_type="STOP_MARKET" if regular else "STOP_LIMIT",
                limit_collar_bps=0 if regular else 50,
                data_source="alpaca_sip" if regular else "alpaca_boats",
            ),
            venue="ALPACA",
        )
        row["staged_at_utc"] = start
        aid = row["alert_id"]
        contract = bridge.staged_contract(row, origin=PresetOrigin.SCAN)
        path.write_text(
            json.dumps({"presets": [row], "preset_contracts_by_alert_id": {aid: contract}})
        )
        with subtests.test(reuse=start, current=end):
            result = bridge.resolve_or_stage_symbol_alert(aid, staged_path=path, now_utc=current)
            assert result["ok"] is valid
        if not valid:
            with (
                subtests.test(confirm=start, current=end),
                pytest.raises(PermissionError, match="expired"),
            ):
                execution.submit_confirmed_tv_preset_paper(
                    tmp_path, alert_id=aid, now_utc=current, dry_run=True
                )
    for bad in (None, "", "bad", "2026-02-04T20:55"):
        with subtests.test(bad=bad):
            assert bridge._expired({"session": "RTH", "staged_at_utc": bad}, current, "RTH")
    path.unlink()

    ny = ZoneInfo("America/New_York")
    assert current_et_session(datetime(2026, 11, 26, 19, 59, tzinfo=ny)) == "CLOSED"
    assert current_et_session(datetime(2026, 11, 26, 20, 0, tzinfo=ny)) == "OVERNIGHT"
    assert current_et_session(datetime(2026, 11, 27, 12, 59, tzinfo=ny)) == "RTH"
    assert current_et_session(datetime(2026, 11, 27, 13, 0, tzinfo=ny)) == "AFTER_HOURS"
    assert current_et_session(datetime(2026, 11, 27, 13, 30, tzinfo=ny)) == "AFTER_HOURS"
    assert current_et_session(datetime(2026, 11, 27, 20, 0, tzinfo=ny)) == "CLOSED"

    v1_movers = {
        "generated_at_utc": "2026-11-27T18:30:00Z",
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": -1, "regime_label": "CRASH_DEFENSIVE"},
        "entries": [
            {
                "symbol": "NVDA",
                "last_price": 140.0,
                "session_move_pct": -3.5,
                "rvol_normalized": 3.4,
                "natr_pct": 0.012,
                "shortable": True,
                "easy_to_borrow": True,
            },
            {
                "symbol": "MEME",
                "last_price": 15.0,
                "session_move_pct": -5.2,
                "rvol_normalized": 4.1,
                "natr_pct": 0.04,
                "shortable": False,
                "easy_to_borrow": False,
            },
            {
                "symbol": "SOXS",
                "last_price": 24.0,
                "session_move_pct": 4.0,
                "rvol_normalized": 3.1,
                "natr_pct": 0.032,
                "extreme_mover_hold_reason": "LOW_RVOL_NOT_EXTREME",
            },
        ],
    }

    closed_doc = build_half_auto_tickets(
        v1_movers, now_utc=datetime(2026, 11, 27, 0, 59, tzinfo=UTC), venue="ALPACA"
    )
    assert closed_doc["active_session"] == "CLOSED"
    assert closed_doc["tickets"] == [] and closed_doc["schema_validated_count"] == 0

    bf_after = build_half_auto_tickets(
        v1_movers, now_utc=datetime(2026, 11, 27, 18, 30, tzinfo=UTC), venue="ALPACA"
    )
    assert bf_after["active_session"] == "AFTER_HOURS"
    assert bf_after["tickets"][0]["order_type_now"] == "STOP_LIMIT"
    assert bf_after["tickets"][0]["collar_now_bps"] == 35

    # 2026-11-26 20:01:10 ET (2026-11-27 01:01:10 UTC) -> OVERNIGHT 50 bps collar, 1.00% cap
    on_bar = "2026-11-27T01:01:00Z"
    on_now = datetime(2026, 11, 27, 1, 1, 10, tzinfo=UTC)
    v2_movers_path = tmp_path / "movers_overnight.json"
    v2_movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T01:01:05Z",
                "feed_sources": ["alpaca_boats"],
                "macro_regime": {"regime": -1, "regime_label": "CRASH_DEFENSIVE"},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        **row,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": on_bar,
                    }
                    for row in v1_movers["entries"]
                ],
            }
        ),
        encoding="utf-8",
    )

    alpaca_dir = tmp_path / "alpaca_out"
    alp_doc = refresh_tickets_from_paths(
        movers_path=v2_movers_path, out_dir=alpaca_dir, venue="ALPACA", now_utc=on_now
    )
    assert alp_doc["active_session"] == "OVERNIGHT"
    alp_by_sym = {t["symbol"]: t for t in alp_doc["tickets"]}
    assert alp_by_sym["NVDA"]["order_type_now"] == "STOP_LIMIT"
    assert alp_by_sym["NVDA"]["collar_now_bps"] == 50
    assert alp_by_sym["NVDA"]["stop_now_pct"] <= 1.0
    assert alp_by_sym["NVDA"]["action_gate"] == "ROUTE_IBKR_OR_INVERSE_HEDGE_SOXS_SQQQ"
    assert alp_by_sym["NVDA"]["reverse_short_mode"] == "ROUTE_IBKR_OR_INVERSE_HEDGE_SOXS_SQQQ"
    assert alp_by_sym["MEME"]["reverse_short_mode"] == "INVERSE_HEDGE_SOXS_SQQQ"
    assert alp_by_sym["SOXS"]["action_gate"] == "READY_HALF_AUTO_HEDGE"
    alp_staged = json.loads((alpaca_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert [p["symbol"] for p in alp_staged["presets"]] == ["SOXS"]
    assert alp_staged["presets"][0]["order_type"] == "STOP_LIMIT"
    assert alp_staged["presets"][0]["limit_collar_bps"] == 50.0

    ibkr_dir = tmp_path / "ibkr_out"
    ibkr_doc = refresh_tickets_from_paths(
        movers_path=v2_movers_path, out_dir=ibkr_dir, venue="IBKR", now_utc=on_now
    )
    ibkr_by_sym = {t["symbol"]: t for t in ibkr_doc["tickets"]}
    assert ibkr_by_sym["NVDA"]["reverse_short_mode"] == "DIRECT_SHORT_ETB"
    ibkr_staged = json.loads((ibkr_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert sorted(p["symbol"] for p in ibkr_staged["presets"]) == ["NVDA", "SOXS"]

    # First completed post-reopen minute and Black Friday's 13:00 ET AFTER_HOURS close label.
    on_ts_ms = int(datetime(2026, 11, 27, 1, 1, tzinfo=UTC).timestamp() * 1000)
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (on_ts_ms + 5_000) * 1_000_000)
    on_wl = {
        "entries": [
            {
                "symbol": "NVDA",
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "ibkr_paper_4002",
                "borrow_as_of_utc": "2026-11-27T01:00:00+00:00",
            }
        ]
    }
    on_sell = _valid_alert(
        ts_utc_ms=on_ts_ms,
        side="SELL",
        venue="IBKR",
        session="OVERNIGHT",
        order_type="STOP_LIMIT",
        trigger_price=140.0,
        stop_price=141.4,
        limit_collar_bps=50.0,
        shortable=True,
        easy_to_borrow=True,
    )
    ok_on = validate_tv_alert_payload(
        on_sell, watchlist_manifest=on_wl, venue="IBKR", live_intake=True
    )
    assert ok_on["session"] == "OVERNIGHT" and ok_on["limit_collar_bps"] == 50.0
    with pytest.raises(ValueError, match="ALPACA overnight SHORT"):
        validate_tv_alert_payload(
            {**on_sell, "venue": "ALPACA"},
            watchlist_manifest=on_wl,
            venue="ALPACA",
            live_intake=True,
        )

    bf_ts_ms = int(datetime(2026, 11, 27, 18, 0, tzinfo=UTC).timestamp() * 1000)
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bf_ts_ms + 5_000) * 1_000_000)
    with pytest.raises(ValueError, match="XNYS bar close"):
        validate_tv_alert_payload(
            _valid_alert(
                ts_utc_ms=bf_ts_ms,
                session="RTH",
                order_type="STOP_MARKET",
                trigger_price=140.0,
                stop_price=137.9,
                limit_collar_bps=0.0,
            ),
            live_intake=True,
        )
    ok_bf = validate_tv_alert_payload(
        _valid_alert(
            ts_utc_ms=bf_ts_ms,
            session="AFTER_HOURS",
            order_type="STOP_LIMIT",
            trigger_price=140.0,
            stop_price=138.25,
            limit_collar_bps=35.0,
        ),
        live_intake=True,
    )
    assert ok_bf["session"] == "AFTER_HOURS" and ok_bf["limit_collar_bps"] == 35.0


def test_live_v2_action_gate_graduation_prior_close_borrow_and_pairs(tmp_path: Path) -> None:
    # Overnight BOATS (2026-11-26 20:10:10 ET -> 2026-11-27T01:10:10Z), regime=0, no bundle file.
    on_bar = "2026-11-27T01:10:00Z"
    on_now = datetime(2026, 11, 27, 1, 10, 10, tzinfo=UTC)
    movers_path = tmp_path / "movers_v2.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T01:10:05Z",
                "feed_sources": ["alpaca_boats"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "SOXS",
                        "last_price": 60.27,
                        "prior_close": 52.21,
                        "annual_borrow_rate": 0.0099,
                        "session_move_pct": 15.44,
                        "rvol_normalized": 3.2,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": on_bar,
                        "shortable": False,
                        "easy_to_borrow": False,
                    },
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "SQQQ",
                        "last_price": 31.50,
                        "prior_close": 29.80,
                        "annual_borrow_rate": 0.0095,
                        "session_move_pct": 5.70,
                        "rvol_normalized": 2.4,
                        "natr_pct": 0.014,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": on_bar,
                        "shortable": False,
                        "easy_to_borrow": False,
                    },
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "TQQQ",
                        "last_price": 78.40,
                        "prior_close": 74.10,
                        "annual_borrow_rate": 0.0,
                        "session_move_pct": 5.80,
                        "rvol_normalized": 3.5,
                        "natr_pct": 0.018,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": on_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "tv_sota_pack"
    doc = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=out_dir, bundle_path=None, venue="ALPACA", now_utc=on_now
    )
    assert doc["active_session"] == "OVERNIGHT"
    assert doc["pin_symbols"] == ["SOXL", "SOXS", "TQQQ", "SQQQ"]
    assert doc["staged_count"] == 3
    by_sym = {t["symbol"]: t for t in doc["tickets"]}

    assert by_sym["SOXS"]["action_gate"] == "READY_HALF_AUTO_HEDGE"
    assert by_sym["SOXS"]["pair_symbol"] == "SOXL"
    assert by_sym["SOXS"]["prior_close"] == pytest.approx(52.21)
    assert by_sym["SOXS"]["annual_borrow_rate"] == pytest.approx(0.0099)

    assert by_sym["SQQQ"]["action_gate"] == "READY_HALF_AUTO_HEDGE"
    assert by_sym["SQQQ"]["pair_symbol"] == "TQQQ"
    assert by_sym["SQQQ"]["prior_close"] == pytest.approx(29.80)
    assert by_sym["SQQQ"]["annual_borrow_rate"] == pytest.approx(0.0095)

    assert by_sym["TQQQ"]["action_gate"] == "READY_HALF_AUTO"
    assert by_sym["TQQQ"]["pair_symbol"] == "SQQQ"
    assert by_sym["TQQQ"]["prior_close"] == pytest.approx(74.10)
    assert by_sym["TQQQ"]["annual_borrow_rate"] == 0.0

    staged = json.loads((out_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    staged_by_sym = {p["symbol"]: p for p in staged["presets"]}
    assert staged_by_sym["SOXS"]["pair_symbol"] == "SOXL"
    assert staged_by_sym["SQQQ"]["pair_symbol"] == "TQQQ"
    assert staged_by_sym["TQQQ"]["pair_symbol"] == "SQQQ"
    assert all(p["qty"] == 1 and p["semi_auto_confirmed"] is False for p in staged["presets"])

    md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    assert "READY_HALF_AUTO_HEDGE" in md and "READY_HALF_AUTO" in md
    assert "↔SOXL" in md and "↔TQQQ" in md and "↔SQQQ" in md
    assert "prev `52.21`" in md and "fee 0.99%/yr" in md

    # Crash SELL in RTH graduates to READY_HALF_AUTO when ETB & bundle absent, stays blocked if
    # non-ETB or if bundle holds explicitly.
    rth_bar = "2026-11-25T15:00:00Z"
    rth_now = datetime(2026, 11, 25, 15, 0, 10, tzinfo=UTC)
    rth_movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": "2026-11-25T15:00:05Z",
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": -1, "regime_label": "CRASH"},
        "entries": [
            {
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "NVDA",
                "last_price": 140.0,
                "prior_close": 146.5,
                "annual_borrow_rate": 0.0,
                "session_move_pct": -4.4,
                "rvol_normalized": 3.6,
                "natr_pct": 0.014,
                "extreme_mover_eligible": True,
                "bar_close_utc": rth_bar,
                "shortable": True,
                "easy_to_borrow": True,
            },
            {
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "MEME",
                "last_price": 18.0,
                "session_move_pct": -6.0,
                "rvol_normalized": 4.2,
                "natr_pct": 0.035,
                "extreme_mover_eligible": True,
                "bar_close_utc": rth_bar,
                "shortable": False,
                "easy_to_borrow": False,
            },
        ],
    }
    rth_doc = build_half_auto_tickets(rth_movers, bundle=None, now_utc=rth_now, venue="ALPACA")
    rth_by_sym = {t["symbol"]: t for t in rth_doc["tickets"]}
    assert rth_by_sym["NVDA"]["action_gate"] == "READY_HALF_AUTO"
    assert rth_by_sym["MEME"]["action_gate"] == "USE_INVERSE_ETF_OR_VERIFY_BORROW"

    held_doc = build_half_auto_tickets(
        rth_movers,
        bundle={
            "top_potential_symbols": [
                {"symbol": "NVDA", "entry_eligible": False, "entry_hold_reason": "COOLDOWN"}
            ]
        },
        now_utc=rth_now,
        venue="ALPACA",
    )
    assert held_doc["tickets"][0]["routing_gate"] == "HOLD (COOLDOWN)"
    assert held_doc["tickets"][0]["action_gate"] == "HOLD"


def test_darkpool_unusual_vol_6section_watchlist_and_compounding_manifest(tmp_path: Path) -> None:
    import hashlib

    rth_bar = "2026-11-25T15:00:00Z"
    rth_now = datetime(2026, 11, 25, 15, 0, 10, tzinfo=UTC)
    movers_path = tmp_path / "movers_darkpool.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-25T15:00:05Z",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "PLTR",
                        "score": 81.5,
                        "dollar_vol": 42_500_000.0,
                        "last_price": 68.40,
                        "prior_close": 65.10,
                        "annual_borrow_rate": 0.0,
                        "session_move_pct": 1.6,
                        "rvol_normalized": 2.3,
                        "darkpool_trf_ratio": 0.44,
                        "hidden_volume_ratio": 3.12,
                        "vol_buildup_ratio": 2.15,
                        "unusual_volume_buildup": True,
                        "peak_confirmed": False,
                        "natr_pct": 0.014,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": rth_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "AMD",
                        "score": 64.2,
                        "dollar_vol": 29_100_000.0,
                        "last_price": 152.20,
                        "prior_close": 149.80,
                        "annual_borrow_rate": 0.0,
                        "session_move_pct": 1.4,
                        "rvol_normalized": 1.7,
                        "darkpool_trf_ratio": 0.22,
                        "hidden_volume_ratio": 1.45,
                        "vol_buildup_ratio": 1.9,
                        "unusual_volume_buildup": True,
                        "peak_confirmed": False,
                        "natr_pct": 0.016,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": rth_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                    {
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "NVDA",
                        "score": 92.0,
                        "dollar_vol": 120_000_000.0,
                        "last_price": 146.85,
                        "prior_close": 140.00,
                        "annual_borrow_rate": 0.0,
                        "session_move_pct": 4.89,
                        "rvol_normalized": 3.8,
                        "darkpool_trf_ratio": 0.38,
                        "hidden_volume_ratio": 2.4,
                        "vol_buildup_ratio": 1.4,
                        "unusual_volume_buildup": False,
                        "peak_confirmed": True,
                        "natr_pct": 0.013,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": rth_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "tv_sota_pack"
    doc = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=out_dir, venue="ALPACA", now_utc=rth_now
    )
    by_sym = {t["symbol"]: t for t in doc["tickets"]}

    # PLTR & AMD graduate to HIDDEN_VOL_ACCUM; NVDA stays EARLY_EP_MOMENTUM_BURST (EP wins).
    assert by_sym["PLTR"]["archetype"] == "HIDDEN_VOL_ACCUM"
    assert by_sym["PLTR"]["darkpool_trf_ratio"] == pytest.approx(0.44)
    assert by_sym["PLTR"]["hidden_volume_ratio"] == pytest.approx(3.12)
    assert by_sym["PLTR"]["vol_buildup_ratio"] == pytest.approx(2.15)
    assert by_sym["PLTR"]["unusual_volume_buildup"] is True
    assert by_sym["PLTR"]["dollar_vol"] == pytest.approx(42_500_000.0)
    assert by_sym["PLTR"]["score"] == pytest.approx(81.5)
    assert by_sym["PLTR"]["tv_alert_preset"]["hidden_volume_ratio"] == pytest.approx(3.12)
    assert by_sym["AMD"]["archetype"] == "HIDDEN_VOL_ACCUM"
    assert by_sym["NVDA"]["archetype"] == "EARLY_EP_MOMENTUM_BURST"
    assert by_sym["NVDA"]["tv_alert_preset"]["peak_confirmed"] is True

    staged = json.loads((out_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    staged_by_sym = {p["symbol"]: p for p in staged["presets"]}
    assert staged_by_sym["PLTR"]["setup_archetype"] == "HIDDEN_VOL_ACCUM"
    assert staged_by_sym["PLTR"]["hidden_volume_ratio"] == pytest.approx(3.12)
    assert staged_by_sym["NVDA"]["peak_confirmed"] is True

    md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    assert "| TRF / UV |" in md
    assert "`44%` (UV 2.1x · HVR 3.1)" in md or "`44%` (UV 2.2x · HVR 3.1)" in md

    from tier0_sota.live.ranking_contract import resolve_canonical_symbol_identity

    dark = publisher.darkpool_members(
        json.loads(movers_path.read_bytes())["entries"],
        resolve_identity=resolve_canonical_symbol_identity,
    )
    wl = publisher.render_watchlist(
        publisher.build_sections([], dark, disarmed=set(), source_available=True)
    ).decode("ascii")
    for sec in (
        "###01_MACRO_REGIME_BREADTH",
        "###02_CRASH_DEFENSIVE_HEDGES",
        "###03_LIVE_MOVERS_TOP15",
        "###04_DARKPOOL_UNUSUAL_VOL",
        "###05_BIDIRECTIONAL_PAIRS",
        "###06_OVERNIGHT_24X5_LEADERS",
    ):
        assert sec in wl
    dp_block = wl.split("###04_DARKPOOL_UNUSUAL_VOL\n", 1)[1].split("###05_BIDIRECTIONAL_PAIRS", 1)[
        0
    ]
    assert "NASDAQ:PLTR" in dp_block and "NASDAQ:AMD" in dp_block and "NASDAQ:NVDA" in dp_block
    pairs_block = wl.split("###05_BIDIRECTIONAL_PAIRS\n", 1)[1].split(
        "###06_OVERNIGHT_24X5_LEADERS", 1
    )[0]
    for p_sym in (
        "AMEX:SOXL",
        "AMEX:SOXS",
        "NASDAQ:TQQQ",
        "NASDAQ:SQQQ",
        "AMEX:UPRO",
        "AMEX:SPXS",
    ):
        assert p_sym in pairs_block
    leaders_block = wl.split("###06_OVERNIGHT_24X5_LEADERS\n", 1)[1]
    for ldr in ("NVDA", "TSLA", "AMD", "PLTR", "SMCI", "MSTR", "COIN", "AVGO", "META"):
        assert f"NASDAQ:{ldr}" in leaders_block

    comp = json.loads((out_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256(
        (REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine").read_bytes()
    ).hexdigest()
    assert comp["schema_version"] == "tier0.tv-compounding-manifest.v1"
    assert comp["paper_only"] is True
    assert comp["semi_auto_confirmed"] is False
    assert comp["live_execution_enabled"] is False
    assert comp["qty"] == 1
    assert comp["active_session"] == "RTH"
    assert comp["tickets_count"] == 3
    assert comp["staged_count"] == 3
    assert comp["unusual_vol_count"] == 2
    assert comp["darkpool_hits_count"] == 2
    assert comp["pin_symbols"] == ["SOXL", "SOXS", "TQQQ", "SQQQ"]
    assert comp["pine_omni_sha256"] == expected_sha
    assert [x["symbol"] for x in comp["top_symbols"]] == ["PLTR", "AMD", "NVDA"]


def test_watchlist_fallback_standby_presets_and_tv_order_template(tmp_path: Path) -> None:
    # Quiet OVERNIGHT tick (2026-11-26 21:22 ET -> 2026-11-27T02:22:10Z): no entry clears strict
    # extreme_mover_eligible=True, yet SOXS (+6.30%, HVR 1.154) and SOXL (-4.45%) are live ranked.
    on_bar = "2026-11-27T02:22:00Z"
    on_now = datetime(2026, 11, 27, 2, 22, 10, tzinfo=UTC)
    movers_path = tmp_path / "movers_quiet_overnight.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T02:22:05Z",
                "feed_sources": ["alpaca_boats"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        "symbol": "SOXS",
                        "score": 55.2,
                        "dollar_vol": 9_100_000.0,
                        "last_price": 55.50,
                        "prior_close": 52.21,
                        "annual_borrow_rate": 0.0099,
                        "session_move_pct": 6.30,
                        "rvol_normalized": 0.62,
                        "hidden_volume_ratio": 1.154,
                        "vol_buildup_ratio": 1.05,
                        "unusual_volume_buildup": False,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": on_bar,
                        "shortable": False,
                        "easy_to_borrow": False,
                    },
                    {
                        "symbol": "SOXL",
                        "score": 41.8,
                        "dollar_vol": 14_200_000.0,
                        "last_price": 35.44,
                        "prior_close": 37.09,
                        "annual_borrow_rate": 0.0,
                        "session_move_pct": -4.45,
                        "rvol_normalized": 0.54,
                        "hidden_volume_ratio": 0.85,
                        "vol_buildup_ratio": 0.92,
                        "unusual_volume_buildup": False,
                        "natr_pct": 0.014,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": on_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                    {
                        "symbol": "ZERO",
                        "last_price": 0.0,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": on_bar,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "tv_sota_pack"
    doc = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=out_dir, venue="ALPACA", now_utc=on_now
    )

    # Strict staging stays 100% fail-closed: 0 tickets, 0 staged presets, no DuckDB audit row.
    assert doc["active_session"] == "OVERNIGHT"
    assert doc["tickets"] == [] and doc["schema_validated_count"] == 0 and doc["staged_count"] == 0
    assert doc["charter_guards"]["semi_auto_confirmed"] is False
    assert doc["charter_guards"]["qty"] == 1
    staged = json.loads((out_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert staged["presets"] == [] and staged["semi_auto_confirmed"] is False
    assert not (out_dir / "tv_half_auto_audit.duckdb").exists()

    # Standby presets compute exact Rule-612 OVERNIGHT levels without staging.
    standby = doc["standby_presets"]
    assert [s["symbol"] for s in standby] == ["SOXS", "SOXL"]
    soxs = standby[0]
    assert soxs["routing_gate"] == "MONITOR_ONLY (<EXTREME GATE)"
    assert soxs["action_gate"] == "HOLD"
    assert soxs["staged"] is False and soxs["semi_auto_confirmed"] is False and soxs["qty"] == 1
    assert "tv_alert_preset" not in soxs
    assert soxs["order_type_now"] == "STOP_LIMIT" and soxs["collar_now_bps"] == 50
    assert soxs["stop_now_pct"] <= 1.0
    assert soxs["lock_at_3r"] > soxs["lock_at_2r"] > soxs["lock_at_1r"] > soxs["be_plus_fee_floor"]

    # The retained pack still exposes its ranked standby symbols. Section four comes
    # from the corresponding scanner entries, independent of ticket admission.
    from tier0_sota.live.ranking_contract import resolve_canonical_symbol_identity

    entries = json.loads(movers_path.read_bytes())["entries"]
    dark = publisher.darkpool_members(entries, resolve_identity=resolve_canonical_symbol_identity)
    projection = publisher.build_sections([], dark, disarmed=set(), source_available=True)
    assert projection.local[2] == ()
    assert "AMEX:SOXS" in projection.local[3] and "AMEX:SOXL" not in projection.local[3]

    # Markdown renders Standby table + Native TradingView Order Preset Template footer.
    md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    assert "## Standby Ranked Reference Presets (MONITOR_ONLY" in md
    assert "MONITOR_ONLY (<EXTREME GATE)" in md and "`55.50`" in md and "HVR 1.2" in md
    assert "## Native TradingView Order Preset Template" in md
    assert "STOP_LIMIT" in md and "50 bps" in md and "STOP_MARKET" in md

    # CLOSED session keeps standby_presets strictly empty (fail-closed).
    closed_doc = build_half_auto_tickets(
        json.loads(movers_path.read_text(encoding="utf-8")),
        now_utc=datetime(2026, 11, 27, 0, 59, tzinfo=UTC),
        venue="ALPACA",
    )
    assert closed_doc["active_session"] == "CLOSED" and closed_doc["standby_presets"] == []


def test_schema_v1_json_exact_parity_with_pydantic_tv_alert_v1() -> None:
    from tier0_sota.tv.bridge import _STAGED_DERIVED_BROKER_FIELDS

    schema_path = REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json"
    schema_bytes = schema_path.read_bytes()
    assert (
        hashlib.sha256(schema_bytes).hexdigest()
        == "f78dcb144641f3b4eedba5b2cbb7fda6524d34b5aa134923829121a91cbbe5ce"
    )
    s1 = json.loads(schema_bytes.decode("utf-8"))
    pyd = TvAlertV1.model_json_schema()

    assert s1["additionalProperties"] is False
    assert set(s1["required"]) == set(pyd["required"])
    assert set(s1["properties"].keys()) == set(pyd["properties"].keys())
    for new_key in (
        "darkpool_trf_ratio",
        "vol_buildup_ratio",
        "unusual_volume_buildup",
        "script_kind",
        "order_preset_id",
    ):
        assert new_key in s1["properties"]
    assert s1["properties"]["trigger_price"]["exclusiveMaximum"] == 1_000_000_000
    assert s1["properties"]["stop_price"]["exclusiveMaximum"] == 1_000_000_000
    assert s1["properties"]["darkpool_trf_ratio"] == {
        "type": "number",
        "minimum": 0,
        "maximum": 1.0,
    }
    assert s1["properties"]["script_kind"]["enum"] == ["indicator", "strategy"]

    # Finding 3: Staged preset schema has wire's 46 properties + 4 derived broker keys,
    # requires wire's 17 + alert_id + 4 derived keys, and reuses neither taken schema name.
    staged_schema_path = REPO_ROOT / "src" / "tier0_sota" / "tv" / "staged_preset_v1.schema.json"
    staged_schema = json.loads(staged_schema_path.read_text(encoding="utf-8"))
    assert staged_schema["additionalProperties"] is False
    for taken in ("tier0.staged-tv-presets.v1", "tier0.staged-preset-contract.v1"):
        assert taken not in staged_schema_path.name
        assert taken not in str(staged_schema.get("$id", ""))
    assert set(staged_schema["properties"].keys()) == (
        set(s1["properties"].keys()) | _STAGED_DERIVED_BROKER_FIELDS
    )
    assert set(s1["required"]) | {"alert_id"} | _STAGED_DERIVED_BROKER_FIELDS <= set(
        staged_schema["required"]
    )
    staged_validator = jsonschema.Draft202012Validator(staged_schema)

    # validate_tv_alert_payload must preserve optional fields (and omit None keys).
    out = validate_tv_alert_payload(
        _valid_alert(
            darkpool_trf_ratio=0.47,
            hidden_volume_ratio=2.8,
            vol_buildup_ratio=2.3,
            unusual_volume_buildup=True,
            peak_confirmed=False,
            script_kind="strategy",
            order_preset_id="tight_near_lossless:PRE_MARKET:EARLY_EP_MOMENTUM_BURST",
            pair_symbol="SOXS",
            shortable=True,
            easy_to_borrow=True,
        )
    )
    assert out["macro_regime"] == 1
    assert out["rvol"] == pytest.approx(3.4)
    assert out["is_leveraged_or_inverse"] is False
    assert out["shortable"] is True
    assert out["easy_to_borrow"] is True
    assert out["darkpool_trf_ratio"] == pytest.approx(0.47)
    assert out["vol_buildup_ratio"] == pytest.approx(2.3)
    assert out["unusual_volume_buildup"] is True
    assert out["script_kind"] == "strategy"
    assert out["order_preset_id"] == "tight_near_lossless:PRE_MARKET:EARLY_EP_MOMENTUM_BURST"
    assert all(v is not None for v in out.values())
    TvAlertV1.model_validate(out)
    assert list(staged_validator.iter_errors(out)) == []

    # Reject out-of-range TRF ratio and bool coercion on optional float fields.
    with pytest.raises(ValueError, match="Invalid TV alert schema"):
        validate_tv_alert_payload(_valid_alert(darkpool_trf_ratio=1.25))
    with pytest.raises(ValueError, match="Invalid TV alert schema"):
        validate_tv_alert_payload(_valid_alert(vol_buildup_ratio=True))


def test_bridge_duckdb_migration_parquet_and_default_movers_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    from tier0_sota.tv import bridge as tv_bridge

    # Seed a legacy 15-column tv_staged_presets DuckDB to verify non-destructive migration.
    pack_dir = tmp_path / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    db_path = pack_dir / "tv_half_auto_audit.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(tv_bridge._DUCKDB_BASE_SCHEMA_SQL)
        conn.execute(
            "INSERT INTO tv_staged_presets VALUES "
            "('aaaaaaaaaaaaaaaa', 'SOXS', 'BUY', 1, 'ALPACA', 'OVERNIGHT', 'STOP_LIMIT', "
            "54.0, 53.46, 50.0, 'tight_near_lossless', FALSE, 'alpaca_boats', "
            "'scanner_tickets', '2026-11-27T02:00:00+00:00')"
        )

    # Default watchlist fallback: missing live_watchlist_manifest.json -> movers manifest.
    ts_dt = datetime(2026, 10, 14, 14, 35, tzinfo=UTC)
    ts_ms = int(ts_dt.timestamp() * 1000)
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (ts_ms + 5_000) * 1_000_000)
    fake_wl = tmp_path / "live_watchlist_manifest.json"
    fake_movers = tmp_path / "live_whole_market_movers_manifest.json"
    fake_movers.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "symbol": "NVDA",
                        "shortable": True,
                        "easy_to_borrow": True,
                        "borrow_source": "ibkr_paper_4002",
                        "borrow_as_of_utc": ts_dt.isoformat(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(tv_bridge, "DEFAULT_WATCHLIST_PATH", fake_wl)
    monkeypatch.setattr(tv_bridge, "DEFAULT_MOVERS_PATH", fake_movers)

    staged = stage_tv_alert_preset(
        _valid_alert(
            data_source="alpaca_sip",
            ts_utc_ms=ts_ms,
            side="SELL",
            session="RTH",
            order_type="STOP_MARKET",
            trigger_price=100.0,
            stop_price=101.5,
            limit_collar_bps=0.0,
            shortable=True,
            easy_to_borrow=True,
            darkpool_trf_ratio=0.42,
            vol_buildup_ratio=2.4,
            unusual_volume_buildup=True,
            script_kind="strategy",
            order_preset_id="tight_near_lossless:RTH:PEAK_REVERSAL",
        ),
        origin=PresetOrigin.SCAN,
        staged_path=pack_dir / "staged_tv_presets.json",
        watchlist_path=fake_wl,
        venue="IBKR",
        live_intake=True,
        expected_source="alpaca_sip",
    )
    assert staged["darkpool_trf_ratio"] == pytest.approx(0.42)
    assert staged["script_kind"] == "strategy"

    # Migrated DuckDB retains legacy row + new enriched columns + Parquet snapshot.
    pq_path = pack_dir / "tv_staged_presets.parquet"
    assert pq_path.is_file()
    summary = load_tv_audit_summary(db_path)
    assert summary["audit_rows"] == 2
    assert summary["parquet_snapshot_present"] is True
    assert set(summary["distinct_symbols"]) == {"NVDA", "SOXS"}

    with duckdb.connect(str(db_path), read_only=True) as conn:
        row = conn.execute(
            "SELECT darkpool_trf_ratio, vol_buildup_ratio, unusual_volume_buildup, "
            "script_kind, order_preset_id, rvol, macro_regime "
            "FROM tv_staged_presets WHERE symbol = 'NVDA'"
        ).fetchone()
    assert row is not None
    assert row[0] == pytest.approx(0.42)
    assert row[1] == pytest.approx(2.4)
    assert row[2] is True
    assert row[3] == "strategy"
    assert row[4] == "tight_near_lossless:RTH:PEAK_REVERSAL"
    assert row[5] == pytest.approx(3.4)
    assert row[6] == 1


def test_zero_ticket_refresh_migrates_existing_legacy_duckdb_and_exports_parquet(
    tmp_path: Path,
) -> None:
    import duckdb

    from tier0_sota.tv import bridge as tv_bridge

    pack_dir = tmp_path / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    db_path = pack_dir / "tv_half_auto_audit.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(tv_bridge._DUCKDB_BASE_SCHEMA_SQL)
        conn.execute(
            "INSERT INTO tv_staged_presets VALUES "
            "('bbbbbbbbbbbbbbbb', 'SOXS', 'BUY', 1, 'ALPACA', 'OVERNIGHT', 'STOP_LIMIT', "
            "54.0, 53.46, 50.0, 'tight_near_lossless', FALSE, 'alpaca_boats', "
            "'scanner_tickets', '2026-11-27T02:00:00+00:00')"
        )
        assert len(conn.execute("DESCRIBE tv_staged_presets").fetchall()) == 15

    on_bar = "2026-11-27T02:22:00Z"
    on_now = datetime(2026, 11, 27, 2, 22, 10, tzinfo=UTC)
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T02:22:05Z",
                "feed_sources": ["alpaca_boats"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        "symbol": "SOXS",
                        "last_price": 54.31,
                        "session_move_pct": 1.2,
                        "rvol_normalized": 0.6,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": on_bar,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    doc = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=pack_dir, venue="ALPACA", now_utc=on_now
    )
    assert doc["tickets"] == [] and doc["staged_count"] == 0

    pq_path = pack_dir / "tv_staged_presets.parquet"
    assert pq_path.is_file()
    with duckdb.connect(str(db_path), read_only=True) as conn:
        cols = conn.execute("DESCRIBE tv_staged_presets").fetchall()
        assert len(cols) == 30
        pq_rows = conn.execute(
            "SELECT alert_id, symbol FROM read_parquet(?)", [str(pq_path)]
        ).fetchall()
        assert pq_rows == [("bbbbbbbbbbbbbbbb", "SOXS")]

    summary = load_tv_audit_summary(db_path)
    assert summary["audit_rows"] == 1 and summary["parquet_snapshot_present"] is True
    comp = json.loads((pack_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert comp["duckdb_audit_rows"] == 1


def test_tickets_order_presets_cards_finos_lwc_v5_exchange_watchlist_and_pine_sync(
    tmp_path: Path,
) -> None:
    on_bar = "2026-11-27T02:22:00Z"
    on_now = datetime(2026, 11, 27, 2, 22, 10, tzinfo=UTC)
    out_dir = tmp_path / "tv_sota_pack"

    # Seed a scan preset and Paper Farm execution status to verify closed-loop merge.
    stage_tv_alert_preset(
        _valid_alert(
            data_source="alpaca_sip",
            symbol="MSTR",
            session="OVERNIGHT",
            order_type="STOP_LIMIT",
            trigger_price=84.0,
            stop_price=83.16,
            limit_collar_bps=50.0,
            script_kind="strategy",
            order_preset_id="OVERNIGHT_24X5_IBKR",
        ),
        origin=PresetOrigin.SCAN,
        now_utc=on_now,
        staged_path=out_dir / "staged_tv_presets.json",
        watchlist_path=tmp_path / "unused.json",
        venue="IBKR",
    )
    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps({"status": "SUPERVISING", "managed_symbols": ["SNDK"]}),
        encoding="utf-8",
    )
    bundle_path = tmp_path / "live_lane_order_preset_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-lane-preset-bundle.v1",
                "tca_calibration_ok": True,
                "top_potential_symbols": [
                    {
                        "symbol": "SNDK",
                        "lane_account": "ALPACA_PA1",
                        "lane_id": "L1_ORB_BURST",
                        "origin": "MOMENTUM_BURST_LONG",
                        "entry_eligible": True,
                        "entry_hold_reason": None,
                    },
                    {
                        "symbol": "SMCI",
                        "lane_account": "ALPACA_PA2",
                        "lane_id": "L2_STRUCTURAL_TREND",
                        "origin": "DIRECT_SHORT_ETB",
                        "entry_eligible": True,
                        "entry_hold_reason": None,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T02:22:05Z",
                "feed_sources": ["alpaca_boats", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "SOXS",
                        "exchange": "ARCX",
                        "score": 32.0,
                        "last_price": 54.31,
                        "prior_close": 52.21,
                        "session_move_pct": 4.02,
                        "rvol_normalized": 0.6,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": False,
                        "pinned": True,
                        "bar_close_utc": on_bar,
                    },
                    {
                        "rank": 2,
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "SNDK",
                        "exchange": "XNAS",
                        "score": 48.0,
                        "last_price": 79.33,
                        "prior_close": 75.06,
                        "session_move_pct": 5.69,
                        "rvol_normalized": 2.75,
                        "darkpool_trf_ratio": 0.43,
                        "darkpool_trf_source": "prior_sip_trf_carryover",
                        "darkpool_block_count": 4,
                        "trf_block_ratio": 0.28,
                        "hidden_volume_ratio": 2.1,
                        "vol_buildup_ratio": 2.2,
                        "unusual_volume_buildup": True,
                        "peak_confirmed": False,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": on_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                    {
                        "rank": 3,
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "SMCI",
                        "exchange": "NASDAQ",
                        "score": 44.0,
                        "last_price": 42.50,
                        "prior_close": 44.00,
                        "session_move_pct": -3.41,
                        "rvol_normalized": 2.6,
                        "darkpool_trf_ratio": 0.39,
                        "peak_confirmed": True,
                        "side": "SELL",
                        "natr_pct": 0.014,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": on_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    },
                    {
                        "rank": 4,
                        "symbol": "CRWV",
                        "exchange": "XNYS",
                        "score": 25.0,
                        "last_price": 51.00,
                        "session_move_pct": 1.8,
                        "rvol_normalized": 2.1,
                        "darkpool_trf_ratio": 0.41,
                        "unusual_volume_buildup": True,
                        "watch_tier": "UV_DARKPOOL_BUILDUP",
                        "extreme_mover_eligible": False,
                        "extreme_mover_hold_reason": "LOW_MOVE_NOT_EXTREME",
                        "natr_pct": 0.013,
                        "bar_close_utc": on_bar,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        bundle_path=bundle_path,
        out_dir=out_dir,
        venue="IBKR",
        now_utc=on_now,
    )
    # Sequential active ticket rank (1, 2) while preserving scanner_rank (2, 3).
    assert [(t["rank"], t["scanner_rank"], t["symbol"]) for t in doc["tickets"]] == [
        (1, 2, "SNDK"),
        (2, 3, "SMCI"),
    ]
    by_sym = {t["symbol"]: t for t in doc["tickets"]}
    assert by_sym["SNDK"]["tv_symbol"] == "NASDAQ:SNDK"
    assert by_sym["SNDK"]["stop_limit_now"] is not None
    assert by_sym["SNDK"]["stop_limit_now"] < by_sym["SNDK"]["stop_now"]
    assert by_sym["SNDK"]["paper_lane_account"] == "ALPACA_PA1"
    assert by_sym["SNDK"]["darkpool_trf_source"] == "prior_sip_trf_carryover"
    assert by_sym["SNDK"]["darkpool_block_count"] == 4
    # Verified reversal peak routes SELL / PEAK_REVERSAL on IBKR overnight.
    assert by_sym["SMCI"]["side"] == "SELL"
    assert by_sym["SMCI"]["archetype"] == "PEAK_REVERSAL"
    assert by_sym["SMCI"]["reverse_short_mode"] == "DIRECT_SHORT_ETB"
    assert by_sym["SMCI"]["stop_limit_now"] > by_sym["SMCI"]["stop_now"]
    # Standby includes UV_DARKPOOL_BUILDUP symbol CRWV (NYSE:CRWV) + SOXS (AMEX:SOXS).
    standby_syms = [s["tv_symbol"] for s in doc["standby_presets"]]
    assert "AMEX:SOXS" in standby_syms and "NYSE:CRWV" in standby_syms

    # Order Preset Pack JSON + Markdown cards landed cleanly.
    presets_doc = json.loads((out_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    assert presets_doc["schema_version"] == "tier0.tv-order-presets.v1"
    assert presets_doc["semi_auto_confirmed"] is False and presets_doc["qty"] == 1
    assert set(presets_doc["session_matrix"].keys()) == {
        "tight_near_lossless",
        "baseline",
        "wide_natr_adaptive",
    }
    assert len(presets_doc["omni_presets"]) == 8
    card_kinds = {c["card_kind"] for c in presets_doc["symbol_order_cards"]}
    assert {"ACTIVE_TICKET", "PINE_STAGED", "STANDBY_REFERENCE"} <= card_kinds
    cards_md = (out_dir / "TV_ORDER_PRESET_CARDS.md").read_text(encoding="utf-8")
    assert "NASDAQ:SNDK" in cards_md and "NASDAQ:MSTR" in cards_md and "NYSE:CRWV" in cards_md

    # FINOS / OpenBB / Lightweight-Charts v5 declarative cockpit JSON (ADR-0021, zero Plotly specs).
    cockpit = json.loads((out_dir / "finos_tv_cockpit.json").read_text(encoding="utf-8"))
    assert cockpit["schema_version"] == "tier0.finos-openbb-tv-cockpit.v1"
    assert cockpit["plugin"] is None
    assert "data" not in cockpit and "layout" not in cockpit
    assert cockpit["semi_auto_confirmed"] is False and cockpit["live_execution_enabled"] is False
    lwc = cockpit["lightweight_charts_v5"]
    assert lwc["api_version"] == "5" and lwc["time_unit"] == "utc_timestamp_seconds"
    assert lwc["display_timezone"] == "America/New_York"
    sndk_marker = lwc["symbols"]["SNDK"]["markers"][0]
    assert 1_000_000_000 < sndk_marker["time"] < 10_000_000_000  # seconds, never ms!
    assert "MSTR" in lwc["symbols"]

    # The retained movers-first list still includes exchange-qualified staged symbols.
    wl = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    assert "NASDAQ:SNDK" in wl and "NYSE:CRWV" in wl and "NASDAQ:MSTR" in wl
    assert resolve_tv_exchange_symbol("TESTX", exchange="ARCX") == "AMEX:TESTX"

    # Pine scripts auto-synced + enriched compounding manifest.
    comp = json.loads((out_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert comp["ready_tickets_count"] == 2
    assert comp["standby_presets_count"] == 2
    assert comp["staged_scan_count"] == 2
    assert comp["staged_manual_count"] == 1
    assert comp["staged_presets_total"] == 3
    assert comp["duckdb_audit_rows"] == 3
    assert comp["darkpool_trf_covered_count"] == 3
    assert "tier0_pure_upstream_sota_24x5.pine" in comp["pine_shas"]
    assert set(comp["pine_shas"].keys()) == {"tier0_pure_upstream_sota_24x5.pine"}
    for pine_name, digest in comp["pine_shas"].items():
        assert (out_dir / pine_name).is_file()
        assert len(digest) == 64
    assert comp["paper_farm_lanes_summary"]["execution_status"] == "SUPERVISING"
    assert (out_dir / "tv_staged_presets.parquet").is_file()


def _render_pine_emit_alert_json(pine_src: str, subs: dict[str, str]) -> dict[str, Any]:
    """Extract emit_alert_json(...) string concatenation from Pine v6 and render to JSON."""
    m = re.search(r"emit_alert_json\([^)]*\)\s*=>.*?\(\n(.*?)\n\s*\)", pine_src, re.DOTALL)
    assert m is not None, "emit_alert_json block not found"
    body = m.group(1)
    parts: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip().rstrip("+").strip()
        if not line:
            continue
        if line == "pair_json":
            parts.append(subs.get("pair_json", ""))
            continue
        # Tokenize string literals and Pine expressions separated by `+`.
        tokens = re.findall(r'"(?:\\.|[^"\\])*"|[^+]+', line)
        for tok in tokens:
            t = tok.strip()
            if not t:
                continue
            if t.startswith('"') and t.endswith('"'):
                parts.append(json.loads(t))
            else:
                assert t in subs, f"Unmapped Pine alert expression: {t}"
                parts.append(subs[t])
    rendered = "".join(parts)
    parsed = json.loads(rendered)
    assert isinstance(parsed, dict)
    return parsed


def test_pine_v6_strategy_darkpool_regime_and_emitted_json_roundtrip() -> None:
    """Retired legacy monoliths stay deleted; pure-upstream companion + TvAlertV1 roundtrip."""
    for legacy_name in (
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
        "tier0_market_regime.pine",
        "tier0_darkpool_uv_buildup.pine",
    ):
        assert not (REPO_ROOT / "pine" / legacy_name).exists(), legacy_name
    pure_src = (
        REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
    ).read_text(encoding="utf-8")
    for tok in (
        "//@version=6",
        "tvta.relativeVolume(",
        "tvta.requestVolumeDelta(",
        "tvtr.calcRatingAll()",
        "tvrv.calcCumulativeSeries(",
        "pctime.formattedNoOfPeriods(",
        "T0_TA14_EARLY_TURN_SIG",
        "T0_TA14_VOL_DELTA",
        "alertcondition(",
    ):
        assert tok in pure_src

    # Round-trip canonical TvAlertV1 overnight payloads (indicator & strategy) through bridge.
    base_payload: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "alert_id": "a0123456789abcde",
        "symbol": "SOXS",
        "ts_utc_ms": 1795747260000,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "venue": "IBKR",
        "venue_profile": "IBKR_PAPER_4002",
        "session": "OVERNIGHT",
        "order_type": "STOP_LIMIT",
        "trigger_price": 54.31,
        "stop_price": 53.77,
        "stop_distance_pct": 0.009943,
        "limit_collar_bps": 50.0,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.012,
        "min_trailing_pct": 0.00384,
        "execution_mechanism": "SYNTHETIC_BOATS_COLLARED_LIMIT",
        "auto_reverse": True,
        "auto_reentry": True,
        "auto_reverse_policy": "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE",
        "reentry_cooldown_secs": 60,
        "strategy_id": "tier0_pure_upstream",
        "semi_auto_confirmed": False,
        "setup_archetype": "HIDDEN_VOL_ACCUM",
        "macro_regime": 1,
        "rvol": 2.85,
        "hidden_volume_ratio": 2.4,
        "vol_buildup_ratio": 2.15,
        "unusual_volume_buildup": True,
        "peak_confirmed": False,
        "is_leveraged_or_inverse": True,
        "order_preset_id": "OVERNIGHT_24X5_IBKR",
        "data_source": "tradingview_pine_v6",
    }
    for expected_kind in ("indicator", "strategy"):
        for pair_sym in ("SOXL", None):
            payload = {**base_payload, "script_kind": expected_kind}
            if pair_sym:
                payload["pair_symbol"] = pair_sym
            assert payload["script_kind"] == expected_kind
            assert payload["qty"] == 1 and payload["semi_auto_confirmed"] is False
            assert payload["min_trailing_pct"] == pytest.approx(0.00384)
            assert payload["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"
            assert payload["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
            TvAlertV1.model_validate(payload)
            staged = validate_tv_alert_payload(payload, venue="IBKR")
            assert staged["script_kind"] == expected_kind
            assert staged["order_preset_id"] == "OVERNIGHT_24X5_IBKR"
            assert staged["vol_buildup_ratio"] == pytest.approx(2.15)
            assert staged["unusual_volume_buildup"] is True
            assert staged["min_trailing_pct"] == pytest.approx(0.00384)
            assert staged["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"
            assert staged["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
            assert staged["session_order_presets"]["OVERNIGHT"][
                "min_trailing_pct"
            ] == pytest.approx(0.00384)
            if pair_sym:
                assert staged["pair_symbol"] == "SOXL"
            else:
                assert "pair_symbol" not in staged


def test_tv_console_sh_syntax_shellcheck_and_ps1_extensions(subtests: pytest.Subtests) -> None:
    ps1_src = (REPO_ROOT / "scripts" / "tv_console.ps1").read_text(encoding="utf-8")
    for fn in (
        "function Resolve-Tier0PythonMode",
        "function Invoke-Tier0Python",
        "function tv-presets",
        "function tv-handles",
        "function tv-sync-pine",
        "function tv-copy-pure-upstream",
        "function tv-ingest",
        "function tv-show",
        "function tv-confirm-paper",
    ):
        assert fn in ps1_src
    for retired_fn in (
        "function tv-stage",
        "function tv-copy-omni",
        "function tv-copy-strategy",
        "function tv-copy-regime",
        "function tv-copy-darkpool",
    ):
        assert retired_fn not in ps1_src
    assert "'--profile', 'paper'" in ps1_src
    assert "'--confirm-tv-alert'" in ps1_src
    assert "'--tv-qty'" in ps1_src
    assert "'--dry-run'" in ps1_src
    assert "--profile live" not in ps1_src and "'--profile', 'live'" not in ps1_src
    assert "| tv-confirm-paper |" in ps1_src
    sync = ps1_src.split("function tv-sync-pine {")[1].split("\n}")[0]
    assert "--sync-pine" in sync and "Invoke-Tier0Python" in sync and "Copy-Item" not in sync
    assert "$LASTEXITCODE" in sync and "throw" in sync
    assert all(
        "-ErrorAction Stop" in line for line in ps1_src.splitlines() if "Set-Clipboard" in line
    )
    assert "Copy failed" in ps1_src

    sh_path = REPO_ROOT / "scripts" / "tv_console.sh"
    sh_src = sh_path.read_text(encoding="utf-8")
    for src in (sh_src, ps1_src):
        assert "LiveIntake" not in src
        assert "--ingest-stdin" in src and "--ingest-file" in src
    assert "--stage-symbol" not in ps1_src and "--live-intake" not in ps1_src
    with subtests.test("display only"):
        assert "alert staging" not in sh_src.splitlines()[3]
    with subtests.test("staged heading"):
        md = render_tickets_markdown({"manual_staged_presets": [{"symbol": "NVDA"}]})
        assert "## Staged Scan and Manual Presets" in md and "`unknown` | `false`" in md
    assert "9223" not in sh_src
    assert "semi_auto_confirmed=false" in sh_src
    assert "http://localhost:11420/" in sh_src
    assert "http://127.0.0.1:11420/" not in sh_src
    for sh_tok in (
        "_tier0_read_clipboard()",
        "tv_ingest_clip()",
        "tv_stage()",
        "tv_handles()",
        "tv_confirm_paper()",
        "tv-confirm-paper",
        "wslpath -w",
    ):
        assert sh_tok in sh_src
    assert (
        "fnox exec --profile paper -- uv run --no-sync python -m tier0_sota.live.runner" in sh_src
    )
    assert "--confirm-tv-alert" in sh_src
    assert "--tv-qty" in sh_src
    assert "--dry-run" in sh_src
    assert "--profile live" not in sh_src
    for forbidden in ("api.alpaca.markets", "4001", "7496", "8798", "8796"):
        assert forbidden not in sh_src

    if os.name != "nt":
        bash_bin = shutil.which("bash")
        assert bash_bin is not None
        for command, reason in (
            ("tv_show NVDA BUY 140 138.25 --live-quote", "--live-quote"),
            ("tv_stage NVDA BUY --live-intake", "--live-intake was removed"),
            ("tv_ingest alert.json --live-intake", "--live-intake was removed"),
        ):
            with subtests.test(command=command):
                proc = subprocess.run(
                    [
                        bash_bin,
                        "-c",
                        'source "$1"; _tier0_python(){ echo false; }; ' + command,
                        "test",
                        str(sh_path),
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert proc.returncode == 2 and reason in proc.stderr
        subprocess.run([bash_bin, "-n", str(sh_path)], check=True, capture_output=True, text=True)
        sc_bin = shutil.which("shellcheck")
        if sc_bin is not None:
            subprocess.run([sc_bin, str(sh_path)], check=True, capture_output=True, text=True)


def test_bearish_neutral_regime_sell_never_flips_to_buy_or_hedge(tmp_path: Path) -> None:
    on_bar = "2026-11-27T03:21:00Z"
    on_now = datetime(2026, 11, 27, 3, 21, 10, tzinfo=UTC)
    movers_doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": "2026-11-27T03:21:05Z",
        "feed_sources": ["alpaca_boats"],
        "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
        "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
        "entries": [
            {
                "rank": 1,
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "SQQQ",
                "exchange": "NASDAQ",
                "score": 53.78,
                "last_price": 46.52,
                "prior_close": 48.62,
                "annual_borrow_rate": 0.0095,
                "session_move_pct": -4.32,
                "rvol_normalized": 3.55,
                "peak_confirmed": False,
                "side": "SELL",
                "natr_pct": 0.012,
                "extreme_mover_eligible": True,
                "pinned": True,
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "alpaca_paper_asset",
                "short_fee_bps": 0.0,
                "bar_close_utc": on_bar,
            },
            {
                "rank": 2,
                "symbol": "SOXL",
                "exchange": "AMEX",
                "score": 28.99,
                "last_price": 36.30,
                "prior_close": 37.09,
                "session_move_pct": -2.13,
                "rvol_normalized": 1.85,
                "unusual_volume_buildup": True,
                "peak_confirmed": False,
                "side": "SELL",
                "natr_pct": 0.014,
                "extreme_mover_eligible": False,
                "pinned": True,
                "shortable": True,
                "easy_to_borrow": True,
                "bar_close_utc": on_bar,
            },
            {
                "rank": 3,
                **MOVER_ADMISSION_EVIDENCE,
                "symbol": "SMCI",
                "exchange": "NASDAQ",
                "score": 44.0,
                "last_price": 42.50,
                "prior_close": 44.00,
                "session_move_pct": -3.41,
                "rvol_normalized": 2.6,
                "peak_confirmed": True,
                "side": "SELL",
                "natr_pct": 0.014,
                "extreme_mover_eligible": True,
                "shortable": True,
                "easy_to_borrow": True,
                "bar_close_utc": on_bar,
            },
        ],
    }
    movers_path = tmp_path / "movers_neutral_sell.json"
    movers_path.write_text(scan_json(movers_doc), encoding="utf-8")
    bundle_path = tmp_path / "bundle_neutral_sell.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-lane-preset-bundle.v1",
                "top_potential_symbols": [
                    {
                        "symbol": "SQQQ",
                        "lane_account": "ALPACA_PA3",
                        "lane_id": "L3_AVWAP_TIGHT_LOCK",
                        "entry_eligible": False,
                        "entry_hold_reason": "MACRO_REGIME_NEUTRAL",
                    },
                    {
                        "symbol": "SMCI",
                        "lane_account": "ALPACA_PA2",
                        "lane_id": "L2_STRUCTURAL_TREND",
                        "entry_eligible": True,
                        "entry_hold_reason": None,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # Alpaca overnight with bundle: SQQQ keeps honest SELL, fails closed HOLD, never stages.
    alp_dir = tmp_path / "alp_out"
    alp_doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        bundle_path=bundle_path,
        out_dir=alp_dir,
        venue="ALPACA",
        now_utc=on_now,
    )
    assert alp_doc["charter_guards"]["live_execution_enabled"] is False
    assert alp_doc["charter_guards"]["semi_auto_confirmed"] is False
    assert alp_doc["charter_guards"]["qty"] == 1
    alp_by_sym = {t["symbol"]: t for t in alp_doc["tickets"]}
    sqqq = alp_by_sym["SQQQ"]
    assert sqqq["side"] == "SELL"
    assert sqqq["stop_now"] > sqqq["live_price"]
    assert sqqq["lock_at_1r"] < sqqq["live_price"]
    assert sqqq["routing_gate"] == "HOLD (MACRO_REGIME_NEUTRAL)"
    assert sqqq["action_gate"] == "HOLD"
    assert "READY_HALF_AUTO" not in sqqq["action_gate"]
    alp_staged = json.loads((alp_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert alp_staged["presets"] == [] and alp_doc["staged_count"] == 0

    # Standby bearish SOXL also preserves honest SELL + short stop even with UV buildup.
    standby_by_sym = {s["symbol"]: s for s in alp_doc["standby_presets"]}
    assert standby_by_sym["SOXL"]["side"] == "SELL"
    assert standby_by_sym["SOXL"]["stop_now"] > standby_by_sym["SOXL"]["live_price"]
    assert standby_by_sym["SOXL"]["routing_gate"] == "MONITOR_ONLY (<EXTREME GATE)"
    assert standby_by_sym["SOXL"]["action_gate"] == "HOLD"

    # IBKR overnight without bundle: SQQQ STILL fails closed HOLD (never staged),
    # while peak_confirmed=True SMCI still routes SELL / PEAK_REVERSAL / READY_HALF_AUTO.
    ibkr_dir = tmp_path / "ibkr_out"
    ibkr_doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        bundle_path=None,
        out_dir=ibkr_dir,
        venue="IBKR",
        now_utc=on_now,
    )
    ibkr_by_sym = {t["symbol"]: t for t in ibkr_doc["tickets"]}
    assert ibkr_by_sym["SQQQ"]["side"] == "SELL"
    assert ibkr_by_sym["SQQQ"]["routing_gate"] == "HOLD (BEARISH_UNCONFIRMED_REGIME)"
    assert ibkr_by_sym["SQQQ"]["action_gate"] == "HOLD"
    assert ibkr_by_sym["SMCI"]["side"] == "SELL"
    assert ibkr_by_sym["SMCI"]["archetype"] == "PEAK_REVERSAL"
    assert ibkr_by_sym["SMCI"]["action_gate"] == "READY_HALF_AUTO"
    ibkr_staged = json.loads((ibkr_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert [p["symbol"] for p in ibkr_staged["presets"]] == ["SMCI"]
    assert all(p["qty"] == 1 and p["semi_auto_confirmed"] is False for p in ibkr_staged["presets"])

    # Crash routing still selects the inverse hedge. A conflicting scanner side blocks it.
    crash_movers = {
        **movers_doc,
        "macro_regime": {"regime": -1, "regime_label": "CRASH"},
    }
    crash_doc = build_half_auto_tickets(crash_movers, now_utc=on_now, venue="ALPACA")
    crash_by_sym = {t["symbol"]: t for t in crash_doc["tickets"]}
    assert crash_by_sym["SQQQ"]["side"] == "BUY"
    assert crash_by_sym["SQQQ"]["archetype"] == "CRASH_ALIGNMENT"
    assert crash_by_sym["SQQQ"]["routing_gate"] == "READY_HALF_AUTO_HEDGE"
    assert "CONFLICTING_EXPLICIT_SIDE" in crash_by_sym["SQQQ"]["disarm_reasons"]
    assert crash_by_sym["SQQQ"]["action_gate"] == "HOLD"
    assert crash_by_sym["SQQQ"]["suggested_qty"] == 0


def test_governed_top15_uses_iex_otc_prefixes_and_preserves_separate_manual_preset_file(
    tmp_path: Path,
) -> None:
    assert resolve_tv_exchange_symbol("IEXX", exchange="IEX") == "IEX:IEXX"
    assert resolve_tv_exchange_symbol("IEXY", exchange="IEXG") == "IEX:IEXY"
    assert resolve_tv_exchange_symbol("OTCX", exchange="OTC") == "OTC:OTCX"

    on_bar = "2026-11-27T03:21:00Z"
    on_now = datetime(2026, 11, 27, 3, 21, 10, tzinfo=UTC)
    out_dir = tmp_path / "tv_sota_pack"

    entries = [
        {
            "rank": i,
            "symbol": f"MV{i:02d}",
            "exchange": "IEX" if i == 1 else ("OTC" if i == 2 else "NASDAQ"),
            "score": 80.0 - i,
            "last_price": 50.0 + i,
            "session_move_pct": 4.0,
            "rvol_normalized": 3.0,
            "natr_pct": 0.015,
            "extreme_mover_eligible": True,
            "bar_close_utc": on_bar,
        }
        for i in range(1, 17)
    ]
    movers_path = tmp_path / "movers_16.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T03:21:05Z",
                "feed_sources": ["alpaca_boats"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )

    for manual_sym in ("RKLB", "CUSTOMZ"):
        stage_tv_alert_preset(
            _valid_alert(
                data_source="alpaca_sip",
                symbol=manual_sym,
                session="OVERNIGHT",
                order_type="STOP_LIMIT",
                trigger_price=40.0,
                stop_price=39.6,
                limit_collar_bps=50.0,
            ),
            origin=PresetOrigin.SCAN,
            now_utc=on_now,
            staged_path=out_dir / "staged_tv_presets.json",
            watchlist_path=tmp_path / "unused.json",
            venue="IBKR",
        )

    refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=out_dir, venue="ALPACA", now_utc=on_now
    )
    rows = [
        {
            "symbol": e["symbol"],
            "tv_symbol": resolve_tv_exchange_symbol(str(e["symbol"]), exchange=e["exchange"]),
            "grand_rank": e["rank"],
            "eligible": True,
        }
        for e in entries
    ]
    projection = publisher.build_sections(rows, [], disarmed=set(), source_available=True)
    assert len(projection.local[2]) == 15
    assert {"IEX:MV01", "OTC:MV02"}.issubset(projection.local[2])
    wl_text = publisher.render_watchlist(projection).decode("ascii")
    assert "MANUAL_STAGED_PRESETS" not in wl_text
    manual = json.loads((out_dir / "staged_tv_presets.json").read_bytes())
    assert {row["symbol"] for row in manual["presets"]} == {"RKLB", "CUSTOMZ"}

    # Every non-header line in .txt watchlist must remain pure TradingView ticker syntax.
    for raw_line in wl_text.splitlines():
        if raw_line.startswith("###"):
            continue
        assert re.fullmatch(r"(?:[A-Z]+:)?[A-Z0-9.-]+", raw_line), f"Polluted ticker: {raw_line!r}"


def test_metadata_propagation_carryover_notice_and_venue_order_handles_parity(
    tmp_path: Path,
) -> None:
    from tier0_sota import engine as eng

    on_bar = "2026-11-27T04:23:00Z"
    on_now = datetime(2026, 11, 27, 4, 23, 10, tzinfo=UTC)
    carry_as_of = "2026-11-25T20:55:00+00:00"
    out_dir = tmp_path / "tv_sota_pack"
    movers_path = tmp_path / "movers_meta.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T04:23:05Z",
                "feed_sources": ["alpaca_boats", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "INTC",
                        "exchange": "NASDAQ",
                        "score": 58.6,
                        "last_price": 56.95,
                        "prior_close": 55.01,
                        "session_move_pct": 3.53,
                        "rvol_normalized": 3.2,
                        "darkpool_trf_ratio": 0.5108,
                        "darkpool_trf_source": "prior_sip_trf_carryover",
                        "darkpool_trf_as_of_utc": carry_as_of,
                        "darkpool_block_count": 20,
                        "trf_block_ratio": 0.4729,
                        "unusual_volume_buildup": True,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": True,
                        "pinned": False,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "borrow_source": "alpaca_paper_asset",
                        "short_fee_bps": 0.0,
                        "bar_close_utc": on_bar,
                    },
                    {
                        "rank": 2,
                        "symbol": "TQQQ",
                        "exchange": "NASDAQ",
                        "score": 32.96,
                        "last_price": 48.54,
                        "prior_close": 46.14,
                        "session_move_pct": 5.20,
                        "rvol_normalized": 0.35,
                        "darkpool_trf_ratio": 0.3338,
                        "darkpool_trf_source": "prior_sip_trf_carryover",
                        "darkpool_trf_as_of_utc": carry_as_of,
                        "natr_pct": 0.012,
                        "extreme_mover_eligible": False,
                        "pinned": True,
                        "shortable": False,
                        "easy_to_borrow": False,
                        "borrow_source": "alpaca_paper_asset",
                        "short_fee_bps": 30.0,
                        "bar_close_utc": on_bar,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    doc = refresh_tickets_from_paths(
        movers_path=movers_path, out_dir=out_dir, venue="ALPACA", now_utc=on_now
    )
    intc = doc["tickets"][0]
    tqqq = doc["standby_presets"][0]
    assert intc["pinned"] is False
    assert intc["borrow_source"] == "alpaca_paper_asset"
    assert intc["short_fee_bps"] == pytest.approx(0.0)
    assert intc["darkpool_trf_as_of_utc"] == carry_as_of
    assert intc["darkpool_trf_age_hours"] == pytest.approx(31.5)

    assert tqqq["pinned"] is True
    assert tqqq["borrow_source"] == "alpaca_paper_asset"
    assert tqqq["short_fee_bps"] == pytest.approx(30.0)
    assert tqqq["darkpool_trf_as_of_utc"] == carry_as_of
    assert tqqq["darkpool_trf_age_hours"] == pytest.approx(31.5)

    tickets_md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    cards_md = (out_dir / "TV_ORDER_PRESET_CARDS.md").read_text(encoding="utf-8")
    for md_text in (tickets_md, cards_md):
        assert "prior_sip_trf_carryover" in md_text
        assert carry_as_of in md_text
        assert "31.5h" in md_text

    # Watchlist .txt remains strictly free of carryover annotations.
    wl_txt = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    assert "prior_sip_trf_carryover" not in wl_txt and "31.5h" not in wl_txt

    # Venue order handles parity matches engine.inspect_venue_capability verbatim.
    presets_doc = json.loads((out_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    assert presets_doc["paper_only"] is True
    assert presets_doc["semi_auto_confirmed"] is False
    assert presets_doc["live_execution_enabled"] is False
    assert presets_doc["qty"] == 1

    vh = presets_doc["venue_order_handles"]
    assert vh["source"] == "tier0_sota.engine.inspect_venue_capability"
    assert vh["paper_only"] is True and vh["live_execution_enabled"] is False
    assert vh["combined_paper_farm_max_rpm"] == 3600
    assert vh["combined_paper_farm_exit_reserve_rpm"] == 360
    assert vh["combined_paper_farm_active_entry_rpm"] == 3240

    alp_cap = eng.inspect_venue_capability("ALPACA_PAPER_200")
    ibkr_cap = eng.inspect_venue_capability("IBKR_PAPER_4002")
    pro_cap = eng.inspect_venue_capability("ALPACA_LIVE_PRO_LINE_1000")

    alp_h = vh["active_paper_handles"]["ALPACA_PAPER_200"]
    assert alp_h["max_rpm"] == alp_cap["max_rpm"] == 200
    assert alp_h["lane_count"] == 3
    assert alp_h["lane_accounts"] == ["ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"]
    assert alp_h["combined_max_rpm"] == 600
    assert alp_h["combined_exit_reserve_rpm"] == 60
    assert alp_h["paper_only"] is True and alp_h["live_execution_enabled"] is False
    assert alp_h["execution_status"] == "PAPER_ACTIVE"

    ibkr_h = vh["active_paper_handles"]["IBKR_PAPER_4002"]
    assert ibkr_h["max_rpm"] == ibkr_cap["max_rpm"] == 3000
    assert ibkr_h["exit_reserve_rpm"] == ibkr_cap["exit_reserve_rpm"] == 300
    assert ibkr_h["combined_max_rpm"] == 3000
    assert ibkr_h["paper_only"] is True and ibkr_h["live_execution_enabled"] is False
    assert ibkr_h["execution_status"] == "PAPER_ACTIVE"

    pro_h = vh["stage5_sandbox_reference_specs"]["ALPACA_LIVE_PRO_LINE_1000"]
    assert pro_h["max_rpm"] == pro_cap["max_rpm"] == 1000
    assert pro_h["max_rps"] == pro_cap["max_rps"] == 25
    assert pro_h["exit_reserve_rpm"] == pro_cap["exit_reserve_rpm"] == 100
    assert pro_h["live_execution_enabled"] is False
    assert pro_h["paper_only"] is True
    assert pro_h["allowed"] is False and pro_h["executable_now"] is False
    assert pro_h["stage5_readiness_spec_only"] is True
    assert pro_h["execution_status"] == "LIVE_REFUSED_PAPER_ONLY_SANDBOX_SPEC"

    for tok in (
        "3600 rpm",
        "ALPACA_PAPER_200",
        "IBKR_PAPER_4002",
        "ALPACA_LIVE_PRO_LINE_1000",
        "LIVE_REFUSED_PAPER_ONLY_SANDBOX_SPEC",
    ):
        assert tok in cards_md

    # Zero live broker endpoints, live ports, or CDP :9223 across all emitted text artifacts.
    for artifact in out_dir.iterdir():
        if artifact.suffix not in {".json", ".md", ".txt"}:
            continue
        blob = artifact.read_text(encoding="utf-8")
        for forbidden in ("api.alpaca.markets", ":4001", ":7496", ":8798", ":8796", "9223"):
            assert forbidden not in blob, f"Forbidden {forbidden!r} in {artifact.name}"


def test_multi_situation_setup_playbook_and_classification() -> None:
    expected_archetypes = {
        "EARLY_EP_MOMENTUM_BURST",
        "VCP_BREAKOUT",
        "VCP_COIL",
        "PEAD_DRIFT",
        "EXHAUSTION_HAMMER",
        "HIDDEN_VOL_ACCUM",
        "PARABOLIC_TOP",
        "PEAK_REVERSAL",
        "CRASH_ALIGNMENT",
        "EXTREME_REVERSAL",
    }
    assert set(MULTI_SITUATION_SETUP_PLAYBOOK) == expected_archetypes
    for arch, pb in MULTI_SITUATION_SETUP_PLAYBOOK.items():
        assert pb["archetype"] == arch
        assert pb["climax_auto_reverse"] is True
        assert pb["reentry_cooldown_secs"] == 60
        assert pb["target_paper_lane"] in {"ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"}

    assert classify_multi_situation_setup(
        {"symbol": "SOXS"}, regime_int=-1, sess_chg=4.0, rvol=2.5
    ) == ("BUY", "LONG", "CRASH_ALIGNMENT")
    assert classify_multi_situation_setup(
        {"symbol": "NVDA"}, regime_int=-1, sess_chg=-3.0, rvol=3.0
    ) == ("SELL", "SHORT", "CRASH_ALIGNMENT")
    assert classify_multi_situation_setup(
        {"symbol": "SMCI", "side": "SELL"},
        regime_int=0,
        sess_chg=-2.5,
        rvol=2.4,
        peak_confirmed=True,
    ) == ("SELL", "SHORT", "PEAK_REVERSAL")
    assert classify_multi_situation_setup(
        {"symbol": "NVDA", "earnings_catalyst": True}, regime_int=1, sess_chg=5.0, rvol=3.5
    ) == ("BUY", "LONG", "PEAD_DRIFT")
    assert classify_multi_situation_setup(
        {"symbol": "PLTR"}, regime_int=1, sess_chg=4.5, rvol=3.8
    ) == ("BUY", "LONG", "EARLY_EP_MOMENTUM_BURST")
    assert classify_multi_situation_setup(
        {"symbol": "AVGO", "vcp_breakout": True}, regime_int=1, sess_chg=1.5, rvol=2.0
    ) == ("BUY", "LONG", "VCP_BREAKOUT")
    assert classify_multi_situation_setup(
        {"symbol": "AMD", "coil_ok": True}, regime_int=1, sess_chg=0.8, rvol=1.4, natr_pct=0.012
    ) == ("BUY", "LONG", "VCP_COIL")
    assert classify_multi_situation_setup(
        {"symbol": "META", "lower_wick_ratio": 0.62}, regime_int=1, sess_chg=0.5, rvol=1.6
    ) == ("BUY", "LONG", "EXHAUSTION_HAMMER")
    assert classify_multi_situation_setup(
        {"symbol": "INTC"},
        regime_int=1,
        sess_chg=1.0,
        rvol=1.8,
        darkpool_trf_ratio=0.45,
        unusual_volume_buildup=True,
    ) == ("BUY", "LONG", "HIDDEN_VOL_ACCUM")
    assert classify_multi_situation_setup(
        {"symbol": "MSTR", "parabolic_top": True}, regime_int=0, sess_chg=1.0, rvol=1.2
    ) == ("SELL", "SHORT", "PARABOLIC_TOP")
    assert classify_multi_situation_setup(
        {"symbol": "MSTR", "parabolic_top": True}, regime_int=1, sess_chg=1.0, rvol=1.2
    ) == ("BUY", "LONG", "PARABOLIC_TOP")
    assert classify_multi_situation_setup(
        {"symbol": "TSLA"}, regime_int=1, sess_chg=1.2, rvol=1.1
    ) == ("BUY", "LONG", "EXTREME_REVERSAL")


def test_venue_profile_order_handles_1000rpm_3000rpm_and_stage5_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TIER0_VENUE_PROFILE", raising=False)
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)

    assert resolve_venue_profile("IBKR") == ("IBKR_PAPER_4002", "IBKR")
    assert resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")
    assert resolve_venue_profile("ALPACA", venue_profile="ALPACA_PAPER_1000") == (
        "ALPACA_PAPER_1000",
        "ALPACA",
    )

    # Env opt-in for ALPACA_PAPER_1000; out-of-range RPM and LIVE env vars fail closed to paper.
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    assert resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_1000", "ALPACA")
    monkeypatch.setenv("TIER0_ALPACA_RPM", "ALPACA_PAPER_1000")
    assert resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_1000", "ALPACA")
    monkeypatch.setenv("TIER0_ALPACA_RPM", "9999")
    assert resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")
    monkeypatch.setenv("TIER0_ALPACA_RPM", "200")
    monkeypatch.setenv("TIER0_VENUE_PROFILE", "ALPACA_LIVE_PRO_LINE_1000")
    assert resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")

    with pytest.raises(ValueError, match="Unsupported TV venue"):
        resolve_venue_profile("CRYPTO")
    with pytest.raises(ValueError, match="Unsupported TV venue_profile"):
        resolve_venue_profile("ALPACA", venue_profile="ALPACA_UNKNOWN")

    # Matrix specs match engine SSOT (IBKR 3000rpm, Alpaca 1000rpm & 200rpm, Stage-5 LIVE refused).
    matrix = build_venue_order_handles_matrix(
        session="OVERNIGHT", trailing_schedule="tight_near_lossless"
    )
    assert matrix["IBKR_PAPER_4002"]["max_rpm"] == 3000
    assert matrix["IBKR_PAPER_4002"]["exit_reserve_rpm"] == 300
    assert matrix["IBKR_PAPER_4002"]["entry_modify_rpm_budget"] == 2700
    assert matrix["IBKR_PAPER_4002"]["executable_now"] is True
    assert matrix["ALPACA_PAPER_1000"]["max_rpm"] == 1000
    assert matrix["ALPACA_PAPER_1000"]["max_rps"] == 25
    assert matrix["ALPACA_PAPER_1000"]["exit_reserve_rpm"] == 100
    assert matrix["ALPACA_PAPER_1000"]["entry_modify_rpm_budget"] == 900
    assert matrix["ALPACA_PAPER_1000"]["executable_now"] is True
    assert matrix["ALPACA_PAPER_1000"]["paper_only"] is True
    assert matrix["ALPACA_PAPER_1000"]["live_execution_enabled"] is False
    assert matrix["ALPACA_LIVE_PRO_LINE_1000"]["executable_now"] is False
    assert matrix["ALPACA_LIVE_PRO_LINE_1000"]["live_execution_enabled"] is False
    assert resolve_venue_order_handle("ALPACA_PAPER_1000", session="RTH")["max_rpm"] == 1000

    # Paper Farm 1000rpm combined handles reach 6,000 rpm while keeping Stage-5 LIVE refused.
    h1000 = build_venue_order_handles(alpaca_venue_profile="ALPACA_PAPER_1000")
    assert h1000["paper_only"] is True and h1000["live_execution_enabled"] is False
    assert h1000["active_alpaca_profile"] == "ALPACA_PAPER_1000"
    assert h1000["combined_paper_farm_max_rpm"] == 6000
    assert h1000["combined_paper_farm_exit_reserve_rpm"] == 600
    assert h1000["combined_paper_farm_active_entry_rpm"] == 5400
    assert h1000["active_paper_handles"]["ALPACA_PAPER_1000"]["execution_status"] == "PAPER_ACTIVE"
    assert (
        h1000["active_paper_handles"]["ALPACA_PAPER_200"]["execution_status"]
        == "PAPER_FALLBACK_200RPM"
    )
    assert (
        h1000["stage5_sandbox_reference_specs"]["ALPACA_LIVE_PRO_LINE_1000"]["execution_status"]
        == "LIVE_REFUSED_PAPER_ONLY_SANDBOX_SPEC"
    )

    presets = build_tv_order_presets(
        {
            "generated_at_et": "2026-11-25T09:35:00-05:00",
            "active_session": "RTH",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "macro_regime": {"regime": 1, "regime_label": "BULL"},
            "tickets": [],
            "standby_presets": [],
        }
    )
    assert presets["venue_profile"] == "ALPACA_PAPER_1000"
    assert presets["venue_order_handles"]["combined_paper_farm_max_rpm"] == 6000


def test_bridge_live_intake_refuses_stage5_live_venue_profile_and_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import duckdb

    from tier0_sota.tv import bridge as tv_bridge

    # Fixed RTH instant: 2026-11-25 14:35:00Z (09:35 ET, valid XNYS RTH session).
    bar_ms = int(datetime(2026, 11, 25, 14, 35, 0, tzinfo=UTC).timestamp() * 1000)
    monkeypatch.setattr(tv_bridge.time, "time_ns", lambda: (bar_ms + 5_000) * 1_000_000)

    rth_buy = _valid_alert(
        symbol="NVDA",
        ts_utc_ms=bar_ms,
        side="BUY",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        session="RTH",
        order_type="STOP_MARKET",
        trigger_price=100.0,
        stop_price=98.5,
        stop_distance_pct=0.015,
        limit_collar_bps=0.0,
        trailing_schedule="tight_near_lossless",
        natr_pct=0.012,
        data_source="tradingview_pine_v6",
    )
    staged_ok = stage_tv_alert_preset(
        dict(rth_buy, data_source="alpaca_sip"),
        origin=PresetOrigin.SCAN,
        staged_path=tmp_path / "staged_tv_presets.json",
        watchlist_path=tmp_path / "missing_wl.json",
        venue="ALPACA",
        live_intake=True,
        expected_source="alpaca_sip",
    )
    assert staged_ok["venue_profile"] == "ALPACA_PAPER_1000"
    assert staged_ok["semi_auto_confirmed"] is False and staged_ok["qty"] == 1

    # DuckDB 30-column audit table persists venue_profile and lifecycle status cleanly.
    db_path = tmp_path / "tv_half_auto_audit.duckdb"
    with duckdb.connect(str(db_path), read_only=True) as conn:
        cols = conn.execute("DESCRIBE tv_staged_presets").fetchall()
        assert len(cols) == 30
        vp_rows = conn.execute(
            "SELECT symbol, venue_profile FROM tv_staged_presets WHERE alert_id = ?",
            [staged_ok["alert_id"]],
        ).fetchall()
        assert vp_rows == [("NVDA", "ALPACA_PAPER_1000")]

    # Live intake MUST refuse Stage-5 LIVE venue profiles and cross-venue mismatches.
    for live_vp in ("ALPACA_LIVE_PRO_LINE_1000", "ALPACA_LIVE_ELITE_SMART_ROUTER"):
        with pytest.raises(ValueError, match="Refused Stage-5 LIVE venue_profile"):
            validate_tv_alert_payload(
                {**rth_buy, "venue_profile": live_vp}, venue="ALPACA", live_intake=True
            )
    with pytest.raises(ValueError, match="disagrees with routed venue"):
        validate_tv_alert_payload(
            {**rth_buy, "venue_profile": "IBKR_PAPER_4002"}, venue="ALPACA", live_intake=True
        )

    # Display preview (live_intake=False) still validates Stage-5 schema enum for read-only HUD.
    preview = validate_tv_alert_payload(
        {**rth_buy, "venue_profile": "ALPACA_LIVE_PRO_LINE_1000"}, venue="ALPACA", live_intake=False
    )
    assert preview["venue_profile"] == "ALPACA_LIVE_PRO_LINE_1000"
    assert preview["semi_auto_confirmed"] is False and preview["qty"] == 1


def test_engine_coordination_manifest_active_positions_and_1000rpm_pack_sync(
    tmp_path: Path,
) -> None:
    import duckdb

    rth_bar = "2026-11-25T15:00:00Z"
    rth_now = datetime(2026, 11, 25, 15, 0, 10, tzinfo=UTC)
    out_dir = tmp_path / "tv_sota_pack"
    out_dir.mkdir(parents=True)

    (tmp_path / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "active_session": "RTH",
                "paper_only": True,
                "live_execution_enabled": False,
                "managed_symbols": ["NVDA"],
                "streams": ["sip", "boats"],
                "active_positions": [
                    {
                        "symbol": "NVDA",
                        "account": "ALPACA_PA1",
                        "lane_id": "L1_ORB_BURST",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "side": "LONG",
                        "qty": 10.0,
                        "entry_price": 145.0,
                        "initial_stop": 142.83,
                        "active_stop": 146.10,
                        "active_session": "RTH",
                        "trailing_schedule": "tight_near_lossless",
                        "lock_tier": 2,
                        "order_mode": "STOP_MARKET",
                        "collar_bps": 0.0,
                    }
                ],
                "active_positions_count": 1,
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "tv_engine_coordination_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-engine-coordination.v1",
                "generated_at_utc": "2026-11-25T15:00:08+00:00",
                "active_session": "RTH",
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "auto_submit_enabled": False,
                "tca_calibration_ok": True,
                "any_breaker_tripped": False,
                "staged_alerts_evaluated": 1,
                "ready_for_operator_confirm_count": 1,
                "blocked_count": 0,
                "coordination_decisions": [
                    {
                        "alert_id": "1234567890abcdef",
                        "symbol": "APP",
                        "side": "LONG",
                        "qty": 1,
                        "venue_profile": "ALPACA_PAPER_1000",
                        "target_account": "ALPACA_PA2",
                        "target_lane_id": "L2_STRUCTURAL_TREND",
                        "semi_auto_confirmed": False,
                        "ready_for_operator_confirm": True,
                        "discipline_gate": "READY_FOR_OPERATOR_CONFIRM",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-25T15:00:05Z",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "macro_regime": {"regime": 1, "regime_label": "RISK_ON"},
                "entries": [
                    {
                        "rank": 1,
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "APP",
                        "exchange": "XNAS",
                        "score": 88.0,
                        "last_price": 320.0,
                        "prior_close": 300.0,
                        "session_move_pct": 6.67,
                        "rvol_normalized": 4.1,
                        "earnings_catalyst": True,
                        "darkpool_trf_ratio": 0.42,
                        "unusual_volume_buildup": True,
                        "natr_pct": 0.014,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": rth_bar,
                        "shortable": True,
                        "easy_to_borrow": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=rth_now,
    )
    assert doc["venue_profile"] == "ALPACA_PAPER_1000"
    assert doc["venue_order_handle"]["max_rpm"] == 1000
    assert doc["tickets"][0]["archetype"] == "PEAD_DRIFT"
    assert doc["tickets"][0]["venue_profile"] == "ALPACA_PAPER_1000"
    assert doc["tickets"][0]["recommended_omni_preset"] == "STOCKBEE_EP_MOMENTUM_BURST"
    assert doc["tickets"][0]["target_paper_lane"] == "ALPACA_PA2"
    assert doc["paper_farm_coordination"]["active_positions_count"] == 1
    assert doc["paper_farm_coordination"]["coordinated_presets_count"] == 1

    with duckdb.connect(str(out_dir / "tv_half_auto_audit.duckdb"), read_only=True) as conn:
        vp_row = conn.execute(
            "SELECT symbol, venue_profile FROM tv_staged_presets WHERE symbol = 'APP'"
        ).fetchone()
    assert vp_row == ("APP", "ALPACA_PAPER_1000")

    md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    assert "## Active Hosted Engine 24/5 Trailing Positions & Order-Handle Coordination" in md
    assert "`ALPACA_PAPER_1000`" in md and "`IBKR_PAPER_4002`" in md
    assert "`146.10`" in md and "`READY_FOR_OPERATOR_CONFIRM`" in md

    presets_doc = json.loads((out_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    assert presets_doc["venue_profile"] == "ALPACA_PAPER_1000"
    assert presets_doc["venue_order_handles"]["combined_paper_farm_max_rpm"] == 6000
    assert len(presets_doc["active_engine_positions"]) == 1
    assert "PEAD_DRIFT" in presets_doc["multi_situation_playbook"]

    cards_md = (out_dir / "TV_ORDER_PRESET_CARDS.md").read_text(encoding="utf-8")
    assert "## Active Hosted Engine 24/5 Trailing & Coordination Status" in cards_md
    assert "## Multi-Situation Setup Playbook" in cards_md and "`PEAD_DRIFT`" in cards_md

    cockpit = json.loads((out_dir / "finos_tv_cockpit.json").read_text(encoding="utf-8"))
    assert cockpit["venue_profile"] == "ALPACA_PAPER_1000"
    assert cockpit["summary"]["active_engine_positions_count"] == 1
    assert cockpit["summary"]["coordinated_presets_count"] == 1
    assert cockpit["openbb_rows"][0]["venue_profile"] == "ALPACA_PAPER_1000"
    assert cockpit["openbb_rows"][0]["max_rpm"] == 1000

    comp = json.loads((out_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert comp["venue_profile"] == "ALPACA_PAPER_1000"
    assert comp["active_engine_positions_count"] == 1
    assert comp["coordinated_presets_count"] == 1
    assert comp["multi_situation_setup_counts"] == {"PEAD_DRIFT": 1}
    assert comp["venue_order_handles_summary"]["ALPACA_PAPER_1000"]["max_rpm"] == 1000
    assert comp["venue_order_handles_summary"]["IBKR_PAPER_4002"]["max_rpm"] == 3000
    assert comp["artifacts"]["layout_blueprints_json"] == "tv_layout_blueprints.json"
    assert comp["artifacts"]["layout_quickstart_md"] == "TV_LAYOUT_AND_PRESET_QUICKSTART.md"

    layout_bp = json.loads((out_dir / "tv_layout_blueprints.json").read_text(encoding="utf-8"))
    assert layout_bp["schema_version"] == "tier0.tv-layout-blueprints.v1"
    assert layout_bp["zero_cdp_policy"] is True
    assert layout_bp["live_execution_enabled"] is False
    assert layout_bp["semi_auto_confirmed"] is False
    assert layout_bp["qty"] == 1
    assert len(layout_bp["tradingview_layouts"]) == 3
    assert len(layout_bp["native_tv_order_panel_presets"]) == 3
    assert layout_bp["finos_openbb_command_center"]["app_catalog_url"].endswith("/apps.json")
    assert layout_bp["finos_openbb_command_center"]["plugins"] == []
    assert layout_bp["mcp_ecosystem"]["user_official_tradingview_mcp"]["zero_cdp"] is True

    quick_md = (out_dir / "TV_LAYOUT_AND_PRESET_QUICKSTART.md").read_text(encoding="utf-8")
    assert "TradingView layout review" in quick_md
    assert "Local paper presets" in quick_md
    assert "Rule-612 SL Cap" not in quick_md
    assert "24/5 Lossless Self-Handling" not in quick_md
    assert "https://mcp.tradingview.com/mcp" in quick_md
    assert "pinescript-mcp" in quick_md
    assert "Zero CDP" in quick_md
    guide = (REPO_ROOT / "src/tier0_sota/tv/REVIEW.md").read_text(encoding="utf-8")
    assert re.search(r"(?im)^- \*\*P0 / P1\b.*\brepainting\b", guide)
    htf = guide.split("### 2.", 1)[1].split("### 3.", 1)[0]
    assert re.search(r"(?i)reject [^.\n]*`expr\[1\]`[^.\n]*`barmerge\.lookahead_off`", htf)
    for text in (quick_md, guide):
        assert "lane-tv" in text and "tv.mcp.json" in text
        assert "personal interactive client outside both repositories" in text
        assert "delete_alert" in text and "delete_watchlist" in text
        assert "remove_from_watchlist" in text
        assert "no webhook" in text.lower()
        assert "Do not launch shared profiles that include it" not in text

    tv_sh = (Path(__file__).resolve().parents[1] / "scripts" / "tv_console.sh").read_text(
        encoding="utf-8"
    )
    tv_ps = (Path(__file__).resolve().parents[1] / "scripts" / "tv_console.ps1").read_text(
        encoding="utf-8"
    )
    assert "tv_layout()" in tv_sh and "tv_mcp_status()" in tv_sh
    assert "function tv-layout" in tv_ps and "function tv-mcp-status" in tv_ps
    assert "tv_watchlist_payload()" in tv_sh and "function tv-watchlist-payload" in tv_ps


def test_watchlist_sync_payload_non_noise_engine_ssot_and_cloud_receipt(tmp_path: Path) -> None:
    from decimal import Decimal

    from tier0_sota import engine as eng

    # 1. Zero-Self-Invention: resolve_non_noise_min_trail_spec delegates directly to engine SSOT.
    for sess, expected_mech in (
        ("RTH", "NATIVE_BROKER_STOP_MARKET_RATCHET"),
        ("PRE_MARKET", "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"),
        ("AFTER_HOURS", "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"),
        ("OVERNIGHT", "SYNTHETIC_BOATS_COLLARED_LIMIT"),
    ):
        spec = resolve_non_noise_min_trail_spec(
            symbol="NVDA",
            entry_price=Decimal("140.00"),
            side="LONG",
            session=sess,
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("4"),
            archetype="EARLY_EP_MOMENTUM_BURST",
            venue_profile="ALPACA_PAPER_1000",
        )
        eng_spec = eng.compute_non_noise_min_trail_spec(
            symbol="NVDA",
            entry_price=Decimal("140.00"),
            side="LONG",
            session=sess,
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("4"),
            archetype="EARLY_EP_MOMENTUM_BURST",
            venue_profile="ALPACA_PAPER_1000",
        )
        assert spec["source"] == "tier0_sota.engine.compute_non_noise_min_trail_spec"
        assert spec["execution_mechanism"] == expected_mech
        assert spec["non_noise_min_trail_pct"] == pytest.approx(
            float(eng_spec["non_noise_min_trail_pct"])
        )
        assert spec["non_noise_min_trail_pct"] <= 0.02
        assert spec["rapid_reentry_policy"]["max_rpm"] == 1000
        assert spec["rapid_reentry_policy"]["rpm_budget_available"] == 900
        assert spec["rapid_reentry_policy"]["reentry_cooldown_secs"] == 60
        assert spec["rapid_reentry_policy"]["exit_reserve_protected"] is True

    # 2. Refresh wires cloud sync receipt, historical audit, paper adoption & watchlist payload.
    bar_utc = "2026-11-25T14:35:00Z"
    now_utc = datetime(2026, 11, 25, 14, 35, 10, tzinfo=UTC)
    manifest_dir = tmp_path / "manifests"
    out_dir = manifest_dir / "tv_sota_pack"
    out_dir.mkdir(parents=True, exist_ok=True)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-25T14:35:04Z",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "early_weights_calibration": {"prewall_cutoff": "2026-10-15", "rvol_w": 0.35},
                "discovery_summary": {"scanned": 420, "eligible": 2},
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "NVDA",
                        "exchange": "NASDAQ",
                        "score": 88.4,
                        "last_price": 145.50,
                        "session_move_pct": 4.2,
                        "rvol_normalized": 3.8,
                        "natr_pct": 0.015,
                        "potential_category": "PREMARKET_CATALYST_LEADER",
                        "calibrated_category": "PREMARKET_CATALYST_LEADER",
                        "min_trailing_pct": 0.0042,
                        "technicals": {"vwap": 144.2, "above_vwap": True},
                        "early_detection": {"calibration_wall_date": "2026-10-15"},
                        "session_order_presets": {
                            "PRE_MARKET": {"order_mode": "STOP_LIMIT"},
                            "RTH": {"order_mode": "STOP_MARKET"},
                            "AFTER_HOURS": {"order_mode": "STOP_LIMIT"},
                            "OVERNIGHT": {"order_mode": "STOP_LIMIT"},
                        },
                        "technical_alignment_score": 0.91,
                        "premarket_ignition": True,
                        "extreme_mover_eligible": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "bar_close_utc": bar_utc,
                    },
                    {
                        "rank": 2,
                        "symbol": "TQQQ",
                        "exchange": "NASDAQ",
                        "score": 61.2,
                        "last_price": 78.20,
                        "session_move_pct": 2.4,
                        "rvol_normalized": 1.6,
                        "natr_pct": 0.018,
                        "potential_category": "EXTREME_MOVER_CONTINUATION",
                        "extreme_mover_eligible": False,
                        "watch_tier": "UV_DARKPOOL_BUILDUP",
                        "unusual_volume_buildup": True,
                        "bar_close_utc": bar_utc,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "paper_only": True,
                "live_execution_enabled": False,
                "active_positions": [
                    {
                        "symbol": "NVDA",
                        "side": "LONG",
                        "lane_account": "ALPACA_PA1",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "entry_price": 144.80,
                        "active_stop": 144.95,
                        "lock_tier": "T1_BE_PLUS_FEE",
                        "adopted_external": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-mcp-sync-receipt.v1",
                "generated_at_utc": "2026-11-25T14:35:00Z",
                "zero_cdp": True,
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "post_fix_replay_status": "DEFERRED_DAILY_QUOTA_RESET",
                "cloud_watchlist": {
                    "watchlist_id": "357504680",
                    "symbols": ["NASDAQ:NVDA", "NASDAQ:TQQQ"],
                },
                "technicals_ratings": {
                    "NASDAQ:NVDA": {"rating": "STRONG_BUY", "rating_score": 0.86},
                },
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "historical_extreme_mover_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.historical-extreme-mover-calibration.v1",
                "generated_at_utc": "2026-11-25T14:00:00Z",
                "prewall_cutoff_iso": "2026-10-01",
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "provenance": {
                    "strict_fit_only": True,
                    "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
                    "postwall_columns_included": False,
                },
                "sessions": {
                    "train_start": "2026-09-01",
                    "train_end": "2026-09-25",
                    "val_start": "2026-09-26",
                    "val_end": "2026-10-01",
                },
                "prewall_benchmark": {"recall_at_top15": 0.82},
                "nvda_monday_premarket_audit": {
                    "first_detect_et": "2026-09-28T07:05:00-04:00",
                    "first_detect_px": 141.20,
                    "peak_px": 149.80,
                    "category": "PREMARKET_CATALYST_LEADER",
                },
            }
        ),
        encoding="utf-8",
    )

    doc, wl_payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_utc,
    )
    nvda = doc["tickets"][0]
    assert nvda["potential_category"] == "PREMARKET_CATALYST_LEADER"
    assert nvda["calibrated_category"] == "PREMARKET_CATALYST_LEADER"
    assert nvda["min_trailing_pct"] == pytest.approx(0.0042)
    assert nvda["technicals"]["above_vwap"] is True
    assert nvda["early_detection"]["calibration_wall_date"] == "2026-10-15"
    assert sorted(nvda["session_order_presets"]) == [
        "AFTER_HOURS",
        "OVERNIGHT",
        "PRE_MARKET",
        "RTH",
    ]
    assert nvda["technical_alignment_score"] == pytest.approx(0.91)
    assert nvda["tv_technicals_rating"] is None
    assert nvda["tv_technicals_score"] is None
    assert nvda["auto_adopted_by_engine"] is True
    assert nvda["engine_adoption_status"] == "AUTO_ADOPTED_EXTERNAL"
    assert wl_payload["schema_version"] == "tier0.tv-watchlist-sync-payload.v1"
    assert wl_payload["zero_cdp"] is True and wl_payload["paper_only"] is True
    assert wl_payload["semi_auto_confirmed"] is False
    assert wl_payload["live_execution_enabled"] is False and wl_payload["qty"] == 1
    assert "mcp_optional_user_ide_oauth_only" not in wl_payload
    assert wl_payload["mcp_live_runtime_dependency"] is False
    assert wl_payload["watchlists"]["active"]["watchlist_id"] == "357504680"
    assert wl_payload["watchlists"]["active"]["name"] == "tier0_sota_tv_movers_first_live"
    assert wl_payload["watchlists"]["alert_bound"]["watchlist_id"] is None
    assert "NASDAQ:NVDA" in wl_payload["watchlists"]["active"]["symbols"]
    assert "NASDAQ:NVDA" in wl_payload["watchlists"]["alert_bound"]["symbols"]
    assert wl_payload["category_counts"]["PREMARKET_CATALYST_LEADER"] == 1
    assert wl_payload["calibrated_category_counts"]["PREMARKET_CATALYST_LEADER"] == 1
    assert wl_payload["categorized_symbols"][0]["session_order_presets_sessions"] == [
        "AFTER_HOURS",
        "OVERNIGHT",
        "PRE_MARKET",
        "RTH",
    ]
    assert wl_payload["tv_cloud_mcp_sync"]["present"] is True
    assert wl_payload["tv_cloud_mcp_sync"]["cloud_watchlist_id"] == "357504680"
    assert "technicals_ratings_count" not in wl_payload["tv_cloud_mcp_sync"]
    assert wl_payload["calibration_metadata"]["early_weights_calibration"]["rvol_w"] == 0.35

    comp = json.loads((out_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert "watchlist_sync_payload_json" not in comp["artifacts"]
    assert "watchlist_txt" not in comp["artifacts"]
    assert "watchlists" not in wl_payload["sync_file_urls"]
    assert comp["artifacts"]["mcp_sync_receipt_json"] == "tv_mcp_sync_receipt.json"
    assert comp["historical_early_mover_audit_summary"]["present"] is True
    assert comp["historical_early_mover_audit_summary"]["nvda_peak_px"] == pytest.approx(149.80)
    assert comp["tv_cloud_mcp_sync_summary"]["present"] is True
    assert comp["tv_cloud_mcp_sync_summary"]["post_fix_replay_status"] == (
        "DEFERRED_DAILY_QUOTA_RESET"
    )

    direct = build_tv_watchlist_sync_payload(
        {**doc, "pin_symbols": ["UNRESOLVED", "TVC:VIX"]},
        movers={"full_market_top_movers": [{"symbol": "UNRESOLVED"}, {"symbol": "NVDA"}]},
        manual_staged_presets=[{"symbol": "UNRESOLVED"}, {"symbol": "TSE:SHOP"}],
    )
    for watchlist in direct["watchlists"].values():
        assert "NASDAQ:NVDA" in watchlist["symbols"]
        assert {"UNRESOLVED", "TVC:VIX", "TSE:SHOP"}.isdisjoint(watchlist["symbols"])
        assert watchlist["symbol_count"] == len(watchlist["symbols"])
    assert direct["top10_membership_symbols"] == direct["watchlists"]["active"]["symbols"][:10]


def test_phase4_24x5_non_noise_min_trail_early_mover_audit_and_cloud_mcp_sync(
    tmp_path: Path,
) -> None:
    # 1. Verify resolve_non_noise_min_trail_spec across all 4 sessions via engine SSOT.
    rth_spec = resolve_non_noise_min_trail_spec(
        symbol="NVDA",
        entry_price=Decimal("145.00"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.014"),
        archetype="EARLY_EP_MOMENTUM_BURST",
        venue_profile="ALPACA_PAPER_1000",
    )
    assert rth_spec["source"] == "tier0_sota.engine.compute_non_noise_min_trail_spec"
    assert rth_spec["execution_mechanism"] == "NATIVE_BROKER_STOP_MARKET_RATCHET"
    assert rth_spec["execution_mechanism_label"] == "RTH: STOP_MARKET 0bp Native Ratchet"
    assert rth_spec["order_type"] == "STOP_MARKET"
    assert rth_spec["collar_bps"] == pytest.approx(0.0)
    assert rth_spec["extended_hours"] is False
    assert 0.0 < rth_spec["non_noise_min_trail_pct"] <= 0.02
    assert rth_spec["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
    assert rth_spec["rapid_reentry_policy"]["reentry_cooldown_secs"] == 60
    assert rth_spec["rapid_reentry_policy"]["max_rpm"] == 1000
    assert rth_spec["rapid_reentry_policy"]["exit_reserve_protected"] is True

    pre_spec = resolve_non_noise_min_trail_spec(
        symbol="NVDA",
        entry_price=Decimal("145.00"),
        side="LONG",
        session="PRE_MARKET",
        natr_pct=Decimal("0.014"),
        archetype="EARLY_EP_MOMENTUM_BURST",
        venue_profile="ALPACA_PAPER_1000",
    )
    assert pre_spec["execution_mechanism"] == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    assert "35bp" in pre_spec["execution_mechanism_label"]
    assert pre_spec["order_type"] == "STOP_LIMIT"
    assert pre_spec["collar_bps"] == pytest.approx(35.0)
    assert pre_spec["extended_hours"] is True

    on_spec = resolve_non_noise_min_trail_spec(
        symbol="NVDA",
        entry_price=Decimal("145.00"),
        side="LONG",
        session="OVERNIGHT",
        natr_pct=Decimal("0.014"),
        archetype="EARLY_EP_MOMENTUM_BURST",
        venue_profile="IBKR_PAPER_4002",
    )
    assert on_spec["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"
    assert "50bp" in on_spec["execution_mechanism_label"]
    assert on_spec["collar_bps"] == pytest.approx(50.0)
    assert on_spec["rapid_reentry_policy"]["max_rpm"] == 3000

    # 2. Verify full Phase 4 & Phase 5 manifest propagation across all emitted tv_sota_pack files.
    manifest_dir = tmp_path / "manifests"
    out_dir = manifest_dir / "tv_sota_pack"
    out_dir.mkdir(parents=True)
    pre_bar = "2026-11-25T13:05:00Z"  # 08:05 ET (PRE_MARKET)
    pre_now = datetime(2026, 11, 25, 13, 5, 10, tzinfo=UTC)

    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-25T13:05:05Z",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 1, "regime_label": "RISK_ON"},
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "NVDA",
                        "exchange": "NASDAQ",
                        "score": 94.5,
                        "last_price": 146.20,
                        "prior_close": 140.00,
                        "session_move_pct": 4.43,
                        "rvol_normalized": 4.8,
                        "vol_buildup_ratio": 3.2,
                        "unusual_volume_buildup": True,
                        "darkpool_trf_ratio": 0.46,
                        "natr_pct": 0.015,
                        "potential_category": "PREMARKET_EARLY_IGNITION",
                        "technical_alignment_score": 91.5,
                        "early_ignition_detected": True,
                        "premarket_ignition": True,
                        "sudden_volume_surge": True,
                        "tuning_run_id": "mlflow-run-phase4-001",
                        "extreme_mover_eligible": True,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "bar_close_utc": pre_bar,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "active_session": "PRE_MARKET",
                "paper_only": True,
                "live_execution_enabled": False,
                "adopted_external_positions_count": 1,
                "synthetic_offhours_trailed_count": 1,
                "peak_reverse_armed_count": 1,
                "rapid_reentry_ready_count": 1,
                "active_positions": [
                    {
                        "symbol": "NVDA",
                        "side": "LONG",
                        "account": "ALPACA_PA1",
                        "lane_id": "L1_ORB_BURST",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "entry_price": 145.00,
                        "active_stop": 145.15,
                        "active_session": "PRE_MARKET",
                        "execution_mechanism": "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT",
                        "non_noise_min_trail_pct": 0.0052,
                        "adopted_external": True,
                        "auto_adopted_by_engine": True,
                        "fast_sell_armed": True,
                        "peak_reverse_armed": True,
                        "reentry_eligible_after_utc": "2026-11-25T13:06:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "early_mover_tuning_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.early-mover-tuning.v1",
                "generated_at_utc": "2026-11-25T13:00:00Z",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "provenance": {
                    "strict_fit_only": True,
                    "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
                    "postwall_columns_included": False,
                },
                "sessions": {
                    "train_start": "2026-09-01",
                    "train_end": "2026-09-25",
                    "val_start": "2026-09-26",
                    "val_end": "2026-10-01",
                },
                "study_name": "tier0_early_mover_compounding",
                "trials_count": 12,
                "mlflow_run_id": "mlflow-run-phase4-001",
                "validation_metrics": {
                    "recall_at_top15": 0.85,
                    "median_time_to_first_detect_mins": 14.5,
                    "mean_post_detect_mfe_capture_pct": 4.25,
                },
                "best_weights": {"w_move": 0.22, "w_rvol": 0.28, "w_premarket_ignition": 0.18},
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "historical_early_mover_audit_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.historical-early-mover-audit.v1",
                "generated_at_utc": "2026-11-25T13:01:00Z",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "provenance": {
                    "strict_fit_only": True,
                    "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
                    "postwall_columns_included": False,
                },
                "sessions": {
                    "train_start": "2026-09-01",
                    "train_end": "2026-09-25",
                    "val_start": "2026-09-26",
                    "val_end": "2026-10-01",
                },
                "mlflow_run_id": "mlflow-run-phase4-001",
                "prewall_benchmark": {
                    "recall_at_top15": 0.85,
                    "median_time_to_first_detect_mins": 14.5,
                    "mean_post_detect_mfe_capture_pct": 4.25,
                },
                "nvda_monday_premarket_audit": {
                    "symbol": "NVDA",
                    "split_tag": "insample_fit_calibration_only",
                    "first_detect_et": "2026-09-28T04:15:00-04:00",
                    "first_detect_px": 141.50,
                    "peak_px": 171.50,
                    "category": "PREMARKET_EARLY_IGNITION",
                },
                "first_detection_timeline": [
                    {
                        "symbol": "NVDA",
                        "date": "2026-09-29",
                        "first_detect_et": "09:35 ET",
                        "first_detect_px": 135.0,
                        "session_high_px": 142.0,
                        "post_detect_mfe_pct": 5.19,
                        "category": "PREMARKET_EARLY_IGNITION",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "tv_cloud_mcp_sync_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-cloud-mcp-sync.v1",
                "generated_at_utc": "2026-11-25T13:04:00Z",
                "zero_cdp": True,
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "official_tv_mcp": {
                    "status": "AUTHENTICATED_DAILY_QUOTA_EXHAUSTED",
                    "endpoint": "https://mcp.tradingview.com/mcp",
                },
                "pinescript_reference_mcp": {
                    "status": "VERIFIED_PASS",
                    "package": "pinescript-mcp==0.7.7",
                },
                "scripts": {
                    "tier0_pure_upstream_sota_24x5.pine": {
                        "status": "VERIFIED_PASS",
                        "error_count": 0,
                    },
                },
                "watchlist_sync_payload": {
                    "name": "Tier-0 SOTA 24x5 Movers & Darkpool",
                    "symbols": ["NASDAQ:NVDA", "AMEX:SOXL", "NASDAQ:TQQQ"],
                },
                "backtest_sync_queue": [
                    {"symbol": "NASDAQ:NVDA", "script": "tier0_pure_upstream_sota_24x5.pine"}
                ],
                "technicals_ratings": {
                    "NASDAQ:NVDA": {"rating": "STRONG_BUY", "rating_score": 0.91},
                },
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "starred_frontier_landscape_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.starred-frontier-landscape.v1",
                "generated_at_utc": "2026-11-25T13:04:30Z",
                "prewall_cutoff": "2026-10-15",
                "mapie": {
                    "empirical_coverage": 0.91,
                    "mean_interval_width": 0.014,
                    "ok": True,
                },
                "skchange": {"changepoints": [12, 48], "ok": True},
                "shapiq": {
                    "top_interactions": [{"features": ["rvol", "move_pct"], "score": 0.14}],
                    "ok": True,
                },
                "sqlglot": {"ok": True, "queries_checked": 4, "unsafe_blocked": 2},
                "edgartools": {"pit_safe": True, "symbols": {"NVDA": {"catalyst_score": 0.8}}},
            }
        ),
        encoding="utf-8",
    )
    # Use the field names emitted by scripts/generate_l15_audit.py.
    audit = {
        "schema_version": "tier0.l15-formal-supply-chain-audit.v1",
        "generated_at_utc": "2026-11-25T13:04:45Z",
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": hashlib.sha256(
            (REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()
        ).hexdigest(),
        "risk_kernel_sha256_match": True,
        "z3_formal_proofs": {"all_unsat": True, "proofs_count": 5},
        "crosshair": {"ok": True, "symbolic_verified": True, "counterexamples": 0},
        "inspect_ai": {"ok": True, "samples_count": 7},
        "alertmanager": {"healthy_9093": True},
        "alertmanager_9093_healthy": True,
        "skills_lock": {"parity_ok": True, "skills_count": 46, "disk_skills_count": 46},
    }
    (manifest_dir / "l15_supply_chain_and_formal_audit.json").write_text(
        json.dumps(audit), encoding="utf-8"
    )

    doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=pre_now,
    )
    nvda = doc["tickets"][0]
    assert nvda["execution_mechanism"] == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    assert "35bp" in nvda["execution_mechanism_label"]
    assert nvda["non_noise_min_trail_pct"] > 0.0
    assert nvda["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
    assert nvda["rapid_reentry_rpm"] == 1000
    assert nvda["reentry_cooldown_secs"] == 60
    assert nvda["auto_adopted_by_engine"] is True
    assert nvda["engine_adoption_status"] == "AUTO_ADOPTED_EXTERNAL"
    assert nvda["potential_category"] == "PREMARKET_EARLY_IGNITION"
    assert nvda["technical_alignment_score"] == pytest.approx(91.5)
    assert nvda["premarket_ignition"] is True
    assert nvda["sudden_volume_surge"] is True
    assert nvda["tv_technicals_rating"] is None

    presets = json.loads((out_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    card0 = presets["symbol_order_cards"][0]
    assert card0["execution_mechanism"] == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    assert card0["auto_adopted_by_engine"] is True
    assert card0["potential_category"] == "PREMARKET_EARLY_IGNITION"
    assert card0["tv_technicals_rating"] is None
    assert card0["rapid_reentry_rpm"] == 1000

    comp = json.loads((out_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert comp["lossless_24x5_summary"]["adopted_external_positions_count"] == 1
    assert comp["lossless_24x5_summary"]["synthetic_offhours_trailed_count"] == 1
    assert comp["early_mover_tuning_summary"]["present"] is True
    assert comp["early_mover_tuning_summary"]["recall_at_top15"] == pytest.approx(0.85)
    assert comp["historical_early_mover_audit_summary"]["present"] is True
    assert comp["historical_early_mover_audit_summary"]["nvda_peak_px"] == pytest.approx(171.50)
    assert comp["tv_cloud_mcp_sync_summary"]["present"] is True
    assert comp["tv_cloud_mcp_sync_summary"]["compiled_pass_count"] == 0
    assert comp["tv_cloud_mcp_sync_summary"]["cloud_watchlist_symbol_count"] is None
    assert "cloud_backtests_count" not in comp["tv_cloud_mcp_sync_summary"]
    assert comp["starred_frontier_landscape_summary"]["present"] is True
    assert comp["starred_frontier_landscape_summary"]["mapie_empirical_coverage"] == pytest.approx(
        0.91
    )
    assert comp["starred_frontier_landscape_summary"]["skchange_changepoints_count"] == 2
    assert comp["starred_frontier_landscape_summary"]["sqlglot_pit_ok"] is True
    assert comp["starred_frontier_landscape_summary"]["edgartools_pit_safe"] is True
    assert comp["l15_formal_audit_summary"]["present"] is True
    assert comp["l15_formal_audit_summary"]["z3_ok"] is True
    assert comp["l15_formal_audit_summary"]["crosshair_ok"] is True
    assert comp["l15_formal_audit_summary"]["alertmanager_healthy"] is True
    assert comp["finos_command_center_summary"]["plugins"] == []
    assert "cloud_mcp_sync_json" not in comp["artifacts"]
    assert (
        comp["artifacts"]["starred_frontier_landscape_json"]
        == "../starred_frontier_landscape_manifest.json"
    )
    assert comp["artifacts"]["l15_formal_audit_json"] == "../l15_supply_chain_and_formal_audit.json"

    layout_bp = json.loads((out_dir / "tv_layout_blueprints.json").read_text(encoding="utf-8"))
    assert layout_bp["finos_openbb_command_center"]["app_catalog_url"].endswith("/apps.json")
    assert layout_bp["finos_openbb_command_center"]["plugins"] == []
    assert layout_bp["early_mover_tuning_summary"]["present"] is True
    assert layout_bp["historical_early_mover_audit_summary"]["present"] is True
    assert layout_bp["tv_cloud_mcp_sync_summary"]["present"] is True
    assert layout_bp["starred_frontier_landscape_summary"]["present"] is True
    assert layout_bp["l15_formal_audit_summary"]["present"] is True

    quick_md = (out_dir / "TV_LAYOUT_AND_PRESET_QUICKSTART.md").read_text(encoding="utf-8")
    cards_md = (out_dir / "TV_ORDER_PRESET_CARDS.md").read_text(encoding="utf-8")
    tickets_md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    assert "85.0%" in quick_md and "0/1 verified" in quick_md
    assert "supplied receipt only" in quick_md
    assert "http://127.0.0.1:16900/widgets.json" in quick_md
    assert "Dagster Asset Lineage" in quick_md
    assert "starred_frontier_landscape_manifest.json" in quick_md
    assert "l15_supply_chain_and_formal_audit.json" in quick_md
    assert "Reported locked skills `46`" in quick_md
    assert "Alertmanager `:9093`" not in quick_md
    from tier0_sota.tv import tickets as tv

    invalid = tv._summarize_l15_formal_audit(
        audit
        | {
            "skills_lock": {"parity_ok": False, "skills_count": 46},
            "z3_formal_proofs": {"all_unsat": "false"},
            "inspect_ai": {"ok": "false"},
            "crosshair": {"ok": True, "symbolic_verified": True},
            "alertmanager_9093_healthy": "false",
        }
    )
    assert invalid["locked_skills_count"] is None
    assert invalid["crosshair_counterexamples"] is None
    assert not any(
        invalid[k] for k in ("z3_ok", "inspect_ai_ok", "crosshair_ok", "alertmanager_healthy")
    )
    partial = tv.render_tv_layout_quickstart_markdown(
        layout_bp
        | {
            "l15_formal_audit_summary": invalid,
            "venue_order_handles_summary": {
                "combined_paper_farm_max_rpm": None,
                "combined_paper_farm_exit_reserve_rpm": 0,
            },
        }
    )
    assert "Reported locked skills `unverified`" in partial and "`None` CE" not in partial
    assert "`unverified rpm`" in partial and "`0 rpm`" in partial
    assert not tv._summarize_l15_formal_audit(audit | {"schema_version": "unknown"})["present"]
    assert not tv._summarize_l15_formal_audit(audit | {"risk_kernel_sha256": "0" * 64})["present"]
    assert "PREMARKET_EARLY_IGNITION" in cards_md and "STRONG_BUY" not in cards_md
    assert "AUTO_ADOPTED_EXTERNAL" in tickets_md and "1000 rpm" in tickets_md

    for artifact in out_dir.iterdir():
        if artifact.suffix not in {".json", ".md", ".txt"}:
            continue
        blob = artifact.read_text(encoding="utf-8")
        for forbidden in ("9223", "api.alpaca.markets", ":4001", ":7496", ":8798", ":8796"):
            assert forbidden not in blob, f"Forbidden token {forbidden!r} in {artifact.name}"


def test_order_preset_cards_full_hydration_early_ignition_sorting_and_receipt_refresh(
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    """Verify zero 0.0 R-lock/stop-limit blanks, extended-hours staging, sorting & receipt sync."""
    from tier0_sota.tv.tickets import render_order_preset_cards_markdown

    manifest_dir = tmp_path / "manifests"
    out_dir = manifest_dir / "tv_sota_pack"
    out_dir.mkdir(parents=True)

    # Active PRE_MARKET instant: 2026-11-27 05:58:40 ET = 2026-11-27 10:58:40 UTC.
    pre_bar = "2026-11-27T10:58:00+00:00"
    pre_now = datetime(2026, 11, 27, 10, 58, 40, tzinfo=UTC)
    pre_bar_ms = int(datetime(2026, 11, 27, 10, 58, 0, tzinfo=UTC).timestamp() * 1000)
    on_bar_ms = int(datetime(2026, 11, 27, 4, 58, 0, tzinfo=UTC).timestamp() * 1000)
    from tier0_sota.tv.tickets import _is_session_early_ignition_candidate, _scanner_technicals

    # live/scanner.py emits bools for comparisons and numbers for prices and ratios.
    assert _scanner_technicals(
        {"technicals": {"above_vwap": 1, "vwap": False, "above_avwap": False, "atr_14": 0}}
    ) == (None, {"above_avwap": False, "atr_14": 0})

    candidate = {
        "symbol": "DRAM",
        "last_price": 37.41,
        "session_move_pct": 3.6,
        "sudden_volume_surge": True,
        "bar_close_utc": pre_bar,
    }
    score = {"technical_alignment_score": 0.91}
    tagged = {**score, "ta_rating_source": "TV_MCP"}
    for mover, bundle, allowed in (
        (score, {}, True),
        ({}, score, True),
        (tagged, {}, False),
        ({}, tagged, False),
        (tagged, score, False),
        (
            {"technicals": {"above_vwap": True}},
            {**score, "technicals": {"ta_rating_source": "TV_MCP"}},
            False,
        ),
        (
            {**score, "technicals": {"ta_rating_source": "TV_MCP"}},
            {"technicals": {"above_vwap": True}},
            False,
        ),
        (score, {"technicals": {"tv_technicals_rating": "STRONG_BUY"}}, False),
    ):
        with subtests.test(mover=mover, bundle=bundle):
            ok, _, _ = _is_session_early_ignition_candidate(
                {**candidate, **mover},
                ts_ms=int(pre_now.timestamp() * 1000),
                active_sess="PRE_MARKET",
                regime_int=0,
                vu="ALPACA",
                b_row=bundle,
                adoption_by_sym={},
            )
            assert ok is allowed

    # Seed prior-session OVERNIGHT and active-session PRE_MARKET raw PINE_STAGED alerts
    # (note: raw staged JSON intentionally omits R-lock/stop-limit/rating/lane fields).
    raw_staged = {
        "schema_version": "tier0.staged-tv-presets.v1",
        "updated_at_utc": "2026-11-27T10:46:15+00:00",
        "semi_auto_confirmed": False,
        "presets": [
            {
                "alert_id": "29f7d3087c18367f",
                "schema_version": "tier0.tv-alert.v1",
                "symbol": "SQQQ",
                "ts_utc_ms": on_bar_ms,
                "bar_confirmed": True,
                "side": "BUY",
                "qty": 1,
                "venue": "ALPACA",
                "venue_profile": "ALPACA_PAPER_1000",
                "session": "OVERNIGHT",
                "order_type": "STOP_LIMIT",
                "trigger_price": 46.59,
                "stop_price": 46.13,
                "stop_distance_pct": 0.009873,
                "limit_collar_bps": 50.0,
                "trailing_schedule": "tight_near_lossless",
                "natr_pct": 0.0016,
                "auto_reverse": True,
                "auto_reentry": True,
                "reentry_cooldown_secs": 60,
                "strategy_id": "SignalExecutionStrategy",
                "semi_auto_confirmed": False,
                "staged_at_utc": "2026-11-27T04:58:10+00:00",
                "data_source": "tradingview_pine_v6",
            },
            {
                "alert_id": "feabe4e34db95720",
                "schema_version": "tier0.tv-alert.v1",
                "symbol": "MSTR",
                "ts_utc_ms": on_bar_ms,
                "bar_confirmed": True,
                "side": "BUY",
                "qty": 1,
                "venue": "ALPACA",
                "venue_profile": "ALPACA_PAPER_1000",
                "session": "OVERNIGHT",
                "order_type": "STOP_LIMIT",
                "trigger_price": 83.99,
                "stop_price": 83.16,
                "stop_distance_pct": 0.009882,
                "limit_collar_bps": 50.0,
                "trailing_schedule": "tight_near_lossless",
                "natr_pct": 0.0024,
                "auto_reverse": True,
                "auto_reentry": True,
                "reentry_cooldown_secs": 60,
                "strategy_id": "SignalExecutionStrategy",
                "semi_auto_confirmed": False,
                "staged_at_utc": "2026-11-27T04:58:15+00:00",
                "data_source": "tradingview_pine_v6",
            },
            {
                "alert_id": "df527f1380ac1fb8",
                "schema_version": "tier0.tv-alert.v1",
                "symbol": "SOXL",
                "ts_utc_ms": pre_bar_ms,
                "bar_confirmed": True,
                "side": "BUY",
                "qty": 1,
                "venue": "ALPACA",
                "venue_profile": "ALPACA_PAPER_1000",
                "session": "PRE_MARKET",
                "order_type": "STOP_LIMIT",
                "trigger_price": 36.72,
                "stop_price": 36.27,
                "stop_distance_pct": 0.012255,
                "limit_collar_bps": 35.0,
                "trailing_schedule": "tight_near_lossless",
                "natr_pct": 0.0024,
                "auto_reverse": True,
                "auto_reentry": True,
                "reentry_cooldown_secs": 60,
                "strategy_id": "SignalExecutionStrategy",
                "semi_auto_confirmed": False,
                "staged_at_utc": "2026-11-27T10:58:10+00:00",
                "data_source": "tradingview_pine_v6",
            },
        ],
    }
    (out_dir / "staged_tv_presets.json").write_text(json.dumps(raw_staged), encoding="utf-8")

    # Seed active broker-adopted TQQQ/SQQQ positions on ALPACA_PA3.
    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "active_session": "PRE_MARKET",
                "paper_only": True,
                "live_execution_enabled": False,
                "managed_symbols": ["SQQQ", "TQQQ"],
                "active_positions": [
                    {
                        "symbol": "SQQQ",
                        "account": "ALPACA_PA3",
                        "lane_id": "L3_AVWAP_TIGHT_LOCK",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "side": "LONG",
                        "qty": 1.0,
                        "entry_price": 45.78,
                        "active_stop": 45.21,
                        "active_session": "PRE_MARKET",
                        "adopted_external": True,
                    },
                    {
                        "symbol": "TQQQ",
                        "account": "ALPACA_PA3",
                        "lane_id": "L3_AVWAP_TIGHT_LOCK",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "side": "LONG",
                        "qty": 1.0,
                        "entry_price": 48.56,
                        "active_stop": 48.83,
                        "active_session": "PRE_MARKET",
                        "adopted_external": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # Seed stale tv_mcp_sync_receipt.json + tv_cloud_mcp_sync_manifest.json with real quota error.
    verbatim_quota = "TOOL_QUOTA_EXCEEDED - You've reached your daily usage limit"
    (out_dir / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-mcp-sync-receipt.v1",
                "generated_at_utc": "2026-11-27T06:26:45+00:00",
                "zero_cdp": True,
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "post_fix_replay_status": "DEFERRED_DAILY_QUOTA_RESET",
                "unknown_mcp_data": {"ohlc": "REPLAY_MCP_CANARY"},
                "official_tv_mcp": {
                    "status": "AUTHENTICATED_DAILY_QUOTA_EXHAUSTED",
                    "verbatim_error": verbatim_quota,
                    "technicals": {"symbol": "REPLAY_MCP_CANARY"},
                },
                "pinescript_reference_mcp": {"status": "VERIFIED_PASS"},
                "pine_cloud_validations": {
                    "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine": {
                        "script_id": "USER;real_existing_id",
                        "sha256": hashlib.sha256(b"previous cloud source").hexdigest(),
                        "ok": True,
                        "status": "PASS",
                        "error_count": 0,
                        "ratings": ["REPLAY_MCP_CANARY"],
                    }
                },
                "technicals_ratings": {
                    "BATS:DRAM": {"rating": "STRONG_BUY", "rating_score": 0.88},
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "tv_cloud_mcp_sync_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-cloud-mcp-sync.v1",
                "generated_at_utc": "2026-11-27T06:17:04+00:00",
                "cloud_watchlist": {"symbols": ["NASDAQ:CLOUD_MCP_CANARY"]},
                "watchlist_sync_payload": {"symbols": ["NASDAQ:CLOUD_MCP_CANARY"]},
                "backtest_sync_queue": {"indicator_runs": [{"close": "CLOUD_MCP_CANARY"}]},
                "deferred_post_fix_replay_queue": [{"symbol": "CLOUD_MCP_CANARY"}],
                "pinescript_reference_mcp": {
                    "package": "pinescript-mcp==0.7.7",
                    "status": "VERIFIED_PASS",
                    "valid_count": 48,
                    "validated_functions_count": 48,
                    "invalid_count": 0,
                    "technicals": {"price": "CLOUD_MCP_CANARY"},
                },
            }
        ),
        encoding="utf-8",
    )

    # Extended-hours movers: ALL have extreme_mover_eligible=False (honest!), with causal ignition,
    # active broker adoption, and liquid >= $10 setup signals (plus a sub-$10 ticker excluded).
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T10:58:35+00:00",
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        "rank": 1,
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "DRAM",
                        "exchange": "BATS",
                        "score": 54.05,
                        "last_price": 37.41,
                        "prior_close": 36.11,
                        "session_move_pct": 3.60,
                        "rvol_normalized": 0.72,
                        "vol_buildup_ratio": 2.38,
                        "unusual_volume_buildup": True,
                        "hidden_volume_ratio": 1.924,
                        "darkpool_trf_ratio": 0.0447,
                        "watch_tier": "PREMARKET_IGNITION",
                        "potential_category": "PREMARKET_EARLY_IGNITION",
                        "technical_alignment_score": 65.66,
                        "premarket_ignition": True,
                        "early_ignition_detected": True,
                        "sudden_volume_surge": True,
                        "technicals": {
                            "above_vwap": True,
                            "technicals_ratings": {"close": "NESTED_MCP_CANARY"},
                        },
                        "natr_pct": 0.001,
                        "extreme_mover_eligible": False,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "bar_close_utc": pre_bar,
                    },
                    {
                        "rank": 2,
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "TQQQ",
                        "exchange": "NASDAQ",
                        "score": 48.0,
                        "last_price": 48.80,
                        "prior_close": 49.14,
                        "session_move_pct": -0.69,
                        "rvol_normalized": 0.17,
                        "unusual_volume_buildup": True,
                        "darkpool_trf_ratio": 0.4861,
                        "watch_tier": "PINNED_STANDBY",
                        "potential_category": "SUDDEN_VOLUME_SURGE",
                        "technical_alignment_score": 51.42,
                        "sudden_volume_surge": True,
                        "pinned": True,
                        "technicals": {"above_vwap": True},
                        "natr_pct": 0.001,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": pre_bar,
                    },
                    {
                        "rank": 3,
                        **MOVER_ADMISSION_EVIDENCE,
                        "symbol": "NVDL",
                        "exchange": "NASDAQ",
                        "score": 45.2,
                        "last_price": 14.71,
                        "prior_close": 14.50,
                        "session_move_pct": 1.45,
                        "rvol_normalized": 0.18,
                        "unusual_volume_buildup": True,
                        "darkpool_trf_ratio": 0.3117,
                        "watch_tier": "PINNED_STANDBY",
                        "potential_category": "SUDDEN_VOLUME_SURGE",
                        "technical_alignment_score": 66.27,
                        "early_ignition_detected": True,
                        "sudden_volume_surge": True,
                        "technicals": {"above_vwap": True},
                        "natr_pct": 0.0014,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": pre_bar,
                    },
                    {
                        "rank": 4,
                        "symbol": "PENNY",
                        "exchange": "NASDAQ",
                        "score": 40.0,
                        "last_price": 4.25,
                        "session_move_pct": 5.0,
                        "rvol_normalized": 1.1,
                        "premarket_ignition": True,
                        "early_ignition_detected": True,
                        "technical_alignment_score": 70.0,
                        "natr_pct": 0.015,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": pre_bar,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    doc = refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=pre_now,
    )

    # 1. Strict extreme flag remains 100% honest (False); early-ignition presets are staged cleanly.
    assert doc["active_session"] == "PRE_MARKET"
    assert doc["extreme_mover_confirmed_count"] == 0
    assert doc["session_early_ignition_count"] == 3  # Only observed bars, not adopted cost basis
    assert doc["schema_validated_count"] == len(doc["tickets"]) > 0
    assert doc["charter_guards"]["qty"] == 1
    assert doc["charter_guards"]["semi_auto_confirmed"] is False
    assert doc["charter_guards"]["live_execution_enabled"] is False
    ticket_syms = {t["symbol"] for t in doc["tickets"]}
    assert ticket_syms == {"DRAM", "TQQQ", "NVDL"}
    assert "PENNY" not in ticket_syms  # < $10 liquidity floor enforced
    for t in doc["tickets"]:
        assert t["extreme_mover_eligible"] is False
        assert t["preset_tier"] == "SESSION_EARLY_IGNITION_PRESET"
        assert t["action_gate"] == "SESSION_EARLY_IGNITION_PRESET"
        assert t["order_type_now"] == "STOP_LIMIT"
        assert t["collar_now_bps"] == 35

    # 2. staged_scan_presets.json is non-empty and every preset passes strict TvAlertV1.
    staged_scan = json.loads((out_dir / "staged_scan_presets.json").read_text(encoding="utf-8"))
    assert staged_scan["semi_auto_confirmed"] is False
    assert staged_scan["extreme_mover_confirmed_count"] == 0
    assert staged_scan["session_early_ignition_count"] == len(staged_scan["presets"]) >= 3
    for p in staged_scan["presets"]:
        assert p["qty"] == 1 and p["semi_auto_confirmed"] is False
        TvAlertV1.model_validate(p)

    # 3. Direct build_tv_order_presets on BOTH active PRE_MARKET and prior OVERNIGHT PINE_STAGED
    # cards guarantees ZERO 0.0 R-lock/stop-limit blanks, explicit evidence gaps & clean sorting.
    presets_doc = build_tv_order_presets(
        doc,
        manual_staged_presets=raw_staged["presets"],
        paper_coordination=doc["paper_farm_coordination"],
        tv_cloud_sync={"technicals_ratings": {"BATS:DRAM": {"rating": "STRONG_SELL"}}},
        movers_entries=json.loads(movers_path.read_text(encoding="utf-8"))["entries"],
    )
    cards = presets_doc["symbol_order_cards"]
    assert len(cards) >= 6
    assert presets_doc["qty"] == 1
    assert presets_doc["semi_auto_confirmed"] is False
    assert presets_doc["live_execution_enabled"] is False

    # Active-session (PRE_MARKET) cards must all precede prior-session (OVERNIGHT) staged cards.
    sessions_order = [c["session"] for c in cards]
    first_overnight_idx = sessions_order.index("OVERNIGHT")
    assert all(s == "PRE_MARKET" for s in sessions_order[:first_overnight_idx])
    assert all(s == "OVERNIGHT" for s in sessions_order[first_overnight_idx:])

    for c in cards:
        assert c["qty"] == 1
        assert c["semi_auto_confirmed"] is False
        assert c["live_execution_enabled"] is False
        assert c["entry_ref_price"] > 0.0
        assert c["entry_limit_price"] > 0.0
        assert c["stop_trigger_price"] > 0.0
        assert c["stop_limit_price"] > 0.0
        assert c["be_plus_fee_floor"] > 0.0
        assert c["lock_at_1r"] > 0.0
        assert c["lock_at_2r"] > 0.0
        assert c["lock_at_3r"] > 0.0
        assert c["fast_sell_rev_trigger"] > 0.0
        assert c["non_noise_min_trail_pct"] > 0.0
        assert c["peak_climax_reverse_trigger_pct"] > 0.0
        assert c["tv_technicals_rating"] is None
        assert c["tv_technicals_score"] is None
        assert c["ta_rating_source"] is None
        assert c["lane_account"] and c["paper_lane_account"] == c["lane_account"]
        assert c["lane_id"] and c["paper_lane_id"] == c["lane_id"]
        if c["side"] == "BUY":
            assert (
                c["stop_limit_price"]
                <= c["stop_trigger_price"]
                < c["entry_ref_price"]
                < c["be_plus_fee_floor"]
                <= c["lock_at_1r"]
                < c["lock_at_2r"]
                < c["lock_at_3r"]
            )

    dram_card = next(c for c in cards if c["symbol"] == "DRAM")
    assert dram_card["technical_alignment_score"] == pytest.approx(65.66)
    assert dram_card["tv_technicals_rating"] is None
    mstr_card = next(c for c in cards if c["symbol"] == "MSTR")
    assert mstr_card["card_kind"] == "PINE_STAGED"
    assert mstr_card["technical_alignment_score"] is None
    assert mstr_card["stop_limit_price"] < mstr_card["stop_trigger_price"]

    # 4. Preserve scenario coverage without inventing alerts, routed orders or market data.
    tickets_md = (out_dir / "LIVE_HALF_AUTO_ORDER_TICKETS.md").read_text(encoding="utf-8")
    assert "No extreme movers" not in tickets_md
    assert "SESSION_EARLY_IGNITION_PRESET" in tickets_md
    assert f"`{doc['schema_validated_count']}/{len(doc['tickets'])}`" in tickets_md

    cards_md = (out_dir / "TV_ORDER_PRESET_CARDS.md").read_text(encoding="utf-8")
    assert "## Session eligibility for paper review" in cards_md
    assert "https://www.tradingview.com/mcp/docs/" in cards_md
    assert "https://docs.alpaca.markets/us/docs/orders-at-alpaca" in cards_md
    assert "extended-hours limit orders" in cards_md
    assert "`day` or `gtc`" in cards_md
    assert "order_eligible=false" in cards_md
    for omni_id in (
        "AUTO_REGIME_ADAPTIVE",
        "LOSSLESS_TIGHT_SCALP",
        "CRASH_DEFENSIVE_INVERSE",
        "MINERVINI_VCP_BREAKOUT",
        "STOCKBEE_EP_MOMENTUM_BURST",
        "STOCKBEE_EXHAUSTION_HAMMER",
        "PARABOLIC_EXHAUSTION_SHORT",
        "OVERNIGHT_24X5_IBKR",
    ):
        assert omni_id in cards_md
    for rendered in (cards_md, render_order_preset_cards_markdown({})):
        assert "1-Click" not in rendered
        assert "Copy-Paste" not in rendered
        assert "tier0.tv-alert.v1" not in rendered
        assert "bar_confirmed" not in rendered
    empty_review = render_order_preset_cards_markdown({})
    assert "NVDA" not in empty_review
    assert "SOXS" not in empty_review
    assert "100.00" not in empty_review

    # 5. tv_mcp_sync_receipt.json refreshes timestamp & local parity without fabricating cloud IDs.
    receipt = json.loads((out_dir / "tv_mcp_sync_receipt.json").read_text(encoding="utf-8"))
    assert receipt["generated_at_utc"] == pre_now.isoformat()
    assert "technicals_ratings" not in receipt
    for generated in out_dir.rglob("*"):
        if generated.is_file() and generated.name != "tv_cloud_mcp_sync_manifest.json":
            with subtests.test(file=generated.name):
                assert b"_MCP_CANARY" not in generated.read_bytes()
    assert "watchlist_sync_payload" not in receipt
    assert "backtest_sync_queue" not in receipt
    assert "deferred_post_fix_replay_queue" not in receipt
    assert "STRONG_BUY" not in cards_md
    assert "STRONG_SELL" not in cards_md
    assert receipt["official_tv_mcp"]["authenticated"] is False
    assert "status" not in receipt["official_tv_mcp"]
    assert receipt["official_tv_mcp"]["verbatim_error"] == "TOOL_QUOTA_EXCEEDED"
    omni = receipt["pine_cloud_validations"][
        "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine"
    ]
    assert "script_id" not in omni
    assert omni["sha256"] == hashlib.sha256(b"previous cloud source").hexdigest()
    assert (
        omni["local_sha256"]
        == hashlib.sha256(
            (REPO_ROOT / "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine").read_bytes()
        ).hexdigest()
    )
    assert omni["sha256_matches_cloud"] is False
    from tier0_sota.tv.tickets import _summarize_tv_cloud_mcp_sync

    for match, status, count in (
        (False, "PASS", 0),
        (None, "PASS", 0),
        (True, "FAILED", 0),
        (True, "PASS", 0),
    ):
        validation = dict(omni, status=status, ok=True, sha256_matches_cloud=match)
        if match:
            validation["sha256"] = validation["local_sha256"]
        if match is None:
            del validation["sha256_matches_cloud"]
        summary = _summarize_tv_cloud_mcp_sync(
            {
                "official_tv_mcp": {"authenticated": True},
                "pine_cloud_validations": {"script.pine": validation},
            }
        )
        assert summary["compiled_pass_count"] == count
        assert summary["official_tv_mcp_status"] is None
    assert receipt["local_mcp_parity"]["pinescript_mcp"]["valid_functions"] == 48
    assert receipt["local_mcp_parity"]["nautilus_engine"]["tools_count"] == 11
    assert receipt["live_pack_counts"]["session_early_ignition_count"] >= 3
    assert receipt["live_pack_counts"]["staged_scan_count"] >= 3
    assert receipt["paper_only"] is True
    assert receipt["semi_auto_confirmed"] is False
    assert receipt["live_execution_enabled"] is False
    assert receipt["quota_deferred"] is True
    assert receipt["primary_signout_proof_cockpit"] == {
        "finos_workspace": "http://127.0.0.1:11420",
        "openbb_backend": "http://127.0.0.1:16900",
        "chart_engine": "tradingview/lightweight-charts@5",
        "tv_role": "secondary_overlay_and_screener_alerts",
    }
    delta = receipt["watchlist_delta"]
    assert delta["desired_count"] >= 3
    assert delta["cloud_synced_count"] is None
    assert isinstance(delta["pending_append_symbols"], list)
    assert delta["pending_append_symbols"] == []
    assert delta["pending_append_symbols_count"] is None


def _check_dashboard_watchlist_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tier0_sota.openbb_backend import build_native_dashboard_manifest as dashboard
    from tier0_sota.tv.tickets import build_tv_upstream_sota_convergence_manifest

    pack = tmp_path / "tv_sota_pack"
    complete_pack(pack)
    monkeypatch.setattr(dashboard, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "TEARSHEETS_DIR", tmp_path / "absent")
    monkeypatch.setattr(dashboard, "_http_probe", lambda *a, **kw: (503, "DOWN", b""))
    for name in ("_probe_grafana", "_probe_mlflow", "_probe_optuna"):
        monkeypatch.setattr(dashboard, name, lambda: (503, "DOWN", 0, 0))
    monkeypatch.setattr(dashboard, "_probe_dagster", lambda: (503, "DOWN", 0))
    comp = build_tv_compounding_manifest({}, tv_cloud_sync={"display_only": True})
    assert comp["tv_cloud_mcp_sync_summary"]["cloud_watchlist_symbol_count"] is None
    (pack / "tv_compounding_manifest.json").write_text(json.dumps(comp))
    surface = dashboard.build_manifest(openbb_widgets_count=1)["surfaces"][-1]
    assert surface["reason"] == "MISSING_WATCHLIST_COUNT"
    for count in (3, 0):
        convergence = build_tv_upstream_sota_convergence_manifest(
            {}, watchlist_payload={"watchlists": {"active": {"symbol_count": count}}}
        )
        (pack / "tv_upstream_sota_convergence_manifest.json").write_text(json.dumps(convergence))
        surface = dashboard.build_manifest(openbb_widgets_count=1)["surfaces"][-1]
        assert surface["reason"] is None
        assert surface["status"] == "UNKNOWN"
        assert surface["counts_summary"] == f"local watchlist symbols={count}"
    comp["tv_cloud_mcp_sync_summary"]["cloud_watchlist_symbol_count"] = 7
    (pack / "tv_compounding_manifest.json").write_text(json.dumps(comp))
    surface = dashboard.build_manifest(openbb_widgets_count=1)["surfaces"][-1]
    assert surface["counts_summary"] == "cloud watchlist symbols=7"


def _check_pine_refresh_replaces_prior_count(tmp_path: Path) -> None:
    from tier0_sota.tv import tickets

    shas = tickets.sync_pine_scripts_to_pack(tmp_path)
    for count in (48, 49, 49):
        evidence = {"ok": True, "valid_count": count, "invalid_count": 0}
        (tmp_path / "tv_cloud_mcp_sync_manifest.json").write_text(
            json.dumps({"pinescript_reference_mcp": evidence})
        )
        receipt = tickets.refresh_tv_mcp_sync_receipt(
            out_dir=tmp_path,
            manifest_dir=tmp_path,
            doc={},
            order_presets={},
            watchlist_payload={},
            pine_shas=shas,
        )
        assert receipt["local_mcp_parity"]["pinescript_mcp"]["status"] == "VERIFIED_PASS"
        assert receipt["pinescript_reference_mcp"]["valid_count"] == count
        assert receipt["pinescript_reference_mcp"]["ok"] is True


def _check_token_expiry_in_openbb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tier0_sota.openbb_backend import main

    pack = tmp_path / "tv_sota_pack"
    pack.mkdir(parents=True)
    (pack / "tv_cloud_mcp_sync_manifest.json").write_text(
        json.dumps({"official_tv_mcp": {"authenticated": False, "status": "TOKEN_EXPIRED"}})
    )
    movers = tmp_path / "movers.json"
    now = datetime.now(UTC)
    movers.write_text(scan_json({"generated_at_utc": now.isoformat(), "entries": []}))
    refresh_tickets_from_paths(movers_path=movers, out_dir=pack, now_utc=now)
    monkeypatch.setattr(main, "TV_PACK_DIR", pack)
    monkeypatch.setattr(main, "MANIFEST_DIR", tmp_path)
    monkeypatch.setattr(main, "LIVE_MANIFEST_DIR", tmp_path)
    rows = {row["component"]: row for row in main.tv_ecosystem_convergence()}
    assert rows["OFFICIAL_TV_MCP"]["status"] == "TOKEN_EXPIRED"
    receipt = json.loads((pack / "tv_mcp_sync_receipt.json").read_bytes())
    assert receipt["official_tv_mcp"] == {"authenticated": False, "status": "TOKEN_EXPIRED"}
    comp = json.loads((pack / "tv_compounding_manifest.json").read_bytes())
    assert comp["tv_cloud_mcp_sync_summary"]["official_tv_mcp_status"] == "TOKEN_EXPIRED"


def test_tv_mcp_sync_receipt_quota_and_cboe_bats_delta(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    """Quota errors stay visible. The local pack never derives actions from cloud symbols."""
    from tier0_sota.tv.tickets import EXCHANGE_PREFIX_ALIASES, refresh_tv_mcp_sync_receipt

    with subtests.test("local and cloud watchlist counts"), pytest.MonkeyPatch.context() as patch:
        _check_dashboard_watchlist_counts(tmp_path / "dashboard", patch)
    with subtests.test("expired login in OpenBB"), pytest.MonkeyPatch.context() as patch:
        _check_token_expiry_in_openbb(tmp_path / "expired", patch)
    with subtests.test("a refresh supersedes its own earlier Pine count"):
        _check_pine_refresh_replaces_prior_count(tmp_path / "catalog")

    out_dir = tmp_path / "pack"
    manifest_dir = tmp_path / "manifests"
    out_dir.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)
    (out_dir / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "official_tv_mcp": {
                    "status": "SYNCED",
                    "verbatim_error": "TOOL_QUOTA_EXCEEDED: daily limit reached",
                },
                "cloud_watchlist": {
                    "watchlist_id": "357504680",
                    "status": "SYNCED_LIVE_VERIFIED",
                    "append_error_code": "TOOL_QUOTA_EXCEEDED",
                    "symbols": ["NASDAQ:NVDA", "CBOE:DRAM"],
                },
            }
        ),
        encoding="utf-8",
    )
    from tier0_sota.tv.tickets import sync_pine_scripts_to_pack

    synced_shas = sync_pine_scripts_to_pack(out_dir, write=True)
    assert len(synced_shas) == 1
    refreshed = refresh_tv_mcp_sync_receipt(
        out_dir=out_dir,
        manifest_dir=manifest_dir,
        doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
        order_presets={"symbol_order_cards": []},
        watchlist_payload={
            "watchlists": {
                "active": {
                    "symbols": ["NASDAQ:NVDA", "BATS:DRAM", "NASDAQ:TSLA"],
                    "symbol_count": 3,
                },
                "alert_bound": {"symbol_count": 1},
            }
        },
        pine_shas=synced_shas,
        now_utc=datetime(2026, 11, 30, 15, 0, tzinfo=UTC),
    )
    expected_quota_status = "AUTHENTICATED_READ_VERIFIED_APPEND_QUOTA_EXCEEDED"
    assert refreshed["quota_deferred"] is True
    assert refreshed["official_tv_mcp"]["authenticated"] is False
    assert "status" not in refreshed["official_tv_mcp"]
    assert refreshed["cloud_watchlist"] == {"watchlist_id": "357504680", "quota_deferred": True}
    assert refreshed["watchlist_delta"]["cloud_synced_count"] is None
    assert refreshed["watchlist_delta"]["pending_append_symbols"] == []
    assert refreshed["watchlist_delta"]["desired_count"] == 3
    assert refreshed["watchlist_delta"]["pending_append_symbols_count"] is None
    assert "symbols" not in refreshed["cloud_watchlist"]
    for wanted, pending in ((0, 0), (3, None)):
        with subtests.test(local_symbol_count=wanted):
            delta = refresh_tv_mcp_sync_receipt(
                out_dir=out_dir,
                manifest_dir=manifest_dir,
                doc={},
                order_presets={},
                watchlist_payload={"watchlists": {"active": {"symbol_count": wanted}}},
                pine_shas=synced_shas,
                write=False,
            )["watchlist_delta"]
            assert delta["desired_count"] == wanted
            assert delta["cloud_synced_count"] is None
            assert delta["pending_append_symbols_count"] == pending
            assert delta["pending_append_symbols"] == []
    assert EXCHANGE_PREFIX_ALIASES["BATS"] == "BATS"
    from tier0_sota.tv import tickets

    for value in (
        "https://www.tradingview.com/watchlists/357054653/",
        "id=357054653",
        "0357054653",
        "357054653.0",
        Decimal("357054653.0"),
        {357054653},
    ):
        with subtests.test(value=value), pytest.raises(ValueError, match="alias"):
            tickets._reject_retired_watchlists({"cloud_watchlists": [{"alias": value}]})
    with subtests.test("harmless amounts"):
        tickets._reject_retired_watchlists(
            {"dollar_vol": 357054653, "note": "357054653", "retired_watchlist_ids": ["357054653"]}
        )

    # Evidence belongs to one observation. Never combine counts and success across files.
    valid = {"ok": True, "valid_count": 2, "invalid_count": 0, "package": "pinescript-mcp==0.7.7"}
    for receipt, cloud, expected in (
        (valid, None, "VERIFIED_PASS"),
        (None, valid, "VERIFIED_PASS"),
        (valid, valid, "VERIFIED_PASS"),
        ({**valid, "validated_functions": []}, None, "FAILED"),
        (None, {**valid, "validated_functions": ["MCP_CANARY"]}, "FAILED"),
        ({"ok": True}, {**valid, "ok": False}, "FAILED"),
        ({"ok": True}, {"valid_count": 2, "invalid_count": 0}, "UNVERIFIED"),
        (valid, {**valid, "valid_count": 1}, "FAILED"),
        ({**valid, "status": "MCP_CANARY"}, None, "FAILED"),
        ({**valid, "package": "MCP_CANARY"}, None, "FAILED"),
        ({**valid, "status": False}, None, "FAILED"),
        ({**valid, "status": []}, None, "FAILED"),
        ({**valid, "status": None}, None, "FAILED"),
        ({**valid, "valid_count": "9" * 5000}, None, "FAILED"),
        ({**valid, "validated_functions": "MCP_CANARY"}, None, "FAILED"),
        ({"ok": True, "valid_count": 2}, None, "UNVERIFIED"),
        ({"ok": True, "valid_count": 2, "invalid_count": None}, None, "UNVERIFIED"),
    ):
        with subtests.test(receipt=receipt, cloud=cloud):
            for filename, evidence in (
                ("tv_mcp_sync_receipt.json", receipt),
                ("tv_cloud_mcp_sync_manifest.json", cloud),
            ):
                record = {"pinescript_reference_mcp": evidence} if evidence is not None else {}
                (out_dir / filename).write_text(json.dumps(record), encoding="utf-8")
            checked = refresh_tv_mcp_sync_receipt(
                out_dir=out_dir,
                manifest_dir=manifest_dir,
                doc={},
                order_presets={},
                watchlist_payload={},
                pine_shas=synced_shas,
                write=False,
            )
            assert "MCP_CANARY" not in json.dumps(checked)
            assert checked["local_mcp_parity"]["pinescript_mcp"]["status"] == expected
            assert "validated_functions" not in checked.get("pinescript_reference_mcp", {})
            assert (checked.get("pinescript_reference_mcp", {}).get("ok") is True) == (
                expected == "VERIFIED_PASS"
            )

    bad_label = {"status": "MCP_CANARY", "environment": "MCP_CANARY"}
    summary = tickets._summarize_tv_cloud_mcp_sync(
        {
            "schema_version": "MCP_CANARY",
            "generated_at_utc": "MCP_CANARY",
            "post_fix_replay_status": "MCP_CANARY",
            "pinescript_reference_mcp": bad_label,
            "watchlist_name": "MCP_CANARY",
            "watchlist_symbols": ["MCP_CANARY"],
        }
    )
    assert "MCP_CANARY" not in json.dumps(summary)
    assert summary["cloud_watchlist_symbol_count"] is None
    assert summary["pinescript_reference_mcp_status"] == "FAILED"
    for invalid_ref in ("corrupt", False, []):
        with subtests.test(invalid_ref=invalid_ref):
            malformed = {"pinescript_reference_mcp": invalid_ref}
            reported = tickets._summarize_tv_cloud_mcp_sync(malformed)
            assert reported["pinescript_reference_mcp_status"] == "FAILED"
            convergence = tickets.build_tv_upstream_sota_convergence_manifest(
                {}, tv_cloud_sync=malformed, pine_shas=synced_shas
            )
            assert (
                convergence["mcp_parity"]["local_mcp_parity"]["pinescript_mcp"]["status"]
                == "FAILED"
            )
    assert summary["live_execution_enabled"] is None
    assert summary["paper_only"] is None
    local = tickets._detect_local_mcp_parity(
        bad_label, nautilus_smoke=bad_label, edgartools_receipt=bad_label
    )
    assert "MCP_CANARY" not in json.dumps(local)

    now = datetime.now(UTC)
    ((name, digest),) = synced_shas.items()
    passed = {
        "status": "PASS",
        "sha256": digest,
        "local_sha256": digest,
        "sha256_matches_cloud": True,
        "runtime_verified_today": True,
        "verified_at_utc": now.isoformat(),
    }
    ok = {
        "endpoint": "https://mcp.tradingview.com/mcp",
        "authenticated": True,
        "status": "OK",
        "checked_at_utc": "2026-12-09T15:00:00Z",
    }
    baseline = {
        "official_tv_mcp": ok,
        "pine_cloud_validations": {name: passed},
        "nautilus_mcp_smoke_receipt": {
            "ok": True,
            "tools_count": 11,
            "environment": "SANDBOX",
            "live_execution_enabled": False,
        },
        "edgartools_smoke_receipt": {"ok": True, "pit_safe": True},
        "pine_destination_parity_ok": True,
    }
    assert tickets._summarize_tv_cloud_mcp_sync(baseline)["compiled_pass_count"] == 1
    valid = tickets.build_tv_upstream_sota_convergence_manifest(
        {}, tv_cloud_sync=baseline, pine_shas=synced_shas
    )
    attested = valid["official_tradingview_upstreams"]["tradingview_official_mcp"]
    for component in ("nautilus_engine", "edgartools"):
        assert valid["mcp_parity"]["local_mcp_parity"][component]["status"] != "VERIFIED_PASS"
    assert attested["cloud_pine_all_sha256_matched"] is True
    assert attested["cloud_pine_compiles"][name]["sha256_matches_cloud"] is True
    assert attested["cloud_pine_compiles"][name]["status"] == "PASS"
    synced = "VERIFIED_LIVE_CLOUD_SYNC"
    login = dict(ok, cloud_compiler_status=synced)
    for extreme in ("0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-12:00"):
        with subtests.test(instant=extreme):
            assert not tickets._cloud_verification_is_from_today(extreme, now_utc=now)
            bad_time = {"official_tv_mcp": dict(login, checked_at_utc=extreme)}
            state, authenticated, _ = tickets._cloud_evidence(baseline, now=now, other=bad_time)
            assert not authenticated
            assert state["cloud_compiler_status"] == "FAILED"
    for change, expected in (
        ({}, synced),
        ({"official_tv_mcp": dict(login, authenticated=False)}, "FAILED"),
        ({"official_tv_mcp": dict(login, status="FAILED")}, "FAILED"),
        ({"official_tv_mcp": dict(login, endpoint=None)}, "FAILED"),
        ({"pine_cloud_validations": {}}, "FAILED"),
        ({"pine_cloud_validations": {name: dict(passed, error_count=1)}}, "FAILED"),
        ({"scripts": {name: {"status": "FAILED"}}}, "FAILED"),
    ):
        with subtests.test(compiler=change):
            cloud = baseline | {"official_tv_mcp": login} | change
            conv = tickets.build_tv_upstream_sota_convergence_manifest(
                {}, pine_shas=synced_shas, tv_cloud_sync=cloud, now_utc=now
            )
            official = conv["official_tradingview_upstreams"]["tradingview_official_mcp"]
            assert official["cloud_compiler_status"] == expected
            assert official["cloud_pine_all_sha256_matched"] is (expected == synced)
            for row in official["cloud_pine_compiles"].values():
                assert row["status"] == ("PASS" if expected == synced else "FAILED")
    for change in (
        {"status": "FAILED"},
        {"errors": ["failed"]},
        {"verbatim_error": "failed"},
        {"error_count": False},
        {"non_repainting_verified": False},
        {"verified_at_utc": "2020-01-01T00:00:00Z"},
        {"sha256": "b" * 64},
        {"status": "unknown"},
        {"runtime_verified_today": None},
        {"local_sha256": "b" * 64},
        {"pine_destination_parity_ok": False},
    ):
        with subtests.test(change=change):
            check = passed | change
            if check["runtime_verified_today"] is None:
                del check["runtime_verified_today"]
            cloud = baseline | {"pine_cloud_validations": {name: check}}
            conv = tickets.build_tv_upstream_sota_convergence_manifest(
                {}, pine_shas=synced_shas, tv_cloud_sync=cloud, now_utc=now
            )
            official = conv["official_tradingview_upstreams"]["tradingview_official_mcp"]
            assert (
                not official["cloud_pine_all_sha256_matched"]
                and official["cloud_pine_sha256_matches_count"] == 0
            )
            assert tickets._summarize_tv_cloud_mcp_sync(cloud)["compiled_pass_count"] == 0
            assert official["cloud_pine_compiles"][name]["status"] == "FAILED"
    for check in (
        {"scripts": {name: {"status": "FAILED"}}},
        {"official_tv_mcp": {"authenticated": True, "status": "OK"}},
        {"official_tv_mcp": dict(ok, endpoint=None)},
        {"official_tv_mcp": dict(ok, endpoint="https://example.invalid/mcp")},
        {"official_tv_mcp": dict(ok, status="ok")},
        {"official_tv_mcp": dict(ok, cloud_compiler_status="FAILED")},
        {"official_tv_mcp": "FAILED", "authenticated": True},
        {"pine_cloud_validations": [passed]},
        {"pine_cloud_validations": {}, "compile_results": [passed]},
    ):
        with subtests.test(check=check):
            assert (
                tickets._summarize_tv_cloud_mcp_sync(baseline | check)["compiled_pass_count"] == 0
            )
    with subtests.test("quota"):
        assert (
            tickets._summarize_tv_cloud_mcp_sync(
                baseline | {"official_tv_mcp": ok | {"status": expected_quota_status}}
            )["compiled_pass_count"]
            == 1
        )
    for stamp in ("2026-12-09T10:25:00-05:00", None):
        with subtests.test(stamp=stamp):
            (out_dir / "tv_mcp_sync_receipt.json").write_text(json.dumps(baseline))
            (out_dir / "tv_cloud_mcp_sync_manifest.json").write_text(
                json.dumps(
                    {
                        "official_tv_mcp": {
                            "authenticated": False,
                            "status": "FAILED",
                            "checked_at_utc": stamp,
                            "cloud_compiler_status": synced,
                        }
                    }
                )
            )
            updated = refresh_tv_mcp_sync_receipt(
                out_dir=out_dir,
                manifest_dir=manifest_dir,
                doc={},
                order_presets={},
                watchlist_payload={},
                pine_shas=synced_shas,
                write=False,
            )
            assert updated["official_tv_mcp"]["authenticated"] is False
            assert updated["official_tv_mcp"]["cloud_compiler_status"] == "FAILED"
            assert tickets._summarize_tv_cloud_mcp_sync(updated)["compiled_pass_count"] == 0

    for nested in (
        {"active": {"id": 357054653}},
        [{"id": "357054653"}],
        {"other": [{"alias": 357054653}]},
    ):
        cloud = {
            "authenticated": True,
            "cloud_watchlist": {"id": 357504680},
            "cloud_watchlists": nested,
        }
        (out_dir / "tv_cloud_mcp_sync_manifest.json").write_text(json.dumps(cloud))
        with pytest.raises(ValueError, match="Retired"):
            refresh_tv_mcp_sync_receipt(
                out_dir=out_dir,
                manifest_dir=manifest_dir,
                doc={},
                order_presets={},
                watchlist_payload={},
                pine_shas=synced_shas,
                write=False,
            )
        with pytest.raises(ValueError, match="Retired"):
            tickets.build_tv_upstream_sota_convergence_manifest({}, tv_cloud_sync=cloud)


def _check_missing_audit_row(
    root: Path,
    scenario: str,
    route: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import duckdb

    from tier0_sota.live.execution import _load_staged_tv_preset

    now = datetime(2026, 2, 4, 15, 2, tzinfo=UTC)
    monkeypatch.setattr(
        "tier0_sota.tv.bridge.time.time_ns", lambda: int(now.timestamp()) * 1_000_000_000
    )
    pack = root / "tv_sota_pack"
    staged = (root if scenario == "3C" else pack) / "staged_tv_presets.json"
    db = pack / "tv_half_auto_audit.duckdb"
    movers = root / "live_whole_market_movers_manifest.json"

    def stage(symbol: str, *, expired: bool = False) -> dict[str, Any]:
        bar = now.replace(hour=13 if expired else 15, minute=0)
        return stage_tv_alert_preset(
            _valid_alert(
                symbol=symbol,
                venue="ALPACA",
                venue_profile="ALPACA_PAPER_1000",
                ts_utc_ms=int(bar.timestamp() * 1000),
                data_source="alpaca_sip",
                session="PRE_MARKET" if expired else "RTH",
                order_type="STOP_LIMIT" if expired else "STOP_MARKET",
                limit_collar_bps=35.0 if expired else 0.0,
            ),
            origin=PresetOrigin.SCAN,
            venue="ALPACA",
            staged_path=staged,
            watchlist_path=root / "missing",
        )

    nvda = stage("NVDA")["alert_id"]
    missing = [nvda]
    if scenario == "3A":
        amd = stage("AMD", expired=True)["alert_id"]
        db.unlink()
        if route == "stage":
            # Direct replay keeps both rows until a prune runs.
            missing.append(amd)
    elif scenario == "3B":
        backup = root / "older.duckdb"
        shutil.copy2(db, backup)
        missing = [stage("AMD")["alert_id"]]
        shutil.copy2(backup, db)
    elif scenario == "3C":
        assert not pack.exists() and (root / db.name).is_file()
        if route in ("stage", "prune"):
            pack.mkdir()
    else:
        db.write_bytes(b"corrupt DuckDB")

    original = staged.read_bytes()
    restored_rows = None
    for cycle in range(3):
        stamp = now + timedelta(minutes=cycle)
        movers.write_text(
            scan_json(
                {
                    "generated_at_utc": stamp.isoformat(),
                    "feed_sources": ["alpaca_sip"],
                    "entries": [
                        {
                            "symbol": "SOXL",
                            "side": "LONG",
                            "last_price": 38.50,
                            "natr_pct": 0.015,
                            "rvol": 3.2,
                            "rvol_normalized": 3.2,
                            "change_pct": 4.2,
                            "session_move_pct": 4.2,
                            "dollar_volume": 50_000_000,
                            "spread_bps": 4.0,
                            "score": 88.0,
                            "extreme_mover_eligible": True,
                            "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
                        }
                    ],
                }
            )
        )
        caplog.clear()
        try:
            if route == "refresh":
                result = refresh_tickets_from_paths(
                    movers_path=movers, out_dir=pack, venue="ALPACA", now_utc=stamp
                )
            elif route == "setup":
                result = run_preset_setup_automation(
                    manifest_dir=root, out_dir=pack, now_utc=stamp, live_intake=False
                )
            elif route == "prune":
                result = prune_and_archive_staged_presets(
                    staged_path=staged,
                    manifest_dir=root,
                    duckdb_path=db,
                    now_utc=stamp,
                    always_write=True,
                )
            else:
                result = stage("MSFT")
        except duckdb.Error:
            if scenario != "corrupt":
                raise
            assert staged.read_bytes() == original and db.read_bytes() == b"corrupt DuckDB"
            return
        assert scenario != "corrupt" and result.get("ok", True)
        assert sorted(result.get("restored_alert_ids", [])) == (
            sorted(missing) if cycle == 0 else []
        )
        doc = json.loads(staged.read_text())
        assert "restored_alert_ids" not in doc
        for key in missing:
            assert caplog.text.count(key) == (1 if cycle == 0 else 0)
            row, _ = _load_staged_tv_preset(root, key, for_confirmation=True)
            assert row in doc["presets"]
        with duckdb.connect(str(db), read_only=True) as conn:
            stored = conn.execute(
                "SELECT alert_id, source, status, contract_json, updated_at_utc "
                "FROM tv_staged_presets JOIN tv_staged_preset_contracts USING (alert_id) "
                "WHERE alert_id IN (SELECT unnest(?)) ORDER BY alert_id",
                [missing],
            ).fetchall()
            assert len(stored) == len(missing)
            for key, source, status, contract, _ in stored:
                assert source == "restored_from_staged_file" and status == "ACTIVE_STAGED"
                assert json.loads(contract) == doc["preset_contracts_by_alert_id"][key]
            if restored_rows is not None:
                assert stored == restored_rows
            restored_rows = stored
            if scenario == "3A" and route != "stage":
                assert conn.execute(
                    "SELECT status FROM tv_staged_presets WHERE symbol='AMD'"
                ).fetchone() == ("EXPIRED_SESSION",)
            if scenario == "3B":
                assert conn.execute(
                    "SELECT source FROM tv_staged_presets WHERE alert_id=?", [nvda]
                ).fetchone() == ("tv_bridge",)
            for item in doc["presets"]:
                assert conn.execute(
                    "SELECT 1 FROM tv_staged_presets WHERE alert_id=?", [item["alert_id"]]
                ).fetchone() == (1,)


def test_prune_and_archive_staged_presets_and_24x5_preset_setup_automation(
    tmp_path: Path,
    subtests: pytest.Subtests,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import duckdb

    for scenario in ("3A", "3B", "3C", "corrupt"):
        for route in ("refresh", "prune", "setup", "stage"):
            with (
                subtests.test(scenario=scenario, route=route),
                pytest.MonkeyPatch.context() as clock,
            ):
                _check_missing_audit_row(
                    tmp_path / scenario / route, scenario, route, caplog, clock
                )

    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    # 2026-11-27 11:05:00Z = 06:05 ET (PRE_MARKET on Black Friday)
    pre_now = datetime(2026, 11, 27, 11, 5, 10, tzinfo=UTC)
    pre_bar_ms = int(datetime(2026, 11, 27, 11, 5, 0, tzinfo=UTC).timestamp() * 1000)

    # Seed Paper Farm DuckDB ledger with an executed TV alert (noesis-tv-<alert_id>).
    with duckdb.connect(str(manifest_dir / "paper_lane_pa3.duckdb")) as conn:
        conn.execute("CREATE TABLE paper_entry_decisions (client_order_id VARCHAR, symbol VARCHAR)")
        conn.execute(
            "INSERT INTO paper_entry_decisions VALUES ('noesis-tv-f34c45558aabc11f', 'SQQQ')"
        )

    # Seed paper_farm_execution_status.json with a second executed TV order + locked symbols.
    (manifest_dir / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "status": "SUPERVISING",
                "active_session": "PRE_MARKET",
                "paper_only": True,
                "live_execution_enabled": False,
                "managed_symbols": ["SQQQ", "TQQQ"],
                "active_positions": [
                    {
                        "symbol": "SQQQ",
                        "account": "ALPACA_PA3",
                        "client_order_id": "noesis-tv-c20975fc3b300caf",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    from tier0_sota.tv.bridge import persist_staged_preset_record

    retained = validate_tv_alert_payload(
        _valid_alert(
            symbol="SOXL",
            ts_utc_ms=pre_bar_ms,
            session="PRE_MARKET",
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            trigger_price=36.28,
            stop_price=35.83,
            data_source="alpaca_sip",
        ),
        venue="ALPACA",
    )
    from contextlib import contextmanager

    from tier0_sota.tv import bridge

    # Publication can wait on the staged file while a writer adds a valid preset.
    later = pre_now + timedelta(seconds=3)
    original_lock = bridge._staged_file_lock
    for operation in ("setup", "refresh"):
        for replay in (False, True):
            with (
                subtests.test(operation=operation, replay=replay),
                pytest.MonkeyPatch.context() as clock,
            ):
                root = tmp_path / operation / str(replay)
                pack = root / "tv_sota_pack"
                pack.mkdir(parents=True)
                movers = root / "live_whole_market_movers_manifest.json"
                movers.write_text(
                    scan_json(
                        {
                            "generated_at_utc": pre_now.isoformat(),
                            "feed_sources": ["alpaca_sip"],
                            "entries": [],
                        }
                    )
                )
                staged = pack / "staged_tv_presets.json"
                fresh = {**retained, "staged_at_utc": later.isoformat()}
                persist_staged_preset_record(staged, fresh, origin=PresetOrigin.MANUAL_SCAN)
                wall = [pre_now]

                @contextmanager
                def delayed_lock(path, *, times=wall, **kwargs):
                    with original_lock(path, **kwargs):
                        times[0] = later
                        yield

                clock.setattr(bridge, "_staged_file_lock", delayed_lock)
                clock.setattr(
                    bridge.time, "time_ns", lambda times=wall: int(times[0].timestamp()) * 10**9
                )
                clock.setattr(publisher, "_wall_now", lambda: pre_now)
                injected = pre_now if replay else None
                if operation == "setup":
                    run_preset_setup_automation(manifest_dir=root, now_utc=injected)
                else:
                    refresh_tickets_from_paths(
                        movers_path=movers, out_dir=pack, venue="ALPACA", now_utc=injected
                    )
                kept = json.loads(staged.read_text())["presets"]
                assert [row["alert_id"] for row in kept] == ([] if replay else [fresh["alert_id"]])

    retained["staged_at_utc"] = "2026-11-27T10:46:15+00:00"
    staged_path = pack_dir / "staged_tv_presets.json"
    retained_contract = persist_staged_preset_record(
        staged_path, retained, origin=PresetOrigin.MANUAL_SCAN
    )
    staged_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "updated_at_utc": "2026-11-27T10:46:15+00:00",
                "semi_auto_confirmed": False,
                "preset_contracts_by_alert_id": {retained["alert_id"]: retained_contract},
                "presets": [
                    {
                        **_valid_alert(
                            symbol="MSTR",
                            session="OVERNIGHT",
                            order_type="STOP_LIMIT",
                            trigger_price=180.0,
                            stop_price=178.2,
                            limit_collar_bps=50.0,
                            venue="ALPACA",
                        ),
                        "alert_id": "feabe4e34db95720",
                        "staged_at_utc": "2026-11-27T02:32:52+00:00",
                    },
                    {
                        **_valid_alert(
                            symbol="SQQQ",
                            session="PRE_MARKET",
                            venue="ALPACA",
                            venue_profile="ALPACA_PAPER_1000",
                            trigger_price=45.78,
                            stop_price=45.21,
                        ),
                        "alert_id": "f34c45558aabc11f",
                        "staged_at_utc": "2026-11-27T10:45:40+00:00",
                    },
                    {
                        **_valid_alert(
                            symbol="TQQQ",
                            session="PRE_MARKET",
                            venue="ALPACA",
                            venue_profile="ALPACA_PAPER_1000",
                            trigger_price=48.56,
                            stop_price=47.96,
                        ),
                        "alert_id": "c20975fc3b300caf",
                        "staged_at_utc": "2026-11-27T10:45:45+00:00",
                    },
                    {
                        **_valid_alert(
                            symbol="AMD",
                            session="OVERNIGHT",
                            order_type="STOP_LIMIT",
                            trigger_price=150.0,
                            stop_price=148.5,
                            limit_collar_bps=50.0,
                            venue="ALPACA",
                            venue_profile="ALPACA_PAPER_1000",
                        ),
                        "alert_id": "1111222233334444",
                        "staged_at_utc": "2026-11-27T03:00:00+00:00",
                    },
                    retained,
                ],
            }
        ),
        encoding="utf-8",
    )

    prune_res = prune_and_archive_staged_presets(
        staged_path=staged_path,
        manifest_dir=manifest_dir,
        now_utc=pre_now,
    )
    assert prune_res["ok"] is True
    assert prune_res["active_session"] == "PRE_MARKET"
    assert prune_res["kept_count"] == 1
    assert prune_res["archived_count"] == 4
    assert prune_res["kept_alert_ids"] == [retained["alert_id"]]
    assert prune_res["pruned_counts"] == {
        "EXPIRED_SESSION": 1,
        "EXECUTED_ARCHIVED": 2,
        "LEGACY_PRUNED": 1,
    }

    db_path = pack_dir / "tv_half_auto_audit.duckdb"
    with duckdb.connect(str(db_path), read_only=True) as conn:
        assert len(conn.execute("DESCRIBE tv_staged_presets").fetchall()) == 30
        statuses = dict(conn.execute("SELECT alert_id, status FROM tv_staged_presets").fetchall())
    assert statuses["feabe4e34db95720"] == "LEGACY_PRUNED"
    assert statuses["f34c45558aabc11f"] == "EXECUTED_ARCHIVED"
    assert statuses["c20975fc3b300caf"] == "EXECUTED_ARCHIVED"
    assert statuses["1111222233334444"] == "EXPIRED_SESSION"

    audit_summary = load_tv_audit_summary(db_path)
    assert audit_summary["by_status"]["EXECUTED_ARCHIVED"] == 2
    assert audit_summary["by_status"]["LEGACY_PRUNED"] == 1
    assert audit_summary["by_status"]["EXPIRED_SESSION"] == 1

    # Verify unified preset-setup skips locked SQQQ/TQQQ & stages fresh unlocked movers.
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": "2026-11-27T11:05:05Z",
                "status": "AVAILABLE",
                "ranked_count": 3,
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "SQQQ",
                        "last_price": 46.05,
                        "session_move_pct": 1.21,
                        "rvol_normalized": 1.6,
                        "natr_pct": 0.012,
                        "watch_tier": "PREMARKET_IGNITION",
                        "calibrated_category": "PARABOLIC_CLIMAX_SHORT_REVERSAL",
                        "darkpool_trf_ratio": 0.31,
                        "technical_alignment_score": 64.2,
                        "bar_close_utc": "2026-11-27T11:05:00Z",
                    },
                    {
                        "rank": 2,
                        "symbol": "DRAM",
                        "last_price": 37.24,
                        "session_move_pct": 3.13,
                        "rvol_normalized": 2.4,
                        "natr_pct": 0.012,
                        "min_trailing_pct": 0.0045,
                        "watch_tier": "PREMARKET_IGNITION",
                        "calibrated_category": "SUDDEN_VOLUME_IGNITION",
                        "darkpool_trf_ratio": 0.14,
                        "technical_alignment_score": 68.5,
                        "premarket_ignition": True,
                        "mtf_aligned_count": 5,
                        "vol_buildup_ratio": 2.0,
                        "dollar_vol": 500_000_000,
                        "vwap_extension_pct": 1.0,
                        "bar_close_utc": "2026-11-27T11:05:00Z",
                    },
                    {
                        "rank": 3,
                        "symbol": "EWZ",
                        "last_price": 33.80,
                        "session_move_pct": 3.46,
                        "rvol_normalized": 2.1,
                        "natr_pct": 0.011,
                        "watch_tier": "PREMARKET_IGNITION",
                        "calibrated_category": "SUDDEN_VOLUME_IGNITION",
                        "darkpool_trf_ratio": 0.24,
                        "technical_alignment_score": 71.2,
                        "premarket_ignition": True,
                        "mtf_aligned_count": 5,
                        "vol_buildup_ratio": 2.0,
                        "dollar_vol": 500_000_000,
                        "vwap_extension_pct": 1.0,
                        "bar_close_utc": "2026-11-27T11:05:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-paper venue_profile"):
        run_preset_setup_automation(
            manifest_dir=manifest_dir,
            out_dir=pack_dir,
            venue="ALPACA",
            venue_profile="ALPACA_LIVE_PRO_LINE_1000",
            now_utc=pre_now,
        )

    setup_res = run_preset_setup_automation(
        manifest_dir=manifest_dir,
        out_dir=pack_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        max_stage=3,
        now_utc=pre_now,
    )
    assert setup_res["ok"] is True
    assert setup_res["paper_only"] is True
    assert setup_res["semi_auto_confirmed"] is False
    assert setup_res["live_execution_enabled"] is False
    assert setup_res["active_staged_count"] == 3
    assert set(setup_res["active_staged_symbols"]) == {"SOXL", "DRAM", "EWZ"}
    assert "SQQQ" in setup_res["locked_symbols_skipped"]

    staged_after = json.loads(staged_path.read_text(encoding="utf-8"))
    assert staged_after["semi_auto_confirmed"] is False
    assert len(staged_after["presets"]) == 3
    assert staged_after["preset_contracts_by_alert_id"][retained["alert_id"]] == retained_contract
    for row in staged_after["presets"]:
        if row["symbol"] != "SOXL":
            assert datetime.fromisoformat(row["staged_at_utc"]) == pre_now
        assert row["session"] == "PRE_MARKET"
        assert row["venue_profile"] == "ALPACA_PAPER_1000"
        assert row["qty"] == 1 and row["semi_auto_confirmed"] is False
        assert row["min_trailing_pct"] > 0.0
        assert row["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
        sop = row["session_order_presets"]
        assert sorted(sop.keys()) == ["AFTER_HOURS", "OVERNIGHT", "PRE_MARKET", "RTH"]
        assert sop["RTH"]["order_mode"] == "STOP_MARKET"
        assert (
            sop["RTH"]["alpaca_order_request"]
            == "LimitOrderRequest(order_class=OTO, time_in_force=GTC, extended_hours=False) "
            "+ StopOrderRequest(GTC)"
        )
        assert sop["RTH"]["optional_native_trailing_request"] == "TrailingStopOrderRequest"
        assert sop["RTH"]["nautilus_order_type"] == "TrailingStopMarketOrder"
        assert sop["PRE_MARKET"]["order_mode"] == "STOP_LIMIT"
        assert sop["PRE_MARKET"]["collar_bps"] == pytest.approx(35.0)
        assert sop["PRE_MARKET"]["extended_hours"] is True
        assert sop["PRE_MARKET"]["synthetic_stop_ratchet"] is True
        assert sop["PRE_MARKET"]["alpaca_entry_modify_rpm_budget"] == 900
        assert sop["PRE_MARKET"]["alpaca_exit_reserve_rpm"] == 100
        assert sop["PRE_MARKET"]["ibkr_max_rpm"] == 3000
        assert sop["PRE_MARKET"]["ibkr_exit_reserve_rpm"] == 300
        assert sop["OVERNIGHT"]["collar_bps"] == pytest.approx(50.0)
        assert set(row["r_lock_levels"].keys()) >= {
            "be_plus_fee_price",
            "lock_at_1r",
            "lock_at_2r",
            "lock_at_3r",
            "fast_sell_non_noise_reverse_trigger",
        }
        TvAlertV1.model_validate(row)

    order_presets = json.loads((pack_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    assert order_presets["symbol_order_cards"]
    for card in order_presets["symbol_order_cards"]:
        assert sorted(card["session_order_presets"].keys()) == [
            "AFTER_HOURS",
            "OVERNIGHT",
            "PRE_MARKET",
            "RTH",
        ]
        assert "momentum_trigger_reason" in card

    tv_sh = (REPO_ROOT / "scripts" / "tv_console.sh").read_text(encoding="utf-8")
    tv_ps = (REPO_ROOT / "scripts" / "tv_console.ps1").read_text(encoding="utf-8")
    assert "tv_preset_setup()" in tv_sh and "tv_prune_stale()" in tv_sh
    assert "preset-setup|tv-preset-setup" in tv_sh
    assert "function tv-preset-setup" in tv_ps and "function tv-prune-stale" in tv_ps


def test_session_order_presets_sell_card_preserves_canonical_overnight_short_route() -> None:
    """SELL/SHORT standby & ignition cards must never inherit BUY overnight short flags."""
    from tier0_sota.live.paper_farm import build_symbol_24x5_session_presets
    from tier0_sota.tv.tickets import _ensure_symbol_session_order_presets

    stale_buy_sop = build_symbol_24x5_session_presets(
        symbol="EWZ",
        side="LONG",
        ref_price=Decimal("33.88"),
        natr_pct=Decimal("0.012"),
        alpaca_venue_profile="ALPACA_PAPER_200",
        alpaca_max_rpm=200,
    )
    stale_buy_sop["OVERNIGHT"]["custom_tag"] = "preserved"
    assert stale_buy_sop["OVERNIGHT"]["alpaca_overnight_short_supported"] is True
    assert stale_buy_sop["OVERNIGHT"]["overnight_short_route"] is None

    merged = _ensure_symbol_session_order_presets(
        stale_buy_sop,
        symbol="EWZ",
        side="SHORT",
        ref_price=Decimal("33.88"),
        natr_pct=Decimal("0.012"),
        venue_profile="ALPACA_PAPER_1000",
    )
    ovn = merged["OVERNIGHT"]
    assert ovn["alpaca_overnight_short_supported"] is False
    assert str(ovn["overnight_short_route"] or "").startswith("IBKR_PAPER_4002_OR_INVERSE_ETF_")
    assert ovn["initial_stop_price"] > ovn["entry_limit_price"]
    assert ovn["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert ovn["alpaca_max_rpm"] == 1000
    assert ovn["custom_tag"] == "preserved"

    presets = build_tv_order_presets(
        {
            "generated_at_et": "2026-11-27T06:45:00-05:00",
            "active_session": "PRE_MARKET",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "macro_regime": {"regime": -1, "regime_label": "BEAR"},
            "tickets": [
                {
                    "symbol": "EWZ",
                    "side": "SELL",
                    "session": "PRE_MARKET",
                    "trigger_price": 33.88,
                    "stop_price": 34.30,
                    "natr_pct": 0.012,
                    "rvol_normalized": 2.6,
                    "score": 82.0,
                    "venue": "ALPACA",
                    "venue_profile": "ALPACA_PAPER_1000",
                    "order_type": "STOP_LIMIT",
                    "limit_collar_bps": 35.0,
                    "trailing_schedule": "tight_near_lossless",
                    "session_order_presets": stale_buy_sop,
                }
            ],
            "standby_presets": [
                {
                    "symbol": "ANT",
                    "side": "SELL",
                    "session": "PRE_MARKET",
                    "trigger_price": 85.84,
                    "stop_price": 86.91,
                    "natr_pct": 0.012,
                    "rvol_normalized": 2.1,
                    "score": 76.0,
                    "venue": "ALPACA",
                    "venue_profile": "ALPACA_PAPER_1000",
                    "order_type": "STOP_LIMIT",
                    "limit_collar_bps": 35.0,
                    "trailing_schedule": "tight_near_lossless",
                    "session_order_presets": stale_buy_sop,
                }
            ],
        }
    )
    sell_cards = [c for c in presets["symbol_order_cards"] if c.get("side") == "SELL"]
    assert len(sell_cards) >= 2
    for card in sell_cards:
        sop = card["session_order_presets"]
        assert sorted(sop.keys()) == ["AFTER_HOURS", "OVERNIGHT", "PRE_MARKET", "RTH"]
        assert sop["OVERNIGHT"]["alpaca_overnight_short_supported"] is False
        assert str(sop["OVERNIGHT"]["overnight_short_route"] or "").startswith(
            "IBKR_PAPER_4002_OR_INVERSE_ETF_"
        )
        assert sop["OVERNIGHT"]["collar_bps"] == pytest.approx(50.0)
        assert sop["PRE_MARKET"]["collar_bps"] == pytest.approx(35.0)
        assert sop["AFTER_HOURS"]["collar_bps"] == pytest.approx(35.0)
        assert sop["RTH"]["collar_bps"] == pytest.approx(0.0)


def test_movers_first_watchlist_zero_bare_tickers_and_market_feed_reasons() -> None:
    """Movers-first watchlist leads with ###01_LIVE_EXTREME_MOVERS_TOP and carries feed reasons."""
    from tier0_sota.tv.tickets import (
        build_tv_watchlist_sync_payload,
        render_order_preset_cards_markdown,
        render_tv_movers_first_watchlist,
    )

    ranked = [
        {
            "symbol": "XP",
            "last_price": 17.04,
            "session_move_pct": 18.42,
            "daily_change_pct": 18.42,
            "intraday_window_pct": -1.45,
            "rvol": 2.1,
            "score": 88.5,
            "side": "BUY",
            "ranking_reason": "+18.42% daily | RVOL 2.10x | Macro:INTRADAY_GAP_FADE_IN_GREEN_TAPE",
            "market_feed_reason": (
                "INTRADAY_GAP_FADE_IN_GREEN_TAPE: Daily green while 1m pulled back"
            ),
        },
        {
            "symbol": "CRWV",
            "last_price": 40.92,
            "session_move_pct": -3.87,
            "daily_change_pct": -3.87,
            "intraday_window_pct": -3.87,
            "rvol": 1.8,
            "score": 65.0,
            "side": "SELL",
            "darkpool_trf_ratio": 0.45,
        },
        {"symbol": "HL", "last_price": 11.84, "session_move_pct": 4.97, "rvol": 1.6, "score": 60.0},
    ]
    txt = render_tv_movers_first_watchlist(
        [], ranked_entries=ranked, staged_presets=[{"symbol": "NU"}]
    )
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    assert lines[0] == "###01_LIVE_EXTREME_MOVERS_TOP"
    assert lines[1] == "NASDAQ:XP"
    assert "NASDAQ:CRWV" in lines
    assert "NYSE:HL" in lines
    assert "NYSE:NU" in lines
    sym_lines = [ln for ln in lines if not ln.startswith("###")]
    assert all(":" in ln for ln in sym_lines), f"Bare ticker leaked: {sym_lines}"

    macro = {
        "regime": 0,
        "regime_label": "NEUTRAL",
        "regime_reason": "INTRADAY_GAP_FADE_IN_GREEN_TAPE: Daily green while 1m pulled back",
    }
    doc = {
        "generated_at_et": "2026-11-27T10:00:00-05:00",
        "active_session": "RTH",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "macro_regime": macro,
        "tickets": [],
        "standby_presets": ranked,
    }
    payload = build_tv_watchlist_sync_payload(doc, movers={"entries": ranked})
    assert payload["mcp_url"] == "https://mcp.tradingview.com/mcp"
    assert payload["mcp_live_runtime_dependency"] is False
    for list_name in ("active", "alert_bound"):
        assert payload["watchlists"][list_name]["mcp_tool"] == "get_watchlist"
        assert payload["watchlists"][list_name]["mcp_symbol_sync_tool"] is None
    assert payload["macro_regime"]["regime_reason"] == macro["regime_reason"]
    xp_row = next(r for r in payload["categorized_symbols"] if r["symbol"] == "XP")
    assert xp_row["daily_change_pct"] == pytest.approx(18.42)
    assert "INTRADAY_GAP_FADE_IN_GREEN_TAPE" in str(xp_row["ranking_reason"])

    md = render_order_preset_cards_markdown(
        {
            "generated_at_et": "2026-11-27T10:00:00-05:00",
            "active_session": "RTH",
            "macro_regime": macro,
            "symbol_order_cards": [],
        }
    )
    assert "**Market Feed Indicator Reason:** INTRADAY_GAP_FADE_IN_GREEN_TAPE" in md

    # Full-market + Early-Stage Ignition sections render with 0 bare tickers
    full_movers = [
        {
            "symbol": "POM",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:POM",
            "daily_change_pct": 83.85,
        },
        {
            "symbol": "UFG",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:UFG",
            "daily_change_pct": 56.69,
        },
        {
            "symbol": "XLAB",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:XLAB",
            "daily_change_pct": 37.25,
        },
        {
            "symbol": "RETO",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:RETO",
            "daily_change_pct": 28.53,
        },
    ]
    early_movers = [
        {
            "symbol": "KYNB",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:KYNB",
            "daily_change_pct": 21.51,
        },
        {
            "symbol": "EWZS",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:EWZS",
            "daily_change_pct": 13.78,
        },
    ]
    txt_full = render_tv_movers_first_watchlist(
        [],
        ranked_entries=ranked,
        full_market_movers=full_movers,
        early_stage_movers=early_movers,
    )
    flines = [ln for ln in txt_full.splitlines() if ln.strip()]
    assert flines[0] == "###01_LIVE_EXTREME_MOVERS_TOP"
    assert "NASDAQ:POM" in flines and "NASDAQ:UFG" in flines and "NASDAQ:RETO" in flines
    assert "###02_EARLY_STAGE_IGNITION_TOP" in flines
    assert "NASDAQ:KYNB" in flines and "NASDAQ:EWZS" in flines
    assert all(":" in ln for ln in flines if not ln.startswith("###"))
    payload2 = build_tv_watchlist_sync_payload(
        doc,
        movers={
            "entries": ranked,
            "full_market_top_movers": full_movers,
            "early_stage_ignition_movers": early_movers,
            "full_market_sweep_summary": {"universe_scanned": 12005},
        },
    )
    assert payload2["full_market_sweep_summary"]["universe_scanned"] == 12005
    assert payload2["watchlists"]["active"]["symbols"][0] == "NASDAQ:POM"
    assert len(payload2["early_stage_ignition_movers"]) == 2


def test_order_preset_cards_sweep_summary_early_stage_table_and_zero_bare_staged(
    tmp_path: Path,
) -> None:
    """TV_ORDER_PRESET_CARDS renders sweep summary + early-stage table with 0 bare tickers."""
    from tier0_sota.tv.tickets import (
        render_tv_movers_first_watchlist,
    )

    out_dir = tmp_path / "tv_sota_pack"
    out_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / ".nms_equity_universe_cache.json").write_text(
        json.dumps(
            {
                "ny_date": "2026-11-27",
                "symbols": {"AEHL": "NASDAQ", "COHX": "BATS", "XP": "NASDAQ", "FIEE": "NASDAQ"},
            }
        ),
        encoding="utf-8",
    )
    bar_ts = "2026-11-27T20:05:00Z"
    now_ts = datetime(2026, 11, 27, 20, 5, 10, tzinfo=UTC)
    stage_tv_alert_preset(
        _valid_alert(
            data_source="alpaca_sip",
            venue="ALPACA",
            symbol="COHX",
            session="AFTER_HOURS",
            order_type="STOP_LIMIT",
            trigger_price=10.38,
            stop_price=10.26,
            limit_collar_bps=35.0,
        ),
        origin=PresetOrigin.SCAN,
        now_utc=now_ts,
        staged_path=out_dir / "staged_tv_presets.json",
        watchlist_path=tmp_path / "unused.json",
        venue="ALPACA",
    )
    stage_tv_alert_preset(
        _valid_alert(
            data_source="alpaca_sip",
            venue="ALPACA",
            symbol="AEHL",
            session="AFTER_HOURS",
            order_type="STOP_LIMIT",
            trigger_price=13.30,
            stop_price=13.14,
            limit_collar_bps=35.0,
        ),
        origin=PresetOrigin.SCAN,
        now_utc=now_ts,
        staged_path=out_dir / "staged_tv_presets.json",
        watchlist_path=tmp_path / "unused.json",
        venue="ALPACA",
    )
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": bar_ts,
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "pin_symbols": ["SOXL", "SOXS", "TQQQ", "SQQQ"],
                "macro_regime": {
                    "regime": 0,
                    "regime_label": "NEUTRAL",
                    "regime_reason": "MIXED_OR_TRANSITIONAL: SPY +1.74%, QQQ +2.57%, SOXX +4.16%",
                },
                "full_market_sweep_summary": {
                    "enabled": True,
                    "universe_scanned": 12005,
                    "qualifying_movers_count": 1299,
                    "early_stage_count": 29,
                    "extreme_expansion_count": 21,
                    "parabolic_climax_count": 10,
                    "elapsed_secs": 1.23,
                },
                "full_market_top_movers": [
                    {
                        "symbol": "AEHL",
                        "exchange": "NASDAQ",
                        "tv_symbol": "NASDAQ:AEHL",
                        "stage": "PARABOLIC_CLIMAX_SURGE",
                        "price_tier": "INSTITUTIONAL_GE10",
                        "last_price": 13.30,
                        "daily_change_pct": 52.40,
                        "tod_rvol": 14.5,
                        "spread_bps": 18.4,
                        "adv_20": 4_250_000.0,
                        "split_adjusted": False,
                        "dollar_vol": 42_500_000.0,
                        "ranking_reason": "+52.40% daily | PaceRVOL 14.50x | Climax Surge",
                    },
                    {
                        "symbol": "PENNY",
                        "exchange": "NASDAQ",
                        "tv_symbol": "NASDAQ:PENNY",
                        "stage": "PARABOLIC_CLIMAX_SURGE",
                        "price_tier": "SUB_DOLLAR",
                        "last_price": 0.45,
                        "daily_change_pct": 90.0,
                        "tod_rvol": 20.0,
                        "dollar_vol": 2_000_000.0,
                        "ranking_reason": "Should be filtered out (< $1)",
                    },
                ],
                "early_stage_ignition_movers": [
                    {
                        "symbol": "XP",
                        "exchange": "NASDAQ",
                        "tv_symbol": "NASDAQ:XP",
                        "stage": "EARLY_STAGE_IGNITION",
                        "price_tier": "INSTITUTIONAL_GE10",
                        "last_price": 17.30,
                        "daily_change_pct": 18.42,
                        "tod_rvol": 4.25,
                        "spread_bps": 24.5,
                        "adv_20": 8_750_000.0,
                        "split_adjusted": True,
                        "split_factor": 5.0,
                        "dollar_vol": 195_000_000.0,
                        "ranking_reason": "+18.42% daily | PaceRVOL 4.25x | Early Ignition",
                    }
                ],
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "AEHL",
                        "exchange": "NASDAQ",
                        "score": 82.0,
                        "last_price": 13.30,
                        "prior_close": 8.73,
                        "session_move_pct": 52.40,
                        "rvol_normalized": 6.0,
                        "natr_pct": 0.014,
                        "darkpool_trf_ratio": 0.46,
                        "unusual_volume_buildup": True,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": bar_ts,
                    },
                    {
                        "rank": 2,
                        "symbol": "SNDQ",
                        "exchange": "BATS",
                        "side": "SELL",
                        "score": 68.0,
                        "last_price": 34.78,
                        "prior_close": 36.10,
                        "session_move_pct": -3.66,
                        "rvol_normalized": 2.4,
                        "natr_pct": 0.012,
                        "darkpool_trf_ratio": 0.74,
                        "watch_tier": "UV_DARKPOOL_BUILDUP",
                        "extreme_mover_eligible": False,
                        "bar_close_utc": bar_ts,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    _, payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_ts,
    )

    wl_mf = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    mf_lines = [ln.strip() for ln in wl_mf.splitlines() if ln.strip()]
    assert mf_lines[0] == "###01_LIVE_EXTREME_MOVERS_TOP"
    assert "###02_EARLY_STAGE_IGNITION_TOP" in mf_lines
    sym_lines = [ln for ln in mf_lines if not ln.startswith("###")]
    assert all(":" in ln for ln in sym_lines), f"Bare ticker in movers-first: {sym_lines}"
    assert "BATS:COHX" in sym_lines and "NASDAQ:AEHL" in sym_lines
    assert sym_lines.count("NASDAQ:AEHL") == 1

    presets = json.loads((out_dir / "tv_order_presets.json").read_text(encoding="utf-8"))
    assert presets["full_market_sweep_summary"]["universe_scanned"] == 12005
    assert presets["paper_only"] is True and presets["live_execution_enabled"] is False
    assert presets["semi_auto_confirmed"] is False and presets["qty"] == 1
    for card in presets["symbol_order_cards"]:
        assert ":" in str(card["tv_symbol"]), f"Bare tv_symbol on card: {card}"
        sop = card["session_order_presets"]
        assert sorted(sop.keys()) == ["AFTER_HOURS", "OVERNIGHT", "PRE_MARKET", "RTH"]
        if card["side"] == "SELL":
            assert sop["OVERNIGHT"]["alpaca_overnight_short_supported"] is False
            assert str(sop["OVERNIGHT"]["overnight_short_route"] or "").startswith(
                "IBKR_PAPER_4002_OR_INVERSE_ETF_"
            )
        else:
            assert sop["OVERNIGHT"]["alpaca_overnight_short_supported"] is True
            assert sop["OVERNIGHT"]["overnight_short_route"] is None
        assert card["be_plus_fee_floor"] is not None
        assert all(card[k] is not None for k in ("lock_at_1r", "lock_at_2r", "lock_at_3r"))

    cards_md = (out_dir / "TV_ORDER_PRESET_CARDS.md").read_text(encoding="utf-8")
    assert "**Market Feed Indicator Reason:** MIXED_OR_TRANSITIONAL" in cards_md
    assert "**Entire-US-Market Sweep Summary:** `12,005` NMS equities in `1.23s`" in cards_md
    assert "Early-Stage Ignition `29` | Extreme Expansion `21` | Parabolic Climax `10`" in cards_md
    assert "## Top Entire-Market Extreme Movers & Early-Stage Ignition (>= $1)" in cards_md
    assert "| Spread (bps) | ADV20 | Split Adj |" in cards_md
    assert "`18.4` | `4.25M` | `NO`" in cards_md
    assert "`24.5` | `8.75M` | `YES (5x)`" in cards_md
    assert "`NASDAQ:AEHL`" in cards_md and "`NASDAQ:XP`" in cards_md and "`BATS:COHX`" in cards_md
    assert "+18.42% daily · PaceRVOL 4.25x · Early Ignition" in cards_md
    assert "NASDAQ:PENNY" not in cards_md
    for wl_key in ("active", "alert_bound"):
        syms = payload["watchlists"][wl_key]["symbols"]
        assert all(":" in s for s in syms), f"Bare ticker in payload[{wl_key}]: {syms}"
    expected_top10 = payload["watchlists"]["active"]["symbols"][:10]
    expected_sha = hashlib.sha256(",".join(expected_top10).encode("utf-8")).hexdigest()
    assert payload["top10_membership_symbols"] == expected_top10
    assert payload["top10_membership_sha256"] == expected_sha
    assert payload["min_cloud_sync_interval_secs"] == 900
    assert payload["sync_policy"] == "delta_gated_15m_max_96_per_day"

    # Direct render call with un-prefixed staged row resolves via full_market_movers automatically
    direct_txt = render_tv_movers_first_watchlist(
        [],
        full_market_movers=[{"symbol": "COHX", "exchange": "BATS", "tv_symbol": "BATS:COHX"}],
        staged_presets=[{"symbol": "COHX"}],
    )
    direct_syms = [
        ln.strip() for ln in direct_txt.splitlines() if ln.strip() and not ln.startswith("###")
    ]
    assert direct_syms == [
        "BATS:COHX",
        "AMEX:SOXS",
        "NASDAQ:SQQQ",
        "AMEX:SPXS",
        "AMEX:SDOW",
        "AMEX:SPY",
        "NASDAQ:QQQ",
        "NASDAQ:SOXX",
        "AMEX:IWM",
        "AMEX:RSP",
        "CBOE:VIX",
        "NASDAQ:TLT",
    ]


def test_refuse_live_endpoints_allows_market_decimals_and_hex_ids_while_blocking_live() -> None:
    """Regression test: fractional market prices/ratios & hex IDs must not false-positive,
    while every live broker host or live port marker remains strictly fail-closed."""
    # True negatives — finite fractional floats/Decimals, stringified decimals,
    # hex alert_ids / client_order_ids, UUIDs, ISO timestamps with .4001 microseconds.
    benign_payload: dict[str, Any] = {
        "price": 74.96,
        "entry_price": 40.01,
        "ts_utc_ms": 1795874960000,
        "trigger_price": 12.4001,
        "stop_price": Decimal("12.2000"),
        "darkpool_trf_ratio": 0.7496,
        "hidden_volume_ratio": Decimal("0.008796"),
        "natr_pct": 101.8798,
        "rvol": 5.8796,
        "high_price_stock": 4001.5,
        "high_price_int": 4001,
        "daily_volume": 7496,
        "share_count": 9223,
        "high_price_dec": Decimal("7496.25"),
        "str_prices": ["12.4001", "74.96", "40.01", "0.7496", "101.8798", "5.8796", "4001.50"],
        "alert_id": "a4001f9c2e8b7d10",
        "alt_alert_ids": [
            "c7496d8e1a2b3c4d",
            "4001a9c2e8b7d10f",
            "9c2e8b7d10fa8798",
            "noesis-tv-9c2e8b7d10fa4001",
        ],
        "uuid": "550e8400-4001-41d4-a716-446655440000",
        "staged_at_utc": "2026-11-27T15:51:19.4001+00:00",
        "dt_obj": datetime(2026, 11, 27, 15, 51, 19, 400100, tzinfo=UTC),
        "notes": "trigger=12.4001 trf=0.7496 high=4001.50 price=74.96",
        "paper_url": "https://paper-api.alpaca.markets/v2/orders",
        "paper_port": 4002,
        "flag_true": True,
        "flag_false": False,
        "none_val": None,
    }
    refuse_live_endpoints(benign_payload)

    # Full validate_tv_alert_payload round-trip with .4001 / .7496 / .8796 / .8798 values
    validated = validate_tv_alert_payload(
        _valid_alert(
            trigger_price=74.96,
            stop_price=74.01,
            ts_utc_ms=1795874960000,
            stop_distance_pct=0.012673,
            darkpool_trf_ratio=0.7496,
            hidden_volume_ratio=0.008796,
            rvol=5.8796,
            natr_pct=0.08798,
            trailing_schedule="wide_natr_adaptive",
        )
    )
    assert validated["symbol"] == "NVDA"
    assert validated["trigger_price"] == pytest.approx(74.96)

    # True positives — EVERY live/CDP port or live host form must STILL fail closed
    forbidden_payloads: list[dict[str, Any]] = [
        {"port": 4001},
        {"port": 7496},
        {"port": 8798},
        {"port": 8796},
        {"port": 9223},
        {"cdp": 9223},
        {"cdp": "9223"},
        {"cdp_port": 9223},
        {"port": 4001.0},
        {"port": Decimal("7496.00")},
        {"port": "4001"},
        {"port": " 7496 "},
        {"port": "4001.0"},
        {"port": "4.001e3"},
        {"ports": [4002, 8798]},
        {"host": "127.0.0.1:4001"},
        {"host": "localhost:4001"},
        {"host": "localhost:7496"},
        {"url": "http://127.0.0.1:7496"},
        {"url": "ibkr://host:8798"},
        {"url": "http://127.0.0.1:8796/v1"},
        {"url": "http://127.0.0.1:9223/json"},
        {"cfg": "port=8796"},
        {"cfg": "port 8798"},
        {"cfg": "--port=4001"},
        {"cfg": "port=4001.0"},
        {"cfg": "cdp=9223"},
        {"cfg": "live4001"},
        {"endpoint_4001": "paper"},
        {"url": "https://api.alpaca.markets/v2/orders"},
        {"url": "https://live.alpaca.markets/v2/orders"},
        {
            "paper": "https://paper-api.alpaca.markets/v2/orders",
            "live": "https://api.alpaca.markets/v2/orders",
        },
        {"nested": [{"host": "127.0.0.1:4001"}]},
        {"mixed": "price=12.4001 host=127.0.0.1:4001"},
        {"mixed_hex": "id=a4001f9c2e8b7d10 host=localhost:7496"},
        {"raw_bytes": b"127.0.0.1:4001"},
    ]
    for bad in forbidden_payloads:
        with pytest.raises(ValueError, match="live broker endpoint"):
            refuse_live_endpoints(bad)


def test_finos_ag_grid_plugin_pin() -> None:
    """Neither local display payload may recommend an unverified grid package."""
    payloads = {
        "tv_compounding_manifest": build_tv_compounding_manifest({})[
            "finos_command_center_summary"
        ]["plugins"],
        "tv_layout_blueprints": build_tv_layout_blueprints({})["finos_openbb_command_center"][
            "plugins"
        ],
    }
    for name, plugins in payloads.items():
        assert plugins == [], name


def test_bridge_clamps_min_trailing_pct_and_propagates_archetype_across_4_sessions() -> None:
    """Bridge clamps oversized/undersized min_trailing_pct & propagates archetype across 24/5."""
    from tier0_sota.live.paper_farm import SESSIONS_24X5, build_symbol_24x5_session_presets

    # 1. Archetype propagates into 4-session presets (PARABOLIC_TOP tighter than VCP_BREAKOUT)
    #    and every session exposes its explicit execution_mechanism + broker_exit_order.
    parabolic = build_symbol_24x5_session_presets(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        natr_pct=Decimal("0.025"),
        archetype="PARABOLIC_TOP",
        alpaca_venue_profile="ALPACA_PAPER_1000",
        alpaca_max_rpm=1000,
    )
    vcp = build_symbol_24x5_session_presets(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140.00"),
        natr_pct=Decimal("0.025"),
        archetype="VCP_BREAKOUT",
        alpaca_venue_profile="ALPACA_PAPER_1000",
        alpaca_max_rpm=1000,
    )
    assert tuple(parabolic.keys()) == SESSIONS_24X5
    assert parabolic["RTH"]["min_trailing_pct"] < vcp["RTH"]["min_trailing_pct"]
    assert parabolic["RTH"]["execution_mechanism"] == "NATIVE_BROKER_STOP_MARKET_RATCHET"
    assert parabolic["PRE_MARKET"]["execution_mechanism"] == (
        "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    )
    assert parabolic["AFTER_HOURS"]["execution_mechanism"] == (
        "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    )
    assert parabolic["OVERNIGHT"]["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"
    for sess in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        assert parabolic[sess]["order_mode"] == "STOP_LIMIT"
        assert parabolic[sess]["extended_hours"] is True
        assert parabolic[sess]["outside_rth"] is True
        assert parabolic[sess]["stop_limit_price"] is not None

    # 2. Bridge strictly clamps oversized (9%) and sub-noise (0.01%) min_trailing_pct to match
    #    session_order_presets[session]["min_trailing_pct"] bounded by Rule-612 initial_max_loss.
    for sess, order_type, collar_bps in (
        ("PRE_MARKET", "STOP_LIMIT", 35.0),
        ("RTH", "STOP_MARKET", 0.0),
        ("AFTER_HOURS", "STOP_LIMIT", 35.0),
        ("OVERNIGHT", "STOP_LIMIT", 50.0),
    ):
        oversized = _valid_alert(
            venue="ALPACA",
            symbol="NVDA",
            session=sess,
            order_type=order_type,
            limit_collar_bps=collar_bps,
            natr_pct=0.012,
            trailing_schedule="tight_near_lossless",
            trigger_price=140.00,
            stop_price=138.60,
            min_trailing_pct=0.09,
            setup_archetype="PARABOLIC_TOP",
        )
        staged_hi = validate_tv_alert_payload(oversized, venue="ALPACA")
        active_hi = staged_hi["session_order_presets"][sess]
        assert staged_hi["min_trailing_pct"] == pytest.approx(active_hi["min_trailing_pct"])
        assert staged_hi["min_trailing_pct"] <= active_hi["initial_max_loss_pct"] <= 0.02

        undersized = _valid_alert(
            venue="ALPACA",
            symbol="NVDA",
            session=sess,
            order_type=order_type,
            limit_collar_bps=collar_bps,
            natr_pct=0.012,
            trailing_schedule="tight_near_lossless",
            trigger_price=140.00,
            stop_price=138.60,
            min_trailing_pct=0.0001,
            setup_archetype="VCP_BREAKOUT",
        )
        staged_lo = validate_tv_alert_payload(
            undersized,
            watchlist_manifest={"entries": [{"symbol": "NVDA", "spread_bps": 6.0}]},
            venue="ALPACA",
        )
        active_lo = staged_lo["session_order_presets"][sess]
        assert staged_lo["min_trailing_pct"] == pytest.approx(active_lo["min_trailing_pct"])
        assert staged_lo["min_trailing_pct"] >= 0.0009  # >= 1.5 * 6bps spread floor


def test_tv_console_ps1_defines_tv_audit_and_matches_windows_just_tv_land() -> None:
    """Windows `just tv-land` must call only functions defined in scripts/tv_console.ps1."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    ps1_path = repo_root / "scripts" / "tv_console.ps1"
    ps1_text = ps1_path.read_text(encoding="utf-8")
    defined_fns = set(re.findall(r"(?im)^\s*function\s+(tv-[a-z0-9-]+)\b", ps1_text))
    assert "tv-audit" in defined_fns
    assert "load_tv_audit_summary" in ps1_text
    assert "tv_half_auto_audit.duckdb" in ps1_text

    just_text = (repo_root / "justfile").read_text(encoding="utf-8")
    win_tv_land = re.search(
        r"(?ms)^\[windows\]\s*\ntv-land[^\n]*:\s*[^\n]*\n((?:[ \t]+[^\n]*\n)+)",
        just_text,
    )
    assert win_tv_land is not None
    invoked_fns = set(re.findall(r"\b(tv-[a-z0-9-]+)\b", win_tv_land.group(1)))
    assert {"tv-tickets", "tv-sync-pine", "tv-audit"}.issubset(invoked_fns)
    assert invoked_fns.issubset(defined_fns), (
        f"Undefined Windows tv-land functions: {sorted(invoked_fns - defined_fns)}"
    )

    pwsh_exe = shutil.which("pwsh")
    if pwsh_exe is not None:
        ast_cmd = (
            "$ErrorActionPreference='Stop'; "
            "$tok=$null; $err=$null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile("
            f"'{ps1_path}',[ref]$tok,[ref]$err); "
            "if($err.Count -gt 0){ throw ($err | Out-String) }"
        )
        proc = subprocess.run(
            [pwsh_exe, "-NoProfile", "-Command", ast_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"tv_console.ps1 AST error: {proc.stderr or proc.stdout}"


def test_sunday_reopen_only_stages_observed_overnight_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    assert current_et_session(datetime(2026, 11, 29, 19, 59, 59, tzinfo=ny)) == "CLOSED"
    assert current_et_session(datetime(2026, 11, 29, 20, tzinfo=ny)) == "OVERNIGHT"
    # Sunday before Labor Day is not an XNYS Monday.
    assert current_et_session(datetime(2026, 9, 6, 20, tzinfo=ny)) == "CLOSED"

    now = datetime(2026, 11, 30, 1, 2, 10, tzinfo=UTC)
    rows = [
        {
            "symbol": sym,
            "last_price": 100,
            "side": "BUY",
            "spread_bps": 4.0,
            "rvol": 3.0,
            "mtf_aligned_count": 5,
            "vol_buildup_ratio": 2.0,
            "dollar_vol": 500_000_000,
            "vwap_extension_pct": 1.0,
            "bar_close_utc": ts,
        }
        for sym, ts in (
            ("STALE", "2026-11-27T17:59:00Z"),
            ("BOUNDARY", "2026-11-30T01:00:00Z"),  # minute began while CLOSED
            ("FUTURE", "2026-11-30T01:03:00Z"),
            ("NAIVE", "2026-11-30T01:01:00"),
            ("INVALID", "not a timestamp"),
            ("MISSING", None),
            ("PARTIAL", "2026-11-30T01:01:00.001Z"),
            ("SOXS", "2026-11-30T01:01:00Z"),
        )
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
        )
    )
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: int(now.timestamp()) * 10**9)
    summary = run_preset_setup_automation(manifest_dir=tmp_path, now_utc=now, live_intake=True)
    assert summary["newly_staged_symbols"] == ["SOXS"]
    (row,) = json.loads(Path(summary["staged_path"]).read_text())["presets"]
    assert row["ts_utc_ms"] == int(now.replace(minute=1, second=0).timestamp() * 1000)
    assert row["data_source"] == "alpaca_boats"
    # Scanner intake must not relax provenance on the external Pine webhook.
    with pytest.raises(ValueError, match="requires tradingview_pine_v6"):
        validate_tv_alert_payload(row, venue="ALPACA", live_intake=True)
    assert row["qty"] == 1 and row["semi_auto_confirmed"] is False
    profile = row["session_order_presets"]["OVERNIGHT"]
    assert profile["order_mode"] == "STOP_LIMIT" and profile["collar_bps"] == 50
    assert profile["outside_rth"] is True
    pack = tmp_path / "tv_sota_pack"
    assert str(tmp_path) not in (pack / "live_half_auto_tickets.json").read_text()


def test_bridge_rejects_late_prior_session_even_when_both_sessions_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Monday 19:59 ET AH bar arrives after 20:00 ET with the old 35bp collar.
    bar_ms = int(datetime(2026, 12, 1, 0, 59, tzinfo=UTC).timestamp() * 1000)
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bar_ms + 60_000) * 1_000_000)
    with pytest.raises(ValueError, match="current.*session"):
        validate_tv_alert_payload(
            _valid_alert(session="AFTER_HOURS", ts_utc_ms=bar_ms), live_intake=True
        )


def test_pine_bridge_requires_an_observed_minute_after_sunday_reopen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_ms = int(datetime(2026, 11, 30, 1, tzinfo=UTC).timestamp() * 1000)
    payload = _valid_alert(session="OVERNIGHT", limit_collar_bps=50, stop_price=138.6)
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (open_ms + 60_000) * 1_000_000)
    with pytest.raises(ValueError, match="minute began while XNYS was closed"):
        validate_tv_alert_payload({**payload, "ts_utc_ms": open_ms}, live_intake=True)
    row = validate_tv_alert_payload({**payload, "ts_utc_ms": open_ms + 60_000}, live_intake=True)
    assert row["session"] == "OVERNIGHT" and row["semi_auto_confirmed"] is False


def test_preview_rejects_inconsistent_route_and_session_collar() -> None:
    payload = _valid_alert(session="OVERNIGHT", limit_collar_bps=50, stop_price=138.6)
    for change in ({"venue": "ALPACA"}, {"venue_profile": "ALPACA_PAPER_1000"}):
        with pytest.raises(ValueError, match="routed venue"):
            validate_tv_alert_payload({**payload, **change}, venue="IBKR")
    with pytest.raises(ValueError, match="collar"):
        validate_tv_alert_payload({**payload, "limit_collar_bps": 35})


@pytest.mark.parametrize(
    "bad",
    [
        {"qty": True},
        {"qty": 2},
        {"qty": 1.5},
        {"semi_auto_confirmed": 0},
        {"semi_auto_confirmed": True},
        {"bar_confirmed": 1},
    ],
)
def test_bridge_does_not_coerce_staging_guards(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Invalid TV alert schema"):
        validate_tv_alert_payload(_valid_alert(**bad))


def test_tickets_cli_pack_follows_input_manifest_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.tv import tickets

    manifests = tmp_path / "isolated-input"
    manifests.mkdir()
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        scan_json({"generated_at_utc": datetime.now(UTC).isoformat(), "entries": []})
    )
    monkeypatch.setattr("sys.argv", ["tickets", "--manifest-dir", str(manifests)])
    monkeypatch.setattr(tickets, "DEFAULT_MANIFEST_DIR", tmp_path / "not-selected")
    tickets.main()
    pack = manifests / "tv_sota_pack"
    assert (pack / "live_half_auto_tickets.json").is_file()
    assert not (pack / "tv_watchlist_sync_payload.json").exists()
    assert not (pack / "tier0_sota_tv_watchlists_live.txt").exists()
    assert not (tmp_path / "not-selected").exists()
    required = {
        "live_half_auto_tickets.json",
        "LIVE_HALF_AUTO_ORDER_TICKETS.md",
        "tv_order_presets.json",
        "TV_ORDER_PRESET_CARDS.md",
        "tv_layout_blueprints.json",
        "TV_LAYOUT_AND_PRESET_QUICKSTART.md",
        "tv_alert_and_screener_blueprints.json",
        "tv_grand_rank_alerts.json",
        "TV_ALERTS_AND_SCREENER_PLAYBOOK.md",
        "tv_upstream_sota_convergence_manifest.json",
        "finos_tv_cockpit.json",
        "tier0_sota_tv_movers_first_live.txt",
        "tier0_sota_tv_landscape_extreme_movers_live.txt",
        "tier0_sota_tv_high_liq_mid_large_caps_live.txt",
    }
    artifacts = json.loads((pack / "tv_compounding_manifest.json").read_bytes())["artifacts"]
    assert required <= set(artifacts.values())
    assert all((pack / name).is_file() for name in required)
    retired = [pack / publisher.WATCH_FILE, pack / publisher.PAYLOAD_FILE]
    for path in retired:
        assert path.name not in artifacts.values()
        path.write_bytes(b"retired synthetic bytes")
    tickets.main()
    assert all(path.read_bytes() == b"retired synthetic bytes" for path in retired)

    from tier0_sota.live import execution

    assert execution.runner.refresh_tickets_from_paths is tickets.refresh_tickets_from_paths


def test_first_hint_watchlist_header_focus_selection_and_blueprints(tmp_path: Path) -> None:
    """Wave 11 pack emits ###00_FIRST_HINT_UNUSUAL_VOL, liquid focus, blueprints & convergence."""
    from tier0_sota.tv.bridge import validate_tv_alert_payload
    from tier0_sota.tv.tickets import refresh_tickets_from_paths

    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": now_utc.isoformat(),
                "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
                "macro_regime": {"regime": 1, "regime_label": "BULL"},
                "pin_symbols": ["NVDA"],
                "first_hint_summary": {
                    "schema_version": "tier0.first-hint-summary.v1",
                    "first_hint_count": 1,
                    "top_symbol": "NVDA",
                    "top_tv_symbol": "NASDAQ:NVDA",
                },
                "first_hint_unusual_volume_movers": [
                    {
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 135.0,
                        "daily_change_pct": 3.2,
                        "dollar_vol": 240_000_000.0,
                        "spread_bps": 6.5,
                        "tod_rvol": 3.4,
                    }
                ],
                "entries": [
                    {
                        "symbol": "AEHL",
                        "tv_symbol": "NASDAQ:AEHL",
                        "exchange": "NASDAQ",
                        "rank": 1,
                        "side": "BUY",
                        "last_price": 4.5,
                        "prior_close": 1.6,
                        "session_move_pct": 180.0,
                        "daily_change_pct": 180.0,
                        "rvol_normalized": 12.0,
                        "dollar_vol": 2_500_000.0,
                        "spread_bps": 119.0,
                        "natr_pct": 0.04,
                        "extreme_mover_eligible": True,
                        "bar_close_utc": "2026-10-15T14:30:00+00:00",
                    },
                    {
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "exchange": "NASDAQ",
                        "rank": 2,
                        "side": "BUY",
                        "last_price": 135.0,
                        "prior_close": 130.8,
                        "session_move_pct": 3.2,
                        "daily_change_pct": 3.2,
                        "rvol_normalized": 3.4,
                        "dollar_vol": 240_000_000.0,
                        "spread_bps": 6.5,
                        "natr_pct": 0.015,
                        "extreme_mover_eligible": False,
                        "bar_close_utc": "2026-10-15T14:30:00+00:00",
                    },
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

    wl_txt = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    wl_lines = [ln.strip() for ln in wl_txt.splitlines() if ln.strip()]
    assert wl_lines[0] == "###00_FIRST_HINT_UNUSUAL_VOL"
    assert "###01_LIVE_EXTREME_MOVERS_TOP" in wl_lines
    assert "###05_MACRO_REGIME_BREADTH" in wl_lines
    sym_lines = [ln for ln in wl_lines if not ln.startswith("###")]
    assert "NASDAQ:NVDA" in sym_lines
    assert all(":" in ln for ln in sym_lines)
    assert len(sym_lines) == len(set(sym_lines))

    bp = json.loads((out_dir / "tv_layout_blueprints.json").read_text(encoding="utf-8"))
    assert bp["primary_focus_symbol"] == "NASDAQ:NVDA"
    quickstart = (out_dir / "TV_LAYOUT_AND_PRESET_QUICKSTART.md").read_text(encoding="utf-8")
    assert "5/5" not in quickstart
    assert "(`10` tools" not in quickstart
    assert "`6/6` runtime config parity" not in quickstart
    assert "`UNVERIFIED` runtime config parity" in quickstart
    assert "https://www.tradingview.com/mcp/docs/" in quickstart
    assert "Deep Backtest" not in quickstart
    assert "(`12` zero-CDP" not in quickstart
    assert bp["mcp_ecosystem"]["local_mit_pine_mcp"]["tools_count"] is None
    assert bp["mcp_ecosystem"]["local_mit_pine_mcp"]["command"] is None
    assert "`just pine-ci` checks" in quickstart
    assert "uv run --offline --no-sync pytest -q tests/test_tv_pine_v6_and_bridge.py" in quickstart
    assert "can download" not in quickstart and "uvx --from" not in quickstart
    assert bp["mcp_ecosystem"]["user_official_tradingview_mcp"]["capabilities"] == [
        "list_watchlists",
        "get_watchlist",
        "list_alerts",
        "get_alerts",
        "get_alerts_log",
        "validate_pine_script",
    ]

    abp = json.loads(
        (out_dir / "tv_alert_and_screener_blueprints.json").read_text(encoding="utf-8")
    )
    assert abp["schema_version"] == "tier0.tv-alert-and-screener-blueprints.v1"
    assert abp["paper_only"] is True
    assert abp["semi_auto_confirmed"] is False
    assert abp["live_execution_enabled"] is False
    assert abp["qty"] == 1
    assert len(abp["tv_alert_v1_templates"]) == 5
    for tpl in abp["tv_alert_v1_templates"]:
        assert tpl["validated_by_bridge"] is True
        res = validate_tv_alert_payload(
            tpl["payload"], venue=tpl["payload"]["venue"], live_intake=False
        )
        assert res["semi_auto_confirmed"] is False
        assert res["qty"] == 1
    plot_titles = {p["plot_title"] for p in abp["pine_screener_plot_flags"]}
    assert plot_titles == {
        "T0_TA14_EARLY_TURN_SIG",
        "T0_TA14_VOL_DELTA",
        "T0_TA14_RVOL_BURST",
        "T0_TA14_VWAP_Z_DIST",
        "T0_TA14_TRACK_BADGE",
    }
    assert abp["decisive_min_score"] == 70.0
    assert isinstance(abp["decisive_candidates"], list)
    assert "disarmed_false_alarms_count" in abp
    assert (out_dir / "TV_ALERTS_AND_SCREENER_PLAYBOOK.md").is_file()

    conv = json.loads(
        (out_dir / "tv_upstream_sota_convergence_manifest.json").read_text(encoding="utf-8")
    )
    assert conv["schema_version"] == "tier0.tv-upstream-sota-convergence.v1"
    assert conv["generated_at_utc"].startswith("2026-10-15T14:30:10")
    assert conv["guardrails"]["risk_kernel_sha256_ok"] is True
    assert conv["guardrails"]["semi_auto_confirmed"] is False
    assert conv["guardrails"]["qty"] == 1
    assert conv["mcp_parity"]["runtime_configs_parity"] == "UNVERIFIED"
    assert conv["mcp_parity"]["pinescript_mcp"]["command"] is None
    assert (
        conv["official_tradingview_upstreams"]["official_pine_v6_libraries_and_standards"][
            "official_imports_verified"
        ]
        == []
    )
    assert (
        conv["official_tradingview_upstreams"]["official_pine_v6_libraries_and_standards"][
            "pinecoders_non_repainting_standards"
        ]["repo_to_pack_sha256_parity"]
        == "1/1_EXACT_MATCH"
    )
    for pack_file in (
        "tv_layout_blueprints.json",
        "TV_LAYOUT_AND_PRESET_QUICKSTART.md",
        "tv_alert_and_screener_blueprints.json",
        "TV_ALERTS_AND_SCREENER_PLAYBOOK.md",
        "tv_upstream_sota_convergence_manifest.json",
    ):
        assert ("/home/" + "sota/") not in (out_dir / pack_file).read_text(encoding="utf-8")


def test_tv_order_presets_dual_qty1_and_quality_scaled_cards() -> None:
    """Preset cards keep qty=1 baseline & semi_auto_confirmed=False while exposing scaled qty."""
    from tier0_sota.tv.tickets import (
        build_tv_order_presets,
        render_order_preset_cards_markdown,
    )

    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    tickets_doc = {
        "schema_version": "tier0.tv-half-auto-tickets.v1",
        "generated_at_utc": now_utc.isoformat(),
        "venue": "ALPACA",
        "tickets": [
            {
                "symbol": "NVDA",
                "tv_symbol": "NASDAQ:NVDA",
                "side": "BUY",
                "status": "READY",
                "order_type": "STOP_LIMIT",
                "entry_price": 135.0,
                "limit_price": 135.2,
                "stop_price": 132.5,
                "target_price": 141.0,
                "qty": 1,
                "semi_auto_confirmed": False,
                "rvol": 4.2,
                "dollar_vol": 320_000_000.0,
                "spread_bps": 4.0,
                "daily_change_pct": 4.1,
                "darkpool_trf_ratio": 0.48,
                "mtf_summary": {
                    "intervals_aligned_long": 5,
                    "mtf_alignment_score": 92.0,
                },
                "technical_alignment_score": 84.0,
            },
            {
                "symbol": "SMCP",
                "tv_symbol": "NASDAQ:SMCP",
                "side": "BUY",
                "status": "READY",
                "order_type": "STOP_LIMIT",
                "entry_price": 14.0,
                "limit_price": 14.08,
                "stop_price": 13.5,
                "target_price": 15.2,
                "qty": 1,
                "semi_auto_confirmed": False,
                "rvol": 4.2,
                "dollar_vol": 9_000_000.0,
                "spread_bps": 28.0,
                "daily_change_pct": 5.5,
                "darkpool_trf_ratio": 0.48,
                "vol_buildup_ratio": 2.1,
                "vwap_dist_pct": 1.0,
                "technical_alignment_score": 82.0,
                "mtf_summary": {
                    "intervals_aligned_long": 5,
                    "mtf_alignment_score": 90.0,
                },
            },
            {
                "symbol": "DRIFT",
                "tv_symbol": "NASDAQ:DRIFT",
                "side": "BUY",
                "status": "READY",
                "order_type": "STOP_LIMIT",
                "entry_price": 50.0,
                "limit_price": 50.1,
                "stop_price": 49.0,
                "target_price": 52.0,
                "qty": 1,
                "semi_auto_confirmed": False,
                "rvol": 1.05,
                "dollar_vol": 20_000_000.0,
                "spread_bps": 8.0,
                "daily_change_pct": 0.9,
                "mtf_summary": {
                    "intervals_aligned_long": 1,
                    "mtf_alignment_score": 30.0,
                },
            },
        ],
    }
    presets = build_tv_order_presets(tickets_doc)
    cards = {c["symbol"]: c for c in presets["symbol_order_cards"]}

    nvda = cards["NVDA"]
    assert nvda["qty"] == 1
    assert nvda["baseline_qty"] == 1
    assert nvda["semi_auto_confirmed"] is False
    assert nvda["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert nvda["decisive_confidence_score"] >= 70.0
    assert nvda["recommended_qty_25k"] > 1
    assert nvda["recommended_qty_100k"] > nvda["recommended_qty_25k"]

    smcp = cards["SMCP"]
    assert smcp["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert smcp["recommended_qty_25k"] == 1
    assert smcp["recommended_qty_100k"] == 1
    assert smcp["hold"] is True and smcp["action_gate"] == "HOLD"
    assert smcp["suggested_qty"] == 0 and smcp["recommended_cash_alloc_pct"] == 0

    drift = cards["DRIFT"]
    assert drift["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert drift["recommended_qty_25k"] == 0
    assert presets["disarmed_false_alarms_count"] >= 1

    cards_md = render_order_preset_cards_markdown(presets)
    assert "`qty=1`" in cards_md
    assert "Decisive / Quality / Scaled Size" in cards_md
    assert f"`{nvda['recommended_qty_25k']}`/`{nvda['recommended_qty_100k']}` sh" in cards_md

    # Verify exact 15-column GFM table alignment across header, separator, and rows (plus empty).
    card_sec = cards_md.split("## Per-Symbol TradingView Order Panel Cards", 1)[1].split(
        "## Session eligibility for paper review", 1
    )[0]
    table_lines = [ln for ln in card_sec.splitlines() if ln.startswith("|")]
    assert len(table_lines) >= 3
    smcp_line = next(line for line in table_lines if "NASDAQ:SMCP" in line)
    assert "**HOLD**" in smcp_line and "`suggested_qty=0`" in smcp_line
    for ln in table_lines:
        assert ln.count("|") - 1 == 15, f"Expected 15 GFM columns, got: {ln}"
    empty_md = render_order_preset_cards_markdown({"symbol_order_cards": []})
    empty_sec = empty_md.split("## Per-Symbol TradingView Order Panel Cards", 1)[1].split(
        "## Session eligibility for paper review", 1
    )[0]
    for ln in [row for row in empty_sec.splitlines() if row.startswith("|")]:
        assert ln.count("|") - 1 == 15

    # Small-cap ticket using entry_price=$6 must NOT inherit NVDA focus_px=$135.
    from tier0_sota.tv.tickets import build_tv_alert_and_screener_blueprints

    abp = build_tv_alert_and_screener_blueprints(
        {
            "venue": "ALPACA",
            "tickets": [
                {
                    "symbol": "PENY",
                    "side": "BUY",
                    "entry_price": 6.0,
                    "rvol": 4.5,
                    "dollar_vol": 25_000_000.0,
                    "spread_bps": 6.0,
                    "daily_change_pct": 5.0,
                    "darkpool_trf_ratio": 0.48,
                    "vwap_dist_pct": 1.0,
                    "technical_alignment_score": 82.0,
                    "mtf_summary": {"intervals_aligned_long": 5, "mtf_alignment_score": 92.0},
                }
            ],
        },
        now_utc=now_utc,
    )
    peny_rows = [c for c in abp["decisive_candidates"] if c["symbol"] == "PENY"]
    assert len(peny_rows) == 1
    assert peny_rows[0]["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"


def test_grand_market_ranking_sync_watchlists_alerts_and_convergence_parity(
    tmp_path: Path,
) -> None:
    """Verify Grand Ranking focus selection, ###00..###02 watchlists, alerts, and auth parity."""
    from tier0_sota.tv.bridge import TvAlertV1, validate_tv_alert_payload
    from tier0_sota.tv.tickets import (
        _select_primary_focus_symbol,
    )

    now_utc = datetime(2026, 10, 15, 14, 30, 10, tzinfo=UTC)
    grand_ranking = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now_utc.isoformat(),
        "active_session": "RTH",
        "macro_regime": {"regime": 1, "regime_label": "BULL"},
        "universe_scanned": 12002,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847",
        "summary": {
            "total_candidates": 5,
            "top_ranked_count": 4,
            "early_momentum_count": 2,
            "at_reversal_count": 1,
            "approaching_reversal_count": 1,
            "extreme_vol_max_leverage_eligible_count": 1,
            "disarmed_count": 2,
            # Intentionally poisoned summary focus to verify disarmed MU is never picked.
            "primary_focus_symbol": "NASDAQ:MU",
        },
        "top_candidates": [
            {
                "grand_rank": 1,
                "symbol": "NVDA",
                "tv_symbol": "NASDAQ:NVDA",
                "exchange": "NASDAQ",
                "side": "BUY",
                "opportunity_track": "EARLY_MOMENTUM_IGNITION",
                "grand_rank_score": 94.2,
                "confidence_score": 91.5,
                "confidence_tier": "DECISIVE_TIER_S",
                "opportunity_quality_score": 93.0,
                "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                "last_price": 138.4,
                "dollar_vol": 420_000_000.0,
                "spread_bps": 4.2,
                "natr_pct": 0.014,
                "playback_scarcity": {
                    "scarcity_tier": "RICH",
                    "playback_events_n": 710,
                    "mtf_intervals_available": ["1m", "5m", "15m", "1h", "1D"],
                    "mtf_coverage_ratio": 1.0,
                    "shrunk_hit_1r_rate": 0.72,
                    "shrunk_rule612_survival_rate": 0.84,
                    "shrunk_reconcile_hit_rate": 0.66,
                    "playback_confidence": 0.91,
                },
                "volume_breakpoint": {
                    "tod_rvol": 4.4,
                    "bar_vol_ratio": 3.1,
                    "vol_zscore": 3.6,
                    "vol_buildup_ratio": 2.4,
                    "hidden_volume_ratio": 2.1,
                    "darkpool_trf_ratio": 0.46,
                    "extreme_early_vol_breakpoint": True,
                },
                "reversal_convergence": {
                    "reversal_stage": "NONE",
                    "reversal_direction": "NONE",
                    "reversal_proximity_score": 18.0,
                    "vwap_dist_natr": 0.9,
                    "wick_rejection_ratio": 0.12,
                    "reconcile_level_px": 136.5,
                    "reconcile_distance_pct": 1.37,
                    "reconcile_confidence": 0.45,
                    "auto_reverse_ready": False,
                },
                "auto_leverage_plan": {
                    "max_leverage_eligible": True,
                    "leverage_stage": "STAGE_1_ETF_PROXY",
                    "resolved_symbol": "NVDL",
                    "target_leverage_factor": 2.0,
                    "blocked_reason": None,
                },
                "lossless_protection": {
                    "entry_px": 138.4,
                    "initial_stop_px": 136.32,
                    "stop_pct": 0.015,
                    "non_noise_min_trail_pct": 0.0042,
                    "be_plus_fee_px": 138.54,
                    "lock_1r_px": 139.34,
                    "lock_2r_px": 141.21,
                    "lock_3r_px": 143.29,
                    "session_order_mode": "STOP_MARKET",
                    "unprotected_shares_count": 0,
                },
            },
            {
                "grand_rank": 2,
                "symbol": "AMD",
                "tv_symbol": "NASDAQ:AMD",
                "exchange": "NASDAQ",
                "side": "BUY",
                "opportunity_track": "EARLY_MOMENTUM_IGNITION",
                "grand_rank_score": 85.4,
                "confidence_score": 82.0,
                "confidence_tier": "CONFIDENT_TIER_A",
                "opportunity_quality_score": 84.0,
                "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                "last_price": 154.0,
                "dollar_vol": 180_000_000.0,
                "spread_bps": 6.0,
                "natr_pct": 0.016,
                "playback_scarcity": {"scarcity_tier": "MID", "playback_events_n": 180},
                "volume_breakpoint": {"tod_rvol": 2.9, "extreme_early_vol_breakpoint": True},
                "reversal_convergence": {
                    "reversal_stage": "NONE",
                    "reconcile_level_px": 151.8,
                },
                "auto_leverage_plan": {
                    "max_leverage_eligible": False,
                    "leverage_stage": "BASE_1X",
                    "resolved_symbol": "AMD",
                    "target_leverage_factor": 1.0,
                },
                "lossless_protection": {
                    "entry_px": 154.0,
                    "initial_stop_px": 151.7,
                    "non_noise_min_trail_pct": 0.0045,
                    "unprotected_shares_count": 0,
                },
            },
            {
                "grand_rank": 3,
                "symbol": "TSLA",
                "tv_symbol": "NASDAQ:TSLA",
                "exchange": "NASDAQ",
                "side": "SELL",
                "opportunity_track": "AT_DECISIVE_REVERSAL",
                "grand_rank_score": 89.1,
                "confidence_score": 88.0,
                "confidence_tier": "DECISIVE_TIER_S",
                "opportunity_quality_score": 87.5,
                "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                "last_price": 258.0,
                "dollar_vol": 390_000_000.0,
                "spread_bps": 5.0,
                "natr_pct": 0.021,
                "playback_scarcity": {"scarcity_tier": "RICH", "playback_events_n": 680},
                "volume_breakpoint": {"tod_rvol": 3.8, "vol_zscore": 3.2},
                "reversal_convergence": {
                    "reversal_stage": "AT_DECISIVE_REVERSAL",
                    "reversal_direction": "SHORT",
                    "reversal_proximity_score": 92.5,
                    "vwap_dist_natr": 2.6,
                    "wick_rejection_ratio": 0.52,
                    "reconcile_level_px": 251.2,
                    "reconcile_distance_pct": 2.64,
                    "reconcile_confidence": 0.84,
                    "auto_reverse_ready": True,
                },
                "auto_leverage_plan": {
                    "max_leverage_eligible": True,
                    "leverage_stage": "STAGE_1_ETF_PROXY",
                    "resolved_symbol": "TSLQ",
                    "target_leverage_factor": 2.0,
                },
                "lossless_protection": {
                    "entry_px": 258.0,
                    "initial_stop_px": 261.8,
                    "non_noise_min_trail_pct": 0.005,
                    "be_plus_fee_px": 257.7,
                    "lock_1r_px": 256.2,
                    "lock_2r_px": 252.5,
                    "lock_3r_px": 248.8,
                    "unprotected_shares_count": 0,
                },
            },
            {
                "grand_rank": 4,
                "symbol": "PLTR",
                "tv_symbol": "NASDAQ:PLTR",
                "exchange": "NASDAQ",
                "side": "SELL",
                "opportunity_track": "APPROACHING_REVERSAL_POINT",
                "grand_rank_score": 76.2,
                "confidence_score": 74.0,
                "confidence_tier": "APPROACHING_WATCH",
                "opportunity_quality_score": 78.0,
                "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                "last_price": 62.5,
                "dollar_vol": 95_000_000.0,
                "spread_bps": 7.5,
                "natr_pct": 0.018,
                "playback_scarcity": {"scarcity_tier": "SCARCE", "playback_events_n": 32},
                "volume_breakpoint": {"tod_rvol": 2.3, "vol_zscore": 1.9},
                "reversal_convergence": {
                    "reversal_stage": "APPROACHING_REVERSAL_POINT",
                    "reversal_direction": "SHORT",
                    "reversal_proximity_score": 74.0,
                    "vwap_dist_natr": 1.75,
                    "reconcile_level_px": 60.8,
                    "reconcile_distance_pct": 2.72,
                    "reconcile_confidence": 0.68,
                    "auto_reverse_ready": False,
                },
                "auto_leverage_plan": {
                    "max_leverage_eligible": False,
                    "leverage_stage": "SCARCITY_CAPPED_1X",
                    "resolved_symbol": "PLTR",
                    "target_leverage_factor": 1.0,
                },
                "lossless_protection": {
                    "entry_px": 62.5,
                    "initial_stop_px": 63.4,
                    "non_noise_min_trail_pct": 0.0048,
                    "unprotected_shares_count": 0,
                },
            },
        ],
        "tracks": {
            "early_momentum_ignition": [],
            "at_decisive_reversal": [],
            "approaching_reversal_point": [],
        },
        "disarmed_candidates": [
            {
                "symbol": "MU",
                "tv_symbol": "NASDAQ:MU",
                "confidence_tier": "DISARMED_FALSE_ALARM",
                "expected_edge_bps": -14.5,
                "disarm_reasons": ["NEGATIVE_EDGE_PREWALL", "MTF_CONFLUENCE_WEAK"],
            },
            {
                "symbol": "WIDESPR",
                "tv_symbol": "NASDAQ:WIDESPR",
                "spread_bps": 64.0,
                "disarm_reasons": ["WIDE_SPREAD_NOISE(64.0bps)"],
            },
        ],
    }
    grand_ranking["tracks"]["early_momentum_ignition"] = [
        grand_ranking["top_candidates"][0],
        grand_ranking["top_candidates"][1],
    ]
    grand_ranking["tracks"]["at_decisive_reversal"] = [grand_ranking["top_candidates"][2]]
    grand_ranking["tracks"]["approaching_reversal_point"] = [grand_ranking["top_candidates"][3]]

    movers_doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_utc.isoformat(),
        "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
        "macro_regime": {"regime": 1, "regime_label": "BULL"},
        "first_hint_summary": {"top_symbol": "MU", "top_tv_symbol": "NASDAQ:MU"},
        "first_hint_unusual_volume_movers": [
            {
                "symbol": "MU",
                "tv_symbol": "NASDAQ:MU",
                "exchange": "NASDAQ",
                "side": "BUY",
                "last_price": 108.0,
                "daily_change_pct": 2.2,
                "dollar_vol": 90_000_000.0,
                "spread_bps": 8.0,
                "tod_rvol": 2.9,
                "confidence_tier": "DISARMED_FALSE_ALARM",
                "disarm_reasons": ["NEGATIVE_EDGE_PREWALL"],
            },
            {
                "symbol": "WIDESPR",
                "tv_symbol": "NASDAQ:WIDESPR",
                "exchange": "NASDAQ",
                "side": "BUY",
                "last_price": 22.0,
                "daily_change_pct": 4.0,
                "dollar_vol": 15_000_000.0,
                "spread_bps": 64.0,
                "tod_rvol": 3.5,
            },
        ],
        "entries": [],
        "grand_market_ranking": grand_ranking,
    }
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(scan_json(movers_doc), encoding="utf-8")

    # Seed ground-truth tv_mcp_sync_receipt.json with nested official_tv_mcp + pine validations.
    out_dir = tmp_path / "tv_sota_pack"
    out_dir.mkdir(parents=True, exist_ok=True)
    omni_sha = hashlib.sha256(
        (REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine").read_bytes()
    ).hexdigest()
    (out_dir / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-mcp-sync-receipt.v1",
                "official_tv_mcp": {
                    "server_name": "TradingView MCP Server",
                    "endpoint": "https://mcp.tradingview.com/mcp",
                    "authenticated": True,
                    "status": "AUTHENTICATED_VERIFIED_LIVE",
                    "checked_at_utc": "2026-10-15T14:25:00+00:00",
                    "verbatim_error": None,
                    "cloud_compiler_status": "VERIFIED_LIVE_CLOUD_SYNC",
                },
                "pinescript_reference_mcp": {
                    "package": "pinescript-mcp==0.7.7",
                    "status": "VERIFIED_PASS",
                    "valid_count": 49,
                    "invalid_count": 0,
                },
                "pine_cloud_validations": {
                    "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine": {
                        "script_id": "USER;pure_upstream",
                        "runtime_verified_today": True,
                        "verified_at_utc": now_utc.isoformat(),
                        "sha256": omni_sha,
                        "status": "PASS",
                        "error_count": 0,
                    },
                    "pine/retired_stale_shadow.pine": {
                        "script_id": "USER;retired",
                        "sha256": "0" * 64,
                        "status": "PASS",
                        "error_count": 0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    assert _select_primary_focus_symbol([], [], movers=movers_doc) == "NASDAQ:NVDA"

    _, wl_payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_utc,
    )

    txt = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    assert lines[0] == "###00_GRAND_RANK_TOP_DECISIVE"
    assert "###01_EARLY_MOMENTUM_IGNITION" in lines
    assert "###02_DECISIVE_REVERSAL_WATCH" in lines
    assert lines.index("###00_GRAND_RANK_TOP_DECISIVE") < lines.index(
        "###01_EARLY_MOMENTUM_IGNITION"
    )
    assert lines.index("###01_EARLY_MOMENTUM_IGNITION") < lines.index(
        "###02_DECISIVE_REVERSAL_WATCH"
    )
    assert "NASDAQ:MU" not in txt
    assert "NASDAQ:WIDESPR" not in txt
    assert "NASDAQ:NVDA" in txt and "NASDAQ:TSLA" in txt and "NASDAQ:PLTR" in txt

    assert set(wl_payload["watchlist_sections"].keys()) == {
        "###00_GRAND_RANK_TOP_DECISIVE",
        "###01_EARLY_MOMENTUM_IGNITION",
        "###02_DECISIVE_REVERSAL_WATCH",
    }
    assert "NASDAQ:MU" not in wl_payload["watchlists"]["active"]["symbols"]
    assert "NASDAQ:WIDESPR" not in wl_payload["watchlists"]["active"]["symbols"]
    assert {"MU", "WIDESPR"}.issubset(set(wl_payload["quarantined_disarmed_symbols"]))

    bp = json.loads((out_dir / "tv_layout_blueprints.json").read_text(encoding="utf-8"))
    assert bp["primary_focus_symbol"] == "NASDAQ:NVDA"

    alerts_doc = json.loads((out_dir / "tv_grand_rank_alerts.json").read_text(encoding="utf-8"))
    assert alerts_doc["schema_version"] == "tier0.tv-grand-rank-alerts.v1"
    assert alerts_doc["paper_only"] is True
    assert alerts_doc["semi_auto_confirmed"] is False
    assert alerts_doc["live_execution_enabled"] is False
    assert alerts_doc["qty"] == 1
    assert alerts_doc["unprotected_shares_count"] == 0
    assert alerts_doc["disarmed_quarantined_count"] == 2
    assert alerts_doc["counts_by_alert_type"] == {
        "EARLY_EXTREME_VOL_BREAKPOINT": 2,
        "APPROACHING_REVERSAL_EARLY_WARN": 1,
        "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE": 1,
    }
    for alert_item in alerts_doc["alerts"]:
        assert alert_item["symbol"] not in {"MU", "WIDESPR"}
        assert alert_item["semi_auto_confirmed"] is False
        assert alert_item["qty"] == 1
        assert alert_item["unprotected_shares_count"] == 0
        payload = alert_item["payload"]
        TvAlertV1.model_validate(payload)
        validate_tv_alert_payload(payload, venue=payload["venue"], live_intake=False)
        mtr = payload["momentum_trigger_reason"]
        assert mtr["reconcile_target_price"] > 0
        assert mtr["scarcity_tier"] in {"RICH", "MID", "SCARCE", "ULTRA_SCARCE"}
        assert mtr["auto_leverage_stage"]
        assert mtr["lossless_trailing_stops"]["unprotected_shares_count"] == 0

    conv = json.loads(
        (out_dir / "tv_upstream_sota_convergence_manifest.json").read_text(encoding="utf-8")
    )
    tv_mcp = conv["official_tradingview_upstreams"]["tradingview_official_mcp"]
    assert tv_mcp["authenticated"] is True
    assert tv_mcp["status"] == "AUTHENTICATED_VERIFIED_LIVE"
    assert (
        tv_mcp["cloud_pine_compiles"]["pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine"][
            "sha256_matches_cloud"
        ]
        is False
    )
    assert "pine/retired_stale_shadow.pine" not in tv_mcp["cloud_pine_compiles"]
    assert tv_mcp["cloud_pine_all_sha256_matched"] is False
    assert conv["mcp_parity"]["local_mcp_parity"]["pinescript_mcp"]["valid_functions"] == 49


def test_pine_v6_grand_ranking_reconcile_plots_and_alerts() -> None:
    """Pure-upstream companion exports 5 T0_TA14_* plots & 3 display alerts; bridge validates."""
    from tier0_sota.tv.bridge import TvAlertV1, validate_tv_alert_payload

    pure_path = REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
    assert sorted((REPO_ROOT / "pine").rglob("*.pine")) == [pure_path]
    src = pure_path.read_text(encoding="utf-8")
    assert src.startswith("//@version=6")
    assert "barstate.isconfirmed" in src
    assert "barmerge.gaps_off" in src
    assert "barmerge.lookahead_off" in src
    for title in (
        "T0_TA14_EARLY_TURN_SIG",
        "T0_TA14_VOL_DELTA",
        "T0_TA14_RVOL_BURST",
        "T0_TA14_VWAP_Z_DIST",
        "T0_TA14_TRACK_BADGE",
    ):
        assert f'title="{title}"' in src
    for ac_title in (
        "PURE_UPSTREAM_EARLY_IGNITION_LONG",
        "PURE_UPSTREAM_EARLY_IGNITION_SHORT",
        "PURE_UPSTREAM_CHASE_EXHAUSTION_WARN",
    ):
        assert ac_title in src

    parsed = {
        "schema_version": "tier0.tv-alert.v1",
        "alert_id": "b0123456789abcde",
        "symbol": "NVDA",
        "ts_utc_ms": 1795747260000,
        "bar_confirmed": True,
        "side": "SELL",
        "qty": 1,
        "venue": "IBKR",
        "venue_profile": "IBKR_PAPER_4002",
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "trigger_price": 138.4,
        "stop_price": 140.47,
        "stop_distance_pct": 0.014957,
        "limit_collar_bps": 0,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.014,
        "min_trailing_pct": 0.0042,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "tier0_grand_rank",
        "semi_auto_confirmed": False,
        "setup_archetype": "PEAK_REVERSAL",
        "calibrated_category": "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
        "macro_regime": 1,
        "rvol": 4.2,
        "script_kind": "indicator",
        "order_preset_id": "AUTO_REGIME_ADAPTIVE",
        "shortable": True,
        "easy_to_borrow": True,
        "data_source": "tradingview_pine_v6",
        "momentum_trigger_reason": {
            "trigger_type": "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
            "reversal_stage": "AT_DECISIVE_REVERSAL",
            "reconcile_reversal": True,
            "reconcile_target_price": 136.5,
            "vwap_distance_natr": 2.4,
        },
    }
    TvAlertV1.model_validate(parsed)
    staged = validate_tv_alert_payload(parsed, venue="IBKR")
    assert staged["semi_auto_confirmed"] is False
    assert staged["qty"] == 1
    assert staged["momentum_trigger_reason"]["reconcile_target_price"] == pytest.approx(136.5)


def test_wave3_dual_watchlists_mega_trend_alerts_and_1000rpm_gain_protect(
    tmp_path: Path,
) -> None:
    """Wave-3A consumes dual lists + MTF 5/5 mega-trend + 1000-RPM gain-protect contract."""
    from tier0_sota.tv.bridge import TvAlertV1, validate_tv_alert_payload

    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    out_dir = tmp_path / "tv_sota_pack"
    now = datetime(2026, 10, 15, 14, 30, 0, tzinfo=UTC)

    mega_nvda = {
        "grand_rank": 1,
        "symbol": "NVDA",
        "tv_symbol": "NASDAQ:NVDA",
        "side": "BUY",
        "opportunity_track": "EARLY_MOMENTUM_IGNITION",
        "grand_rank_score": 96.4,
        "confidence_score": 92.8,
        "confidence_tier": "DECISIVE_TIER_S",
        "opportunity_quality_score": 94.0,
        "symbol_quality_tier": "MID_LARGE_LIQUID",
        "last_price": 141.5,
        "dollar_vol": 980_000_000.0,
        "spread_bps": 2.5,
        "natr_pct": 0.018,
        "early_momentum_rocket": False,
        "list_memberships": ["MEGA_TREND_MTF_UNANIMOUS", "LOSSLESS_HIGH_LIQ_MID_LARGE_CAPS"],
        "mtf_mega_trend": {
            "aligned": True,
            "agreement_ratio": 1.0,
            "aligned_intervals_count": 5,
            "total_intervals": 5,
            "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
            "direction": "LONG",
        },
        "lossless_1000rpm_plan": {
            "venue_profile": "ALPACA_PAPER_1000",
            "max_rpm": 1000,
            "exit_reserve_rpm": 100,
            "ratchet_cadence_secs": 0.75,
            "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
            "fast_sell_reentry_profile": "LIQUID_MID_LARGE_TRAIL_ONLY",
            "size_cap_policy": "STANDARD_STAGE",
            "unprotected_shares_count": 0,
        },
        "lossless_protection": {
            "entry_px": 141.5,
            "initial_stop_px": 139.0,
            "stop_pct": 0.0177,
            "non_noise_min_trail_pct": 0.0055,
            "be_plus_fee_px": 141.65,
            "lock_1r_px": 142.8,
            "lock_2r_px": 145.1,
            "lock_3r_px": 148.0,
            "session_order_mode": "STOP_MARKET",
        },
    }
    rocket_reto = {
        "grand_rank": 2,
        "symbol": "RETO",
        "tv_symbol": "NASDAQ:RETO",
        "side": "BUY",
        "opportunity_track": "EARLY_MOMENTUM_IGNITION",
        "grand_rank_score": 89.0,
        "confidence_score": 84.5,
        "confidence_tier": "CONFIDENT_TIER_A",
        "opportunity_quality_score": 86.0,
        "symbol_quality_tier": "SMALL_CAP_ROCKET",
        "last_price": 5.48,
        "dollar_vol": 28_500_000.0,
        "spread_bps": 12.0,
        "natr_pct": 0.045,
        "early_momentum_rocket": True,
        "list_memberships": ["LANDSCAPE_EXTREME_MOVERS", "MEGA_TREND_MTF_UNANIMOUS"],
        "mtf_mega_trend": {
            "aligned": True,
            "agreement_ratio": 1.0,
            "aligned_intervals_count": 5,
            "total_intervals": 5,
            "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
            "direction": "LONG",
        },
        "lossless_1000rpm_plan": {
            "venue_profile": "ALPACA_PAPER_1000",
            "max_rpm": 1000,
            "exit_reserve_rpm": 100,
            "ratchet_cadence_secs": 0.60,
            "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
            "fast_sell_reentry_profile": "FAST_SELL_PEAK_LOCK_REENTRY",
            "size_cap_policy": "LIQUIDITY_TIER_CAP",
            "unprotected_shares_count": 0,
        },
        "lossless_protection": {
            "entry_px": 5.48,
            "initial_stop_px": 5.38,
            "stop_pct": 0.0182,
            "non_noise_min_trail_pct": 0.009,
        },
    }
    rev_tsla = {
        "grand_rank": 3,
        "symbol": "TSLA",
        "tv_symbol": "NASDAQ:TSLA",
        "side": "SELL",
        "opportunity_track": "AT_DECISIVE_REVERSAL",
        "grand_rank_score": 85.2,
        "confidence_score": 82.0,
        "confidence_tier": "DECISIVE_TIER_S",
        "symbol_quality_tier": "MID_LARGE_LIQUID",
        "last_price": 261.2,
        "dollar_vol": 720_000_000.0,
        "spread_bps": 3.0,
        "list_memberships": ["LOSSLESS_HIGH_LIQ_MID_LARGE_CAPS"],
        "reversal_convergence": {
            "reversal_stage": "AT_DECISIVE_REVERSAL",
            "reversal_direction": "SHORT",
            "reconcile_level_px": 256.8,
            "reconcile_distance_pct": 1.68,
            "reconcile_confidence": 0.88,
            "vwap_dist_natr": 2.4,
            "auto_reverse_ready": True,
        },
    }
    wide_junk = {
        "grand_rank": 4,
        "symbol": "JUNK",
        "tv_symbol": "NASDAQ:JUNK",
        "side": "BUY",
        "opportunity_track": "EARLY_MOMENTUM_IGNITION",
        "last_price": 12.0,
        "spread_bps": 62.0,
        "list_memberships": ["LANDSCAPE_EXTREME_MOVERS"],
    }
    neg_mu = {
        "symbol": "MU",
        "tv_symbol": "NASDAQ:MU",
        "side": "BUY",
        "opportunity_track": "DISARMED",
        "disarmed": True,
        "confidence_tier": "DISARMED_FALSE_ALARM",
        "disarm_reasons": ["NEGATIVE_EDGE_DISARMED"],
        "last_price": 98.0,
    }
    grand_ranking = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "summary": {
            "primary_focus_symbol": "NASDAQ:NVDA",
            "mega_trend_unanimous_count": 2,
            "landscape_extreme_movers_count": 1,
            "lossless_high_liq_mid_large_caps_count": 2,
            "disarmed_count": 2,
        },
        "top_candidates": [mega_nvda, rocket_reto, rev_tsla, wide_junk],
        "tracks": {
            "early_momentum_ignition": [mega_nvda, rocket_reto],
            "at_decisive_reversal": [rev_tsla],
            "approaching_reversal_point": [],
            "mega_trend_mtf_unanimous": [mega_nvda, rocket_reto],
        },
        "landscape_extreme_movers": [rocket_reto, wide_junk],
        "lossless_high_liq_mid_large_caps": [mega_nvda, rev_tsla],
        "disarmed_candidates": [neg_mu, wide_junk],
    }
    (tmp_path / "1000rpm_lossless_workflow_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.1000rpm-lossless-workflow.v1",
                "venue_profile": "ALPACA_PAPER_1000",
                "rate_budgets": {"total_rpm_budget": 1000, "exit_reserve_rpm": 120},
                "cadence": {
                    "fast_gain_lock_cadence_secs": 0.60,
                    "trailing_ratchet_cadence_secs": 0.75,
                },
                "grand_ranking_gain_protect": {
                    "available": True,
                    "mega_trend_unanimous_count": 2,
                    "landscape_extreme_movers_count": 1,
                    "lossless_high_liq_mid_large_caps_count": 2,
                    "landscape_rocket_cadence_secs": 0.60,
                    "mid_large_cap_cadence_secs": 0.75,
                    "exit_reserve_rpm": 120,
                    "unprotected_shares_count": 0,
                    "top_mega_trend_symbols": ["NVDA", "RETO"],
                    "top_landscape_extreme_symbols": ["RETO"],
                    "top_high_liq_mid_large_symbols": ["NVDA", "TSLA"],
                },
            }
        ),
        encoding="utf-8",
    )
    movers_doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now.isoformat(),
        "macro_regime": {"regime": 1, "label": "RISK_ON"},
        "entries": [
            {
                "symbol": "NVDA",
                "exchange": "NASDAQ",
                "last_price": 141.5,
                "dollar_vol": 980_000_000.0,
                "score": 96.4,
            },
            {
                "symbol": "RETO",
                "exchange": "NASDAQ",
                "last_price": 5.48,
                "dollar_vol": 28_500_000.0,
                "score": 89.0,
            },
            {
                "symbol": "JUNK",
                "exchange": "NASDAQ",
                "last_price": 12.0,
                "spread_bps": 62.0,
                "score": 99.0,
            },
            {
                "symbol": "MU",
                "exchange": "NASDAQ",
                "last_price": 98.0,
                "edge_bps": -15.0,
                "score": 70.0,
            },
        ],
        "grand_market_ranking": grand_ranking,
    }
    movers_path.write_text(scan_json(movers_doc), encoding="utf-8")

    _, wl_payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now,
    )

    txt = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    idx_mega = txt.index("###00_GRAND_RANK_MEGA_TREND_TOP")
    idx_land = txt.index("###01_LANDSCAPE_EXTREME_MOVERS")
    idx_mid = txt.index("###02_LOSSLESS_HIGH_LIQ_MID_LARGE_CAPS")
    idx_rev = txt.index("###03_DECISIVE_REVERSAL_WATCH")
    assert idx_mega < idx_land < idx_mid < idx_rev
    assert "JUNK" not in txt
    assert "NASDAQ:MU" not in txt

    land_txt = (out_dir / "tier0_sota_tv_landscape_extreme_movers_live.txt").read_text(
        encoding="utf-8"
    )
    assert "###00_LANDSCAPE_EXTREME_MOVERS_24X5" in land_txt
    assert "NASDAQ:RETO" in land_txt
    assert "JUNK" not in land_txt

    mid_txt = (out_dir / "tier0_sota_tv_high_liq_mid_large_caps_live.txt").read_text(
        encoding="utf-8"
    )
    assert "###00_HIGH_LIQ_MID_LARGE_CAPS" in mid_txt
    assert "NASDAQ:NVDA" in mid_txt
    assert "NASDAQ:TSLA" in mid_txt
    assert "NASDAQ:RETO" not in mid_txt
    assert "landscape_extreme_movers" in wl_payload["watchlists"]
    assert "lossless_high_liq_mid_large_caps" in wl_payload["watchlists"]
    assert wl_payload["watchlists"]["landscape_extreme_movers"]["symbols"] == ["NASDAQ:RETO"]
    assert wl_payload["watchlists"]["lossless_high_liq_mid_large_caps"]["symbols"] == [
        "NASDAQ:NVDA",
        "NASDAQ:TSLA",
    ]
    assert wl_payload["1000rpm_gain_protect"]["exit_reserve_rpm"] == 120
    assert wl_payload["1000rpm_gain_protect"]["unprotected_shares_count"] == 0
    assert (
        "tier0_sota_tv_landscape_extreme_movers_live.txt"
        in wl_payload["sync_file_urls"]["landscape_extreme_movers"]
    )
    assert len(wl_payload["mega_trend_mtf_unanimous"]) == 2

    alerts_doc = json.loads((out_dir / "tv_grand_rank_alerts.json").read_text(encoding="utf-8"))
    assert alerts_doc["paper_only"] is True
    assert alerts_doc["semi_auto_confirmed"] is False
    assert alerts_doc["live_execution_enabled"] is False
    assert alerts_doc["qty"] == 1
    assert alerts_doc["unprotected_shares_count"] == 0
    assert alerts_doc["counts_by_alert_type"]["MEGA_TREND_MTF_UNANIMOUS"] == 2
    mega_alerts = [a for a in alerts_doc["alerts"] if a["alert_type"] == "MEGA_TREND_MTF_UNANIMOUS"]
    assert {a["symbol"] for a in mega_alerts} == {"NVDA", "RETO"}
    for ma in mega_alerts:
        TvAlertV1.model_validate(ma["payload"])
        validated = validate_tv_alert_payload(ma["payload"], venue="ALPACA")
        assert validated["semi_auto_confirmed"] is False
        assert validated["qty"] == 1
        assert (
            validated["momentum_trigger_reason"]["mtf_mega_trend"]["aligned_intervals_count"] == 5
        )

    comp_doc = json.loads((out_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert (
        comp_doc["artifacts"]["landscape_extreme_movers_watchlist_txt"]
        == "tier0_sota_tv_landscape_extreme_movers_live.txt"
    )
    assert (
        comp_doc["artifacts"]["high_liq_mid_large_caps_watchlist_txt"]
        == "tier0_sota_tv_high_liq_mid_large_caps_live.txt"
    )

    pure_src = (
        REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
    ).read_text(encoding="utf-8")
    assert 'title="T0_TA14_EARLY_TURN_SIG"' in pure_src
    assert "PURE_UPSTREAM_EARLY_IGNITION_LONG" in pure_src
    assert "PURE_UPSTREAM_EARLY_IGNITION_SHORT" in pure_src

    sh_src = (REPO_ROOT / "scripts" / "tv_console.sh").read_text(encoding="utf-8")
    assert "tv_copy_landscape_watchlist()" in sh_src
    assert "tv_copy_high_liq_watchlist()" in sh_src


def test_r4_p1_4_rth_ticket_and_grand_rank_producers_agree_on_entry_limit_stop(
    tmp_path: Path,
) -> None:
    """P1-4: build_half_auto_tickets cards and grand-rank blueprints agree on RTH 98.05/101.94."""
    from tier0_sota.tv.tickets import (
        build_half_auto_tickets,
        build_tv_alert_and_screener_blueprints,
    )

    rth_now = datetime(2026, 11, 25, 15, 0, 10, tzinfo=UTC)
    rth_bar = "2026-11-25T15:00:00Z"
    movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": "2026-11-25T15:00:05Z",
        "feed_sources": ["alpaca_sip"],
        "macro_regime": {"regime": 0, "regime_label": "NEUTRAL"},
        "entries": [
            {
                "symbol": "LONGX",
                "score": 85.0,
                "dollar_vol": 50_000_000.0,
                "last_price": 100.00,
                "prior_close": 95.00,
                "session_move_pct": 5.26,
                "rvol_normalized": 3.5,
                "natr_pct": 0.035,
                "side": "BUY",
                "extreme_mover_eligible": True,
                "bar_close_utc": rth_bar,
                "shortable": True,
                "easy_to_borrow": True,
            },
            {
                "symbol": "SHORTX",
                "score": 84.0,
                "dollar_vol": 50_000_000.0,
                "last_price": 100.00,
                "prior_close": 105.00,
                "session_move_pct": -4.76,
                "rvol_normalized": 3.5,
                "natr_pct": 0.035,
                "side": "SELL",
                "peak_confirmed": True,
                "extreme_mover_eligible": True,
                "bar_close_utc": rth_bar,
                "shortable": True,
                "easy_to_borrow": True,
            },
        ],
    }

    doc = build_half_auto_tickets(movers, venue="ALPACA", now_utc=rth_now)
    by_sym = {t["symbol"]: t for t in doc["tickets"]}
    assert by_sym["LONGX"]["stop_now"] == pytest.approx(98.05)
    assert by_sym["LONGX"]["tv_alert_preset"]["stop_price"] == pytest.approx(98.05)
    assert by_sym["LONGX"]["session_order_presets"]["RTH"]["initial_stop_price"] == pytest.approx(
        98.05
    )

    assert by_sym["SHORTX"]["stop_now"] == pytest.approx(101.94)
    assert by_sym["SHORTX"]["tv_alert_preset"]["stop_price"] == pytest.approx(101.94)
    assert by_sym["SHORTX"]["session_order_presets"]["RTH"]["initial_stop_price"] == pytest.approx(
        101.94
    )

    # build_tv_alert_and_screener_blueprints must not raise on $100 RTH BUY/SELL grand ranks.
    grand = {
        "top_candidates": [
            {
                "symbol": "LONGX",
                "side": "BUY",
                "grand_rank": 1,
                "grand_rank_score": 91.0,
                "last_price": 100.00,
                "natr_pct": 0.035,
                "shortable": True,
                "easy_to_borrow": True,
                "lossless_protection": {"entry_px": 100.00, "initial_stop_px": 98.00},
            },
            {
                "symbol": "SHORTX",
                "side": "SELL",
                "grand_rank": 2,
                "grand_rank_score": 90.0,
                "last_price": 100.00,
                "natr_pct": 0.035,
                "shortable": True,
                "easy_to_borrow": True,
                "lossless_protection": {"entry_px": 100.00, "initial_stop_px": 102.00},
            },
        ]
    }
    bp = build_tv_alert_and_screener_blueprints(doc, grand_ranking=grand, now_utc=rth_now)
    alerts_by_sym = {a["symbol"]: a for a in bp["grand_rank_alerts"]}
    assert alerts_by_sym["LONGX"]["payload"]["stop_price"] == pytest.approx(98.05)
    assert alerts_by_sym["SHORTX"]["payload"]["stop_price"] == pytest.approx(101.94)

    # Card display, sizing distance, the card's own alert preset and the grand-rank alert all
    # carry the one stop the nested executable RTH preset accepts.
    for sym, stop in (("LONGX", 98.05), ("SHORTX", 101.94)):
        card = by_sym[sym]
        assert card["stop_now_pct"] == pytest.approx(abs(100.0 - stop))
        assert alerts_by_sym[sym]["payload"]["stop_price"] == card["tv_alert_preset"]["stop_price"]

    # Stage only the scan cards. The grand-rank examples are display only.
    wl_path = tmp_path / "wl_r4_p1_4.json"
    wl_doc = {
        "entries": [
            {"symbol": "LONGX", "shortable": True, "easy_to_borrow": True},
            {"symbol": "SHORTX", "shortable": True, "easy_to_borrow": True},
        ]
    }
    wl_path.write_text(json.dumps(wl_doc), encoding="utf-8")
    staged_path = tmp_path / "staged_r4_p1_4.json"
    for sym, stop in (("LONGX", 98.05), ("SHORTX", 101.94)):
        payload = alerts_by_sym[sym]["payload"]
        validated = validate_tv_alert_payload(payload, watchlist_manifest=wl_doc, venue="ALPACA")
        assert validated["stop_price"] == pytest.approx(stop)
        staged = stage_tv_alert_preset(
            by_sym[sym]["tv_alert_preset"],
            origin=PresetOrigin.SCAN,
            staged_path=staged_path,
            watchlist_path=wl_path,
            venue="ALPACA",
        )
        assert staged["session_order_presets"]["RTH"]["initial_stop_price"] == pytest.approx(stop)
    assert {p["symbol"] for p in json.loads(staged_path.read_text("utf-8"))["presets"]} == {
        "LONGX",
        "SHORTX",
    }

    # An invalid wire override is still rejected: the pre-fix trigger-based stops.
    for sym, bad_stop in (("LONGX", 98.00), ("SHORTX", 102.00)):
        bad = {**alerts_by_sym[sym]["payload"], "stop_price": bad_stop}
        with pytest.raises(ValueError, match="exceeds immutable risk cap"):
            validate_tv_alert_payload(bad, watchlist_manifest=wl_doc, venue="ALPACA")

    # Sub-penny last prices under $20: Rule-612 rounding puts the 5 bps RTH entry limit on the
    # near side of the trigger ($10.00 for a $10.0049 BUY, $10.01 for a $10.0095 SELL), so a stop
    # capped from that limit alone would be more than 2% from the trigger. The producers use
    # the tighter of the two capped stops, and card, alert and nested RTH preset still agree.
    off_tick = {
        **movers,
        "entries": [
            {**movers["entries"][0], "symbol": "OFFL", "last_price": 10.0049, "prior_close": 9.5},
            {**movers["entries"][1], "symbol": "OFFS", "last_price": 10.0095, "prior_close": 10.5},
        ],
    }
    off_doc = build_half_auto_tickets(off_tick, venue="ALPACA", now_utc=rth_now)
    off_by_sym = {t["symbol"]: t for t in off_doc["tickets"]}
    off_wl = {
        "entries": [
            {"symbol": sym, "shortable": True, "easy_to_borrow": True} for sym in ("OFFL", "OFFS")
        ]
    }
    for sym, trigger, stop in (("OFFL", 10.0049, 9.81), ("OFFS", 10.0095, 10.20)):
        card = off_by_sym[sym]
        assert card["stop_now"] == pytest.approx(stop)
        assert card["tv_alert_preset"]["stop_price"] == pytest.approx(stop)
        assert card["session_order_presets"]["RTH"]["initial_stop_price"] == pytest.approx(stop)
        assert abs(trigger - stop) / trigger <= 0.02
        validated = validate_tv_alert_payload(
            {k: v for k, v in card["tv_alert_preset"].items() if k in TvAlertV1.model_fields},
            watchlist_manifest=off_wl,
            venue="ALPACA",
        )
        assert validated["stop_price"] == pytest.approx(stop)


def test_r4_p1_4_live_intake_accepts_the_alpaca_rth_entry_limit_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-4: live intake accepts the entry-limit stop the Alpaca RTH producers now emit.

    The gate used to demand the trigger-based stop exactly, so a producer on the entry-limit
    base (preset setup automation runs with live intake) would have every RTH candidate dropped.
    """
    from tier0_sota.tv import bridge as tv_bridge

    # Fixed instants on 2026-11-25: 14:35:00Z (09:35 ET, RTH) and 12:35:00Z (07:35 ET, PRE_MARKET).
    rth_ms = int(datetime(2026, 11, 25, 14, 35, 0, tzinfo=UTC).timestamp() * 1000)
    pre_ms = int(datetime(2026, 11, 25, 12, 35, 0, tzinfo=UTC).timestamp() * 1000)
    bar_ms = rth_ms
    monkeypatch.setattr(tv_bridge.time, "time_ns", lambda: (rth_ms + 5_000) * 1_000_000)

    wl_doc = {
        "entries": [
            {
                "symbol": "NVDA",
                "shortable": True,
                "easy_to_borrow": True,
                "borrow_source": "alpaca_paper_asset",
                "borrow_as_of_utc": datetime.fromtimestamp(bar_ms / 1000, tz=UTC).isoformat(),
            }
        ]
    }

    def intake(
        schedule: str,
        natr: float,
        trigger: float,
        stop: float,
        *,
        venue: str = "ALPACA",
        side: str = "BUY",
        session: str = "RTH",
    ) -> float:
        alert = _valid_alert(
            ts_utc_ms=bar_ms,
            side=side,
            venue=venue,
            venue_profile="ALPACA_PAPER_1000" if venue == "ALPACA" else "IBKR_PAPER_4002",
            session=session,
            order_type="STOP_MARKET" if session == "RTH" else "STOP_LIMIT",
            trigger_price=trigger,
            stop_price=stop,
            limit_collar_bps=0.0 if session == "RTH" else 35.0,
            trailing_schedule=schedule,
            natr_pct=natr,
        )
        staged = validate_tv_alert_payload(
            alert, watchlist_manifest=wl_doc, venue=venue, live_intake=True
        )
        return float(staged["stop_price"])

    refused = "Stop disagrees with Rule-612 initial stop"
    tight, wide = ("tight_near_lossless", 0.012), ("wide_natr_adaptive", 0.035)

    # 1.5% schedule at $100: entry limit $100.05 -> $98.55; the trigger-based $98.50 stays accepted.
    assert intake(*tight, 100.0, 98.55) == 98.55
    assert intake(*tight, 100.0, 98.50) == 98.50
    # 2% schedule: only the entry-limit stop is within the cap of the $100.05 / $99.95 limit.
    assert intake(*wide, 100.0, 98.05) == 98.05
    assert intake(*wide, 100.0, 101.94, side="SELL") == 101.94
    with pytest.raises(ValueError, match="exceeds immutable risk cap"):
        intake(*wide, 100.0, 98.00)
    # Any other stop is refused.
    for schedule, stop in ((tight, 98.60), (wide, 98.20)):
        with pytest.raises(ValueError, match=refused):
            intake(*schedule, 100.0, stop)

    # A sub-penny trigger whose entry limit rounds to its near side ($10.00 for $10.0049): the
    # stop capped from that limit alone ($9.80 at 2%, $9.85 at 1.5%) is looser than the cap from
    # the trigger and is refused. Only the tighter one is accepted.
    assert intake(*wide, 10.0049, 9.81) == 9.81
    assert intake(*tight, 10.0049, 9.86) == 9.86
    with pytest.raises(ValueError, match=r"Stop distance 0\.0204\d+ exceeds 0\.0200"):
        intake(*wide, 10.0049, 9.80)
    with pytest.raises(ValueError, match=refused):
        intake(*tight, 10.0049, 9.85)

    # The entry-limit base is Alpaca RTH only: IBKR RTH and Alpaca PRE_MARKET keep the trigger base.
    assert intake(*tight, 100.0, 98.50, venue="IBKR") == 98.50
    with pytest.raises(ValueError, match=refused):
        intake(*tight, 100.0, 98.55, venue="IBKR")
    monkeypatch.setattr(tv_bridge.time, "time_ns", lambda: (pre_ms + 5_000) * 1_000_000)
    bar_ms = pre_ms
    _, profiles = tv_bridge._eng.select_pooled_trailing_schedule(Decimal("0.012"))
    pre_prof = tv_bridge._eng.get_session_protection_profile("PRE_MARKET", profiles)
    from_trigger = tv_bridge._risk.compute_capped_stop_price(
        Decimal("100"), "LONG", max_loss_pct=pre_prof.initial_max_loss_pct
    )
    from_limit = tv_bridge._risk.compute_capped_stop_price(
        tv_bridge._eng.compute_collared_entry_limit_price(
            Decimal("100"), "LONG", pre_prof.limit_collar_pct
        ),
        "LONG",
        max_loss_pct=pre_prof.initial_max_loss_pct,
    )
    assert from_limit != from_trigger
    assert intake(*tight, 100.0, float(from_trigger), session="PRE_MARKET") == float(from_trigger)
    with pytest.raises(ValueError, match=refused):
        intake(*tight, 100.0, float(from_limit), session="PRE_MARKET")


@pytest.mark.parametrize("command", ["watchlist-payload", "copy-watchlist"])
def test_retired_console_display_commands_refuse_existing_pack_files(tmp_path, command):
    pack = tmp_path / "manifests" / "tv_sota_pack"
    pack.mkdir(parents=True)
    for name in (publisher.WATCH_FILE, publisher.PAYLOAD_FILE):
        (pack / name).write_bytes(b"fictional retired content")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is unavailable")
    result = subprocess.run(
        [bash, str(REPO_ROOT / "scripts" / "tv_console.sh"), command],
        env={**os.environ, "TIER0_DATA_ROOT": str(tmp_path), "TIER0_PACK_DIR": str(pack)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout) == (1, "")
    assert "matching receipts" in result.stderr
    assert {f.name: f.read_bytes() for f in pack.iterdir()} == {
        publisher.WATCH_FILE: b"fictional retired content",
        publisher.PAYLOAD_FILE: b"fictional retired content",
    }


def test_item400_f2_reconcile_target_price_exemption_and_endpoint_key_words() -> None:
    """Finding 2: reconcile_target_price passes 5 port numbers; endpoint words stay refused."""
    for port_num in (4001, 7496, 8796, 8798, 9223):
        for val in (port_num, float(port_num)):
            alert = _valid_alert(
                symbol="FQZA",
                momentum_trigger_reason={
                    "alert_type": "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
                    "reversal_stage": "AT_DECISIVE_REVERSAL",
                    "reconcile_target_price": val,
                },
            )
            refuse_live_endpoints(alert)
            staged = validate_tv_alert_payload(alert, venue="IBKR", live_intake=False)
            assert staged["momentum_trigger_reason"]["reconcile_target_price"] == val

    # A price key under a parent that names an endpoint keeps its refusal.
    for parent in ("endpoint", "target", "host", "broker_cfg"):
        with pytest.raises(ValueError, match="live broker endpoint"):
            refuse_live_endpoints({parent: {"reconcile_target_price": 4001}})

    # Every word listed in _ENDPOINT_KEY_RE still refuses forbidden port numbers.
    kept_words = (
        "port",
        "ports",
        "endpoint",
        "endpoints",
        "host",
        "hosts",
        "url",
        "urls",
        "uri",
        "uris",
        "cdp",
        "broker",
        "gateway",
        "socket",
        "addr",
        "address",
        "target",
        "proxy",
        "relay",
        "webhook",
        "server",
        "listen",
        "bind",
    )
    for word in kept_words:
        with pytest.raises(ValueError, match="live broker endpoint"):
            refuse_live_endpoints({f"cfg_{word}_val": 4001})
    with pytest.raises(ValueError, match="live broker endpoint"):
        refuse_live_endpoints({"momentum_trigger_reason": {"target_leverage_factor": 4001.0}})


def test_item400_f2_refresh_pack_atomic_on_alert_refusal(tmp_path: Path) -> None:
    """Finding 2: Refusal in alert build keeps all regenerated pack files from the prior run."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    manifest_dir.mkdir(parents=True)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    t1 = datetime(2025, 10, 15, 15, 30, 5, tzinfo=UTC)
    t2 = datetime(2025, 10, 15, 15, 31, 5, tzinfo=UTC)

    def _mk_movers(symbol: str, *, bar_iso: str, target_lev: float) -> dict[str, Any]:
        return {
            "schema_version": "tier0.whole-market-movers.v2",
            "generated_at_utc": bar_iso,
            "feed_sources": ["alpaca_sip"],
            "macro_regime": {"regime": 1, "regime_label": "RISK_ON"},
            "entries": [
                {
                    "rank": 1,
                    "symbol": symbol,
                    "exchange": "NASDAQ",
                    "side": "BUY",
                    "last_price": 120.0,
                    "session_move_pct": 4.2,
                    "change_pct": 4.2,
                    "rvol_normalized": 3.5,
                    "natr_pct": 0.014,
                    "dollar_vol": 45_000_000.0,
                    "spread_bps": 4.0,
                    "extreme_mover_eligible": True,
                    "watch_tier": "TECHNICAL_BREAKOUT_LEADER",
                    "bar_close_utc": bar_iso,
                }
            ],
            "grand_market_ranking": {
                "schema_version": "tier0.grand-market-ranking.v1",
                "generated_at_utc": bar_iso,
                "top_candidates": [
                    {
                        "symbol": symbol,
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "grand_rank": 1,
                        "grand_rank_score": 92.0,
                        "confidence_score": 88.0,
                        "confidence_tier": "DECISIVE_TIER_S",
                        "opportunity_track": "EARLY_EXTREME_VOL_BREAKPOINT",
                        "last_price": 120.0,
                        "natr_pct": 0.014,
                        "auto_leverage_plan": {
                            "leverage_stage": "BASE_1X",
                            "resolved_symbol": symbol,
                            "target_leverage_factor": target_lev,
                        },
                        "reversal_convergence": {
                            "reconcile_level_px": 4001.0,
                            "reversal_stage": "NONE",
                        },
                    }
                ],
            },
        }

    # Prior run succeeds (including reconcile_target_price = 4001.0!).
    movers_path.write_text(
        scan_json(_mk_movers("FQZB", bar_iso="2025-10-15T15:30:00+00:00", target_lev=1.0)),
        encoding="utf-8",
    )
    refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=pack_dir,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=t1,
    )
    compounding_before = json.loads(
        (pack_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8")
    )
    artifacts = compounding_before["artifacts"]
    governed_files = [
        fname
        for key, fname in artifacts.items()
        if key not in {"audit_duckdb", "audit_parquet", "mcp_sync_receipt_json"}
        and not str(fname).startswith("..")
    ]
    governed_files.append("tv_compounding_manifest.json")
    prior_snapshots = {
        fname: (pack_dir / fname).read_bytes() for fname in sorted(set(governed_files))
    }
    assert len(prior_snapshots) >= 15

    # Second run carries a forbidden port under a kept key (target_leverage_factor = 4001.0).
    movers_path.write_text(
        scan_json(_mk_movers("FQZC", bar_iso="2025-10-15T15:31:00+00:00", target_lev=4001.0)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="live broker endpoint"):
        refresh_tickets_from_paths(
            movers_path=movers_path,
            out_dir=pack_dir,
            venue="IBKR",
            venue_profile="IBKR_PAPER_4002",
            now_utc=t2,
        )

    fault = json.loads((pack_dir / "tv_mcp_sync_receipt.json").read_bytes())
    assert fault["complete"] is False and fault["error"] == "ValueError"
    # Every other regenerated document must remain byte-identical and none missing.
    for fname, expected_bytes in prior_snapshots.items():
        target_path = pack_dir / fname
        assert target_path.is_file(), f"Missing regenerated pack file after refusal: {fname}"
        assert target_path.read_bytes() == expected_bytes, (
            f"Mixed-generation write detected in {fname} after alert-build refusal"
        )


def test_item400_f2_explicit_refusal_reporting_in_prune_and_preset_setup(
    tmp_path: Path,
) -> None:
    """Finding 2: Prune and re-validation report refused counts and reasons explicitly."""
    import duckdb

    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    staged_path = pack_dir / "staged_tv_presets.json"
    now_dt = datetime(2025, 10, 15, 15, 30, 5, tzinfo=UTC)  # RTH
    bar_ms = int(datetime(2025, 10, 15, 15, 30, 0, tzinfo=UTC).timestamp() * 1000)

    valid_expired = validate_tv_alert_payload(
        _valid_alert(
            symbol="FQZE",
            session="PRE_MARKET",
            order_type="STOP_LIMIT",
            limit_collar_bps=35.0,
            trigger_price=100.0,
            stop_price=98.75,
            ts_utc_ms=bar_ms,
        ),
        venue="IBKR",
    )
    tainted_expired = {
        **validate_tv_alert_payload(
            _valid_alert(
                symbol="FQZD",
                session="PRE_MARKET",
                order_type="STOP_LIMIT",
                limit_collar_bps=35.0,
                trigger_price=100.0,
                stop_price=98.75,
                ts_utc_ms=bar_ms,
            ),
            venue="IBKR",
        ),
        "alert_id": "deadbeef11223344",
        "momentum_trigger_reason": {"port": 4001},
    }
    missing_fields_expired = {
        "alert_id": "1111222233334444",
        "symbol": "",
        "session": "PRE_MARKET",
        "venue_profile": "IBKR_PAPER_4002",
        "qty": 1,
        "semi_auto_confirmed": False,
    }
    bad_qty_legacy = {
        **valid_expired,
        "alert_id": "5555666677778888",
        "symbol": "FQZQ",
        "qty": 2,
    }
    staged_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "presets": [
                    valid_expired,
                    tainted_expired,
                    missing_fields_expired,
                    bad_qty_legacy,
                ],
            }
        ),
        encoding="utf-8",
    )
    prune_res = prune_and_archive_staged_presets(
        staged_path=staged_path,
        manifest_dir=manifest_dir,
        now_utc=now_dt,
        active_session="RTH",
    )
    assert prune_res["archived_count"] == 1
    assert prune_res["refused_count"] == 3
    refused_by_id = {r["alert_id"]: r for r in prune_res["refused_records"]}
    assert "live broker endpoint" in refused_by_id["deadbeef11223344"]["reason"]
    assert "Missing required alert fields" in refused_by_id["1111222233334444"]["reason"]
    assert "Invalid semi_auto_confirmed or qty" in refused_by_id["5555666677778888"]["reason"]
    with duckdb.connect(str(pack_dir / "tv_half_auto_audit.duckdb"), read_only=True) as conn:
        archived_ids = {
            r[0] for r in conn.execute("SELECT alert_id FROM tv_staged_presets").fetchall()
        }
    assert archived_ids == {valid_expired["alert_id"]}

    # Path 2: run_preset_setup_automation reports re-validation refusals and reasons.
    tainted_current = {
        **_valid_alert(
            symbol="FQZF",
            session="RTH",
            order_type="STOP_MARKET",
            limit_collar_bps=0.0,
            trigger_price=100.0,
            stop_price=98.5,
            ts_utc_ms=bar_ms,
        ),
        "venue_profile": "IBKR_PAPER_4002",
        "alert_id": "aabbccdd11223344",
        "staged_at_utc": now_dt.isoformat(),
        "momentum_trigger_reason": {"port": 4001},
    }
    staged_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "presets": [tainted_current],
            }
        ),
        encoding="utf-8",
    )
    setup_res = run_preset_setup_automation(
        manifest_dir=manifest_dir,
        out_dir=pack_dir,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=now_dt,
        live_intake=False,
    )
    assert setup_res["revalidation_refused_count"] == 1
    assert setup_res["revalidation_refused"][0]["symbol"] == "FQZF"
    assert setup_res["revalidation_refused"][0]["alert_id"] == "aabbccdd11223344"
    assert "live broker endpoint" in setup_res["revalidation_refused"][0]["reason"]


def test_item400_f4_pack_payloads_have_stable_key_sets_and_pass_schemas(tmp_path: Path) -> None:
    """Finding 4 & 3: Pack wire templates pass schema_v1 and grand-rank payloads pass staged."""
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    manifest_dir.mkdir(parents=True)
    movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
    fixed_now = datetime(2025, 10, 15, 15, 30, 5, tzinfo=UTC)
    bar_iso = "2025-10-15T15:30:00+00:00"
    movers_path.write_text(
        scan_json(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "generated_at_utc": bar_iso,
                "feed_sources": ["alpaca_sip"],
                "macro_regime": {"regime": 1, "regime_label": "RISK_ON"},
                "entries": [
                    {
                        "rank": 1,
                        "symbol": "FQZM",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 110.0,
                        "session_move_pct": 3.8,
                        "change_pct": 3.8,
                        "rvol_normalized": 3.2,
                        "natr_pct": 0.014,
                        "dollar_vol": 30_000_000.0,
                        "spread_bps": 4.0,
                        "extreme_mover_eligible": True,
                        "watch_tier": "TECHNICAL_BREAKOUT_LEADER",
                        "bar_close_utc": bar_iso,
                    }
                ],
                "grand_market_ranking": {
                    "schema_version": "tier0.grand-market-ranking.v1",
                    "generated_at_utc": bar_iso,
                    "top_candidates": [
                        {
                            "symbol": "FQZM",
                            "exchange": "NASDAQ",
                            "side": "BUY",
                            "grand_rank": 1,
                            "grand_rank_score": 90.0,
                            "confidence_score": 86.0,
                            "confidence_tier": "DECISIVE_TIER_S",
                            "opportunity_track": "EARLY_EXTREME_VOL_BREAKPOINT",
                            "last_price": 110.0,
                            "natr_pct": 0.014,
                            "reversal_convergence": {
                                "reconcile_level_px": 108.5,
                                "reversal_stage": "NONE",
                            },
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=pack_dir,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        now_utc=fixed_now,
    )
    schema_v1 = json.loads(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(encoding="utf-8")
    )
    staged_schema = json.loads(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "staged_preset_v1.schema.json").read_text(
            encoding="utf-8"
        )
    )
    wire_validator = jsonschema.Draft202012Validator(schema_v1)
    staged_validator = jsonschema.Draft202012Validator(staged_schema)

    bp = json.loads(
        (pack_dir / "tv_alert_and_screener_blueprints.json").read_text(encoding="utf-8")
    )
    assert bp["tv_alert_v1_templates"]
    for tpl in bp["tv_alert_v1_templates"]:
        wire_payload = tpl["payload"]
        assert all(v is not None for v in wire_payload.values())
        assert list(wire_validator.iter_errors(wire_payload)) == []
        TvAlertV1.model_validate(wire_payload)

    grand_doc = json.loads((pack_dir / "tv_grand_rank_alerts.json").read_text(encoding="utf-8"))
    assert grand_doc["alerts"]
    for entry in grand_doc["alerts"]:
        staged_payload = entry["payload"]
        assert all(v is not None for v in staged_payload.values())
        assert list(staged_validator.iter_errors(staged_payload)) == []
        TvAlertV1.model_validate(staged_payload)


def test_sync_pine_scripts_resolves_repo_root_and_cwd_from_sealed_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    """Sealed src/-only releases lack release/pine; sync must resolve TIER0_REPO_ROOT or cwd."""
    import tier0_sota.tv.tickets as tickets_mod

    expected = {
        name: hashlib.sha256(
            (REPO_ROOT / "pine" / tickets_mod.CANONICAL_PINE_REL_PATHS[name]).read_bytes()
        ).hexdigest()
        for name in tickets_mod.CANONICAL_PINE_SCRIPTS
    }
    sealed_missing_pine = tmp_path / "tier0-live-releases" / "current" / "pine"
    monkeypatch.setattr(tickets_mod, "_REPO_PINE_DIR", sealed_missing_pine)
    monkeypatch.setattr(
        tickets_mod,
        "_REPO_PINE_OMNI_PATH",
        sealed_missing_pine / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine",
    )

    # 1. Explicit missing repo_pine_dir stays fail-closed (no unintended fallback).
    explicit_missing_out = tmp_path / "pack_explicit_missing"
    assert (
        tickets_mod.sync_pine_scripts_to_pack(
            explicit_missing_out, repo_pine_dir=tmp_path / "does_not_exist"
        )
        == {}
    )

    # 2. TIER0_REPO_ROOT fallback (even from an unrelated cwd) syncs canonical pure-upstream Pine.
    unrelated_cwd = tmp_path / "elsewhere"
    unrelated_cwd.mkdir()
    monkeypatch.chdir(unrelated_cwd)
    monkeypatch.setenv("TIER0_REPO_ROOT", str(REPO_ROOT))
    out_env = tmp_path / "pack_env"
    shas_env = tickets_mod.sync_pine_scripts_to_pack(out_env)
    assert shas_env == expected
    for name, digest in expected.items():
        assert hashlib.sha256((out_env / name).read_bytes()).hexdigest() == digest

    # 3. WorkingDirectory fallback (matches 90-frozen-release-observe.conf repo cwd).
    monkeypatch.delenv("TIER0_REPO_ROOT", raising=False)
    monkeypatch.chdir(REPO_ROOT)
    out_cwd = tmp_path / "pack_cwd"
    shas_cwd = tickets_mod.sync_pine_scripts_to_pack(out_cwd)
    assert shas_cwd == expected

    import errno

    from tests.tv_pack_fixtures import available_scan

    now = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
    movers = tmp_path / "movers.json"
    scan = available_scan({"entries": []}, now)
    movers.write_text(json.dumps(scan))
    name = next(iter(expected))
    receipt = "tv_mcp_sync_receipt.json"

    def publish(pack: Path) -> dict[str, Any]:
        return refresh_tickets_from_paths(movers_path=movers, out_dir=pack, now_utc=now)

    with subtests.test("release identity"):
        assert expected == tickets_mod.PINE_SHA256
        assert {p.name for p in (REPO_ROOT / "pine").rglob("*.pine")} == set(expected)
        git = shutil.which("git")
        assert git
        committed = subprocess.check_output(
            [git, "ls-tree", "-r", "--name-only", "HEAD", "--", "pine"],
            cwd=REPO_ROOT,
            text=True,
            timeout=5,
        )
        assert {
            Path(path).name: hashlib.sha256(
                subprocess.check_output([git, "show", f"HEAD:{path}"], cwd=REPO_ROOT, timeout=5)
            ).hexdigest()
            for path in committed.splitlines()
            if path.lower().endswith(".pine")
        } == expected
    with subtests.test("missing git"), monkeypatch.context() as local:
        local.setattr(
            subprocess, "check_output", lambda *a, **kw: pytest.fail("refresh spawned Git")
        )
        assert publish(tmp_path / "nogit")["ok"]
    with subtests.test("receipt freshness"):
        pack = tmp_path / "clock"
        result = publish(pack)
        for seconds, reason in ((180, None), (181, "STALE_PACK"), (-6, "INVALID_PACK_CLOCK")):
            state, docs = tickets_mod.read_ticket_pack(
                pack, now_utc=now + timedelta(seconds=seconds)
            )
            assert state["reason"] == reason and state["age_secs"] == seconds
            assert bool(docs) == (reason is None)
        state, docs = tickets_mod.read_ticket_pack(
            pack, refresh=dict(result, pack_id="other"), now_utc=now
        )
        assert state["reason"] == "PACK_GENERATION_MISMATCH" and not docs
    with subtests.test("dirty checkout"), monkeypatch.context() as local:
        clone = tmp_path / "dirty"
        shutil.copytree(REPO_ROOT / "pine", clone / "pine")
        (clone / "pine" / tickets_mod.CANONICAL_PINE_REL_PATHS[name]).write_text("wrong")
        local.chdir(clone)
        result = publish(tmp_path / "not-created")
        assert name in result["mismatched_pine_files"]
        assert (
            "the checkout's script is not the one this release was built with" in result["reason"]
        )
        assert not (tmp_path / "not-created").exists()
    for variant in ("link", "extra", "race", "full"):
        with subtests.test(variant=variant), monkeypatch.context() as local:
            pack = tmp_path / variant
            pack.mkdir()
            login = {"authenticated": True, "status": "OK"}
            evidence = {"official_tv_mcp": login, "scripts": {name: {"status": "PASS"}}}
            (pack / receipt).write_text(json.dumps(evidence))
            if variant == "link":
                (pack / "linked").symlink_to(out_env, target_is_directory=True)
            if variant == "extra":
                (pack / "rogue.pine").write_text("old")
            replace = os.replace

            def disrupt(
                src: Any,
                dst: Any,
                variant: str = variant,
                pack: Path = pack,
                replace: Any = replace,
            ) -> None:
                if Path(dst).name == "live_half_auto_tickets.json":
                    if variant == "full":
                        raise OSError(errno.ENOSPC, "full")
                    if variant == "race":
                        (pack / name).write_text("tampered")
                        (pack / "late.PINE").write_text("extra")
                replace(src, dst)

            local.setattr(os, "replace", disrupt)
            if variant == "full":
                with pytest.raises(OSError):
                    publish(pack)
                assert not list(pack.glob("tmp*"))
            else:
                assert publish(pack).get("ok") is False
            saved = json.loads((pack / receipt).read_bytes())
            assert saved["ok"] is False and saved["complete"] is False
            assert all(saved[key] == val for key, val in evidence.items())
    for patch in [
        dict(schema_version="bad"),
        dict(status="UNAVAILABLE"),
        dict(ranked_count=42),
        dict(status="AVAILABLE", reason="FEED_BOUNDARY_FIRST_MINUTE_NO_BARS"),
        dict(status="AVAILABLE", scan_clock_evidence={}),
    ]:
        with subtests.test(patch=patch):
            movers.write_text(json.dumps(scan | patch))
            invalid = tmp_path / "invalid"
            assert publish(invalid).get("ok") is False
            assert not (invalid / "live_half_auto_tickets.json").exists()

    # 4. Compounding & convergence manifests preserve 1/1 parity under a sealed release.
    stub_doc: dict[str, Any] = {
        "generated_at_et": "2026-09-15T10:30:00-04:00",
        "active_session": "RTH",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_200",
        "tickets": [],
        "standby_presets": [],
        "staged_count": 0,
    }
    comp = tickets_mod.build_tv_compounding_manifest(stub_doc)
    assert comp["pine_shas"] == expected
    assert comp["pine_omni_sha256"] == expected["tier0_pure_upstream_sota_24x5.pine"]

    conv = tickets_mod.build_tv_upstream_sota_convergence_manifest(
        stub_doc,
        pine_shas=shas_cwd,
        now_utc=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
    )
    pine_std = conv["official_tradingview_upstreams"]["official_pine_v6_libraries_and_standards"][
        "pinecoders_non_repainting_standards"
    ]
    assert pine_std["repo_to_pack_sha256_parity"] == "1/1_EXACT_MATCH"
    assert pine_std["pine_v6_suite_shas"] == expected


def test_summarize_early_mover_tuning_supports_prewall_calibration_and_blocks_exposed_holdout() -> (
    None
):
    """Pre-wall calibration keys populate summary cleanly; exposed 2026-10-02..15 fails closed."""
    from tier0_sota.tv.tickets import (
        _summarize_early_mover_tuning,
        build_finos_tv_cockpit,
        build_tv_compounding_manifest,
    )

    prewall_cal = {
        "schema_version": "tier0.prewall-early-mover-calibration.v1",
        "generated_at_utc": "2026-12-08T11:48:17.469044+00:00",
        "tuning_run_id": "fit-run-20261001",
        "cohort_id": "fit_cohort_oct01",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "prewall_wall_date": "2026-10-01",
        "sessions": {
            "train_start": "2026-09-08",
            "train_end": "2026-09-25",
            "val_start": "2026-09-26",
            "val_end": "2026-10-01",
        },
        "optuna": {"n_trials": 40, "complete_trials": 40, "study_name": "fit_study_40"},
        "calibrated_weights": {"move_weight": 4.125, "trf_weight": 12.2314},
        "provenance": {
            "strict_fit_only": True,
            "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
            "postwall_columns_included": False,
        },
    }
    hist_prewall = {
        "schema_version": "tier0.historical-extreme-mover-calibration.v1",
        "generated_at_utc": "2026-12-08T11:48:17.469044+00:00",
        "tuning_run_id": "fit-run-20261001",
        "cohort_id": "fit_cohort_oct01",
        "prewall_cutoff_iso": "2026-10-01",
        "prewall_wall_date": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "sessions": {
            "train_start": "2026-09-08",
            "train_end": "2026-09-25",
            "val_start": "2026-09-26",
            "val_end": "2026-10-01",
        },
        "calibrated_weights": {"move_weight": 4.125, "trf_weight": 12.2314},
        "provenance": {
            "strict_fit_only": True,
            "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
            "postwall_columns_included": False,
        },
        "holdout_metrics": {
            "calibrated": {
                "recall_at_k": 0.5899,
                "median_lead_minutes_to_peak": 475.0,
                "median_remaining_move_to_peak_pct": 5.785,
            }
        },
    }

    # 1. Pre-wall calibration alone: weights/trials/cutoff populated, missing metrics stay None.
    alone = _summarize_early_mover_tuning(prewall_cal)
    assert alone["present"] is True
    assert alone["prewall_cutoff"] == "2026-10-01"
    assert alone["trials_count"] == 40
    assert alone["study_name"] == "fit_study_40"
    assert alone["best_weights"] == {"move_weight": 4.125, "trf_weight": 12.2314}
    assert alone["recall_at_top15"] is None
    assert alone["median_time_to_first_detect_mins"] is None
    assert alone["mean_post_detect_mfe_capture_pct"] is None

    # 2. Paired with strictly pre-wall (<= 2026-10-01) historical calibration: non-null metrics flow
    #    through build_tv_compounding_manifest -> build_finos_tv_cockpit.
    stub_doc: dict[str, Any] = {
        "generated_at_et": "2026-09-15T10:30:00-04:00",
        "active_session": "RTH",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_200",
        "tickets": [],
        "standby_presets": [],
        "staged_count": 0,
    }
    comp = build_tv_compounding_manifest(
        stub_doc, early_mover_tuning=prewall_cal, historical_audit=hist_prewall
    )
    cockpit = build_finos_tv_cockpit(stub_doc, compounding=comp)
    em = cockpit["early_mover_tuning_summary"]
    assert em["present"] is True
    assert em["prewall_cutoff"] == "2026-10-01"
    assert em["trials_count"] == 40
    assert em["best_weights"] == {"move_weight": 4.125, "trf_weight": 12.2314}
    assert em["recall_at_top15"] is None
    assert em["median_time_to_first_detect_mins"] is None
    assert em["mean_post_detect_mfe_capture_pct"] is None
    assert em["calibrated_recall_at_k"] == pytest.approx(0.5899)
    assert em["calibrated_median_lead_minutes_to_peak"] == pytest.approx(475.0)
    assert em["calibrated_median_remaining_move_to_peak_pct"] == pytest.approx(5.785)

    # 2b. When top_k == 15 is explicitly declared, recall_at_top15 reflects recall_at_k.
    hist_top15 = {**hist_prewall, "top_k": 15}
    top15_summary = _summarize_early_mover_tuning(prewall_cal, historical_audit=hist_top15)
    assert top15_summary["recall_at_top15"] == pytest.approx(0.5899)
    assert top15_summary["median_time_to_first_detect_mins"] is None
    assert top15_summary["mean_post_detect_mfe_capture_pct"] is None

    # 3. Fail-closed: exposed holdout date (> 2026-10-01), mixed cutoffs, or touched flag blocked.
    for contaminated in (
        {**hist_prewall, "prewall_cutoff_iso": "2026-10-15", "prewall_wall_date": "2026-10-15"},
        {**hist_prewall, "prewall_cutoff_iso": "2026-10-02", "prewall_wall_date": "2026-10-02"},
        {**hist_prewall, "prewall_cutoff_iso": "2026-10-01", "fit_cutoff_iso": "2026-10-15"},
        {**hist_prewall, "prewall_cutoff_iso": "2026-10-01", "fit_cutoff_iso": None},
        {
            **hist_prewall,
            "provenance": {
                "strict_fit_only": False,
                "sealed_holdout_2026_10_02_to_2026_10_15_touched": True,
            },
        },
        {
            **hist_prewall,
            "provenance": {"postwall_columns_included": True},
        },
        # Top-level cutoffs claim 2026-10-01, but split bounds or embedded metric dates leak.
        {
            **hist_prewall,
            "sessions": {
                "train_start": "2026-09-08",
                "train_end": "2026-10-01",
                "holdout_start": "2026-10-02",
                "holdout_end": "2026-10-15",
            },
        },
        {
            **hist_prewall,
            "holdout_metrics": {
                "holdout_end": "2026-10-15",
                "calibrated": {
                    "recall_at_k": 0.5899,
                    "median_lead_minutes_to_peak": 475.0,
                    "median_remaining_move_to_peak_pct": 5.785,
                },
            },
        },
        {
            **hist_prewall,
            "holdout_metrics": {
                "calibrated": {
                    "recall_at_k": 0.5899,
                    "median_lead_minutes_to_peak": 475.0,
                    "median_remaining_move_to_peak_pct": 5.785,
                    "latency_table": [{"trade_date": "2026-10-02"}],
                },
            },
        },
        {
            **hist_prewall,
            "holdout_metrics": {
                "calibrated": {
                    "recall_at_k": 0.5899,
                    "holdout_days": ["2026-10-01", "2026-10-02"],
                },
            },
        },
        {
            **hist_prewall,
            "holdout_metrics": {
                "calibrated": {
                    "recall_at_k": 0.5899,
                    "date_range": "2026-09-28..2026-10-15",
                },
            },
        },
    ):
        blocked = _summarize_early_mover_tuning(prewall_cal, historical_audit=contaminated)
        assert blocked["recall_at_top15"] is None
        assert blocked["median_time_to_first_detect_mins"] is None
        assert blocked["mean_post_detect_mfe_capture_pct"] is None
        assert blocked["calibrated_recall_at_k"] is None
        assert blocked["calibrated_median_lead_minutes_to_peak"] is None
        assert blocked["calibrated_median_remaining_move_to_peak_pct"] is None


def test_wave1b_delete_to_add_retires_cloud_watchlist_ids_and_preserves_mcp_parity() -> None:
    """Wave 1B Delete-to-Add: dead v1 watchlist IDs retired, OAuth optional, 11/11 MCP parity."""
    import asyncio
    import copy

    from scripts import nautilus_mcp_server as mcp_srv

    import tier0_sota.tv as tv_pkg
    import tier0_sota.tv.tickets as tv_tickets

    assert not hasattr(tv_tickets, "TV_CLOUD_WATCHLIST_IDS")
    assert not hasattr(tv_pkg, "TV_CLOUD_WATCHLIST_IDS")

    wl = build_tv_watchlist_sync_payload(
        {"tickets": [], "standby_tickets": [], "venue": "IBKR", "venue_profile": "IBKR_PAPER_4002"},
        movers={"entries": []},
        sync_receipt=None,
    )
    assert wl["mcp_url"] == "https://mcp.tradingview.com/mcp"
    assert "mcp_optional_user_ide_oauth_only" not in wl
    assert wl["mcp_live_runtime_dependency"] is False
    assert wl["watchlists"]["active"]["watchlist_id"] is None
    assert wl["watchlists"]["alert_bound"]["watchlist_id"] is None

    conv = tv_tickets.build_tv_upstream_sota_convergence_manifest(
        {"tickets": [], "venue_profile": "IBKR_PAPER_4002"},
        watchlist_payload=wl,
        tv_cloud_sync=None,
    )
    tv_mcp = conv["official_tradingview_upstreams"]["tradingview_official_mcp"]
    assert tv_mcp["endpoint"] == "https://mcp.tradingview.com/mcp"
    assert "optional_user_ide_oauth_only" not in tv_mcp
    assert tv_mcp["transport"] == "streamable_http_oauth_2_1"
    assert tv_mcp["live_runtime_dependency"] is False
    assert tv_mcp["verified_cloud_watchlists"] == {}

    wl_nested = build_tv_watchlist_sync_payload(
        {"tickets": [], "standby_tickets": [], "venue": "IBKR", "venue_profile": "IBKR_PAPER_4002"},
        movers={"entries": []},
        sync_receipt={
            "watchlists": {
                "active": {"watchlist_id": "357504680"},
                "alert_bound": {"watchlist_id": "357553990"},
            }
        },
    )
    assert wl_nested["watchlists"]["active"]["watchlist_id"] == "357504680"
    assert wl_nested["watchlists"]["alert_bound"]["watchlist_id"] == "357553990"
    conv_unauth = tv_tickets.build_tv_upstream_sota_convergence_manifest(
        {"tickets": [], "venue_profile": "IBKR_PAPER_4002"},
        watchlist_payload=wl_nested,
        tv_cloud_sync={"authenticated": False},
    )
    assert (
        conv_unauth["official_tradingview_upstreams"]["tradingview_official_mcp"][
            "verified_cloud_watchlists"
        ]
        == {}
    )

    for login, verified in (
        ({}, False),
        ({"authenticated": "true"}, False),
        ({"authenticated": True, "ok": False}, False),
        ({"authenticated": True, "official_tv_mcp": {"status": "FAILED"}}, False),
        (
            {
                "official_tv_mcp": {
                    "endpoint": "https://example.invalid/mcp",
                    "authenticated": True,
                    "status": "OK",
                }
            },
            False,
        ),
        ({"authenticated": True}, False),
        ({"official_tv_mcp": {"authenticated": True, "status": "OK"}}, False),
        (
            {
                "official_tv_mcp": {
                    "endpoint": "https://mcp.tradingview.com/mcp",
                    "authenticated": True,
                    "status": "OK",
                }
            },
            True,
        ),
    ):
        cloud = dict(
            login,
            scripts={"x.pine": {"status": "FAILED"}},
            watchlist_sync_payload={"watchlist_id": 357504680},
        )
        conv = tv_tickets.build_tv_upstream_sota_convergence_manifest({}, tv_cloud_sync=cloud)
        official = conv["official_tradingview_upstreams"]["tradingview_official_mcp"]
        assert official["endpoint"] == "https://mcp.tradingview.com/mcp"
        assert official["authenticated"] is verified
        assert official["verified_cloud_watchlists"] == {}
        # A local import target is never proof of a watchlist on the server.
        local_only = tv_tickets.build_tv_upstream_sota_convergence_manifest(
            {}, watchlist_payload=wl_nested, tv_cloud_sync=login
        )
        recorded = local_only["official_tradingview_upstreams"]["tradingview_official_mcp"]
        assert recorded["verified_cloud_watchlists"] == {}

    # Both modes expose the same eleven tools.
    all_tools = asyncio.run(mcp_srv.mcp.list_tools())
    assert len(all_tools) == 11
    assert "stage_semi_auto_order_preset" not in {tool.name for tool in all_tools}
    smoke = mcp_srv.run_smoke_check()
    assert smoke["ok"] is True
    assert smoke["tools_count"] == 11
    assert smoke["live_execution_enabled"] is False
    _ = copy.deepcopy(smoke)


def test_operational_fs_check_darwin_native_apfs_vs_linux_mountinfo_9p_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Darwin native /sbin/mount accepts APFS while refusing network FS; Linux stays ext4-only."""
    from tier0_sota.live import workflow_manifest as wf_mod

    darwin_mounts = "\n".join(
        [
            "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)",
            "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled, nobrowse)",
            "map auto_home on /System/Volumes/Data/home (autofs, automounted, nobrowse)",
            "//user@nas/share on /Volumes/RemoteSMB (smbfs, nodev, nosuid)",
            "nas:/export/data on /Volumes/RemoteNFS (nfs, nodev, nosuid)",
            "drvfs on /Volumes/Wsl9p (9p, nodev, nosuid)",
        ]
    )
    linux_mountinfo = tmp_path / "mountinfo"
    linux_mountinfo.write_text(
        "\n".join(
            [
                "22 1 8:16 / / rw,relatime - ext4 /dev/sdc rw",
                "44 22 0:38 / /mnt/c rw,noatime - drvfs C:\\ rw",
                "45 22 0:39 / /mnt/z rw,noatime - 9p drvfs rw",
                "46 22 0:40 / /mnt/apfs rw,noatime - apfs /dev/disk3s1 rw",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. Darwin native path (no mountinfo override): accepts local APFS, refuses smbfs/nfs/9p/autofs
    monkeypatch.setattr(wf_mod.sys, "platform", "darwin")
    monkeypatch.delenv("TIER0_MOUNTINFO_PATH", raising=False)
    monkeypatch.setattr(wf_mod, "_read_darwin_mount_output", lambda: (darwin_mounts, None))

    apfs_ok = wf_mod.validate_operational_data_root_filesystem(tmp_path)
    assert apfs_ok["ok"] is True
    assert apfs_ok["fstype"] == "apfs"

    data_vol_ok = wf_mod.validate_operational_data_root_filesystem(
        "/System/Volumes/Data/tmp/noesis"
    )
    assert data_vol_ok["ok"] is True
    assert data_vol_ok["mount_point"] == "/System/Volumes/Data"
    assert data_vol_ok["fstype"] == "apfs"

    for bad_path, bad_fs in (
        ("/Volumes/RemoteSMB/sota-data", "smbfs"),
        ("/volumes/remotesmb/sota-data", "smbfs"),
        ("/VOLUMES/RemoteSMB/nested/sota-data", "smbfs"),
        ("/Volumes/RemoteNFS/sota-data", "nfs"),
        ("/volumes/remotenfs/sota-data", "nfs"),
        ("/Volumes/Wsl9p/sota-data", "9p"),
        ("/volumes/wsl9p/sota-data", "9p"),
        ("/System/Volumes/Data/home/user", "autofs"),
        ("/system/volumes/data/HOME/user", "autofs"),
    ):
        refused = wf_mod.validate_operational_data_root_filesystem(bad_path)
        assert refused["ok"] is False
        assert refused["fstype"] == bad_fs
        assert refused["reason"] == f"non_native_operational_filesystem:{bad_fs}"

    # Darwin /sbin/mount failure must still fail closed.
    monkeypatch.setattr(
        wf_mod,
        "_read_darwin_mount_output",
        lambda: (None, "darwin_mount_unreadable:exit=1"),
    )
    mount_err = wf_mod.validate_operational_data_root_filesystem(tmp_path)
    assert mount_err["ok"] is False
    assert mount_err["reason"] == "darwin_mount_unreadable:exit=1"

    # Explicit mountinfo_path or TIER0_MOUNTINFO_PATH overrides Darwin native check strictly.
    explicit_ext4 = wf_mod.validate_operational_data_root_filesystem(
        tmp_path, mountinfo_path=linux_mountinfo
    )
    assert explicit_ext4["ok"] is True
    assert explicit_ext4["fstype"] == "ext4"
    explicit_9p = wf_mod.validate_operational_data_root_filesystem(
        "/mnt/z/sota-data", mountinfo_path=linux_mountinfo
    )
    assert explicit_9p["ok"] is False
    assert explicit_9p["reason"] == "non_native_operational_filesystem:9p"

    # 2. Linux/WSL2 path: strict /proc/self/mountinfo preserved (missing mountinfo & /mnt/c & 9p)
    monkeypatch.setattr(wf_mod.sys, "platform", "linux")
    monkeypatch.setattr(
        wf_mod, "_DEFAULT_LINUX_MOUNTINFO_PATH", tmp_path / "missing_proc_mountinfo"
    )
    linux_missing = wf_mod.validate_operational_data_root_filesystem(tmp_path)
    assert linux_missing["ok"] is False
    assert str(linux_missing["reason"]).startswith("mountinfo_unreadable:")

    monkeypatch.setattr(wf_mod, "_DEFAULT_LINUX_MOUNTINFO_PATH", linux_mountinfo)
    linux_ext4 = wf_mod.validate_operational_data_root_filesystem(tmp_path)
    assert linux_ext4["ok"] is True
    assert linux_ext4["fstype"] == "ext4"

    for wsl_bad_path, expected_fs in (
        ("/mnt/c/sota-data", "drvfs"),
        ("/mnt/z/sota-data", "9p"),
        ("/mnt/apfs/sota-data", "apfs"),
    ):
        wsl_refused = wf_mod.validate_operational_data_root_filesystem(wsl_bad_path)
        assert wsl_refused["ok"] is False
        assert wsl_refused["fstype"] == expected_fs
        assert wsl_refused["reason"] == f"non_native_operational_filesystem:{expected_fs}"

    sym_to_mnt_c = tmp_path / "symlink_to_mnt_c"
    sym_to_mnt_c.symlink_to("/mnt/c/sota-data")
    sym_refused = wf_mod.validate_operational_data_root_filesystem(sym_to_mnt_c)
    assert sym_refused["ok"] is False
    assert sym_refused["fstype"] == "drvfs"
    assert sym_refused["reason"] == "non_native_operational_filesystem:drvfs"


def test_item1041_seven_display_conditions_pine_readback_and_import_hint_sections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 1041: 7 FIT display conditions, Dec-4 quarantine, Pine readback, import_hint parity."""
    import tier0_sota.tv.tickets as tickets_mod

    valid_base: dict[str, Any] = {
        "schema_version": "tier0.early-mover-tuning.v1",
        "generated_at_utc": "2026-12-14T12:00:00Z",
        "tuning_run_id": "fit-run-1041",
        "cohort_id": "cohort-oct01",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "sessions": {
            "train_start": "2026-09-01",
            "train_end": "2026-09-25",
            "val_start": "2026-09-26",
            "val_end": "2026-10-01",
        },
        "provenance": {
            "strict_fit_only": True,
            "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
            "postwall_columns_included": False,
        },
        "best_weights": {"w_move": 0.4},
        "trials_count": 20,
        "study_name": "fit_study_1041",
        "validation_metrics": {
            "recall_at_top15": 0.0,
            "median_time_to_first_detect_mins": 0.0,
            "mean_post_detect_mfe_capture_pct": 0.0,
        },
    }

    # 1. Valid strict FIT <= 2026-10-01 preserves genuine 0.0 metrics, binding hash & caption.
    ok_sum = tickets_mod._summarize_early_mover_tuning(valid_base)
    assert ok_sum["present"] is True
    assert ok_sum["declared_fit_cutoff_iso"] == "2026-10-01"
    assert ok_sum["recall_at_top15"] == 0.0
    assert ok_sum["median_time_to_first_detect_mins"] == 0.0
    assert ok_sum["mean_post_detect_mfe_capture_pct"] == 0.0
    assert len(ok_sum["source_doc_sha256"]) == 64
    assert "In-sample FIT calibration only." in ok_sum["fit_calibration_caption"]

    # 2. Every Condition 1-5 rejection suppresses ALL values & identifying fields (Condition 3).
    rejected_cases = [
        {k: v for k, v in valid_base.items() if k != "provenance"},
        {k: v for k, v in valid_base.items() if k not in {"prewall_cutoff_iso", "fit_cutoff_iso"}},
        {k: v for k, v in valid_base.items() if k != "sessions"},
        {**valid_base, "fit_cutoff_iso": "2026-09-30"},  # contradictory cutoff aliases
        {**valid_base, "prewall_cutoff_iso": "2026-10-15", "fit_cutoff_iso": "2026-10-15"},
        {**valid_base, "unknown_audit_note": "evaluated through 2026-10-08"},
        {
            **valid_base,
            "provenance": {
                "strict_fit_only": True,
                "sealed_holdout_2026_10_02_to_2026_10_15_touched": "false",  # non-bool string
                "postwall_columns_included": False,
            },
        },
        {
            **valid_base,
            "provenance": {
                "strict_fit_only": True,
                "sealed_holdout_2026_10_02_to_2026_10_15_touched": 0,  # non-bool int
                "postwall_columns_included": False,
            },
        },
        {**valid_base, "source_sha256": "9769c83ddeadbeef"},  # Dec 4 quarantined output
        {**valid_base, "provenance": {**valid_base["provenance"], "quarantined": True}},
    ]
    for bad_doc in rejected_cases:
        for fn in (
            tickets_mod._summarize_early_mover_tuning,
            tickets_mod._summarize_historical_audit,
        ):
            res = fn(bad_doc)
            assert res["present"] is False, (fn.__name__, bad_doc)
            assert res["status"] == "HELD_BACK"
            assert res["prewall_cutoff"] == "not declared"
            assert "best_weights" not in res
            assert "trials_count" not in res
            assert "tuning_run_id" not in res
            assert "recall_at_top15" not in res

    # 3. Metric definitions stay distinct on historical path & cross-file fallback checks run match.
    hist_k10 = {
        **valid_base,
        "validation_metrics": {},
        "holdout_metrics": {
            "calibrated": {
                "top_k": 10,
                "recall_at_k": 0.62,
                "median_lead_minutes_to_peak": 120.0,
                "median_remaining_move_to_peak_pct": 6.5,
            }
        },
    }
    hist_sum_k10 = tickets_mod._summarize_historical_audit(hist_k10)
    assert hist_sum_k10["present"] is True
    assert hist_sum_k10["recall_at_top15"] is None
    assert hist_sum_k10["median_time_to_first_detect_mins"] is None
    assert hist_sum_k10["mean_post_detect_mfe_capture_pct"] is None
    assert hist_sum_k10["calibrated_recall_at_k"] == pytest.approx(0.62)
    assert hist_sum_k10["calibrated_median_lead_minutes_to_peak"] == pytest.approx(120.0)
    assert hist_sum_k10["calibrated_median_remaining_move_to_peak_pct"] == pytest.approx(6.5)

    # Mismatched run_id cross-file fallback must be withheld.
    base_no_metrics = {k: v for k, v in valid_base.items() if k != "validation_metrics"}
    hist_other_run = {**hist_k10, "tuning_run_id": "other-run-999"}
    mixed = tickets_mod._summarize_early_mover_tuning(
        base_no_metrics, historical_audit=hist_other_run
    )
    assert mixed["calibrated_recall_at_k"] is None

    # Quickstart suppresses rejected sources and never invents 2026-10-15 default cutoff.
    bp_rejected = tickets_mod.build_tv_layout_blueprints(
        {"active_session": "RTH", "venue": "ALPACA", "tickets": [], "standby_presets": []},
        early_mover_tuning={**valid_base, "prewall_cutoff_iso": "2026-10-15"},
        historical_audit={**valid_base, "prewall_cutoff_iso": "2026-10-15"},
    )
    qs_md = tickets_mod.render_tv_layout_quickstart_markdown(bp_rejected)
    assert "2026-10-15" not in qs_md
    assert "Held back" in qs_md

    # 4. Dec 4 prewall calibration manifest is NEVER loaded by refresh_tickets_from_paths.
    m_dir = tmp_path / "manifests_1041"
    p_dir = m_dir / "tv_sota_pack"
    m_dir.mkdir(parents=True)
    (m_dir / "prewall_early_mover_calibration_manifest.json").write_text(
        json.dumps(valid_base), encoding="utf-8"
    )
    movers_path = m_dir / "movers.json"
    movers_path.write_text(
        scan_json(
            {
                "generated_at_utc": "2026-12-14T15:00:00Z",
                "active_session": "RTH",
                "entries": [],
                "grand_market_ranking": {
                    "mega_trend_top": [{"symbol": "NVDA", "exchange": "NASDAQ"}],
                    "landscape_extreme_movers": [{"symbol": "TSLA", "exchange": "NASDAQ"}],
                    "high_liq_mid_large_caps": [{"symbol": "AMD", "exchange": "NASDAQ"}],
                    "decisive_reversal_watch": [{"symbol": "META", "exchange": "NASDAQ"}],
                    "summary": {"total_ranked": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    tickets_mod.refresh_tickets_from_paths(
        movers_path=movers_path,
        out_dir=p_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=datetime(2026, 12, 14, 15, 0, tzinfo=UTC),
    )
    comp = json.loads((p_dir / "tv_compounding_manifest.json").read_text(encoding="utf-8"))
    assert comp["early_mover_tuning_summary"]["present"] is False
    assert comp["historical_early_mover_audit_summary"]["present"] is False

    # 5. e31560 import_hint_sections matches rendered Wave 3 dual headers & fails closed if empty.
    wl_text = (p_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    rendered_hdrs = [ln.strip() for ln in wl_text.splitlines() if ln.strip().startswith("###")]
    conv = json.loads(
        (p_dir / "tv_upstream_sota_convergence_manifest.json").read_text(encoding="utf-8")
    )
    wl_step = json.dumps(conv)
    for expected_hdr in rendered_hdrs[:4]:
        assert expected_hdr in wl_step
    assert "###00_GRAND_RANK_TOP_DECISIVE" not in wl_step

    with pytest.raises(ValueError, match="zero ### section headers"):
        tickets_mod.build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "venue": "ALPACA", "tickets": []},
            movers_first_watchlist_text="NASDAQ:NVDA\n",
        )

    # 6. Finding 3 + e31560: empty pine_shas never self-matches 4/4, stale destination fails write,
    #    and missing MCP evidence reports UNKNOWN instead of 12/48/VERIFIED_PASS.
    conv_empty_shas = tickets_mod.build_tv_upstream_sota_convergence_manifest(
        {"active_session": "RTH", "venue": "ALPACA", "tickets": []},
        pine_shas={},
        tv_cloud_sync={
            "pine_cloud_validations": {
                "tier0_pure_upstream_sota_24x5.pine": {
                    "sha256": "deadbeef",
                    "sha256_matches_cloud": True,
                }
            }
        },
    )
    pine_std = conv_empty_shas["official_tradingview_upstreams"][
        "official_pine_v6_libraries_and_standards"
    ]["pinecoders_non_repainting_standards"]
    assert pine_std["repo_to_pack_sha256_parity"] == "0/1_MISMATCH_OR_UNVERIFIED"
    cloud_comp = conv_empty_shas["official_tradingview_upstreams"]["tradingview_official_mcp"]
    assert cloud_comp["cloud_pine_sha256_matches_count"] == 0
    assert cloud_comp["cloud_pine_all_sha256_matched"] is False

    bad_pack = tmp_path / "pack_missing_pine"
    bad_pack.mkdir()
    (bad_pack / "tv_mcp_sync_receipt.json").write_text(
        json.dumps({"official_tv_mcp": {"status": "SYNCED"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Pine destination hash verification failed"):
        tickets_mod.refresh_tv_mcp_sync_receipt(
            out_dir=bad_pack,
            manifest_dir=m_dir,
            doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
            order_presets={"symbol_order_cards": []},
            watchlist_payload={"watchlists": {}},
            pine_shas={},
            write=True,
            require_complete_pine_pack=True,
        )

    monkeypatch.setattr(tickets_mod, "_REPO_PINE_DIR", tmp_path / "no_pine_dir")
    monkeypatch.delenv("TIER0_REPO_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    mcp_unverified = tickets_mod._detect_local_mcp_parity({})
    assert mcp_unverified["pinescript_mcp"]["status"] == "UNVERIFIED"
    assert mcp_unverified["pinescript_mcp"]["valid_functions"] == 0
    assert mcp_unverified["nautilus_engine"]["status"] == "UNAVAILABLE"
    assert mcp_unverified["nautilus_engine"]["tools_count"] == 0


def test_detect_local_mcp_parity_no_unmeasured_verified_pass_d2a02(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2A-02 (ADR-0048 D3 #1): empirical producer-consumer parity; zero unmeasured passes."""
    from scripts import nautilus_mcp_server

    from tier0_sota.tv import tickets as tv_tickets

    # 1. Empty receipts never fabricate VERIFIED_PASS, counts, package, SANDBOX, or pit_safe.
    unmeasured = tv_tickets._detect_local_mcp_parity({})
    assert unmeasured["pinescript_mcp"]["status"] == "UNVERIFIED"
    assert unmeasured["pinescript_mcp"]["package"] is None
    assert unmeasured["pinescript_mcp"]["valid_functions"] == 0
    assert unmeasured["pinescript_mcp"]["total_functions"] == 0
    assert unmeasured["nautilus_engine"]["tools_count"] == 11
    assert unmeasured["nautilus_engine"]["tools_verified"] == 0
    assert unmeasured["nautilus_engine"]["environment"] == "UNVERIFIED"
    assert unmeasured["nautilus_engine"]["live_execution_enabled"] is None
    assert unmeasured["nautilus_engine"]["status"] == "UNVERIFIED"
    assert unmeasured["edgartools"]["pit_safe"] is None
    assert unmeasured["edgartools"]["status"] in {"UNVERIFIED", "UNAVAILABLE"}
    for key in ("pinescript_mcp", "nautilus_engine", "edgartools"):
        assert unmeasured[key]["status"] != "VERIFIED_PASS"

    # 2. Unchecked / contradictory caller status strings CANNOT forge VERIFIED_PASS.
    forged = tv_tickets._detect_local_mcp_parity(
        {"status": "VERIFIED_PASS"},
        nautilus_smoke={"status": "VERIFIED_PASS"},
        edgartools_receipt={"status": "VERIFIED_PASS"},
    )
    for key in ("pinescript_mcp", "nautilus_engine", "edgartools"):
        assert forged[key]["status"] != "VERIFIED_PASS"

    contradictory = tv_tickets._detect_local_mcp_parity(
        {"ok": False, "status": "VERIFIED_PASS", "valid_count": 48, "invalid_count": 0},
        nautilus_smoke={"ok": False, "status": "VERIFIED_PASS", "tools_count": 12},
        edgartools_receipt={"ok": False, "status": "VERIFIED_PASS"},
    )
    assert contradictory["pinescript_mcp"]["status"] == "FAILED"
    assert contradictory["nautilus_engine"]["status"] == "FAILED"
    assert contradictory["nautilus_engine"]["tools_verified"] == 0
    if contradictory["edgartools"]["version"] != "not_installed":
        assert contradictory["edgartools"]["status"] == "FAILED"

    explicit_pine_fail = tv_tickets._detect_local_mcp_parity(
        {"ok": True, "status": "FAILED", "valid_count": 48, "invalid_count": 0}
    )
    assert explicit_pine_fail["pinescript_mcp"]["status"] == "FAILED"

    # Pine status string alone without ok=True cannot forge VERIFIED_PASS; malformed counts fail.
    pine_no_ok = tv_tickets._detect_local_mcp_parity(
        {"status": "VERIFIED_PASS", "valid_count": 48, "invalid_count": 0}
    )
    assert pine_no_ok["pinescript_mcp"]["status"] == "UNVERIFIED"
    assert pine_no_ok["pinescript_mcp"]["valid_functions"] == 48
    for bad_pine in (
        {"ok": True, "valid_count": 48, "invalid_count": True},
        {"ok": True, "valid_count": 48, "invalid_count": -1},
        {"ok": True, "valid_count": 48.5, "invalid_count": 0},
        {"ok": True, "valid_count": 48, "validated_functions_count": 12, "invalid_count": 0},
    ):
        bad_pine_res = tv_tickets._detect_local_mcp_parity(bad_pine)
        assert bad_pine_res["pinescript_mcp"]["status"] == "FAILED", bad_pine

    # Malformed or contradictory Nautilus smoke receipts MUST fail closed even when ok=True.
    for bad_naut in (
        {"ok": True, "tools_verified": -1, "tools_count": 12},
        {"ok": True, "tools_verified": True, "tools_count": 12},
        {"ok": True, "tools_count": 1.5},
        {"ok": True, "tools_verified": 1, "tools_count": 0},
        {"ok": True, "tools_count": 12, "tools": []},
        {"ok": True, "tools_verified": 12, "passed_tools": 6},
    ):
        bad_naut_res = tv_tickets._detect_local_mcp_parity({}, nautilus_smoke=bad_naut)
        assert bad_naut_res["nautilus_engine"]["status"] == "FAILED", bad_naut
        assert bad_naut_res["nautilus_engine"]["tools_verified"] == 0, bad_naut

    # 3. Real unmodified scripts/nautilus_mcp_server.py::run_smoke_check() payload promotes cleanly.
    live_smoke = nautilus_mcp_server.run_smoke_check()
    assert live_smoke["ok"] is True
    assert live_smoke["tools_count"] == 11
    verified = tv_tickets._detect_local_mcp_parity(
        {
            "package": "pinescript-mcp==0.7.7",
            "ok": True,
            "valid_count": 48,
            "invalid_count": 0,
        },
        nautilus_smoke=live_smoke,
        edgartools_receipt={"ok": True, "pit_safe": True},
    )
    assert verified["pinescript_mcp"]["status"] == "VERIFIED_PASS"
    assert verified["pinescript_mcp"]["package"] == "pinescript-mcp==0.7.7"
    assert verified["pinescript_mcp"]["valid_functions"] == 48
    assert verified["nautilus_engine"]["status"] == "VERIFIED_PASS"
    assert verified["nautilus_engine"]["tools_verified"] == 11
    assert verified["nautilus_engine"]["environment"] == "SANDBOX"
    assert verified["nautilus_engine"]["live_execution_enabled"] is False
    for bad_smoke in (
        {**live_smoke, "environment": "LIVE"},
        {**live_smoke, "live_execution_enabled": True},
        {**live_smoke, "tools_verified": 1},
        {"ok": True, "tools_count": 11},
    ):
        withheld = tv_tickets._detect_local_mcp_parity(
            {}, nautilus_smoke=bad_smoke, edgartools_receipt={"ok": True, "pit_safe": False}
        )
        assert withheld["nautilus_engine"]["status"] != "VERIFIED_PASS"
        assert withheld["edgartools"]["status"] != "VERIFIED_PASS"
    if verified["edgartools"]["version"] != "not_installed":
        assert verified["edgartools"]["status"] == "VERIFIED_PASS"
        assert verified["edgartools"]["pit_safe"] is True

    # 4. Missing nautilus script reports 0 tools and UNAVAILABLE (no fabricated 12).
    fake_pine_dir = tmp_path / "pine"
    fake_pine_dir.mkdir()
    monkeypatch.setattr(tv_tickets, "_resolve_repo_pine_dir", lambda: fake_pine_dir)
    missing_naut = tv_tickets._detect_local_mcp_parity(
        {},
        nautilus_smoke={"ok": False, "tools_verified": 0, "status": "SMOKE_FAIL"},
    )
    assert missing_naut["nautilus_engine"]["tools_count"] == 0
    assert missing_naut["nautilus_engine"]["tools_verified"] == 0
    assert missing_naut["nautilus_engine"]["status"] == "SMOKE_FAIL"

    missing_no_smoke = tv_tickets._detect_local_mcp_parity({})
    assert missing_no_smoke["nautilus_engine"]["tools_count"] == 0
    assert missing_no_smoke["nautilus_engine"]["tools_verified"] == 0
    assert missing_no_smoke["nautilus_engine"]["status"] == "UNAVAILABLE"


def test_item1041_astra_r1_adversarial_fit_quickstart_pine_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adversarial regression matrix for PR #402 Astra R1 findings (P1-1..P1-4, P2-1..P2-2)."""
    from tier0_sota.tv import tickets as tickets_mod

    valid_fit = {
        "schema_version": "tier0.early-mover-tuning.v1",
        "generated_at_utc": "2026-12-14T10:00:00Z",
        "tuning_run_id": "run-fit-alpha",
        "cohort_id": "cohort-oct01",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "sessions": {
            "train_start": "2026-09-08",
            "train_end": "2026-09-25",
            "val_start": "2026-09-26",
            "val_end": "2026-10-01",
        },
        "best_weights": {"move_weight": 4.0},
        "validation_metrics": {"recall_at_top15": 0.72, "top_k": 15},
        "provenance": {
            "strict_fit_only": True,
            "sealed_holdout_2026_10_02_to_2026_10_15_touched": False,
            "postwall_columns_included": False,
        },
    }
    assert tickets_mod._summarize_early_mover_tuning(valid_fit)["present"] is True

    # P1-1a: Date > 2026-10-01 hidden in a mapping KEY (not value) is rejected.
    bad_key_date = {**valid_fit, "daily_scores": {"2026-10-08": 0.91}}
    assert tickets_mod._summarize_early_mover_tuning(bad_key_date)["present"] is False

    # P1-1b: Non-boolean postwall/touched flag at top-level or nested metadata is rejected.
    bad_top_flag = {**valid_fit, "postwall_columns_included": "false"}
    assert tickets_mod._summarize_early_mover_tuning(bad_top_flag)["present"] is False
    bad_nested_flag = {**valid_fit, "metadata": {"holdout_leak_checked": "no"}}
    assert tickets_mod._summarize_early_mover_tuning(bad_nested_flag)["present"] is False

    # P1-1c: Quarantined Dec-4 SHA prefix nested under metadata is rejected.
    bad_nested_sha = {**valid_fit, "metadata": {"parent_artifact_sha256": "9769c83ddeadbeef"}}
    assert tickets_mod._summarize_early_mover_tuning(bad_nested_sha)["present"] is False
    bad_nested_q = {**valid_fit, "metadata": {"quarantined": True}}
    assert tickets_mod._summarize_early_mover_tuning(bad_nested_q)["present"] is False

    # P1-2: Cross-file fallback rejects missing cohort or missing weights (never None == None).
    no_cohort_p = {
        k: v
        for k, v in valid_fit.items()
        if k not in {"cohort_id", "sessions", "validation_metrics"}
    }
    no_cohort_p["train_start"] = "2026-09-08"
    no_cohort_p["train_end"] = "2026-09-25"
    no_cohort_s = {
        **no_cohort_p,
        "val_start": "2026-09-26",
        "val_end": "2026-10-01",
        "holdout_metrics": {"calibrated": {"recall_at_k": 0.55, "top_k": 15}},
    }
    assert (
        tickets_mod._documents_match_same_fit_run(
            no_cohort_p, no_cohort_s, declared_cutoff="2026-10-01"
        )
        is False
    )
    no_weights_p = {k: v for k, v in valid_fit.items() if k != "best_weights"}
    no_weights_s = {k: v for k, v in valid_fit.items() if k != "best_weights"}
    assert (
        tickets_mod._documents_match_same_fit_run(
            no_weights_p, no_weights_s, declared_cutoff="2026-10-01"
        )
        is False
    )

    # P1-3: Quickstart rejects legacy unvalidated present=True dicts, never mixes distinct runs,
    # and _summarize_starred_frontier_landscape never defaults prewall_cutoff to 2026-10-15.
    qs_legacy = tickets_mod.render_tv_layout_quickstart_markdown(
        {
            "active_session": "RTH",
            "early_mover_tuning_summary": {"present": True, "recall_at_top15": 0.99},
            "historical_early_mover_audit_summary": {"present": True, "recall_at_top15": 0.88},
        }
    )
    # The server's tool set changes. An unmeasured layout has no count to advertise.
    assert "ALPACA_PAPER_1000" not in qs_legacy
    assert "`nautilus-engine` (local server)" in qs_legacy
    for count in (None, 0, 7):
        rendered = tickets_mod.render_tv_layout_quickstart_markdown(
            {"mcp_ecosystem": {"nautilus_engine_tools_count": count}}
        )
        prefix = f"`{count}` tools, " if count else ""
        assert f"`nautilus-engine` ({prefix}local server)" in rendered
    assert "Held back" in qs_legacy
    assert "99.0%" not in qs_legacy and "88.0%" not in qs_legacy

    qs_diff_runs = tickets_mod.render_tv_layout_quickstart_markdown(
        {
            "active_session": "RTH",
            "historical_early_mover_audit_summary": {
                "present": True,
                "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                "declared_fit_cutoff_iso": "2026-09-25",
                "source_doc_sha256": "a" * 64,
                "tuning_run_id": "run-audit-1",
                "recall_at_top15": 0.60,
                "median_time_to_first_detect_mins": None,
            },
            "early_mover_tuning_summary": {
                "present": True,
                "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                "declared_fit_cutoff_iso": "2026-10-01",
                "source_doc_sha256": "b" * 64,
                "tuning_run_id": "run-tune-2",
                "recall_at_top15": 0.95,
                "median_time_to_first_detect_mins": 4.2,
            },
        }
    )
    assert "60.0%" in qs_diff_runs
    assert "4.2m" not in qs_diff_runs
    assert "2026-09-25" in qs_diff_runs

    frontier_no_cutoff = tickets_mod._summarize_starred_frontier_landscape({"schema_version": "v1"})
    assert frontier_no_cutoff["prewall_cutoff"] == "not declared"

    # P1-4: refresh_tv_mcp_sync_receipt requires passed_sha == disk_sha (empty pine_shas => False)
    # and refresh_tickets_from_paths detects mid-run tampering against synced_pine_shas.
    pack_dir = tmp_path / "pack_p1_4"
    synced = tickets_mod.sync_pine_scripts_to_pack(pack_dir, write=True)
    assert len(synced) == len(tickets_mod.CANONICAL_PINE_SCRIPTS)
    (pack_dir / "tv_mcp_sync_receipt.json").write_text(
        json.dumps({"official_tv_mcp": {"status": "SYNCED"}}), encoding="utf-8"
    )
    rec_empty_passed = tickets_mod.refresh_tv_mcp_sync_receipt(
        out_dir=pack_dir,
        manifest_dir=tmp_path,
        doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
        order_presets={"symbol_order_cards": []},
        watchlist_payload={"watchlists": {}},
        pine_shas={},
        write=False,
    )
    assert rec_empty_passed["pine_destination_parity_ok"] is False

    rec_matched = tickets_mod.refresh_tv_mcp_sync_receipt(
        out_dir=pack_dir,
        manifest_dir=tmp_path,
        doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
        order_presets={"symbol_order_cards": []},
        watchlist_payload={"watchlists": {}},
        pine_shas=synced,
        write=False,
    )
    assert rec_matched["pine_destination_parity_ok"] is True

    # Tamper one destination file after sync -> receipt write with require_complete_pine_pack fails.
    first_pine = pack_dir / tickets_mod.CANONICAL_PINE_SCRIPTS[0]
    first_pine.write_text("// tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Pine destination hash verification failed"):
        tickets_mod.refresh_tv_mcp_sync_receipt(
            out_dir=pack_dir,
            manifest_dir=tmp_path,
            doc={"active_session": "RTH", "venue_profile": "ALPACA_PAPER_1000"},
            order_presets={"symbol_order_cards": []},
            watchlist_payload={"watchlists": {}},
            pine_shas=synced,
            write=True,
            require_complete_pine_pack=True,
        )

    # P2-1: Contradictory explicit top_k != 15 withholds recall_at_top15 even if key is present.
    bad_topk_tune = {
        **valid_fit,
        "validation_metrics": {"recall_at_top15": 0.81, "top_k": 10},
    }
    assert tickets_mod._summarize_early_mover_tuning(bad_topk_tune)["recall_at_top15"] is None
    bad_topk_hist = {
        **valid_fit,
        "prewall_benchmark": {"recall_at_top15": 0.81, "top_k": 10},
    }
    assert tickets_mod._summarize_historical_audit(bad_topk_hist)["recall_at_top15"] is None

    # P2-2: Non-native destination directory is rejected fail-closed before mkdir/write,
    # and _resolve_repo_pine_dir never falls back to a rejected non-native _REPO_PINE_DIR.
    non_native_dest = tmp_path / "non_native_dest" / "nested"
    monkeypatch.setattr(tickets_mod, "_is_native_pine_source_dir", lambda _p: False)
    assert tickets_mod.sync_pine_scripts_to_pack(non_native_dest, write=True) == {}
    assert not non_native_dest.exists()
    assert tickets_mod._resolve_repo_pine_dir() == Path("/nonexistent")

    # Astra R2 P2-2: refresh_tickets_from_paths refuses non-native destination BEFORE any writes.
    movers_nn = tmp_path / "movers_nn.json"
    movers_nn.write_text(
        json.dumps(
            {"generated_at_utc": "2026-12-14T15:00:00Z", "active_session": "RTH", "entries": []}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-native filesystem destination"):
        tickets_mod.refresh_tickets_from_paths(
            movers_path=movers_nn,
            out_dir=non_native_dest,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
        )
    assert not non_native_dest.exists()

    # Astra R2 P1-1: source_hashes list, filename-keyed digest map, nested status=QUARANTINED,
    # and post-cutoff date inside non-string timestamp-exempt object are all rejected.
    assert (
        tickets_mod._summarize_early_mover_tuning(
            {**valid_fit, "source_hashes": ["9769c83ddeadbeef"]}
        )["present"]
        is False
    )
    assert (
        tickets_mod._summarize_early_mover_tuning(
            {**valid_fit, "digests": {"cal.json": "b0ba8d1c12345678"}}
        )["present"]
        is False
    )
    assert (
        tickets_mod._summarize_early_mover_tuning(
            {**valid_fit, "metadata": {"status": "QUARANTINED"}}
        )["present"]
        is False
    )
    assert (
        tickets_mod._summarize_early_mover_tuning(
            {**valid_fit, "generated_at_utc": {"holdout": "2026-10-08"}}
        )["present"]
        is False
    )

    # Astra R2 P1-2: Quickstart rejects non-hex SHA ("z"*64) and declared cutoff > 2026-10-01.
    qs_bad_sha = tickets_mod.render_tv_layout_quickstart_markdown(
        {
            "active_session": "RTH",
            "early_mover_tuning_summary": {
                "present": True,
                "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                "declared_fit_cutoff_iso": "2026-10-01",
                "source_doc_sha256": "z" * 64,
                "recall_at_top15": 0.91,
            },
        }
    )
    assert "Held back" in qs_bad_sha and "91.0%" not in qs_bad_sha
    qs_post_cutoff = tickets_mod.render_tv_layout_quickstart_markdown(
        {
            "active_session": "RTH",
            "early_mover_tuning_summary": {
                "present": True,
                "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                "declared_fit_cutoff_iso": "2026-10-08",
                "source_doc_sha256": "a" * 64,
                "recall_at_top15": 0.91,
            },
        }
    )
    assert "Held back" in qs_post_cutoff and "2026-10-08" not in qs_post_cutoff

    # Astra R2 P1-3: Quickstart never mixes metrics across different cohorts/weights even when
    # tuning_run_id and declared_fit_cutoff_iso match.
    qs_diff_cohort = tickets_mod.render_tv_layout_quickstart_markdown(
        {
            "active_session": "RTH",
            "historical_early_mover_audit_summary": {
                "present": True,
                "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                "declared_fit_cutoff_iso": "2026-10-01",
                "source_doc_sha256": "a" * 64,
                "tuning_run_id": "run-same",
                "cohort_id": "cohort-A",
                "best_weights": {"move_weight": 4.0},
                "recall_at_top15": 0.61,
                "median_time_to_first_detect_mins": None,
            },
            "early_mover_tuning_summary": {
                "present": True,
                "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                "declared_fit_cutoff_iso": "2026-10-01",
                "source_doc_sha256": "b" * 64,
                "tuning_run_id": "run-same",
                "cohort_id": "cohort-B",
                "best_weights": {"move_weight": 4.0},
                "recall_at_top15": 0.95,
                "median_time_to_first_detect_mins": 4.2,
            },
        }
    )
    assert "61.0%" in qs_diff_cohort and "4.2m" not in qs_diff_cohort

    # Astra R2 P2-1: Primary top_k=15 never promotes calibrated top_k=10 recall_at_k,
    # and fractional top_k=15.5 never truncates to 15.
    primary_k15_no_rec = {
        **{k: v for k, v in valid_fit.items() if k != "validation_metrics"},
        "top_k": 15,
    }
    hist_cal_k10 = {
        **{k: v for k, v in valid_fit.items() if k != "validation_metrics"},
        "holdout_metrics": {"calibrated": {"recall_at_k": 0.61, "top_k": 10}},
    }
    cross_k_sum = tickets_mod._summarize_early_mover_tuning(
        primary_k15_no_rec, historical_audit=hist_cal_k10
    )
    assert cross_k_sum["recall_at_top15"] is None
    assert cross_k_sum["calibrated_recall_at_k"] == pytest.approx(0.61)

    frac_k_sum = tickets_mod._summarize_early_mover_tuning(
        {**valid_fit, "validation_metrics": {"recall_at_top15": 0.72, "top_k": 15.5}}
    )
    assert frac_k_sum["recall_at_top15"] is None
    frac_hist_sum = tickets_mod._summarize_historical_audit(
        {**valid_fit, "prewall_benchmark": {"recall_at_k": 0.72, "top_k": 15.5}}
    )
    assert frac_hist_sum["recall_at_top15"] is None

    # Astra R3 boundary fixes:
    # 1. Quickstart rejects whitespace-padded/newline-suffixed SHA digests.
    for padded_sha in (" " + "a" * 64, "a" * 64 + "\n", "a" * 64 + " "):
        qs_pad = tickets_mod.render_tv_layout_quickstart_markdown(
            {
                "active_session": "RTH",
                "early_mover_tuning_summary": {
                    "present": True,
                    "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                    "declared_fit_cutoff_iso": "2026-10-01",
                    "source_doc_sha256": padded_sha,
                    "recall_at_top15": 0.88,
                },
            }
        )
        assert "Held back" in qs_pad and "88.0%" not in qs_pad

    # 2. Quickstart never mixes when tuning_run_id is None vs "None" or whitespace-only.
    for a_rid, t_rid in (("None", None), ("   ", "   ")):
        qs_bad_rid = tickets_mod.render_tv_layout_quickstart_markdown(
            {
                "active_session": "RTH",
                "historical_early_mover_audit_summary": {
                    "present": True,
                    "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                    "declared_fit_cutoff_iso": "2026-10-01",
                    "source_doc_sha256": "a" * 64,
                    "tuning_run_id": a_rid,
                    "cohort_id": "cohort-A",
                    "best_weights": {"move_weight": 4.0},
                    "recall_at_top15": 0.61,
                    "median_time_to_first_detect_mins": None,
                },
                "early_mover_tuning_summary": {
                    "present": True,
                    "status": "ACCEPTED_INSAMPLE_FIT_ONLY",
                    "declared_fit_cutoff_iso": "2026-10-01",
                    "source_doc_sha256": "b" * 64,
                    "tuning_run_id": t_rid,
                    "cohort_id": "cohort-A",
                    "best_weights": {"move_weight": 4.0},
                    "recall_at_top15": 0.95,
                    "median_time_to_first_detect_mins": 4.2,
                },
            }
        )
        assert "61.0%" in qs_bad_rid and "4.2m" not in qs_bad_rid

    # 3. _is_connect_unavailable_error rejects FileNotFoundError / ENOENT.
    import errno as _errno

    from tier0_sota.openbb_backend import main as openbb_main

    assert openbb_main._is_connect_unavailable_error(FileNotFoundError("no such file")) is False
    assert (
        openbb_main._is_connect_unavailable_error(OSError(_errno.ENOENT, "no such file")) is False
    )
    assert openbb_main._is_connect_unavailable_error(ConnectionRefusedError("refused")) is True


def test_overnight_display_evidence_and_schedule() -> None:
    from tier0_sota.tv import tickets as tv

    pine = (REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine").read_text(
        encoding="utf-8"
    )
    assert 'str.format_time(time, "HH:mm", "America/New_York")' in pine
    assert "OVERNIGHT_24X5" in pine and "TV_NATIVE_STOP_LIMIT_50BP" in pine
    assert "ny_mins" not in pine and "ny_yyyymmdd" not in pine
    source = {
        "entries": [{"symbol": "AMD", "last_price": 100, "daily_change_pct": 6, "side": "BUY"}]
    }
    for venue in ("IBKR", "ALPACA"):
        for stamp, window in (
            ("2026-12-04T02:00:00Z", "20:00-04:00 BOATS"),
            ("2026-12-07T01:59:00Z", "20:00-21:00 BOATS-ONLY"),
            ("2026-12-07T02:00:00Z", "21:00-04:00 SIP 23x5"),
            ("2026-12-07T05:00:00Z", "21:00-04:00 SIP 23x5"),
        ):
            now = datetime.fromisoformat(stamp)
            doc = tv.build_half_auto_tickets(source, now_utc=now, venue=venue)
            expected = "ibkr_overnight" if venue == "IBKR" else window
            pack = tv.build_tv_order_presets(doc)
            card = pack["symbol_order_cards"][0]
            bp = tv.build_tv_layout_blueprints(doc)
            comp = tv.build_tv_compounding_manifest(doc)
            for value in (
                doc["tickets"][0],
                card,
                card["session_order_presets"]["OVERNIGHT"],
                comp["lossless_24x5_summary"],
                *(r["OVERNIGHT"] for r in pack["session_matrix"].values()),
            ):
                label = value["execution_mechanism_label"]
                assert expected in label and "schedule" in label.lower()
                if venue == "IBKR":
                    assert "BOATS" not in label
            assert expected in bp["lossless_24x5_mechanisms"]["OVERNIGHT"]["label"]
            assert expected in tv.render_tickets_markdown(doc)
            assert expected in tv.render_order_preset_cards_markdown(pack)
            assert expected in tv.render_tv_layout_quickstart_markdown(bp)
    for raw in (None, "invalid", "2026-12-07T15:00:00Z", "2026-12-07T15:00:00"):
        doc = {"venue": "ALPACA", "generated_at_utc": raw, "tickets": []}
        overnight = tv.build_tv_order_presets(doc)["lossless_24x5_mechanisms"]["OVERNIGHT"]
        assert "unknown" in overnight["label"].lower() or "21:00-04:00 SIP" in overnight["label"]
    holiday = datetime.fromisoformat("2026-12-25T01:00:00Z")
    assert tv.current_et_session(holiday) == "CLOSED"
    assert (
        "CLOSED"
        in tv.build_tv_order_presets({"venue": "ALPACA", "generated_at_utc": holiday.isoformat()})[
            "lossless_24x5_mechanisms"
        ]["OVERNIGHT"]["label"]
    )
    sip = datetime.fromisoformat("2026-12-07T02:01:00Z")
    alert = _valid_alert(
        venue="ALPACA",
        session="OVERNIGHT",
        ts_utc_ms=int(sip.timestamp() * 1000),
        stop_price=138.6,
        limit_collar_bps=50,
        execution_mechanism="SYNTHETIC_SIP_23X5_COLLARED_LIMIT",
    )
    assert validate_tv_alert_payload(alert, venue="ALPACA")["semi_auto_confirmed"] is False
    row = {
        "execution_mechanism": "SYNTHETIC_BOATS_COLLARED_LIMIT",
        "execution_mechanism_label": "observed fallback",
    }
    doc = tv.build_half_auto_tickets(
        {"entries": [source["entries"][0] | row]}, now_utc=sip, venue="ALPACA"
    )
    for item in (doc["tickets"][0], tv.build_tv_order_presets(doc)["symbol_order_cards"][0]):
        assert item["execution_mechanism"] == row["execution_mechanism"]
        assert item["execution_mechanism_label"] == "observed fallback"


def test_console_verifies_four_current_scripts_before_sync(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    import sys

    from tier0_sota.tv.tickets import CANONICAL_PINE_REL_PATHS, CANONICAL_PINE_SCRIPTS

    bash = shutil.which("bash")
    assert bash
    console = REPO_ROOT / "scripts/tv_console.sh"
    pack = tmp_path / "pack"
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
        # Resolve the same checkout as tv_sync_pine, even without an editable install.
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "TIER0_PACK_DIR": str(pack),
        "TIER0_DATA_ROOT": str(tmp_path / "empty"),
    }

    def sync(**extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [bash, str(console), "sync-pine"], env=env | extra, text=True, capture_output=True
        )

    for prepare, command, code in [
        ("_tier0_copy_clipboard(){ return 22; }", "tv_copy_pure_upstream", 22),
        (
            "_tier0_fnox_paper_run(){ echo staged; }; "
            "_tier0_copy_clipboard(){ cat >/dev/null; return 23; }",
            "tv_stage NVDA BUY",
            23,
        ),
        ("tv_tickets(){ return 17; }", "tv_copy_landscape_watchlist", 17),
        (
            "tv_tickets(){ :; }; clip.exe(){ :; }; wslpath(){ return 18; }",
            "tv_copy_high_liq_watchlist",
            18,
        ),
        ("_tier0_fnox_paper_run(){ return 19; }", "tv_stage NVDA BUY", 19),
        ("_tier0_python(){ echo false; }", "tv_show NVDA BUY 100 99", 1),
        (
            "_tier0_python(){ echo fake; }; "
            "fake(){ if [[ $2 == -c ]]; then echo payload; else return 21; fi; }",
            "tv_show NVDA BUY 100 99",
            21,
        ),
    ]:
        with subtests.test(command=command, code=code):
            result = subprocess.run(
                [
                    bash,
                    "-c",
                    'source "$1"; _tier0_copy_clipboard(){ cat >/dev/null; }; '
                    + prepare
                    + "; if "
                    + command
                    + "; then exit 0; else exit $?; fi",
                    "_",
                    str(console),
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            assert result.returncode == code and "[OK]" not in result.stdout, result

    # Deliberately expose no clipboard program, independent of host packages.
    tools = tmp_path / "tools"
    tools.mkdir()
    for cmd in ("dirname", "uname", "cat"):
        path = shutil.which(cmd)
        assert path
        (tools / cmd).symlink_to(path)
    copied = subprocess.run(
        [bash, str(console), "copy-pure-upstream"],
        env=env | {"PATH": str(tools)},
        text=True,
        capture_output=True,
    )
    assert copied.returncode != 0 and "Copied" not in copied.stdout
    assert "Copy failed" in copied.stderr and CANONICAL_PINE_SCRIPTS[0] in copied.stderr
    help_text = subprocess.check_output(
        [sys.executable, "-m", "tier0_sota.tv.tickets", "--help"], text=True, env=env
    )
    assert "four-script" not in help_text and "committed" in help_text

    pack.mkdir()
    mount = tmp_path / "mountinfo"
    for fs in ("9p", "drvfs"):
        mount.write_text(
            f"30 1 0:1 / / rw - ext4 /dev/test rw\n31 30 0:2 / {pack} rw - {fs} drvfs rw\n"
        )
        assert sync(TIER0_MOUNTINFO_PATH=str(mount)).returncode != 0
        assert not list(pack.iterdir())
    redirect = tmp_path / "redirect"
    redirect.symlink_to(pack, target_is_directory=True)
    assert sync(TIER0_PACK_DIR=str(redirect)).returncode != 0 and not list(pack.iterdir())
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("unchanged")
    first = pack / CANONICAL_PINE_SCRIPTS[-1]
    first.symlink_to(sentinel)
    assert sync().returncode != 0 and first.is_symlink() and sentinel.read_text() == "unchanged"
    first.unlink()
    unexpected_legacy = pack / "tier0_omni_sota_24x5.pine"
    unexpected_legacy.write_text("legacy")
    assert sync().returncode != 0 and list(pack.glob("*.pine")) == [unexpected_legacy]
    unexpected_legacy.unlink()
    current = sync()
    assert current.returncode == 0, current.stderr
    shas = json.loads(current.stdout)["pine_shas"]
    assert set(shas) == set(CANONICAL_PINE_SCRIPTS)
    for name, digest in shas.items():
        assert digest == hashlib.sha256((pack / name).read_bytes()).hexdigest()
        assert (
            digest
            == hashlib.sha256(
                (REPO_ROOT / "pine" / CANONICAL_PINE_REL_PATHS[name]).read_bytes()
            ).hexdigest()
        )

    # Isolate a stale checkout without Git metadata.
    clone = tmp_path / "copy"
    (clone / "scripts").mkdir(parents=True)
    shutil.copyfile(console, clone / "scripts" / console.name)
    shutil.copytree(
        REPO_ROOT / "src/tier0_sota",
        clone / "src/tier0_sota",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    console = clone / "scripts" / console.name
    empty = tmp_path / "missing"
    env["TIER0_PACK_DIR"] = str(empty)
    assert sync().returncode != 0 and not empty.exists()
    src = clone / "pine"
    shutil.copytree(REPO_ROOT / "pine", src)
    stale = src / CANONICAL_PINE_REL_PATHS[CANONICAL_PINE_SCRIPTS[-1]]
    stale.write_text("//@version=5\n")
    assert sync().returncode != 0 and not empty.exists()
    stale.unlink()
    assert sync().returncode != 0 and not empty.exists()


def test_console_paper_rpm_and_scan_failure(tmp_path: Path) -> None:
    import sys

    bash = shutil.which("bash")
    assert bash
    cmd = [bash, str(REPO_ROOT / "scripts/tv_console.sh")]
    env = {
        "PATH": f"{tmp_path}:{os.defpath}",
        "HOME": str(tmp_path),
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
        "TIER0_DATA_ROOT": str(tmp_path / "empty"),
    }
    for rpm in ("", "200"):
        override = {"TIER0_ALPACA_RPM": rpm} if rpm else {}
        out = subprocess.check_output([*cmd, "handles"], text=True, env=env | override)
        assert json.loads(out)["active_alpaca_profile"] == f"ALPACA_PAPER_{rpm or '1000'}"
    fake = tmp_path / "fnox"
    fake.write_text('#!/bin/sh\nprintf "%s" "$TIER0_ALPACA_RPM" > "$HOME/rpm"\nexit 7\n')
    fake.chmod(0o700)
    env["FNOX_AGE_KEY_FILE"] = str(fake)
    rejected = subprocess.run(
        [*cmd, "e2e", "--skip-tests", "--venue-profile", "UNRECOGNIZED"],
        text=True,
        capture_output=True,
        env=env,
    )
    assert rejected.returncode == 2
    assert not (tmp_path / "rpm").exists()
    for args, rpm in (([], "1000"), (["--venue-profile", "ALPACA_PAPER_200"], "200")):
        failed = subprocess.run(
            [*cmd, "e2e", "--skip-tests", *args], text=True, capture_output=True, env=env
        )
        assert failed.returncode != 0 and "[VERDICT: PASS]" not in failed.stdout
        assert (tmp_path / "rpm").read_text() == rpm
        assert not (tmp_path / "empty").exists()
