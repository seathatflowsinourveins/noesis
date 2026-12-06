"""Offline tests for scripts/nautilus_mcp_server.py FastMCP tools and --smoke CLI."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import nautilus_mcp_server as mcp_srv  # noqa: E402

from tier0_sota.discovery import BAR_DURATION_NS, PreWallViolationError  # noqa: E402

NY_TZ = ZoneInfo("America/New_York")


def test_fastmcp_registry_all_10_tools_and_dispatch() -> None:
    """Verify all 12 FastMCP tools register cleanly."""
    assert mcp_srv.mcp.name == "tier0-nautilus-engine"
    tools = asyncio.run(mcp_srv.mcp.list_tools())
    expected = [
        "check_prewall_pit_session",
        "compute_risk_sized_stop",
        "evaluate_l1_queue_markout",
        "get_engine_backbone_status",
        "get_live_performance_manifest",
        "get_live_tier_status_manifest",
        "get_live_watchlist_manifest",
        "get_tv_ecosystem_and_first_hint_snapshot",
        "inspect_venue_profile",
        "rank_symbols_advisory",
        "run_prewall_native_backbone_parity",
        "stage_semi_auto_order_preset",
    ]
    assert sorted(t.name for t in tools) == expected
    for tool in tools:
        assert isinstance(tool.description, str) and tool.description.strip()
        assert isinstance(tool.inputSchema, dict) and tool.inputSchema

    assert asyncio.run(mcp_srv.mcp.list_resources()) == []
    assert asyncio.run(mcp_srv.mcp.list_prompts()) == []

    call_res: Any = asyncio.run(
        mcp_srv.mcp.call_tool("check_prewall_pit_session", {"day": "2026-10-15"})
    )
    structured = call_res[1] if isinstance(call_res, tuple) else call_res
    if not isinstance(structured, dict):
        structured = json.loads(getattr(call_res[0][0], "text", "{}"))
    assert structured["pre_wall_ok"] is True
    assert structured["prior_xnys_session"] == "2026-10-14"


def test_tool_annotations_match_side_effects() -> None:
    """MCP ToolAnnotations: eleven local read-only tools, one local staged-ticket writer."""
    tools = {t.name: t.annotations for t in asyncio.run(mcp_srv.mcp.list_tools())}
    assert len(tools) == 12
    writer = tools.pop("stage_semi_auto_order_preset")
    assert writer is not None
    assert (
        writer.readOnlyHint,
        writer.destructiveHint,
        writer.idempotentHint,
        writer.openWorldHint,
    ) == (False, True, False, False)
    for name, ann in tools.items():
        assert ann is not None, name
        assert (ann.readOnlyHint, ann.destructiveHint, ann.idempotentHint, ann.openWorldHint) == (
            True,
            False,
            True,
            False,
        ), name


def test_engine_backbone_and_venue_live_refusals() -> None:
    for venue in ("IBKR_PAPER_4002", "ALPACA_PAPER_200"):
        st = mcp_srv.get_engine_backbone_status(venue)
        assert st["environment"] == "SANDBOX"
        assert st["broker_ports_open"] == 0
        assert st["paper_live_deployed"] is False
        assert st["live_execution_enabled"] is False
        assert st["risk_engine"]["bypass"] is False
        assert st["sessions_24x5"] == ["AFTER_HOURS", "OVERNIGHT", "PRE_MARKET", "RTH"]

    for live_venue in ("IBKR_LIVE_3000", "ALPACA_LIVE_ELITE_SMART_ROUTER"):
        with pytest.raises(PermissionError):
            mcp_srv.get_engine_backbone_status(live_venue)
        rep = mcp_srv.inspect_venue_profile(live_venue)
        assert rep["allowed"] is False and rep["executable_now"] is False
        assert "LIVE execution hard-refused (live_execution_enabled=False)" in rep["reasons"]
        rep_prot = mcp_srv.inspect_venue_profile(live_venue, intent="PROTECTIVE")
        assert rep_prot["allowed"] is False and rep_prot["executable_now"] is False

    # ADR-0029: ALPACA_LIVE_PRO_LINE_1000 refuses default Tier-3 autonomous entry while granting
    # Tiers 1-2 standing authorization (READ_ONLY, PROTECTIVE, OWNER_LINEAGE_ENTRY,
    # OPERATOR_CONFIRMED_ENTRY) with live_execution_enabled=False.
    with pytest.raises(PermissionError):
        mcp_srv.get_engine_backbone_status("ALPACA_LIVE_PRO_LINE_1000")
    pro_t3 = mcp_srv.inspect_venue_profile("ALPACA_LIVE_PRO_LINE_1000")
    assert pro_t3["allowed"] is False and pro_t3["executable_now"] is False
    assert pro_t3["live_execution_enabled"] is False
    assert any("Tiers 1-2 granted via ADR-0029" in r for r in pro_t3["reasons"])
    assert pro_t3["live_tiers"] == {
        "tier1_protective": True,
        "tier2_operator_confirmed": True,
        "tier3_autonomous_default": False,
    }
    for standing_intent in ("READ_ONLY", "PROTECTIVE", "OPERATOR_CONFIRMED_ENTRY"):
        pro_standing = mcp_srv.inspect_venue_profile(
            "ALPACA_LIVE_PRO_LINE_1000", intent=standing_intent
        )
        assert pro_standing["allowed"] is True and pro_standing["executable_now"] is True
        assert pro_standing["reasons"] == [] and pro_standing["live_execution_enabled"] is False

    assert mcp_srv.inspect_venue_profile("ALPACA_PAPER_200", algo="DMA")["allowed"] is False
    assert (
        mcp_srv.inspect_venue_profile("ALPACA_PAPER_200", require_24x5_overnight=True)["allowed"]
        is False
    )


def test_risk_stop_parity_pit_and_l1_markout(tmp_path: Path) -> None:
    long_res = mcp_srv.compute_risk_sized_stop("100.00", "long", "100000")
    assert long_res["capped_stop_price"] == "98.00" and long_res["shares"] == 100
    assert Decimal(long_res["max_loss_pct"]) == Decimal("0.0200")
    with pytest.raises(ValueError, match="violates hard Tier-0 cap"):
        mcp_srv.compute_risk_sized_stop("100.00", "LONG", "100000", "0.05")
    with pytest.raises(InvalidOperation):
        mcp_srv.compute_risk_sized_stop("bad", "LONG", "100000")

    par = mcp_srv.run_prewall_native_backbone_parity(symbol="NVDA", day="2026-10-15")
    assert par["overall_ok"] is True and par["live_profile_refused"] is True
    with pytest.raises(PreWallViolationError):
        mcp_srv.run_prewall_native_backbone_parity(symbol="NVDA", day="2026-10-16")
    with pytest.raises(PreWallViolationError):
        mcp_srv.check_prewall_pit_session("2026-10-16")

    t0 = int(datetime(2026, 10, 15, 9, 30, tzinfo=NY_TZ).astimezone(UTC).timestamp()) * 10**9
    q_dir = tmp_path / "published-orb" / "quotes" / "NVDA"
    t_dir = tmp_path / "published-orb" / "trades" / "NVDA"
    q_dir.mkdir(parents=True)
    t_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "t_ns": [t0 + i * 1_000_000_000 for i in range(30)],
            "bp": [100.00 + (0.02 if i > 10 else 0.0) for i in range(30)],
            "bs": [500.0] * 30,
            "ap": [100.02 + (0.02 if i > 10 else 0.0) for i in range(30)],
            "as": [500.0] * 30,
        }
    ).write_parquet(q_dir / "2026-10-15_00.parquet")
    pl.DataFrame(
        {
            "t_ns": [t0 + i * 2_000_000_000 + 500_000_000 for i in range(10)],
            "p": [100.00] * 10,
            "s": [600.0] * 10,
        }
    ).write_parquet(t_dir / "2026-10-15_00.parquet")
    l1_res = mcp_srv.evaluate_l1_queue_markout("NVDA", day="2026-10-15", root=str(tmp_path))
    assert l1_res["ok"] is True and l1_res["passive_order_submitted"] is True


def test_manifests_ranking_and_semi_auto_staging(tmp_path: Path) -> None:
    wl = tmp_path / "live_watchlist_manifest.json"
    wl.write_text(
        json.dumps({"schema_version": "tier0.watchlist-manifest.v1", "entries": []}),
        encoding="utf-8",
    )
    assert mcp_srv.get_live_watchlist_manifest(str(wl))["ok"] is True
    assert mcp_srv.get_live_watchlist_manifest(str(tmp_path / "missing.json"))["ok"] is False

    pf = tmp_path / "perf.json"
    pf.write_text(json.dumps({"schema_version": "tier0.perf.v1", "equity": 100000}), "utf-8")
    assert mcp_srv.get_live_performance_manifest(str(pf))["ok"] is True

    t0 = int(datetime(2026, 10, 15, 9, 30, tzinfo=NY_TZ).astimezone(UTC).timestamp()) * 10**9
    bars_dir = tmp_path / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15"
    bars_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA", "SOXL", "SOXL"],
            "t_ns": [t0, t0 + BAR_DURATION_NS, t0, t0 + BAR_DURATION_NS],
            "o": [100.0, 102.0, 30.0, 30.1],
            "h": [103.0, 105.0, 30.2, 30.2],
            "l": [99.5, 101.5, 29.9, 30.0],
            "c": [102.0, 104.5, 30.1, 30.15],
            "v": [100_000.0, 120_000.0, 200_000.0, 200_000.0],
        }
    ).write_parquet(bars_dir / "part.parquet")
    rk = mcp_srv.rank_symbols_advisory(day="2026-10-15", min_dollar_volume=1e6, root=str(tmp_path))
    assert rk["ok"] is True and rk["entries"][0]["symbol"] == "NVDA"
    assert "reconcile_level_px" in rk["entries"][0]
    assert "reversal_stage" in rk["entries"][0]
    assert "grand_market_ranking" in rk and rk["grand_market_ranking"]["present"] is False
    assert "decisive_summary" in rk
    assert "approaching_reversals" in rk
    assert "tv_sync_status" in rk

    staged_p = tmp_path / "staged.json"
    ok_s = mcp_srv.stage_semi_auto_order_preset(
        symbol="NVDA",
        side="BUY",
        session="AFTER_HOURS",
        payload={"limit_collar_bps": 35},
        staged_path=str(staged_p),
    )
    assert ok_s["ok"] is True and ok_s["semi_auto_confirmed"] is False
    bad_live = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "NVDA",
            "side": "BUY",
            "session": "RTH",
            "endpoint": "api.alpaca.markets",
        }
    )
    assert bad_live["ok"] is False


def test_mcp_server_smoke_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert mcp_srv.main(["--smoke"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["tools_count"] == 12

    calls: list[str] = []
    monkeypatch.setattr(mcp_srv.mcp, "run", lambda *, transport="stdio": calls.append(transport))
    assert mcp_srv.main([]) == 0
    assert calls == ["stdio"]

    proc = subprocess.run(
        [sys.executable, "scripts/nautilus_mcp_server.py", "--smoke"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    sub = json.loads(proc.stdout)
    assert sub["ok"] is True and sub["tools_count"] == 12


def test_get_live_tier_status_manifest_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify get_live_tier_status_manifest reads local ADR-0029 manifests read-only."""
    tools = {t.name: t for t in asyncio.run(mcp_srv.mcp.list_tools())}
    lt_schema = tools["get_live_tier_status_manifest"].inputSchema
    assert lt_schema.get("properties", {}) == {}

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    miss = mcp_srv.get_live_tier_status_manifest()
    assert miss["ok"] is False
    assert miss["read_only"] is True
    assert miss["broker_calls"] == 0
    assert miss["live_execution_enabled"] is False
    assert miss["missing"] == ["observer", "lossless_coverage", "live_promotion_state"]

    (tmp_path / "manifests").mkdir(parents=True)
    (tmp_path / "live" / "manifests").mkdir(parents=True)
    (tmp_path / "manifests" / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "read_only": True,
                "live_execution_enabled": False,
                "live_total_open_shares": 166,
                "live_protected_shares_count": 165,
                "live_unprotected_shares_count": 1,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "live" / "manifests" / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.lossless-coverage.v1",
                "unprotected_shares_count": 1,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "live" / "manifests" / "live_promotion_state.json").write_text(
        json.dumps(
            {
                "schema": "tier0.live-promotion-state.v1",
                "legs": {
                    "LONG": {"status": "PAPER", "live_entry_eligible": False, "latched": False},
                    "SHORT": {"status": "PAPER", "live_entry_eligible": False, "latched": False},
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "live" / "manifests" / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "gain_protect_exits_total": 3,
                "fast_sell_reentries_total": 2,
                "dynamic_ratchet_cadence_secs": {"ALPACA_LIVE1": 0.4},
            }
        ),
        encoding="utf-8",
    )
    ok_res = mcp_srv.get_live_tier_status_manifest()
    assert ok_res["ok"] is True
    assert ok_res["read_only"] is True
    assert ok_res["broker_calls"] == 0
    assert ok_res["live_execution_enabled"] is False
    assert ok_res["unprotected_shares_count"] == 1
    assert ok_res["missing"] == []
    assert ok_res["refused"] == {}
    assert ok_res["tier3_legs"]["LONG"]["status"] == "PAPER"
    assert ok_res["tier3_legs"]["SHORT"]["live_entry_eligible"] is False
    assert ok_res["micro_live_1share"]["gain_protect_exits_total"] == 3
    assert ok_res["micro_live_1share"]["fast_sell_reentries_total"] == 2
    assert ok_res["micro_live_1share"]["dynamic_ratchet_cadence_secs"] == pytest.approx(0.4)

    # Verify Track 12E telemetry keys merge cleanly even when observer["micro_live_1share"] exists!
    (tmp_path / "manifests" / "live_account_tier1_telemetry_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-account-tier1-telemetry.v1",
                "read_only": True,
                "live_execution_enabled": False,
                "live_total_open_shares": 166,
                "live_protected_shares_count": 166,
                "live_unprotected_shares_count": 0,
                "micro_live_1share": {
                    "enabled": True,
                    "max_qty": 1,
                    "entries_submitted": 7,
                    "fills_confirmed": 6,
                },
            }
        ),
        encoding="utf-8",
    )
    obs_res = mcp_srv.get_live_tier_status_manifest()
    assert obs_res["micro_live_1share"]["entries_submitted"] == 7
    assert obs_res["micro_live_1share"]["gain_protect_exits_total"] == 3
    assert obs_res["micro_live_1share"]["fast_sell_reentries_total"] == 2
    assert obs_res["micro_live_1share"]["dynamic_ratchet_cadence_secs"] == pytest.approx(0.4)


def test_workflow_manifest_summary_surfaces_exact_degraded_predicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP telemetry states why the workflow manifest is DEGRADED, not only that it is."""
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    (tmp_path / "live" / "manifests").mkdir(parents=True)
    wf_path = manifests / "1000rpm_lossless_workflow_manifest.json"

    assert mcp_srv.get_live_tier_status_manifest()["workflow_manifest_summary"] is None

    generated = datetime.now(UTC) - timedelta(seconds=40)
    wf_doc: dict[str, Any] = {
        "schema_version": "tier0.1000rpm-lossless-workflow.v1",
        "generated_at_utc": generated.isoformat(),
        "manifest_health": "DEGRADED",
        # Order, duplicates and junk entries of the source file must not reach the operator.
        "degraded_reasons": [
            "stale:paper_execution_status",
            "paper_reconcile_failing:PermissionError",
            "stale:paper_execution_status",
            7,
            "",
        ],
        "micro_live_1share_enabled": True,
        "tiers": {"tier1_protective": {"unprotected_shares_count": 0}},
    }
    wf_path.write_text(json.dumps(wf_doc), encoding="utf-8")
    summary = mcp_srv.get_live_tier_status_manifest()["workflow_manifest_summary"]
    assert summary["manifest_health"] == "DEGRADED"
    assert summary["degraded_reasons"] == [
        "paper_reconcile_failing:PermissionError",
        "stale:paper_execution_status",
    ]
    assert summary["generated_at_utc"] == generated.isoformat()
    assert 40 <= summary["manifest_age_secs"] < 160
    assert summary["micro_live_1share_enabled"] is True
    assert summary["tier1_protective"] == {"unprotected_shares_count": 0}

    # A healthy manifest reports an empty list, and a malformed field never raises.
    for raw_reasons in ([], None, "stale:paper_execution_status", {"a": 1}):
        wf_path.write_text(
            json.dumps(wf_doc | {"manifest_health": "OK", "degraded_reasons": raw_reasons}),
            encoding="utf-8",
        )
        ok_summary = mcp_srv.get_live_tier_status_manifest()["workflow_manifest_summary"]
        assert ok_summary["manifest_health"] == "OK"
        assert ok_summary["degraded_reasons"] == []

    # The performance tool reads the same manifest and reports the same predicates.
    wf_path.write_text(json.dumps(wf_doc), encoding="utf-8")
    perf_path = manifests / "paper_farm_live_performance_manifest.json"
    perf_path.write_text(
        json.dumps({"schema_version": "tier0.paper-farm-live-performance.v1"}), encoding="utf-8"
    )
    perf = mcp_srv.get_live_performance_manifest(str(perf_path))
    assert perf["ok"] is True
    assert perf["workflow_1000rpm"]["manifest_health"] == "DEGRADED"
    assert perf["workflow_1000rpm"]["degraded_reasons"] == summary["degraded_reasons"]


def test_manifest_tools_refuse_secret_and_out_of_root_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify manifest MCP tools reject credential paths, non-manifest names, and symlinks."""
    secret_file = tmp_path / "auth.json"
    secret_file.write_text(json.dumps({"token": "do-not-expose"}), encoding="utf-8")

    # 1. Credential paths & unapproved filenames are refused on watchlist & performance tools.
    for bad_path in (
        "~/.codex/auth.json",
        "~/.claude/.credentials.json",
        "~/.config/fnox/live-age.txt",
        str(secret_file),
        str(Path.home() / ".codex" / "auth.json"),
    ):
        wl_bad = mcp_srv.get_live_watchlist_manifest(bad_path)
        assert wl_bad["ok"] is False
        assert "Refused" in wl_bad["error"]

        pf_bad = mcp_srv.get_live_performance_manifest(bad_path)
        assert pf_bad["ok"] is False
        assert "Refused" in pf_bad["error"]

    # 2. Outside-temp non-manifest path (even with a valid manifest filename) is refused.
    outside_named = Path.home() / "live_watchlist_manifest.json"
    wl_out = mcp_srv.get_live_watchlist_manifest(str(outside_named))
    assert wl_out["ok"] is False
    assert "Refused" in wl_out["error"]

    # 3. Symlink escape inside TIER0_DATA_ROOT/manifests -> outside secret is refused via realpath.
    outside_root = tmp_path / "outside_root"
    outside_root.mkdir()
    outside_secret = outside_root / "live_account_tier1_telemetry_manifest.json"
    outside_secret.write_text(json.dumps({"secret": "leaked"}), encoding="utf-8")

    data_root = tmp_path / "data_root"
    (data_root / "manifests").mkdir(parents=True)
    (data_root / "live" / "manifests").mkdir(parents=True)
    escape_link = data_root / "manifests" / "live_account_tier1_telemetry_manifest.json"
    escape_link.symlink_to(outside_secret)

    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))
    escaped_res = mcp_srv.get_live_tier_status_manifest()
    assert escaped_res["ok"] is False
    assert "observer" in escaped_res["refused"]
    assert escaped_res["observer"] is None


def test_mcp_stage_preset_24x5_session_parity_and_watchlist_tv_sync(tmp_path: Path) -> None:
    staged_p = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    staged_p.parent.mkdir(parents=True)
    res = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "DRAM",
            "side": "BUY",
            "session": "PRE_MARKET",
            "limit_collar_bps": 35,
            "trigger_price": 37.24,
            "natr_pct": 0.012,
            "rvol": 2.8,
            "darkpool_trf_ratio": 0.41,
            "technical_alignment_score": 74.5,
            "calibrated_category": "SUDDEN_VOLUME_IGNITION",
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
    )
    assert res["ok"] is True
    assert res["qty"] == 1
    assert res["semi_auto_confirmed"] is False
    assert res["live_execution_enabled"] is False
    assert res["paper_only"] is True
    assert res["venue_profile"] == "ALPACA_PAPER_1000"
    assert res["min_trailing_pct"] > 0.0
    assert res["auto_reverse_policy"] == "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE"
    sop = res["session_order_presets"]
    assert sorted(sop.keys()) == ["AFTER_HOURS", "OVERNIGHT", "PRE_MARKET", "RTH"]
    assert sop["RTH"]["order_mode"] == "STOP_MARKET"
    assert (
        sop["RTH"]["alpaca_order_request"]
        == "LimitOrderRequest(order_class=OTO, time_in_force=GTC, extended_hours=False) "
        "+ StopOrderRequest(GTC)"
    )
    assert sop["RTH"]["optional_native_trailing_request"] == "TrailingStopOrderRequest"
    assert sop["RTH"]["nautilus_order_type"] == "TrailingStopMarketOrder"
    assert sop["RTH"]["protective_order_mechanism"] == "GTC_NATIVE_STOP_RATCHET"
    assert sop["RTH"]["broker_entry_order"]["order_class"] == "OTO"
    assert sop["RTH"]["broker_entry_order"]["time_in_force"] == "GTC"
    assert sop["RTH"]["broker_entry_order"]["extended_hours"] is False
    assert sop["RTH"]["broker_protective_order"]["native_trailing_on_normal_path"] is False
    assert sop["RTH"]["broker_protective_order"]["alpaca_request_class"] == "StopOrderRequest"
    assert sop["PRE_MARKET"]["order_mode"] == "STOP_LIMIT"
    assert sop["PRE_MARKET"]["protective_order_mechanism"] == "SUPERVISED_STOP_COLLARED_DAY_LIMIT"
    assert sop["PRE_MARKET"]["broker_entry_order"]["order_class"] == "SIMPLE"
    assert sop["PRE_MARKET"]["broker_entry_order"]["time_in_force"] == "DAY"
    assert sop["PRE_MARKET"]["broker_entry_order"]["extended_hours"] is True
    assert sop["PRE_MARKET"]["collar_bps"] == 35.0
    assert sop["PRE_MARKET"]["alpaca_entry_modify_rpm_budget"] == 900
    assert sop["PRE_MARKET"]["alpaca_exit_reserve_rpm"] == 100
    assert sop["OVERNIGHT"]["collar_bps"] == 50.0
    assert sop["OVERNIGHT"]["ibkr_max_rpm"] == 3000
    assert sop["OVERNIGHT"]["ibkr_exit_reserve_rpm"] == 300
    assert set(res["r_lock_levels"].keys()) >= {
        "be_plus_fee_price",
        "lock_at_1r",
        "lock_at_2r",
        "lock_at_3r",
        "fast_sell_non_noise_reverse_trigger",
    }
    assert res["momentum_trigger_reason"]["calibrated_category"] == "SUDDEN_VOLUME_IGNITION"
    assert res["momentum_trigger_reason"]["rvol"] == pytest.approx(2.8)
    assert res["momentum_trigger_reason"]["darkpool_trf_ratio"] == pytest.approx(0.41)

    # Verify get_live_watchlist_manifest exposes sibling staged_tv_presets & tv_order_presets.
    (staged_p.parent / "tv_order_presets.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-order-presets.v1",
                "venue_profile": "ALPACA_PAPER_1000",
                "symbol_order_cards": [{"symbol": "DRAM"}],
            }
        ),
        encoding="utf-8",
    )
    (staged_p.parent / "tv_watchlist_sync_payload.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-watchlist-sync-payload.v1",
                "watchlists": {
                    "active": {"symbol_count": 5},
                    "alert_bound": {"symbol_count": 3},
                },
            }
        ),
        encoding="utf-8",
    )
    movers_p = tmp_path / "live_whole_market_movers_manifest.json"
    movers_p.write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "entries": [{"symbol": "DRAM"}],
            }
        ),
        encoding="utf-8",
    )
    wl_res = mcp_srv.get_live_watchlist_manifest(str(movers_p))
    assert wl_res["ok"] is True
    tv_sync = wl_res["tv_sync"]
    assert tv_sync["staged_tv_presets_count"] == 1
    assert tv_sync["staged_tv_presets"][0]["symbol"] == "DRAM"
    assert tv_sync["staged_tv_presets"][0]["sessions_covered"] == [
        "AFTER_HOURS",
        "OVERNIGHT",
        "PRE_MARKET",
        "RTH",
    ]
    assert tv_sync["tv_order_presets_count"] == 1
    assert tv_sync["tv_order_presets_venue_profile"] == "ALPACA_PAPER_1000"
    assert "watchlist_sync_payload_counts" not in tv_sync
    assert [row["symbol"] for row in tv_sync["early_mover_rankings"]] == ["DRAM"]

    # Direct read of tv_order_presets.json and staged_tv_presets.json also admitted fail-closed.
    assert mcp_srv.get_live_watchlist_manifest(str(staged_p))["ok"] is True
    assert (
        mcp_srv.get_live_watchlist_manifest(str(staged_p.parent / "tv_order_presets.json"))["ok"]
        is True
    )


def test_get_tv_ecosystem_and_first_hint_snapshot_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 12th MCP tool reads TV ecosystem & First-Hint manifests read-only and symlink-safe."""
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    miss = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot()
    assert miss["ok"] is False
    assert miss["read_only"] is True
    assert miss["broker_calls"] == 0
    assert miss["live_execution_enabled"] is False
    assert miss["semi_auto_confirmed"] is False

    manifests = tmp_path / "manifests"
    tv_pack = manifests / "tv_sota_pack"
    tv_pack.mkdir(parents=True)
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "first_hint_summary": {"eligible_count": 1},
                "first_hint_unusual_volume_movers": [
                    {
                        "symbol": "SOXL",
                        "tod_rvol": 3.4,
                        "spread_bps": 12.0,
                        "decisive_confidence_score": 88.5,
                        "confidence_tier": "DECISIVE_TIER_S",
                        "decisive_setup_mode": "MTF_CONFIDENT_MOVER_LONG",
                        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                        "recommended_cash_alloc_pct": 0.2,
                        "disarm_reasons": [],
                    }
                ],
                "unusual_volume_anomalies": [{"symbol": "NVDA", "hidden_vol_ratio": 2.2}],
            }
        ),
        encoding="utf-8",
    )
    (manifests / "multi_interval_sota_decision_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.multi-interval-sota-decision.v1",
                "market_indicator_mtf_sync": {"mtf_sync_state": "PULLBACK_LONG_DIP"},
                "symbol_mtf_decisions": {
                    "SOXL": {
                        "symbol": "SOXL",
                        "recommended_side": "LONG",
                        "decisive_confidence_score": 88.5,
                        "confidence_tier": "DECISIVE_TIER_S",
                        "decisive_setup_mode": "MTF_CONFIDENT_MOVER_LONG",
                        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                        "recommended_cash_alloc_pct": 0.2,
                    },
                    "THIN": {
                        "symbol": "THIN",
                        "recommended_side": "NONE",
                        "decisive_confidence_score": 45.0,
                        "confidence_tier": "DISARMED_FALSE_ALARM",
                        "decisive_setup_mode": "DISARMED_FALSE_ALARM",
                        "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
                        "recommended_cash_alloc_pct": 0.0,
                        "disarm_reasons": ["WIDE_SPREAD_THIN"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "summary": {
                    "primary_focus_symbol": "NASDAQ:NVDA",
                    "top_ranked_count": 2,
                    "disarmed_count": 1,
                },
                "top_candidates": [
                    {
                        "grand_rank": 1,
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "side": "BUY",
                        "opportunity_track": "EARLY_MOMENTUM_IGNITION",
                        "grand_rank_score": 93.5,
                        "confidence_score": 91.0,
                        "confidence_tier": "DECISIVE_TIER_S",
                        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                    },
                    {
                        "grand_rank": 2,
                        "symbol": "TSLA",
                        "tv_symbol": "NASDAQ:TSLA",
                        "side": "SELL",
                        "opportunity_track": "APPROACHING_REVERSAL_POINT",
                        "grand_rank_score": 81.2,
                        "confidence_score": 76.0,
                        "confidence_tier": "APPROACHING_WATCH",
                        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                        "reversal_convergence": {
                            "reversal_stage": "APPROACHING_REVERSAL_POINT",
                            "reversal_direction": "SHORT",
                            "reversal_proximity_score": 78.5,
                            "vwap_dist_natr": 1.85,
                            "reconcile_level_px": 252.4,
                            "reconcile_distance_pct": 2.1,
                            "reconcile_confidence": 0.72,
                            "auto_reverse_ready": False,
                        },
                    },
                ],
                "tracks": {
                    "early_momentum_ignition": [],
                    "at_decisive_reversal": [],
                    "approaching_reversal_point": [
                        {
                            "symbol": "TSLA",
                            "tv_symbol": "NASDAQ:TSLA",
                            "side": "SELL",
                            "opportunity_track": "APPROACHING_REVERSAL_POINT",
                            "confidence_tier": "APPROACHING_WATCH",
                            "grand_rank_score": 81.2,
                            "reversal_convergence": {
                                "reversal_stage": "APPROACHING_REVERSAL_POINT",
                                "reversal_direction": "SHORT",
                                "reversal_proximity_score": 78.5,
                                "vwap_dist_natr": 1.85,
                                "reconcile_level_px": 252.4,
                                "reconcile_distance_pct": 2.1,
                                "reconcile_confidence": 0.72,
                                "auto_reverse_ready": False,
                            },
                        }
                    ],
                },
                "disarmed_candidates": [{"symbol": "MU"}],
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "tv_upstream_sota_convergence_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tv-upstream-sota-convergence.v1",
                "mcp_tools_count": 12,
                "official_tradingview_upstreams": {
                    "tradingview_official_mcp": {
                        "authenticated": True,
                        "status": "AUTHENTICATED_VERIFIED_LIVE",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "tv_mcp_sync_receipt.json").write_text(
        json.dumps(
            {
                "official_tv_mcp": {
                    "authenticated": True,
                    "status": "AUTHENTICATED_VERIFIED_LIVE",
                },
                "pinescript_reference_mcp": {"status": "VERIFIED_PASS"},
                "pine_cloud_validations": {
                    "pine/tier0_omni_sota_24x5.pine": {"sha256_matches_cloud": True}
                },
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "tv_grand_rank_alerts.json").write_text(
        json.dumps({"schema_version": "tier0.tv-grand-rank-alerts.v1", "alerts_count": 2}),
        encoding="utf-8",
    )
    (tv_pack / "tv_alert_and_screener_blueprints.json").write_text(
        json.dumps(
            {
                "disarmed_false_alarms_count": 2,
                "grand_rank_alerts_count": 2,
                "alert_templates": [{"id": "first_hint"}],
                "screener_filters": [{"id": "T0_PINE_SCREENER_FIRST_HINT"}],
                "mtf_layouts": [{"id": "LAYOUT_A"}],
                "order_presets": [{"id": "T0_EXT_COLLARED_35BP"}],
            }
        ),
        encoding="utf-8",
    )
    (tv_pack / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [{"symbol": "SOXL", "semi_auto_confirmed": False}]}),
        encoding="utf-8",
    )

    ok_res = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot(limit=5)
    assert ok_res["ok"] is True
    assert ok_res["read_only"] is True
    assert ok_res["broker_calls"] == 0
    assert ok_res["live_execution_enabled"] is False
    assert ok_res["semi_auto_confirmed"] is False
    assert ok_res["first_hint_count"] == 1
    assert ok_res["first_hint_unusual_volume_movers"][0]["symbol"] == "SOXL"
    assert ok_res["market_indicator_mtf_sync"]["mtf_sync_state"] == "PULLBACK_LONG_DIP"
    assert ok_res["tv_blueprints_summary"]["alert_templates_count"] == 1
    assert ok_res["tv_blueprints_summary"]["disarmed_false_alarms_count"] == 2
    assert ok_res["tv_blueprints_summary"]["grand_rank_alerts_count"] == 2
    assert ok_res["decisive_summary"]["decisive_candidates_count"] == 3
    assert ok_res["decisive_summary"]["disarmed_false_alarms_count"] == 2
    assert ok_res["decisive_summary"]["top_decisive_candidates"][0]["symbol"] == "NVDA"
    assert any(
        item["symbol"] == "SOXL" for item in ok_res["decisive_summary"]["top_decisive_candidates"]
    )
    assert ok_res["decisive_summary"]["top_disarm_reasons"] == ["WIDE_SPREAD_THIN"]
    assert ok_res["decisive_summary"]["primary_focus_symbol"] == "NASDAQ:NVDA"
    assert ok_res["grand_market_ranking"]["present"] is True
    assert ok_res["grand_market_ranking"]["summary"]["primary_focus_symbol"] == "NASDAQ:NVDA"
    assert ok_res["approaching_reversals"][0]["symbol"] == "TSLA"
    assert ok_res["approaching_reversals"][0]["reconcile_level_px"] == pytest.approx(252.4)
    assert ok_res["tv_sync_status"]["official_tv_mcp_authenticated"] is True
    assert ok_res["tv_sync_status"]["auth_status_consistent"] is True
    assert ok_res["tv_sync_status"]["pine_cloud_sha256_matches_count"] == 1
    assert ok_res["tv_sync_status"]["grand_rank_alerts_count"] == 2
    assert ok_res["staged_presets_count"] == 1
    assert ok_res["refused"] == {}

    # Symlink escape outside TIER0_DATA_ROOT/manifests must be refused.
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"secret": "no"}), encoding="utf-8")
    (tv_pack / "tv_upstream_sota_convergence_manifest.json").unlink()
    (tv_pack / "tv_upstream_sota_convergence_manifest.json").symlink_to(outside)
    escaped = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot()
    assert escaped["ok"] is False
    assert "tv_convergence" in escaped["refused"]


def test_mcp_wave3_dual_lists_mega_trend_and_1000rpm_gain_protect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 12/12 MCP tools expose Wave-3A dual lists, 5/5 mega-trend & 1000-RPM gain protect."""
    lake = tmp_path / "lake"
    td = "2026-10-15"
    bar_dir = lake / "alpaca-sip" / "raw" / "bars-1min" / td
    bar_dir.mkdir(parents=True)
    t0 = int(datetime(2026, 10, 15, 9, 30, tzinfo=NY_TZ).astimezone(UTC).timestamp()) * 10**9
    pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "t_ns": [t0, t0 + BAR_DURATION_NS],
            "o": [138.0, 139.0],
            "h": [140.0, 141.5],
            "l": [137.8, 138.9],
            "c": [139.5, 141.2],
            "v": [500_000.0, 650_000.0],
        }
    ).write_parquet(bar_dir / "part.parquet")

    manifests = tmp_path / "manifests"
    tv_pack = manifests / "tv_sota_pack"
    tv_pack.mkdir(parents=True)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))

    mega_nvda = {
        "grand_rank": 1,
        "symbol": "NVDA",
        "tv_symbol": "NASDAQ:NVDA",
        "side": "BUY",
        "opportunity_track": "EARLY_MOMENTUM_IGNITION",
        "grand_rank_score": 96.4,
        "confidence_score": 92.8,
        "confidence_tier": "DECISIVE_TIER_S",
        "mtf_mega_trend": {"aligned": True, "aligned_intervals_count": 5, "total_intervals": 5},
        "list_memberships": ["MEGA_TREND_MTF_UNANIMOUS", "LOSSLESS_HIGH_LIQ_MID_LARGE_CAPS"],
    }
    rocket_reto = {
        "grand_rank": 2,
        "symbol": "RETO",
        "tv_symbol": "NASDAQ:RETO",
        "side": "BUY",
        "opportunity_track": "EARLY_MOMENTUM_IGNITION",
        "grand_rank_score": 88.2,
        "confidence_score": 83.0,
        "confidence_tier": "CONFIDENT_TIER_A",
        "early_momentum_rocket": True,
        "list_memberships": ["LANDSCAPE_EXTREME_MOVERS"],
    }
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({"schema_version": "tier0.whole-market-movers.v2", "entries": [mega_nvda]}),
        encoding="utf-8",
    )
    (manifests / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "summary": {
                    "primary_focus_symbol": "NASDAQ:NVDA",
                    "mega_trend_unanimous_count": 1,
                    "landscape_extreme_movers_count": 1,
                    "lossless_high_liq_mid_large_caps_count": 1,
                },
                "top_candidates": [mega_nvda, rocket_reto],
                "tracks": {
                    "early_momentum_ignition": [mega_nvda, rocket_reto],
                    "at_decisive_reversal": [],
                    "approaching_reversal_point": [],
                    "mega_trend_mtf_unanimous": [mega_nvda],
                },
                "landscape_extreme_movers": [rocket_reto],
                "lossless_high_liq_mid_large_caps": [mega_nvda],
                "disarmed_candidates": [],
            }
        ),
        encoding="utf-8",
    )
    (manifests / "1000rpm_lossless_workflow_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.1000rpm-lossless-workflow.v1",
                "venue_profile": "ALPACA_PAPER_1000",
                "rate_budgets": {"total_rpm_budget": 1000, "exit_reserve_rpm": 125},
                "grand_ranking_gain_protect": {
                    "available": True,
                    "mega_trend_unanimous_count": 1,
                    "landscape_extreme_movers_count": 1,
                    "lossless_high_liq_mid_large_caps_count": 1,
                    "landscape_rocket_cadence_secs": 0.60,
                    "mid_large_cap_cadence_secs": 0.75,
                    "exit_reserve_rpm": 125,
                    "unprotected_shares_count": 0,
                    "top_mega_trend_symbols": ["NVDA"],
                    "top_landscape_extreme_symbols": ["RETO"],
                    "top_high_liq_mid_large_symbols": ["NVDA"],
                },
            }
        ),
        encoding="utf-8",
    )

    tools = asyncio.run(mcp_srv.mcp.list_tools())
    assert len(tools) == 12

    snap = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot(limit=5)
    assert snap["ok"] is True
    assert snap["mega_trend_mtf_unanimous"][0]["symbol"] == "NVDA"
    assert snap["landscape_extreme_movers"][0]["symbol"] == "RETO"
    assert snap["lossless_high_liq_mid_large_caps"][0]["symbol"] == "NVDA"
    assert snap["lossless_1000rpm_gain_protect"]["exit_reserve_rpm"] == 125
    assert snap["lossless_1000rpm_gain_protect"]["unprotected_shares_count"] == 0

    adv = mcp_srv.rank_symbols_advisory(
        day=td, top_k=5, min_dollar_volume=100_000.0, root=str(lake)
    )
    assert adv["ok"] is True
    assert adv["advisory_only"] is True
    assert adv["mega_trend_mtf_unanimous"][0]["symbol"] == "NVDA"
    assert adv["landscape_extreme_movers"][0]["symbol"] == "RETO"
    assert adv["lossless_high_liq_mid_large_caps"][0]["symbol"] == "NVDA"
    assert adv["lossless_1000rpm_gain_protect"]["exit_reserve_rpm"] == 125

    # Symlink escape on 1000rpm_lossless_workflow_manifest.json must be refused.
    outside = tmp_path / "outside_wf.json"
    outside.write_text(json.dumps({"bad": True}), encoding="utf-8")
    (manifests / "1000rpm_lossless_workflow_manifest.json").unlink()
    (manifests / "1000rpm_lossless_workflow_manifest.json").symlink_to(outside)
    escaped = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot(limit=5)
    assert escaped["ok"] is False
    assert "workflow_manifest" in escaped["refused"]


def _make_v1_session_payload(
    *,
    session: str,
    side: str = "BUY",
    venue: str = "ALPACA",
    venue_profile: str = "ALPACA_PAPER_1000",
    ts_utc: datetime | None = None,
    data_source: str = "tradingview_pine_v6",
    **overrides: Any,
) -> dict[str, Any]:
    from tier0_sota import engine as eng

    prof = eng.get_session_protection_profile(session)
    ref_px = Decimal("100.00")
    stop_px = Decimal("99.00") if side == "BUY" else Decimal("101.00")
    stamp = ts_utc or datetime(2026, 12, 2, 15, 0, 0, tzinfo=UTC)
    payload: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "strategy_id": "SignalExecutionStrategy",
        "data_source": data_source,
        "symbol": "SOXL",
        "ts_utc_ms": int(stamp.timestamp() * 1000),
        "bar_confirmed": True,
        "venue": venue,
        "venue_profile": venue_profile,
        "side": side,
        "session": session,
        "order_type": prof.order_mode,
        "trigger_price": float(ref_px),
        "stop_price": float(stop_px),
        "limit_collar_bps": float(prof.limit_collar_pct * Decimal("10000")),
        "natr_pct": 0.020,
        "trailing_schedule": "baseline",
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "qty": 1,
        "semi_auto_confirmed": False,
    }
    payload.update(overrides)
    return payload


def test_mcp_stage_preset_4session_minimal_and_v1_parity_and_broker_transparency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minimal and v1 presets enforce identical 4-session contracts with zero dispatch."""
    from alpaca.trading.client import TradingClient

    from tier0_sota.live.paper_farm import AlpacaPaperLane
    from tier0_sota.tv import bridge as tv_bridge

    dispatches: list[Any] = []
    monkeypatch.setattr(
        TradingClient,
        "submit_order",
        lambda self, *a, **kw: dispatches.append(("submit_order", a, kw)),
    )
    monkeypatch.setattr(
        AlpacaPaperLane,
        "broker_submit",
        lambda self, *a, **kw: dispatches.append(("broker_submit", a, kw)),
    )

    wl_path = tmp_path / "watchlist.json"
    wl_path.write_text(json.dumps({"entries": [{"symbol": "SOXL"}]}), encoding="utf-8")

    # Pre-Dec 6, Dec 6 20:30 ET dark window, and post-Dec 6 21:05 ET SIP 23/5 handoff
    pre_cutover_ovn = datetime(2026, 12, 3, 3, 5, 0, tzinfo=UTC)  # Dec 2 22:05 ET
    dark_window_ovn = datetime(2026, 12, 7, 1, 30, 0, tzinfo=UTC)  # Dec 6 20:30 ET
    post_cutover_ovn = datetime(2026, 12, 7, 2, 5, 0, tzinfo=UTC)  # Dec 6 21:05 ET

    for sess in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"):
        is_ext = sess != "RTH"
        prof = mcp_srv.SESSION_PROTECTION_24X5[sess]
        expected_collar = float(prof.limit_collar_pct * Decimal("10000"))

        min_path = tmp_path / f"min_{sess.lower()}.json"
        min_payload: dict[str, Any] = {
            "symbol": "SOXL",
            "side": "BUY",
            "session": sess,
            "trigger_price": 100.00,
            "natr_pct": 0.020,
            "ts_utc_ms": int(post_cutover_ovn.timestamp() * 1000),
        }
        if is_ext:
            min_payload["limit_collar_bps"] = expected_collar
        min_res = mcp_srv.stage_semi_auto_order_preset(
            payload=min_payload,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(min_path),
        )
        v1_path = tmp_path / f"v1_{sess.lower()}.json"
        v1_res = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(session=sess, ts_utc=post_cutover_ovn),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(v1_path),
            watchlist_path=str(wl_path),
            live_intake=False,
        )

        for mode_label, res, disk_path in (
            ("minimal", min_res, min_path),
            ("v1", v1_res, v1_path),
        ):
            assert res["ok"] is True, f"{mode_label} {sess}: {res}"
            assert res["qty"] == 1
            assert res["semi_auto_confirmed"] is False
            assert res["live_execution_enabled"] is False
            assert res["paper_only"] is True
            assert res["order_type"] == prof.order_mode
            assert res["limit_collar_bps"] == pytest.approx(expected_collar)

            reloaded_doc = json.loads(disk_path.read_text(encoding="utf-8"))
            assert reloaded_doc["semi_auto_confirmed"] is False
            assert len(reloaded_doc["presets"]) == 1
            rec = reloaded_doc["presets"][0]
            assert rec["session"] == sess
            assert rec["qty"] == 1
            assert rec["semi_auto_confirmed"] is False

            # Check distinct broker metadata on BOTH returned response and persisted session preset.
            sp = rec["session_order_presets"][sess]
            for holder in (res, sp):
                entry_meta = holder["broker_entry_order"]
                prot_meta = holder["broker_protective_order"]
                src_meta = holder["market_data_source_policy"]
                if is_ext:
                    assert entry_meta["order_type"] == "LIMIT"
                    assert entry_meta["order_class"] == "SIMPLE"
                    assert entry_meta["time_in_force"] == "DAY"
                    assert entry_meta["extended_hours"] is True
                    assert entry_meta["attached_stop_loss"] is False
                    assert (
                        holder["protective_order_mechanism"] == "SUPERVISED_STOP_COLLARED_DAY_LIMIT"
                    )
                    assert prot_meta["alpaca_request_class"] == "LimitOrderRequest"
                    assert prot_meta["extended_hours"] is True
                    assert prot_meta["native_trailing_on_normal_path"] is False
                    assert prot_meta["optional_native_trailing_request_class"] is None
                else:
                    assert entry_meta["order_type"] == "LIMIT"
                    assert entry_meta["order_class"] == "OTO"
                    assert entry_meta["time_in_force"] == "GTC"
                    assert entry_meta["extended_hours"] is False
                    assert entry_meta["attached_stop_loss"] is True
                    assert holder["protective_order_mechanism"] == "GTC_NATIVE_STOP_RATCHET"
                    assert prot_meta["alpaca_request_class"] == "StopOrderRequest"
                    assert prot_meta["time_in_force"] == "GTC"
                    assert prot_meta["native_trailing_on_normal_path"] is False
                    assert prot_meta["optional_native_trailing_request_class"] == (
                        "TrailingStopOrderRequest"
                    )
                if sess == "OVERNIGHT":
                    assert src_meta["scheduled_primary_feed"] == "alpaca_sip"
                    assert src_meta["fallback_feed"] == "alpaca_boats"
                    assert src_meta["observed_data_source"] == "unknown"
                    assert src_meta["active_market_data_source"] == "unknown"
                    assert src_meta["post_cutover_sip_23x5_active"] is True
                    assert src_meta["policy_mode"] == (
                        "POST_CUTOVER_SIP_23X5_PRIMARY_WITH_BOATS_FALLBACK"
                    )
                    assert rec["execution_mechanism"] == "SYNTHETIC_SIP_23X5_COLLARED_LIMIT"
                else:
                    assert src_meta["scheduled_primary_feed"] == "alpaca_sip"
                    assert src_meta["observed_data_source"] == "unknown"
                    assert src_meta["active_market_data_source"] == "unknown"
                    assert src_meta["policy_mode"] == "SIP_PRIMARY"

            # The stop-limit is the collar floor rounded down to its tick (independent Decimal).
            stop_d = Decimal(str(sp["initial_stop_price"]))
            if is_ext:
                raw_floor = stop_d * (Decimal("1") - prof.limit_collar_pct)
                stop_lim_d = Decimal(str(sp["stop_limit_price"]))
                assert raw_floor - Decimal("0.01") < stop_lim_d <= raw_floor
                assert stop_lim_d < stop_d
            else:
                assert sp["stop_limit_price"] is None

            if mode_label == "v1":
                tv_bridge.TvAlertV1.model_validate(rec)

    # Verify OVERNIGHT source policy distinguishes pre-cutover, dark window, and 21:00+ ET.
    pre_meta = tv_bridge.build_session_broker_metadata(
        "OVERNIGHT", ts_utc_ms=int(pre_cutover_ovn.timestamp() * 1000)
    )["market_data_source_policy"]
    assert pre_meta["scheduled_primary_feed"] == "alpaca_boats"
    assert pre_meta["policy_mode"] == "PRE_CUTOVER_BOATS_PRIMARY"
    assert pre_meta["post_cutover_sip_23x5_active"] is False

    dark_meta = tv_bridge.build_session_broker_metadata(
        "OVERNIGHT", ts_utc_ms=int(dark_window_ovn.timestamp() * 1000)
    )["market_data_source_policy"]
    assert dark_meta["scheduled_primary_feed"] == "alpaca_boats"
    assert dark_meta["policy_mode"] == "POST_CUTOVER_2000_2100_ET_BOATS_PRIMARY"
    assert dark_meta["post_cutover_sip_23x5_active"] is True

    post_meta = tv_bridge.build_session_broker_metadata(
        "OVERNIGHT", ts_utc_ms=int(post_cutover_ovn.timestamp() * 1000)
    )["market_data_source_policy"]
    assert post_meta["scheduled_primary_feed"] == "alpaca_sip"
    assert post_meta["fallback_feed"] == "alpaca_boats"
    assert post_meta["policy_mode"] == "POST_CUTOVER_SIP_23X5_PRIMARY_WITH_BOATS_FALLBACK"

    assert dispatches == [], f"Staging must never dispatch broker orders, got {dispatches!r}"


def test_mcp_stage_preset_fail_closed_adversarial_matrix(tmp_path: Path) -> None:
    """Reject bad collars, invalid RTH mode, contradictory wire fields, bad qty & OVN short."""
    wl_path = tmp_path / "watchlist.json"
    wl_path.write_text(json.dumps({"entries": [{"symbol": "SOXL"}]}), encoding="utf-8")

    # 1. Zero, negative, non-finite, and mismatched collars rejected on all 3 off-hours sessions.
    for ext_sess in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        for bad_collar in (0, 0.0, -5.0, float("nan"), float("inf"), 10.0, True):
            min_out = tmp_path / f"reject_min_{ext_sess}_{bad_collar}.json"
            r_min = mcp_srv.stage_semi_auto_order_preset(
                payload={
                    "symbol": "SOXL",
                    "side": "BUY",
                    "session": ext_sess,
                    "limit_collar_bps": bad_collar,
                },
                venue="ALPACA",
                venue_profile="ALPACA_PAPER_1000",
                staged_path=str(min_out),
            )
            assert r_min["ok"] is False and r_min["semi_auto_confirmed"] is False
            assert not min_out.exists()

            v1_out = tmp_path / f"reject_v1_{ext_sess}_{bad_collar}.json"
            r_v1 = mcp_srv.stage_semi_auto_order_preset(
                payload=_make_v1_session_payload(session=ext_sess, limit_collar_bps=bad_collar),
                venue="ALPACA",
                venue_profile="ALPACA_PAPER_1000",
                staged_path=str(v1_out),
                watchlist_path=str(wl_path),
            )
            assert r_v1["ok"] is False and r_v1["semi_auto_confirmed"] is False
            assert not v1_out.exists()

    # 2. Invalid RTH STOP_LIMIT override and off-hours STOP_MARKET override rejected on BOTH forms.
    for bad_mode_payload in (
        {"symbol": "SOXL", "side": "BUY", "session": "RTH", "order_type": "STOP_LIMIT"},
        _make_v1_session_payload(session="RTH", order_type="STOP_LIMIT"),
        {"symbol": "SOXL", "side": "BUY", "session": "PRE_MARKET", "order_type": "STOP_MARKET"},
        _make_v1_session_payload(session="AFTER_HOURS", order_type="STOP_MARKET"),
    ):
        res = mcp_srv.stage_semi_auto_order_preset(
            payload=bad_mode_payload,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            watchlist_path=str(wl_path),
        )
        assert res["ok"] is False and res["semi_auto_confirmed"] is False

    # 3. Contradictory wire fields rejected on BOTH minimal and v1 inputs.
    wire_cases: list[tuple[str, dict[str, Any]]] = [
        ("OVERNIGHT", {"extended_hours": False, "time_in_force": "ioc"}),
        ("OVERNIGHT", {"extended_hours": False}),
        ("PRE_MARKET", {"extended_hours": False}),
        ("AFTER_HOURS", {"extended_hours": False}),
        ("RTH", {"extended_hours": True}),
        ("OVERNIGHT", {"time_in_force": "ioc"}),
        ("PRE_MARKET", {"time_in_force": "fok"}),
        ("AFTER_HOURS", {"tif": "opg"}),
        ("RTH", {"time_in_force": "cls"}),
        ("OVERNIGHT", {"order_class": "oto"}),
        ("PRE_MARKET", {"order_class": "bracket"}),
        ("OVERNIGHT", {"notional": 100.0}),
        ("OVERNIGHT", {"trail_price": 0.50}),
        ("AFTER_HOURS", {"trail_percent": 1.0}),
        ("RTH", {"trail_price": 0}),
        ("RTH", {"trail_price": -0.25}),
        ("RTH", {"trail_price": float("nan")}),
        ("RTH", {"trail_percent": 0.0}),
        ("RTH", {"trail_percent": 2.5}),
        ("RTH", {"trail_price": 0.50, "trail_percent": 0.5}),
        ("OVERNIGHT", {"outside_rth": False}),
        ("OVERNIGHT", {"type": "market"}),
        ("OVERNIGHT", {"semi_auto_confirmed": True}),
        ("OVERNIGHT", {"live_execution_enabled": True}),
    ]
    for sess, bad_wire in wire_cases:
        r_min = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "SOXL", "side": "BUY", "session": sess, **bad_wire},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
        )
        assert r_min["ok"] is False, f"Expected minimal reject for {sess} {bad_wire}"
        r_v1 = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(session=sess, **bad_wire),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            watchlist_path=str(wl_path),
        )
        assert r_v1["ok"] is False, f"Expected v1 reject for {sess} {bad_wire}"

    # 4. Fractional, 2-share, zero, negative, and boolean qty rejected via payload AND kwarg.
    for bad_qty in (0.5, 1.0, 2, 0, -1, True, "0.5"):
        r_min_p = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "SOXL", "side": "BUY", "session": "OVERNIGHT", "qty": bad_qty},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
        )
        assert r_min_p["ok"] is False
        r_min_k = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "SOXL", "side": "BUY", "session": "OVERNIGHT", "qty": 1},
            qty=bad_qty,  # type: ignore[arg-type]
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
        )
        assert r_min_k["ok"] is False
        r_v1_p = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(session="OVERNIGHT", qty=bad_qty),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            watchlist_path=str(wl_path),
        )
        assert r_v1_p["ok"] is False

    # 5. ALPACA overnight opening-short policy rejected on BOTH minimal and v1 (IBKR allowed).
    for side_tok in ("SELL", "SHORT"):
        r_alp_min = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "SOXL", "side": side_tok, "session": "OVERNIGHT"},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
        )
        assert r_alp_min["ok"] is False
        assert "ALPACA_OVERNIGHT_SHORT_UNSUPPORTED" in r_alp_min["error"]
    r_alp_v1 = mcp_srv.stage_semi_auto_order_preset(
        payload=_make_v1_session_payload(session="OVERNIGHT", side="SELL"),
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        watchlist_path=str(wl_path),
    )
    assert r_alp_v1["ok"] is False
    assert "ALPACA_OVERNIGHT_SHORT_UNSUPPORTED" in r_alp_v1["error"]

    r_ibkr_min = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "SELL",
            "session": "OVERNIGHT",
            "limit_collar_bps": 50,
        },
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
    )
    assert r_ibkr_min["ok"] is True and r_ibkr_min["side"] == "SELL"
    assert r_ibkr_min["broker_entry_order"]["alpaca_request_class"] is None
    assert r_ibkr_min["broker_entry_order"]["broker_request_class"] == "IBKR_LMT_OUTSIDE_RTH"
    assert r_ibkr_min["session_order_presets"]["RTH"]["alpaca_order_request"] is None


def test_native_rth_trailing_stop_helper_blocks_alpaca_zero_trail_price_gap() -> None:
    """Native RTH trailing stop helpers enforce finite positive trail and <= 2% strategy cap."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest

    from tier0_sota.live.paper_farm import build_alpaca_rth_trailing_stop_request
    from tier0_sota.tv.bridge import build_validated_alpaca_rth_trailing_stop_request

    # Confirm pinned alpaca-py SDK gap: raw TrailingStopOrderRequest allows trail_price=0.
    raw_sdk_zero = TrailingStopOrderRequest(
        symbol="SOXL",
        qty=1,
        side=OrderSide.SELL,
        trail_price=0.0,
        time_in_force=TimeInForce.DAY,
        extended_hours=False,
    )
    assert raw_sdk_zero.trail_price == 0.0

    # Validated helper fails closed on zero, negative, non-finite, over-cap, both, neither, ext.
    bad_cases: list[dict[str, Any]] = [
        {"trail_price": 0, "ref_price": "100.00"},
        {"trail_price": 0.0, "ref_price": "100.00"},
        {"trail_price": -0.50, "ref_price": "100.00"},
        {"trail_price": float("nan"), "ref_price": "100.00"},
        {"trail_price": float("inf"), "ref_price": "100.00"},
        {"trail_price": 2.01, "ref_price": "100.00"},
        {"trail_price": 1.00},  # missing ref_price for cap check
        {"trail_percent": 0},
        {"trail_percent": -0.5},
        {"trail_percent": float("nan")},
        {"trail_percent": 2.01},
        {"trail_price": 0.50, "trail_percent": 0.5, "ref_price": "100.00"},
        {},
        {"trail_percent": 1.0, "session": "OVERNIGHT"},
        {"trail_percent": 1.0, "session": "PRE_MARKET"},
        {"trail_percent": 1.0, "extended_hours": True},
        {"trail_percent": 1.0, "time_in_force": "IOC"},
        {"trail_percent": 1.0, "qty": 0.5},
    ]
    for bad_kw in bad_cases:
        call_kw: dict[str, Any] = {
            "symbol": "SOXL",
            "qty": 1,
            "side": "LONG",
            "client_order_id": "noesis-rth-trail-test",
            **bad_kw,
        }
        with pytest.raises(ValueError):
            build_validated_alpaca_rth_trailing_stop_request(**call_kw)

    # paper_farm optional helper also rejects zero/negative/non-finite/over-cap trail_percent.
    for bad_pct in (0, -0.25, float("nan"), float("inf"), 2.01):
        with pytest.raises(ValueError):
            build_alpaca_rth_trailing_stop_request(
                symbol="SOXL",
                qty=1,
                side="LONG",
                trail_percent=bad_pct,
                client_order_id="noesis-rth-trail-pf",
            )

    # Valid RTH trail_price and trail_percent succeed cleanly.
    ok_px = build_validated_alpaca_rth_trailing_stop_request(
        symbol="SOXL",
        qty=1,
        side="LONG",
        trail_price="1.50",
        ref_price="100.00",
        time_in_force="DAY",
        client_order_id="noesis-rth-trail-px",
    )
    assert isinstance(ok_px, TrailingStopOrderRequest)
    assert ok_px.trail_price == pytest.approx(1.50)
    assert ok_px.trail_percent is None
    assert ok_px.extended_hours is False
    assert ok_px.time_in_force == TimeInForce.DAY

    ok_pct = build_validated_alpaca_rth_trailing_stop_request(
        symbol="SOXL",
        qty=1,
        side="SHORT",
        trail_percent="1.25",
        time_in_force="GTC",
        client_order_id="noesis-rth-trail-pct",
    )
    assert isinstance(ok_pct, TrailingStopOrderRequest)
    assert ok_pct.side == OrderSide.BUY
    assert ok_pct.trail_percent == pytest.approx(1.25)
    assert ok_pct.trail_price is None
    assert ok_pct.extended_hours is False
    assert ok_pct.time_in_force == TimeInForce.GTC


def test_r2_p1_3_minimal_v1_atomic_merge_duckdb_readback_and_concurrency(tmp_path: Path) -> None:
    """P1-3: Minimal & v1 preserve earlier tickets, persist canonical DuckDB audit, & serialize."""
    from concurrent.futures import ThreadPoolExecutor

    import duckdb

    from tier0_sota.tv import bridge as tv_bridge

    staged_p = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    wl_p = tmp_path / "watchlist.json"
    wl_p.write_text(json.dumps({"entries": [{"symbol": "SOXL"}, {"symbol": "NVDA"}]}), "utf-8")
    db_p = staged_p.with_name("tv_half_auto_audit.duckdb")

    # 1. Stage v1 RTH -> then minimal PRE_MARKET at same path: BOTH must survive!
    v1_rth = mcp_srv.stage_semi_auto_order_preset(
        payload=_make_v1_session_payload(session="RTH"),
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
        watchlist_path=str(wl_p),
    )
    assert v1_rth["ok"] is True
    v1_id = v1_rth["alert_id"]

    min_pre = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "NVDA",
            "side": "BUY",
            "session": "PRE_MARKET",
            "limit_collar_bps": 35,
            "trigger_price": 120.00,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
    )
    assert min_pre["ok"] is True
    min_id = min_pre["alert_id"]
    assert isinstance(min_id, str) and len(min_id) == 16 and min_id != v1_id

    doc_after = json.loads(staged_p.read_text(encoding="utf-8"))
    ids_on_disk = {row["alert_id"] for row in doc_after["presets"]}
    assert {v1_id, min_id} <= ids_on_disk
    assert {v1_id, min_id} <= set(doc_after["preset_contracts_by_alert_id"].keys())

    # 2. Repeated identical minimal input is idempotent (same alert_id, no duplicate row).
    min_pre_dup = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "NVDA",
            "side": "BUY",
            "session": "PRE_MARKET",
            "limit_collar_bps": 35,
            "trigger_price": 120.00,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
    )
    assert min_pre_dup["ok"] is True and min_pre_dup["alert_id"] == min_id
    assert len(json.loads(staged_p.read_text(encoding="utf-8"))["presets"]) == 2

    # 3. Minimal -> v1 at a fresh path also preserves minimal ticket.
    staged_rev = tmp_path / "rev" / "staged_tv_presets.json"
    rev_min = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "BUY",
            "session": "AFTER_HOURS",
            "limit_collar_bps": 35,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_rev),
    )
    rev_v1 = mcp_srv.stage_semi_auto_order_preset(
        payload=_make_v1_session_payload(session="RTH"),
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_rev),
        watchlist_path=str(wl_p),
    )
    assert rev_min["ok"] is True and rev_v1["ok"] is True
    rev_ids = {r["alert_id"] for r in json.loads(staged_rev.read_text("utf-8"))["presets"]}
    assert {rev_min["alert_id"], rev_v1["alert_id"]} == rev_ids

    # 4. Validation failure leaves existing file byte-identical.
    before_bytes = staged_p.read_bytes()
    bad = mcp_srv.stage_semi_auto_order_preset(
        payload={"symbol": "NVDA", "side": "BUY", "session": "OVERNIGHT"},  # missing collar
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
    )
    assert bad["ok"] is False
    assert staged_p.read_bytes() == before_bytes

    # 5. Fresh DuckDB connection reconstructs canonical active contract for BOTH minimal & v1,
    #    while keeping tv_staged_presets strictly at 30 columns.
    with duckdb.connect(str(db_p), read_only=True) as conn:
        assert len(conn.execute("DESCRIBE tv_staged_presets").fetchall()) == 30
    v1_audit = tv_bridge.load_tv_staged_preset_audit_record(db_p, v1_id)
    min_audit = tv_bridge.load_tv_staged_preset_audit_record(db_p, min_id)
    assert v1_audit is not None and min_audit is not None
    assert v1_audit["input_form"] == "tv_alert_v1"
    assert v1_audit["protective_order_mechanism"] == "GTC_NATIVE_STOP_RATCHET"
    assert v1_audit["broker_entry_order"] == v1_rth["broker_entry_order"]
    assert v1_audit["broker_protective_order"] == v1_rth["broker_protective_order"]
    assert v1_audit["market_data_source_policy"] == v1_rth["market_data_source_policy"]
    assert min_audit["input_form"] == "minimal"
    assert min_audit["protective_order_mechanism"] == "SUPERVISED_STOP_COLLARED_DAY_LIMIT"
    assert min_audit["broker_entry_order"] == min_pre["broker_entry_order"]
    assert min_audit["market_data_source_policy"] == min_pre["market_data_source_policy"]

    # 6. Legacy 30-col DuckDB row without contracts table reads optional contract fields as unknown.
    legacy_db = tmp_path / "legacy.duckdb"
    with duckdb.connect(str(legacy_db)) as conn:
        conn.execute(tv_bridge._DUCKDB_BASE_SCHEMA_SQL)
        for stmt in tv_bridge._DUCKDB_ALTER_STMTS:
            conn.execute(stmt)
        conn.execute(
            "INSERT INTO tv_staged_presets (alert_id, symbol, side, qty, venue, session, "
            "order_type, trigger_price, stop_price, limit_collar_bps, trailing_schedule, "
            "semi_auto_confirmed, data_source, source, staged_at_utc) VALUES "
            "('aaaaaaaaaaaaaaaa', 'SOXL', 'BUY', 1, 'ALPACA', 'RTH', 'STOP_MARKET', "
            "40.0, 39.2, 0.0, 'baseline', FALSE, 'tradingview_pine_v6', 'legacy', '2026-10-15')"
        )
    leg_rec = tv_bridge.load_tv_staged_preset_audit_record(legacy_db, "aaaaaaaaaaaaaaaa")
    assert leg_rec is not None
    assert leg_rec["contract_schema_version"] == "unknown"
    assert leg_rec["broker_entry_order"] is None

    # 7. Concurrent writers preserve all staged tickets cleanly.
    conc_p = tmp_path / "conc" / "staged_tv_presets.json"
    syms = ("AAPL", "MSFT", "NVDA", "SOXL", "AMD", "META")

    def _stage_one(s: str) -> str:
        r = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": s, "side": "BUY", "session": "RTH", "trigger_price": 100.0},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(conc_p),
        )
        assert r["ok"] is True
        return str(r["alert_id"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_ids = set(pool.map(_stage_one, syms))
    conc_disk = {r["alert_id"] for r in json.loads(conc_p.read_text("utf-8"))["presets"]}
    assert conc_ids == conc_disk and len(conc_disk) == len(syms)


def test_r2_p1_4_p1_5_p1_7_p1_8_p1_9_p1_10_comprehensive_contract_hardening(
    tmp_path: Path,
) -> None:
    """Cover P1-4 wire overrides, P1-5 collar required, P1-7 venue/borrow, P1-8/9/10."""
    from tier0_sota.tv import bridge as tv_bridge

    staged_p = tmp_path / "existing.json"
    wl_p = tmp_path / "wl.json"
    wl_p.write_text(json.dumps({"entries": [{"symbol": "SOXL"}]}), encoding="utf-8")
    seed = mcp_srv.stage_semi_auto_order_preset(
        payload={"symbol": "SOXL", "side": "BUY", "session": "RTH", "trigger_price": 40.0},
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
    )
    assert seed["ok"] is True
    frozen_bytes = staged_p.read_bytes()

    # P1-4: Contradictory minimal wire overrides rejected & pre-existing file stays byte-identical.
    bad_overrides: list[dict[str, Any]] = [
        {"session": "RTH", "type": "market"},
        {"session": "RTH", "type": "trailing_stop"},
        {"session": "RTH", "order_class": "SIMPLE"},
        {"session": "RTH", "time_in_force": "day"},
        {"session": "RTH", "trail_price": 0.50},
        {"session": "RTH", "trail_percent": 1.0},
        {"session": "RTH", "stop_loss": {"stop_price": 35.0}},
        {"session": "RTH", "take_profit": {"limit_price": 45.0}},
        {"session": "RTH", "limit_price": -1.0},
        {"session": "RTH", "limit_price": 99.0},
        {"session": "RTH", "stop_price": -5.0},
        {"session": "RTH", "stop_price": float("nan")},
        {"session": "RTH", "manual_confirmation": False},
        {"session": "OVERNIGHT", "limit_collar_bps": 50, "time_in_force": "gtc"},
        {"session": "PRE_MARKET", "limit_collar_bps": 35, "stop_loss": {"stop_price": 35.0}},
        {"session": "AFTER_HOURS", "limit_collar_bps": 35, "take_profit": {"limit_price": 45.0}},
        {"session": "AFTER_HOURS", "limit_collar_bps": 35, "limit_price": -1.0},
    ]
    for ov in bad_overrides:
        res = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "SOXL", "side": "BUY", "trigger_price": 40.0, **ov},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(staged_p),
        )
        assert res["ok"] is False, f"Expected reject for {ov}"
        assert staged_p.read_bytes() == frozen_bytes

    # Positive controls for matching explicit wire terms on minimal input.
    ok_rth_wire = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "BUY",
            "session": "RTH",
            "trigger_price": 40.0,
            "type": "LIMIT",
            "order_class": "OTO",
            "time_in_force": "GTC",
            "extended_hours": False,
            "manual_confirmation": True,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
    )
    assert ok_rth_wire["ok"] is True
    ok_ovn_wire = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "BUY",
            "session": "OVERNIGHT",
            "limit_collar_bps": 50,
            "trigger_price": 40.0,
            "type": "LIMIT",
            "order_class": "SIMPLE",
            "time_in_force": "DAY",
            "extended_hours": True,
            "manual_confirmation": True,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
    )
    assert ok_ovn_wire["ok"] is True

    # P1-5: Missing and null off-hours limit_collar_bps rejected across all 3 off-hours sessions.
    for ext_sess in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        for extra in ({}, {"limit_collar_bps": None}):
            r = mcp_srv.stage_semi_auto_order_preset(
                payload={"symbol": "SOXL", "side": "BUY", "session": ext_sess, **extra},
                venue="ALPACA",
                venue_profile="ALPACA_PAPER_1000",
                staged_path=str(staged_p),
            )
            assert r["ok"] is False, f"Expected missing/null collar reject for {ext_sess} {extra}"
            assert staged_p.read_bytes() == frozen_bytes

    # P1-7: Venue-profile conflict rejected even when payload.venue omitted, plus non-ETB SELL.
    r_conflict = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "SELL",
            "session": "OVERNIGHT",
            "limit_collar_bps": 50,
            "venue_profile": "IBKR_PAPER_4002",
        },
        venue="ALPACA",
    )
    assert r_conflict["ok"] is False and "disagrees with routed venue" in r_conflict["error"]

    for sess, col in (("PRE_MARKET", 35), ("RTH", 0), ("AFTER_HOURS", 35)):
        for borrow_bad in ({"shortable": False}, {"easy_to_borrow": False}):
            r_nb = mcp_srv.stage_semi_auto_order_preset(
                payload={
                    "symbol": "SOXL",
                    "side": "SELL",
                    "session": sess,
                    "limit_collar_bps": col,
                    **borrow_bad,
                },
                venue="ALPACA",
                venue_profile="ALPACA_PAPER_1000",
            )
            assert r_nb["ok"] is False and "non-ETB" in r_nb["error"]

    # P1-8: Default IBKR route never advertises Alpaca request classes; unobserved source=unknown.
    dec2_ms = int(datetime(2026, 12, 3, 3, 5, 0, tzinfo=UTC).timestamp() * 1000)
    ibkr_rth = mcp_srv.stage_semi_auto_order_preset(
        payload={"symbol": "SOXL", "side": "BUY", "session": "RTH"},
        venue="IBKR",
    )
    assert ibkr_rth["ok"] is True
    assert ibkr_rth["broker_entry_order"]["alpaca_request_class"] is None
    assert ibkr_rth["broker_entry_order"]["broker_request_class"] == "IBKR_LMT_ORDER"
    assert ibkr_rth["broker_protective_order"]["alpaca_request_class"] is None
    assert ibkr_rth["session_order_presets"]["RTH"]["alpaca_order_request"] is None

    dec2_decl_sip = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "BUY",
            "session": "OVERNIGHT",
            "limit_collar_bps": 50,
            "ts_utc_ms": dec2_ms,
            "data_source": "alpaca_sip",
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
    )
    assert dec2_decl_sip["ok"] is True
    pol = dec2_decl_sip["market_data_source_policy"]
    assert pol["scheduled_primary_feed"] == "alpaca_boats"
    assert pol["declared_data_source"] == "alpaca_sip"
    assert pol["observed_data_source"] == "unknown"
    assert pol["active_market_data_source"] == "unknown"
    assert dec2_decl_sip["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"

    # Observed source only populated with timestamped observation.
    obs_meta = tv_bridge.build_session_broker_metadata(
        "OVERNIGHT",
        venue="ALPACA",
        ts_utc_ms=int(datetime(2026, 12, 7, 2, 5, 0, tzinfo=UTC).timestamp() * 1000),
        observed_data_source="alpaca_boats",
        observed_data_ts_utc_ms=int(datetime(2026, 12, 7, 2, 4, 58, tzinfo=UTC).timestamp() * 1000),
    )
    assert obs_meta["execution_mechanism"] == "SYNTHETIC_SIP_23X5_COLLARED_LIMIT"
    assert obs_meta["market_data_source_policy"]["scheduled_primary_feed"] == "alpaca_sip"
    assert obs_meta["market_data_source_policy"]["observed_data_source"] == "alpaca_boats"
    assert obs_meta["market_data_source_policy"]["active_market_data_source"] == "alpaca_boats"

    # P1-9: Post-quantization sub-quantum trail_percent="0.001" and trail_price="0.001" MUST fail.
    with pytest.raises(ValueError, match="Quantized trail_percent"):
        tv_bridge.validate_native_trailing_stop_params(trail_percent="0.001", session="RTH")
    with pytest.raises(ValueError, match="Quantized trail_percent"):
        tv_bridge.build_validated_alpaca_rth_trailing_stop_request(
            symbol="SOXL", qty=1, side="LONG", trail_percent="0.001", client_order_id="cid"
        )
    with pytest.raises(ValueError, match="Quantized trail_price"):
        tv_bridge.validate_native_trailing_stop_params(
            trail_price="0.001", ref_price="100.00", session="RTH"
        )
    min_q = tv_bridge.build_validated_alpaca_rth_trailing_stop_request(
        symbol="SOXL", qty=1, side="LONG", trail_percent="0.01", client_order_id="cid-min"
    )
    assert min_q.trail_percent == pytest.approx(0.01)

    # P1-10: Sub-dollar RTH OTO $0.01 base-to-stop feasibility ($0.5432 fails, $0.9234 passes).
    for side in ("BUY", "SELL"):
        bad_min = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "PENNY",
                "side": side,
                "session": "RTH",
                "trigger_price": 0.5432,
                "natr_pct": 0.015,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(staged_p),
        )
        assert bad_min["ok"] is False and "$0.01" in bad_min["error"]
        assert staged_p.read_bytes() == frozen_bytes

        v1_bad_stop = 0.5353 if side == "BUY" else 0.5511
        bad_v1 = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(
                session="RTH",
                side=side,
                symbol="PENNY",
                trigger_price=0.5432,
                stop_price=v1_bad_stop,
                natr_pct=0.015,
                trailing_schedule="tight_near_lossless",
            ),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(staged_p),
            watchlist_path=str(wl_p),
        )
        assert bad_v1["ok"] is False and "$0.01" in bad_v1["error"]
        assert staged_p.read_bytes() == frozen_bytes

        ok_min = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "PENNY",
                "side": side,
                "session": "RTH",
                "trigger_price": 0.9234,
                "natr_pct": 0.015,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
        )
        assert ok_min["ok"] is True

        v1_ok_stop = 0.9100 if side == "BUY" else 0.9368
        ok_v1 = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(
                session="RTH",
                side=side,
                symbol="PENNY",
                trigger_price=0.9234,
                stop_price=v1_ok_stop,
                natr_pct=0.015,
                trailing_schedule="tight_near_lossless",
            ),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / f"ok_9234_{side}.json"),
            watchlist_path=str(wl_p),
        )
        assert ok_v1["ok"] is True


def test_r2_p1_6_mcp_protocol_boundary_rejects_coerced_outer_qty(tmp_path: Path) -> None:
    """P1-6: Real in-memory MCP ClientSession refuses qty=true, 1.0, and '1' on minimal & v1."""
    import anyio
    from mcp.client.session import ClientSession
    from mcp.shared.message import SessionMessage
    from mcp.types import JSONRPCMessage

    wl_p = tmp_path / "wl.json"
    wl_p.write_text(json.dumps({"entries": [{"symbol": "SOXL"}]}), encoding="utf-8")

    async def _run_protocol_checks() -> None:
        c2s_send, c2s_recv = anyio.create_memory_object_stream[SessionMessage | Exception](16)
        s2c_send, s2c_recv = anyio.create_memory_object_stream[SessionMessage](16)

        server = mcp_srv.mcp._mcp_server
        init_opts = server.create_initialization_options()

        async with anyio.create_task_group() as tg:
            tg.start_soon(server.run, c2s_recv, s2c_send, init_opts)
            async with ClientSession(s2c_recv, c2s_send) as client:
                await client.initialize()
                v1_payload = _make_v1_session_payload(session="RTH")
                min_payload = {"symbol": "SOXL", "side": "BUY", "session": "RTH"}

                for form_name, pl_dict in (("minimal", min_payload), ("v1", v1_payload)):
                    for bad_qty in (True, 1.0, "1", 0.5, 2):
                        res = await client.call_tool(
                            "stage_semi_auto_order_preset",
                            {
                                "payload": pl_dict,
                                "qty": bad_qty,
                                "venue": "ALPACA",
                                "venue_profile": "ALPACA_PAPER_1000",
                                "staged_path": str(tmp_path / f"bad_{form_name}.json"),
                                "watchlist_path": str(wl_p),
                            },
                        )
                        if not res.isError:
                            txt = getattr(res.content[0], "text", "")
                            parsed = json.loads(txt)
                            assert parsed.get("ok") is False, (
                                f"MCP boundary accepted {bad_qty!r} on {form_name}: {parsed}"
                            )
                    assert not (tmp_path / f"bad_{form_name}.json").exists()

                ok_res = await client.call_tool(
                    "stage_semi_auto_order_preset",
                    {
                        "payload": min_payload,
                        "qty": 1,
                        "venue": "ALPACA",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "staged_path": str(tmp_path / "ok_min.json"),
                    },
                )
                assert not ok_res.isError
                assert json.loads(getattr(ok_res.content[0], "text", ""))["ok"] is True
                _ = JSONRPCMessage  # keep import check happy
            tg.cancel_scope.cancel()

    asyncio.run(_run_protocol_checks())


def test_r3_f1_rth_oto_entry_limit_vs_stop_risk_cap_both_forms_and_sides(tmp_path: Path) -> None:
    """F1: RTH OTO must check accepted stop_price against entry_limit_price for <= 2% cap."""
    staged_p = tmp_path / "staged_f1.json"
    wl_p = tmp_path / "wl_f1.json"
    wl_p.write_text(
        json.dumps({"entries": [{"symbol": "SOXL", "shortable": True, "easy_to_borrow": True}]}),
        encoding="utf-8",
    )

    for side, bad_stop, ok_stop in (("BUY", 98.00, 98.10), ("SELL", 102.00, 101.90)):
        bad_min = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "SOXL",
                "side": side,
                "session": "RTH",
                "trigger_price": 100.00,
                "stop_price": bad_stop,
                "natr_pct": 0.02,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(staged_p),
            watchlist_path=str(wl_p),
        )
        assert bad_min["ok"] is False
        assert "entry_limit_price" in bad_min["error"]
        assert not staged_p.exists()

        bad_v1 = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(
                session="RTH",
                side=side,
                symbol="SOXL",
                trigger_price=100.00,
                stop_price=bad_stop,
                natr_pct=0.02,
                trailing_schedule="baseline",
            ),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(staged_p),
            watchlist_path=str(wl_p),
        )
        assert bad_v1["ok"] is False
        assert "entry_limit_price" in bad_v1["error"]
        assert not staged_p.exists()

        ok_min = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "SOXL",
                "side": side,
                "session": "RTH",
                "trigger_price": 100.00,
                "stop_price": ok_stop,
                "natr_pct": 0.02,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / f"ok_min_{side}.json"),
            watchlist_path=str(wl_p),
        )
        assert ok_min["ok"] is True
        assert ok_min["stop_price"] == pytest.approx(ok_stop)

        ok_v1 = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(
                session="RTH",
                side=side,
                symbol="SOXL",
                trigger_price=100.00,
                stop_price=ok_stop,
                natr_pct=0.02,
                trailing_schedule="baseline",
            ),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / f"ok_v1_{side}.json"),
            watchlist_path=str(wl_p),
        )
        assert ok_v1["ok"] is True
        assert ok_v1["stop_price"] == pytest.approx(ok_stop)


def test_r3_f2_explicit_stop_synchronizes_active_session_stop_and_collar(tmp_path: Path) -> None:
    """F2: Explicit stop_price syncs active_sp.initial_stop_price & stop_limit_price (BUY/SELL)."""
    wl_p = tmp_path / "wl_f2.json"
    wl_p.write_text(
        json.dumps({"entries": [{"symbol": "SOXL", "shortable": True, "easy_to_borrow": True}]}),
        encoding="utf-8",
    )

    # Stop-limits: 39.91 x (1 - 35 bps) = 39.770315 and 40.15 x (1 + 35 bps) = 40.290525, each
    # rounded away from the stop to its tick.
    for side, explicit_stop, expected_stop_lim, expected_lock_2r in (
        ("BUY", 39.91, 39.77, 40.53),
        ("SELL", 40.15, 40.30, 39.53),
    ):
        min_path = tmp_path / f"min_f2_{side}.json"
        res_min = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "SOXL",
                "side": side,
                "session": "PRE_MARKET",
                "trigger_price": 40.03,
                "stop_price": explicit_stop,
                "limit_collar_bps": 35.0,
                "natr_pct": 0.02,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(min_path),
            watchlist_path=str(wl_p),
        )
        assert res_min["ok"] is True
        sp_min = res_min["session_order_presets"]["PRE_MARKET"]
        assert sp_min["initial_stop_price"] == pytest.approx(explicit_stop)
        assert sp_min["stop_limit_price"] == pytest.approx(expected_stop_lim)
        assert sp_min["lock_at_2r"] == pytest.approx(expected_lock_2r)
        assert res_min["r_lock_levels"]["lock_at_2r"] == pytest.approx(expected_lock_2r)
        disk_min = json.loads(min_path.read_text(encoding="utf-8"))["presets"][0]
        assert disk_min["session_order_presets"]["PRE_MARKET"][
            "initial_stop_price"
        ] == pytest.approx(explicit_stop)
        assert disk_min["session_order_presets"]["PRE_MARKET"]["stop_limit_price"] == pytest.approx(
            expected_stop_lim
        )
        assert disk_min["r_lock_levels"]["lock_at_2r"] == pytest.approx(expected_lock_2r)

        v1_path = tmp_path / f"v1_f2_{side}.json"
        res_v1 = mcp_srv.stage_semi_auto_order_preset(
            payload=_make_v1_session_payload(
                session="PRE_MARKET",
                side=side,
                symbol="SOXL",
                trigger_price=40.03,
                stop_price=explicit_stop,
                natr_pct=0.02,
                trailing_schedule="baseline",
            ),
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(v1_path),
            watchlist_path=str(wl_p),
        )
        assert res_v1["ok"] is True
        sp_v1 = res_v1["session_order_presets"]["PRE_MARKET"]
        assert sp_v1["initial_stop_price"] == pytest.approx(explicit_stop)
        assert sp_v1["stop_limit_price"] == pytest.approx(expected_stop_lim)
        assert sp_v1["lock_at_2r"] == pytest.approx(expected_lock_2r)
        assert res_v1["r_lock_levels"]["lock_at_2r"] == pytest.approx(expected_lock_2r)
        disk_v1 = json.loads(v1_path.read_text(encoding="utf-8"))["presets"][0]
        assert disk_v1["session_order_presets"]["PRE_MARKET"][
            "initial_stop_price"
        ] == pytest.approx(explicit_stop)
        assert disk_v1["session_order_presets"]["PRE_MARKET"]["stop_limit_price"] == pytest.approx(
            expected_stop_lim
        )
        assert disk_v1["r_lock_levels"]["lock_at_2r"] == pytest.approx(expected_lock_2r)

    # RTH explicit stop syncs initial_stop_price and keeps stop_limit_price=None.
    rth_res = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "BUY",
            "session": "RTH",
            "trigger_price": 100.00,
            "stop_price": 98.50,
            "natr_pct": 0.02,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(tmp_path / "rth_f2.json"),
    )
    assert rth_res["ok"] is True
    assert rth_res["session_order_presets"]["RTH"]["initial_stop_price"] == pytest.approx(98.50)
    assert rth_res["session_order_presets"]["RTH"]["stop_limit_price"] is None


def test_r3_f3_rth_entry_limit_collar_matches_5bps_ssot(tmp_path: Path) -> None:
    """F3: RTH explicit limit_price check must match paper_farm 5 bps collar (100.05/99.95)."""
    wl_p = tmp_path / "wl_f3.json"
    wl_p.write_text(
        json.dumps({"entries": [{"symbol": "SOXL", "shortable": True, "easy_to_borrow": True}]}),
        encoding="utf-8",
    )
    for side, ok_lim, bad_lim in (("BUY", 100.05, 100.10), ("SELL", 99.95, 99.90)):
        ok_res = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "SOXL",
                "side": side,
                "session": "RTH",
                "trigger_price": 100.00,
                "limit_price": ok_lim,
                "natr_pct": 0.02,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / f"f3_ok_{side}.json"),
            watchlist_path=str(wl_p),
        )
        assert ok_res["ok"] is True
        assert ok_res["session_order_presets"]["RTH"]["entry_limit_price"] == pytest.approx(ok_lim)

        bad_path = tmp_path / f"f3_bad_{side}.json"
        bad_res = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "SOXL",
                "side": side,
                "session": "RTH",
                "trigger_price": 100.00,
                "limit_price": bad_lim,
                "natr_pct": 0.02,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(bad_path),
            watchlist_path=str(wl_p),
        )
        assert bad_res["ok"] is False
        assert "Contradictory limit_price" in bad_res["error"]
        assert not bad_path.exists()


def test_r3_f6_persisted_v1_rows_carry_broker_metadata_and_validate(tmp_path: Path) -> None:
    """F6: Serialized v1 presets[] rows carry all 4 top-level broker fields and validate."""
    from tier0_sota.tv import bridge as tv_bridge

    staged_p = tmp_path / "staged_f6.json"
    wl_p = tmp_path / "wl_f6.json"
    wl_p.write_text(json.dumps({"entries": [{"symbol": "SOXL"}]}), encoding="utf-8")

    res = mcp_srv.stage_semi_auto_order_preset(
        payload=_make_v1_session_payload(session="PRE_MARKET", side="BUY", symbol="SOXL"),
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
        watchlist_path=str(wl_p),
    )
    assert res["ok"] is True
    aid = res["alert_id"]
    doc = json.loads(staged_p.read_text(encoding="utf-8"))
    persisted_row = doc["presets"][0]
    contract_row = doc["preset_contracts_by_alert_id"][aid]
    audit_row = tv_bridge.load_tv_staged_preset_audit_record(
        tmp_path / "tv_half_auto_audit.duckdb", aid
    )
    assert audit_row is not None

    for key in (
        "broker_entry_order",
        "protective_order_mechanism",
        "broker_protective_order",
        "market_data_source_policy",
    ):
        assert key in persisted_row
        assert persisted_row[key] == res[key]
        assert persisted_row[key] == contract_row[key]
        assert persisted_row[key] == audit_row[key]

    # Persisted v1 row validates cleanly under TvAlertV1 while schema_v1.json parity holds.
    tv_bridge.TvAlertV1.model_validate(persisted_row)
    schema_v1 = json.loads(
        (
            Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "tv" / "schema_v1.json"
        ).read_text(encoding="utf-8")
    )
    assert set(schema_v1["properties"].keys()) == set(
        tv_bridge.TvAlertV1.model_json_schema()["properties"].keys()
    )

    # Fresh un-staged payload with injected broker_entry_order still fails extra="forbid".
    injected = _make_v1_session_payload(session="PRE_MARKET", side="BUY", symbol="SOXL")
    injected["broker_entry_order"] = persisted_row["broker_entry_order"]
    with pytest.raises(ValueError, match="Invalid TV alert schema"):
        tv_bridge.validate_tv_alert_payload(injected, venue="ALPACA")

    # Tampered derived field on a replayed staged row fails closed.
    tampered = dict(persisted_row)
    tampered["broker_entry_order"] = {**persisted_row["broker_entry_order"], "order_class": "OTO"}
    with pytest.raises(ValueError, match="Contradictory broker_entry_order"):
        tv_bridge.validate_tv_alert_payload(tampered, venue="ALPACA")


def test_r3_f7_minimal_sell_enforces_watchlist_borrow_gate_all_sessions(tmp_path: Path) -> None:
    """F7: Minimal SELL enforces watchlist shortable/easy_to_borrow gate before writing."""
    wl_p = tmp_path / "wl_f7.json"
    wl_p.write_text(
        json.dumps(
            {
                "entries": [
                    {"symbol": "HTBSYM", "shortable": False, "easy_to_borrow": True},
                    {"symbol": "NOETB", "shortable": True, "easy_to_borrow": False},
                    {"symbol": "ETBOK", "shortable": True, "easy_to_borrow": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    for sess in ("PRE_MARKET", "RTH", "AFTER_HOURS"):
        extra = {"limit_collar_bps": 35.0} if sess != "RTH" else {}
        for blocked_sym in ("HTBSYM", "NOETB"):
            bad_path = tmp_path / f"f7_bad_{sess}_{blocked_sym}.json"
            res = mcp_srv.stage_semi_auto_order_preset(
                payload={"symbol": blocked_sym, "side": "SELL", "session": sess, **extra},
                venue="ALPACA",
                venue_profile="ALPACA_PAPER_1000",
                staged_path=str(bad_path),
                watchlist_path=str(wl_p),
            )
            assert res["ok"] is False
            assert "watchlist borrow gate" in res["error"]
            assert not bad_path.exists()

        ok_sell = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "ETBOK", "side": "SELL", "session": sess, **extra},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / f"f7_ok_sell_{sess}.json"),
            watchlist_path=str(wl_p),
        )
        assert ok_sell["ok"] is True

        ok_buy = mcp_srv.stage_semi_auto_order_preset(
            payload={"symbol": "HTBSYM", "side": "BUY", "session": sess, **extra},
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / f"f7_ok_buy_{sess}.json"),
            watchlist_path=str(wl_p),
        )
        assert ok_buy["ok"] is True


def test_r3_f9_f10_minimal_ts_utc_ms_age_pruning_and_unknown_duckdb_data_source(
    tmp_path: Path,
) -> None:
    """F9 + F10: Minimal ts_utc_ms enables max_age_ms pruning; omitted data_source -> 'unknown'."""
    from tier0_sota.tv import bridge as tv_bridge

    staged_p = tmp_path / "staged_f9_f10.json"
    now_utc = datetime(2026, 11, 18, 16, 0, 0, tzinfo=UTC)  # RTH 11:00 ET
    old_ts_ms = int((now_utc - timedelta(hours=2)).timestamp() * 1000)

    for bad_ts in (True, -1, "123456", 123.45):
        bad_res = mcp_srv.stage_semi_auto_order_preset(
            payload={
                "symbol": "SOXL",
                "side": "BUY",
                "session": "RTH",
                "ts_utc_ms": bad_ts,
            },
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(staged_p),
        )
        assert bad_res["ok"] is False
        assert "ts_utc_ms" in bad_res["error"]

    res = mcp_srv.stage_semi_auto_order_preset(
        payload={
            "symbol": "SOXL",
            "side": "BUY",
            "session": "RTH",
            "ts_utc_ms": old_ts_ms,
        },
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        staged_path=str(staged_p),
    )
    assert res["ok"] is True
    assert res["ts_utc_ms"] == old_ts_ms

    # F10: Minimal preset without data_source records 'unknown' in DuckDB (not tradingview_pine_v6).
    audit_row = tv_bridge.load_tv_staged_preset_audit_record(
        tmp_path / "tv_half_auto_audit.duckdb", res["alert_id"]
    )
    assert audit_row is not None
    assert audit_row["data_source"] == "unknown"

    # F9: Same-session age pruning archives the 2-hour-old minimal preset cleanly.
    prune_res = tv_bridge.prune_and_archive_staged_presets(
        staged_path=staged_p,
        now_utc=now_utc,
        active_session="RTH",
        max_age_ms=60_000,
    )
    assert prune_res["ok"] is True
    assert prune_res["kept_count"] == 0
    assert prune_res["pruned_counts"]["EXPIRED_SESSION"] == 1
    assert json.loads(staged_p.read_text(encoding="utf-8"))["presets"] == []


def test_r5_p1_4_minimal_rth_staging_uses_shared_stop_contract_through_live_intake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-4: minimal Alpaca RTH staging emits the stop that live intake accepts.

    The 5 bps entry limit of a sub-penny trigger rounds to its near side ($10.00 for a $10.0049
    buy, $10.01 for a $10.0051 sell). A stop capped from that limit alone is past the schedule
    cap measured from the trigger: at 2% minimal staging refused its own default, and at 1.5%
    it staged a stop looser than the cap, which live intake refuses.
    """
    from tier0_sota import engine as eng
    from tier0_sota.live.paper_farm import build_symbol_24x5_session_presets
    from tier0_sota.tv import bridge as tv_bridge

    bar = datetime(2026, 12, 2, 15, 0, 0, tzinfo=UTC)  # 10:00 ET, a regular session
    bar_ms = int(bar.timestamp() * 1000)
    monkeypatch.setattr(tv_bridge.time, "time_ns", lambda: (bar_ms + 5_000) * 1_000_000)
    # A generated watchlist with fresh borrow evidence: the SELL cases need it at live intake.
    wl_p = tmp_path / "wl_r5_p14.json"
    wl_p.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "symbol": "ZZSYN",
                        "shortable": True,
                        "easy_to_borrow": True,
                        "borrow_source": "alpaca_paper_asset",
                        "borrow_as_of_utc": bar.isoformat(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def stage(payload: dict[str, Any], name: str, *, live_intake: bool = False) -> dict[str, Any]:
        return mcp_srv.stage_semi_auto_order_preset(
            payload=payload,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            staged_path=str(tmp_path / name),
            watchlist_path=str(wl_p),
            live_intake=live_intake,
        )

    def staged_and_taken(
        name: str, side: str, trigger: str, natr: float, schedule: str, cap: str, entry_limit: str
    ) -> tuple[Decimal, dict[str, Any]]:
        """Stage the minimal preset, then pass its trigger and stop through live intake."""
        trig, cap_d, limit_d = Decimal(trigger), Decimal(cap), Decimal(entry_limit)
        _, profiles = eng.select_pooled_trailing_schedule(Decimal(str(natr)))
        assert eng.get_session_protection_profile("RTH", profiles).initial_max_loss_pct == cap_d
        res = stage(
            {
                "symbol": "ZZSYN",
                "side": side,
                "session": "RTH",
                "trigger_price": float(trigger),
                "natr_pct": natr,
            },
            f"min_{name}.json",
        )
        assert res["ok"] is True, res.get("error")
        assert res["trailing_schedule"] == schedule
        stop = Decimal(str(res["stop_price"]))
        rth = res["session_order_presets"]["RTH"]
        assert Decimal(str(rth["entry_limit_price"])) == limit_d
        assert Decimal(str(rth["initial_stop_price"])) == stop
        assert rth["stop_limit_price"] is None
        # Inside the schedule cap of the trigger and of the limit, a cent or more from both.
        for base in (trig, limit_d):
            assert abs(base - stop) / base <= cap_d
            assert abs(base - stop) >= Decimal("0.01")
        disk = json.loads((tmp_path / f"min_{name}.json").read_text(encoding="utf-8"))["presets"]
        assert [row["stop_price"] for row in disk] == [float(stop)]
        assert disk[0]["session_order_presets"]["RTH"]["initial_stop_price"] == float(stop)

        # Actual intake: a confirmed bar carrying that trigger and stop is accepted and staged.
        alert = _make_v1_session_payload(
            session="RTH",
            side=side,
            symbol="ZZSYN",
            ts_utc=bar,
            trigger_price=float(trigger),
            stop_price=float(stop),
            natr_pct=natr,
            trailing_schedule=schedule,
        )
        taken = stage(alert, f"intake_{name}.json", live_intake=True)
        assert taken["ok"] is True, taken.get("error")
        assert (taken["trigger_price"], taken["stop_price"]) == (float(trigger), float(stop))
        assert taken["session_order_presets"]["RTH"]["initial_stop_price"] == float(stop)
        rows = json.loads((tmp_path / f"intake_{name}.json").read_text(encoding="utf-8"))
        assert [row["stop_price"] for row in rows["presets"]] == [float(stop)]
        return stop, alert

    wide, tight = ("wide_natr_adaptive", "0.02"), ("tight_near_lossless", "0.015")
    # A sub-penny trigger: the stop capped from the trigger is the tighter one.
    for n, (side, trigger, natr, (schedule, cap), entry_limit, want, limit_only) in enumerate(
        (
            ("BUY", "10.0049", 0.035, wide, "10.00", "9.81", "9.80"),
            ("BUY", "10.0049", 0.012, tight, "10.00", "9.86", "9.85"),
            ("SELL", "10.0051", 0.035, wide, "10.01", "10.20", "10.21"),
            ("SELL", "10.0051", 0.012, tight, "10.01", "10.15", "10.16"),
        )
    ):
        trig, cap_d, loose_d = Decimal(trigger), Decimal(cap), Decimal(limit_only)
        # The stop from the limit alone is inside the cap of the limit and past it from the trigger.
        assert abs(Decimal(entry_limit) - loose_d) / Decimal(entry_limit) <= cap_d
        assert abs(trig - loose_d) / trig > cap_d
        stop, alert = staged_and_taken(
            f"subpenny_{n}", side, trigger, natr, schedule, cap, entry_limit
        )
        assert stop == Decimal(want)
        # The stop from the limit alone is refused at intake, and nothing is staged for it.
        refused = stage(
            {**alert, "stop_price": float(limit_only)}, f"refused_{n}.json", live_intake=True
        )
        assert refused["ok"] is False
        assert (
            "exceeds 0.0200" in refused["error"]
            or "Stop disagrees with Rule-612 initial stop" in refused["error"]
        ), refused["error"]
        assert not (tmp_path / f"refused_{n}.json").exists()

    # A trigger on the cent grid: the entry limit lies beyond it, so the stop capped from the
    # limit is the tighter one. The same helper gives it; the trigger alone would give
    # $98.00, $102.00, $98.50 and $101.50.
    for n, (side, natr, (schedule, cap), entry_limit, want) in enumerate(
        (
            ("BUY", 0.035, wide, "100.05", "98.05"),
            ("SELL", 0.035, wide, "99.95", "101.94"),
            ("BUY", 0.012, tight, "100.05", "98.55"),
            ("SELL", 0.012, tight, "99.95", "101.44"),
        )
    ):
        stop, _ = staged_and_taken(f"grid_{n}", side, "100.00", natr, schedule, cap, entry_limit)
        assert stop == Decimal(want)

    # Outside Alpaca RTH the default is the session preset's own stop, as before.
    for venue, session, side in (
        ("IBKR", "RTH", "BUY"),
        ("IBKR", "RTH", "SELL"),
        ("ALPACA", "PRE_MARKET", "BUY"),
        ("ALPACA", "AFTER_HOURS", "SELL"),
        ("ALPACA", "OVERNIGHT", "BUY"),
    ):
        payload = {
            "symbol": "ZZSYN",
            "side": side,
            "session": session,
            "trigger_price": 10.0049 if side == "BUY" else 10.0051,
            "natr_pct": 0.035,
        }
        if session != "RTH":
            _, profiles = eng.select_pooled_trailing_schedule(Decimal("0.035"))
            off_prof = eng.get_session_protection_profile(session, profiles)
            payload["limit_collar_bps"] = float(off_prof.limit_collar_pct * 10_000)
        res = mcp_srv.stage_semi_auto_order_preset(
            payload=payload,
            venue=venue,
            staged_path=str(tmp_path / f"other_{venue}_{session}_{side}.json"),
            watchlist_path=str(wl_p),
        )
        assert res["ok"] is True, res.get("error")
        built = build_symbol_24x5_session_presets(
            symbol="ZZSYN",
            side="LONG" if side == "BUY" else "SHORT",
            ref_price=Decimal(str(payload["trigger_price"])),
            natr_pct=Decimal("0.035"),
        )[session]
        assert res["stop_price"] == built["initial_stop_price"]


@pytest.mark.parametrize(
    "schema", [None, "tier0.tv-watchlist-sync-payload.v1", "tier0.tv-watchlist-sync-payload.v2"]
)
@pytest.mark.parametrize("tickets_present", [False, True])
def test_watchlist_rankings_ignore_retired_pack_payload(
    tmp_path, monkeypatch, schema, tickets_present
):
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests = tmp_path / "manifests"
    pack = manifests / "tv_sota_pack"
    pack.mkdir(parents=True)
    movers = manifests / "live_whole_market_movers_manifest.json"
    movers.write_text(
        json.dumps(
            {"schema_version": "tier0.whole-market-movers.v2", "entries": [{"symbol": "FMOV"}]}
        )
    )
    if tickets_present:
        (pack / "live_half_auto_tickets.json").write_text(
            json.dumps({"tickets": [{"symbol": "FTKT"}]})
        )
    if schema:
        (pack / "tv_watchlist_sync_payload.json").write_text(
            json.dumps(
                {
                    "schema_version": schema,
                    "early_mover_rankings": [{"symbol": "FOLD"}],
                    "watchlists": {"active": {"symbol_count": 71}},
                }
            )
        )
    result = mcp_srv.get_live_watchlist_manifest(str(movers))
    assert result["ok"]
    assert "watchlist_sync_payload_counts" not in result["tv_sync"]
    expected = ["FTKT"] if tickets_present else ["FMOV"]
    for scope in (result, result["tv_sync"]):
        assert [r["symbol"] for r in scope["early_mover_rankings"]] == expected
