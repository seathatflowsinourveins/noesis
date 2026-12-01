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
        symbol="NVDA", side="BUY", session="AFTER_HOURS", staged_path=str(staged_p)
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
    assert sop["RTH"]["alpaca_order_request"] == "TrailingStopOrderRequest"
    assert sop["RTH"]["nautilus_order_type"] == "TrailingStopMarketOrder"
    assert sop["PRE_MARKET"]["order_mode"] == "STOP_LIMIT"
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
    assert tv_sync["watchlist_sync_payload_counts"] == {"active": 5, "alert_bound": 3}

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
