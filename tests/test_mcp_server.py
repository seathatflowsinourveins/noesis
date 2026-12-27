"""Offline tests for scripts/nautilus_mcp_server.py FastMCP tools and --smoke CLI."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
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
from tier0_sota.tv import audit_status  # noqa: E402

NY_TZ = ZoneInfo("America/New_York")


def _annotation_hints(ann: Any) -> tuple[Any, ...]:
    """(readOnly, destructive, idempotent, openWorld) under SDK 1.x camelCase and 2.x snake_case."""
    names = (
        ("read_only_hint", "readOnlyHint"),
        ("destructive_hint", "destructiveHint"),
        ("idempotent_hint", "idempotentHint"),
        ("open_world_hint", "openWorldHint"),
    )
    return tuple(
        getattr(ann, snake) if hasattr(ann, snake) else getattr(ann, camel)
        for snake, camel in names
    )


def test_fastmcp_registry_all_11_tools_and_dispatch() -> None:
    """Verify all 11 FastMCP tools register cleanly."""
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
    ]
    assert sorted(t.name for t in tools) == expected
    for tool in tools:
        assert isinstance(tool.description, str) and tool.description.strip()
        assert isinstance(_tool_schema(tool), dict) and _tool_schema(tool)

    assert asyncio.run(mcp_srv.mcp.list_resources()) == []
    assert asyncio.run(mcp_srv.mcp.list_prompts()) == []

    call_res: Any = asyncio.run(
        mcp_srv.mcp.call_tool("check_prewall_pit_session", {"day": "2026-10-15"})
    )
    if hasattr(call_res, "structured_content"):  # SDK 2.x returns a CallToolResult
        structured = _call_payload(call_res)
    else:  # SDK 1.x returns (content, structured) or content
        structured = call_res[1] if isinstance(call_res, tuple) else call_res
        if not isinstance(structured, dict):
            structured = json.loads(getattr(call_res[0][0], "text", "{}"))
    assert structured["pre_wall_ok"] is True
    assert structured["prior_xnys_session"] == "2026-10-14"


def test_tool_annotations_match_side_effects() -> None:
    """MCP ToolAnnotations: eleven local read-only tools."""
    tools = {t.name: t.annotations for t in asyncio.run(mcp_srv.mcp.list_tools())}
    assert len(tools) == 11
    for name, ann in tools.items():
        assert ann is not None, name
        assert _annotation_hints(ann) == (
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


def test_manifests_ranking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.tv_pack_fixtures import complete_pack

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    pack = tmp_path / "manifests" / "tv_sota_pack"
    pack.mkdir(parents=True)
    complete_pack(pack)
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

    t0 = int(datetime(2026, 10, 1, 9, 30, tzinfo=NY_TZ).astimezone(UTC).timestamp()) * 10**9
    bars_dir = tmp_path / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-01"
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
    rk = mcp_srv.rank_symbols_advisory(day="2026-10-01", min_dollar_volume=1e6, root=str(tmp_path))
    assert rk["ok"] is True and rk["entries"][0]["symbol"] == "NVDA"
    assert "reconcile_level_px" in rk["entries"][0]
    assert "reversal_stage" in rk["entries"][0]
    assert "grand_market_ranking" in rk and rk["grand_market_ranking"]["present"] is False
    assert "decisive_summary" in rk
    assert "approaching_reversals" in rk
    assert rk["tv_sync_status"]["available"] is True
    assert rk["tv_sync_status"]["pine_cloud_validations_count"] is None
    assert rk["tv_sync_status"]["reason"] == "MISSING_TV_FIGURES"


def test_mcp_server_smoke_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert mcp_srv.main(["--smoke"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["tools_count"] == 11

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
    assert sub["ok"] is True and sub["tools_count"] == 11


def test_get_live_tier_status_manifest_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify get_live_tier_status_manifest reads local ADR-0029 manifests read-only."""
    tools = {t.name: t for t in asyncio.run(mcp_srv.mcp.list_tools())}
    lt_schema = _tool_schema(tools["get_live_tier_status_manifest"])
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

    # 2. Keep the isolated HOME outside this MCP instance's allowed temp root.
    monkeypatch.setattr(mcp_srv, "gettempdir", lambda: str(tmp_path))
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


def test_mcp_watchlist_tv_sync(tmp_path: Path) -> None:
    staged_p = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    staged_p.parent.mkdir(parents=True)
    sessions = ("AFTER_HOURS", "OVERNIGHT", "PRE_MARKET", "RTH")
    staged_p.write_text(
        json.dumps(
            {
                "schema_version": "tier0.staged-tv-presets.v1",
                "presets": [
                    {"symbol": "DRAM", "session_order_presets": {key: {} for key in sessions}}
                ],
            }
        ),
        encoding="utf-8",
    )

    # Order cards are outside the checked document set.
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
    from tests.tv_pack_fixtures import complete_pack

    assert mcp_srv.get_live_watchlist_manifest(str(staged_p))["ok"] is False
    missing = mcp_srv.get_live_watchlist_manifest(str(movers_p))["tv_sync"]
    assert missing["staged_tv_presets_count"] is None and missing["ticket_pack"]["reason"]
    (staged_p.parent / "live_half_auto_tickets.json").write_text("{}")
    complete_pack(staged_p.parent)
    wl_res = mcp_srv.get_live_watchlist_manifest(str(movers_p))
    assert wl_res["ok"] is True
    tv_sync = wl_res["tv_sync"]
    assert tv_sync["tickets_count"] is None and tv_sync["ticket_pack"]["reason"]
    assert tv_sync["staged_tv_presets_count"] == 1
    assert tv_sync["staged_tv_presets"][0]["symbol"] == "DRAM"
    assert tv_sync["staged_tv_presets"][0]["sessions_covered"] == [
        "AFTER_HOURS",
        "OVERNIGHT",
        "PRE_MARKET",
        "RTH",
    ]
    assert "tv_order_presets_count" not in tv_sync
    assert "watchlist_sync_payload_counts" not in tv_sync
    assert [row["symbol"] for row in tv_sync["early_mover_rankings"]] == ["DRAM"]

    # Only members returned by the shared reader are available.
    assert mcp_srv.get_live_watchlist_manifest(str(staged_p))["ok"] is True
    assert (
        mcp_srv.get_live_watchlist_manifest(str(staged_p.parent / "tv_order_presets.json"))["ok"]
        is False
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
                        "cloud_pine_compiles": {"one": {"sha256_matches_cloud": True}},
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
                    "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine": {
                        "sha256_matches_cloud": True
                    }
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

    from tests.tv_pack_fixtures import complete_pack

    unchecked = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot()
    assert unchecked["staged_presets_count"] is None
    complete_pack(tv_pack)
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
    assert ok_res["tv_sync_status"]["available"] is True
    assert ok_res["tv_sync_status"]["pine_cloud_sha256_matches_count"] == 1
    assert ok_res["tv_sync_status"]["grand_rank_alerts_count"] == 2
    assert ok_res["staged_presets_count"] == 1
    assert ok_res["refused"] == {}
    assert ok_res["tv_sync_status"]["reason"] is None
    bp_path = tv_pack / "tv_alert_and_screener_blueprints.json"
    bp = json.loads(bp_path.read_text())
    bp["grand_rank_alerts_count"] = 0
    bp["order_presets"] = []
    bp_path.write_text(json.dumps(bp))
    zero = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot()
    assert zero["tv_sync_status"]["reason"] is None
    assert zero["tv_blueprints_summary"]["order_presets_count"] == 0
    del bp["order_presets"]
    bp_path.write_text(json.dumps(bp))
    partial = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot()
    assert partial["tv_blueprints_summary"]["order_presets_count"] is None
    assert partial["tv_sync_status"]["reason"] == "MISSING_TV_FIGURES"

    # Symlink escape outside TIER0_DATA_ROOT/manifests must be refused.
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"secret": "no"}), encoding="utf-8")
    (tv_pack / "tv_upstream_sota_convergence_manifest.json").unlink()
    (tv_pack / "tv_upstream_sota_convergence_manifest.json").symlink_to(outside)
    escaped = mcp_srv.get_tv_ecosystem_and_first_hint_snapshot()
    assert escaped["ok"] is False
    assert "tv_pack" in escaped["refused"]


def test_mcp_wave3_dual_lists_mega_trend_and_1000rpm_gain_protect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 11/11 MCP tools expose Wave-3A dual lists, 5/5 mega-trend & 1000-RPM gain protect."""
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
    assert len(tools) == 11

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


def test_native_rth_trailing_stop_helper_blocks_alpaca_zero_trail_price_gap() -> None:
    """Native RTH trailing stop helpers enforce finite positive trail and <= 2% strategy cap."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest

    from tier0_sota.live.paper_farm import build_alpaca_rth_trailing_stop_request
    from tier0_sota.tv.bridge import (
        build_validated_alpaca_rth_trailing_stop_request,
        validate_native_trailing_stop_params,
    )

    # Both prices are inside the raw cap. Rounding to cents crosses opposite bounds.
    for price, ref in (("0.001", "100.00"), ("1.999", "99.96")):
        with pytest.raises(ValueError, match="Quantized trail_price"):
            validate_native_trailing_stop_params(trail_price=price, ref_price=ref)
    assert validate_native_trailing_stop_params(trail_price="2", ref_price="100") == (
        Decimal("2.00"),
        None,
    )

    for invalid in (False, float("inf"), "2.01"):
        with pytest.raises(ValueError, match="trail_price"):
            validate_native_trailing_stop_params(trail_price=invalid, ref_price="100")
    minimum = build_validated_alpaca_rth_trailing_stop_request(
        symbol="SOXL", qty=1, side="LONG", trail_percent="0.01", client_order_id="cid-min"
    )
    assert minimum.trail_percent == pytest.approx(0.01)
    assert minimum.trail_price is None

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
    else:
        (pack / "live_half_auto_tickets.json").write_text("{}")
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
    from tests.tv_pack_fixtures import complete_pack

    complete_pack(pack)
    result = mcp_srv.get_live_watchlist_manifest(str(movers))
    assert result["ok"]
    assert "watchlist_sync_payload_counts" not in result["tv_sync"]
    expected = ["FTKT"] if tickets_present else ["FMOV"]
    for scope in (result, result["tv_sync"]):
        assert [r["symbol"] for r in scope["early_mover_rankings"]] == expected


# ---------------------------------------------------------------------------------------------
# Item 505: loopback read-only HTTP entry, its two projections and their original synthetic
# controls. The projection tests run under SDK 1.x and 2.x; the wire tests need SDK 2.x
# (`uv sync --no-group research --group readonly-mcp`) and skip on SDK 1.x.
# ---------------------------------------------------------------------------------------------

READONLY_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "readonly_mcp"
OPTIONS_FIXTURE = READONLY_FIXTURES / "options_surface_gex_manifest_positive_fixture.json"
OPTIONS_FIXTURE_SHA256 = "0f8875d7802b0a3e293804cad3162daa7beef219168a7615f541549fa1486b92"
OPTIONS_FIXTURE_CLOCK = datetime(2026, 9, 15, 15, 1, tzinfo=UTC)
BRIDGE_SCHEMA_PATH = READONLY_FIXTURES / "tier0.tv-bridge-audit-status.v1.schema.json"
BRIDGE_TSV_PATH = READONLY_FIXTURES / "SYNTHETIC-STORE.tsv"
BRIDGE_EXPECTED = READONLY_FIXTURES / "expected"
BRIDGE_CLOCK_EXCEPTIONS = ("observed_at_utc", "release_identity", "release_identity_reason")
BRIDGE_PLANTED = (
    "FQZA",
    "FQZB",
    "FQZC",
    "FQZD",
    "FQZE",
    "FQZF",
    "00000000000000a1",
    "00000000000000a2",
    "00000000000000a3",
    "00000000000000a4",
    "00000000000000a5",
    "00000000000000a6",
    "free text from a caller",
    "SOMETHING_ELSE",
    "another form",
    "some.other.version",
    "not a time",
    "12.34",
    "12.10",
    "12.1,",
    "SYNTHVENUE",
)
SYNTHETIC_RELEASE = audit_status.ReleaseIdentity("ab" * 32, None)


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _options_doc() -> dict[str, Any]:
    return json.loads(OPTIONS_FIXTURE.read_text(encoding="utf-8"))


def _write_options(tmp_path: Path, doc: Any, name: str = "options.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc) if not isinstance(doc, str) else doc, encoding="utf-8")
    return path


def _synthetic_options(path: Path, clock: datetime = OPTIONS_FIXTURE_CLOCK) -> dict[str, Any]:
    return mcp_srv.project_options_surface_and_gex(
        mcp_srv.synthetic_options_gex_source(path, clock)
    )


def _assert_options_unavailable(res: dict[str, Any], status: str) -> None:
    assert res["ok"] is False, res
    assert res["status"] == status, res
    assert res["symbols"] == []
    assert (res["read_only"], res["broker_calls"], res["real_data"]) == (True, 0, False)
    assert res["live_execution_enabled"] is False
    assert set(res) == {
        "schema_version",
        "source_schema_version",
        "source_mode",
        "read_only",
        "real_data",
        "broker_calls",
        "live_execution_enabled",
        "ok",
        "status",
        "reason",
        "symbols",
    }


def test_readonly_options_fixture_is_the_binding_original() -> None:
    raw = OPTIONS_FIXTURE.read_bytes()
    assert len(raw) == 2142
    assert _sha256(OPTIONS_FIXTURE) == OPTIONS_FIXTURE_SHA256


def test_readonly_options_synthetic_positive_projects_documented_aggregates() -> None:
    res = _synthetic_options(OPTIONS_FIXTURE)
    assert res["ok"] is True and res["status"] == "OK_SYNTHETIC", res
    assert res["real_data"] is False and res["source_mode"] == "synthetic"
    assert res["clock_source"] == "operator_fixture_clock"
    assert res["age_seconds"] == 60.0 and res["max_age_seconds"] == 180.0
    assert res["source_class"] == "ORIGINAL_SYNTHETIC"
    assert res["entitlement"] == {
        "entitled": True,
        "feed": "SYNTHETIC_FIXTURE",
        "entitlement_ref": "original-synthetic-item506-v1",
        "redistribution_allowed": False,
    }
    conventions = res["conventions"]
    assert conventions["greeks_model"] == (
        "european_bsm_approximation_nautilus_2_0_0rc9_scipy_1_18_1"
    )
    assert conventions["gex_unit"] == "usd_delta_change_per_1pct_spot_move"
    assert conventions["multiplier_policy"] == "explicit_contract_multiplier"
    assert conventions["sign_convention"] == "dealer_long_call_short_put_assumption"
    (sym,) = res["symbols"]
    assert sym["symbol"] == "SYNTH" and sym["open_interest_date"] == "2026-09-14"
    assert sym["gex_usd_delta_change_per_1pct_spot_move"] == 741295.54
    assert sym["vex_usd_per_1pct_iv_move"] == 308328.1
    assert sym["cex_usd_per_calendar_day"] == -211535.27
    assert sym["no_arbitrage_checks"] == {
        "butterfly_ok": True,
        "calendar_ok": True,
        "put_call_parity_ok": True,
        "right_wing_asymptotic_ok": True,
    }
    assert sum(sym["contracts_rejected_by_reason"].values()) == 0
    assert sym["contracts_included"] == 6
    # Only documented aggregates leave: no raw quotes, ticks, accounts or orders.
    assert set(sym) == {
        "symbol",
        "open_interest_date",
        "greeks_model",
        "sign_convention",
        "spot_reference",
        "spot_timestamp_utc",
        "gex_usd_delta_change_per_1pct_spot_move",
        "vex_usd_per_1pct_iv_move",
        "cex_usd_per_calendar_day",
        "iv_skew_25d_by_expiry",
        "uoa_active",
        "uoa_call_put_ratio",
        "uoa_vol_oi_ratio",
        "contracts_included",
        "contracts_rejected_by_reason",
        "no_arbitrage_checks",
    }


@pytest.mark.parametrize(
    ("clock", "status"),
    [
        (OPTIONS_FIXTURE_CLOCK + timedelta(seconds=120), "OK_SYNTHETIC"),
        (OPTIONS_FIXTURE_CLOCK + timedelta(seconds=121), "UNAVAILABLE_STALE"),
        (OPTIONS_FIXTURE_CLOCK - timedelta(seconds=61), "UNAVAILABLE_FUTURE"),
    ],
)
def test_readonly_options_freshness_uses_the_operator_fixture_clock(
    clock: datetime, status: str
) -> None:
    res = _synthetic_options(OPTIONS_FIXTURE, clock)
    if status == "OK_SYNTHETIC":
        assert res["ok"] is True and res["age_seconds"] == 180.0
    else:
        _assert_options_unavailable(res, status)


def _drop(doc: dict[str, Any], *path: str) -> dict[str, Any]:
    target: Any = doc
    for key in path[:-1]:
        target = target[key] if not isinstance(target, list) else target[int(key)]
    del target[path[-1]]
    return doc


def _put(doc: dict[str, Any], value: Any, *path: str) -> dict[str, Any]:
    target: Any = doc
    for key in path[:-1]:
        target = target[key] if not isinstance(target, list) else target[int(key)]
    target[path[-1]] = value
    return doc


def _fail_no_arb_check(check: str) -> Any:
    return lambda d: _put(d, False, "symbols", "0", "no_arbitrage_checks", check)


@pytest.mark.parametrize(
    ("mutate", "status", "reason"),
    [
        (
            lambda d: _drop(d, "symbols", "0", "open_interest_date"),
            "UNAVAILABLE_INVALID",
            "open_interest_date_missing",
        ),
        (
            lambda d: _drop(d, "symbols", "0", "greeks_model"),
            "UNAVAILABLE_INVALID",
            "greeks_model_missing",
        ),
        (
            lambda d: _drop(d, "conventions", "greeks_model"),
            "UNAVAILABLE_INVALID",
            "greeks_model_missing",
        ),
        (
            lambda d: _put(d, "dealer_short_call_long_put", "symbols", "0", "sign_convention"),
            "UNAVAILABLE_INVALID",
            "sign_convention_unexpected",
        ),
        (
            lambda d: _put(d, "usd_per_1pct_spot_move", "conventions", "gex_unit"),
            "UNAVAILABLE_INVALID",
            "gex_unit_unexpected",
        ),
        (
            lambda d: _put(d, "tier0.options-surface-gex.v2", "schema_version"),
            "UNAVAILABLE_INVALID",
            "schema_version_unexpected",
        ),
        (
            lambda d: _put(d, True, "live_execution_enabled"),
            "UNAVAILABLE_INVALID",
            "live_execution_enabled_not_false",
        ),
        (
            lambda d: _put(d, "1", "symbols", "0", "contracts_included"),
            "UNAVAILABLE_INVALID",
            "contracts_included_not_a_count",
        ),
        (
            lambda d: _put(d, "yes", "symbols", "0", "no_arbitrage_checks", "butterfly_ok"),
            "UNAVAILABLE_INVALID",
            "butterfly_ok_not_boolean",
        ),
        (
            lambda d: _put(d, [], "symbols"),
            "UNAVAILABLE_INVALID",
            "symbols_missing",
        ),
        (
            lambda d: _put(d, False, "entitlement", "entitled"),
            "UNAVAILABLE_UNAUTHORIZED",
            "entitlement_not_granted",
        ),
        (
            lambda d: _put(d, "LICENSED_VENDOR", "source_class"),
            "UNAVAILABLE_UNAUTHORIZED",
            "synthetic_opt_in_needs_original_synthetic_source",
        ),
    ]
    + [
        (
            _fail_no_arb_check(check),
            "UNAVAILABLE_NO_ARB_FAILED",
            "no_arbitrage_check_false",
        )
        for check in (
            "put_call_parity_ok",
            "butterfly_ok",
            "calendar_ok",
            "right_wing_asymptotic_ok",
        )
    ],
    ids=[
        "missing-symbol-open-interest-date",
        "missing-symbol-greeks-model",
        "missing-conventions-greeks-model",
        "unexpected-sign-convention",
        "unexpected-gex-unit",
        "unexpected-schema-version",
        "live-execution-enabled-true",
        "contracts-included-string",
        "butterfly-ok-non-boolean",
        "empty-symbols-list",
        "entitlement-false",
        "source-class-licensed-vendor",
        "no-arb-put-call-parity-false",
        "no-arb-butterfly-false",
        "no-arb-calendar-false",
        "no-arb-right-wing-asymptotic-false",
    ],
)
def test_readonly_options_synthetic_negative_controls_return_empty_symbols(
    tmp_path: Path, mutate: Any, status: str, reason: str
) -> None:
    res = _synthetic_options(_write_options(tmp_path, mutate(_options_doc())))
    _assert_options_unavailable(res, status)
    assert res["reason"] == reason


def test_readonly_options_missing_malformed_and_unconfigured_sources(tmp_path: Path) -> None:
    _assert_options_unavailable(_synthetic_options(tmp_path / "absent.json"), "UNAVAILABLE_MISSING")
    _assert_options_unavailable(
        _synthetic_options(_write_options(tmp_path, "{not json")), "UNAVAILABLE_INVALID"
    )
    nan_doc = OPTIONS_FIXTURE.read_text(encoding="utf-8").replace("741295.54", "NaN")
    _assert_options_unavailable(
        _synthetic_options(_write_options(tmp_path, nan_doc, "nan.json")), "UNAVAILABLE_INVALID"
    )
    _assert_options_unavailable(
        mcp_srv.project_options_surface_and_gex(None), "UNAVAILABLE_MISSING"
    )


def test_readonly_options_production_never_grants_synthetic_or_self_asserted_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    source = mcp_srv.production_options_gex_source()
    assert source.path == manifests / "options_surface_gex_manifest.json"
    as_of = datetime.fromisoformat(_options_doc()["as_of_utc"])
    host_now = as_of + timedelta(seconds=60)

    def read() -> dict[str, Any]:
        return mcp_srv.project_options_surface_and_gex(source, host_now_utc=host_now)

    _assert_options_unavailable(read(), "UNAVAILABLE_MISSING")
    # The original synthetic fixture at the production path: never served as real data.
    source.path.write_bytes(OPTIONS_FIXTURE.read_bytes())
    res = read()
    _assert_options_unavailable(res, "UNAVAILABLE_SYNTHETIC_NOT_OPTED_IN")
    assert res["source_mode"] == "production"
    # A document claiming a licensed feed and its own entitlement is still unauthorized,
    # because no producer is approved for the receiving audience.
    claimed = _options_doc()
    claimed["source_class"] = "LICENSED_VENDOR"
    claimed["entitlement"]["feed"] = "OPRA_VENDOR_X"
    claimed["producer_id"] = "self.asserted.producer"
    source.path.write_text(json.dumps(claimed), encoding="utf-8")
    assert mcp_srv.APPROVED_OPTIONS_PRODUCERS == {}
    res = read()
    _assert_options_unavailable(res, "UNAVAILABLE_UNAUTHORIZED")
    assert res["reason"] == "producer_not_approved"
    # A grant for another audience does not cover this entry.
    monkeypatch.setattr(
        mcp_srv,
        "APPROVED_OPTIONS_PRODUCERS",
        {"self.asserted.producer": frozenset({"another-audience"})},
    )
    res = read()
    _assert_options_unavailable(res, "UNAVAILABLE_UNAUTHORIZED")
    assert res["reason"] == "grant_excludes_receiving_audience"
    # Only a reviewed grant plus host-clock freshness yields a real read.
    monkeypatch.setattr(
        mcp_srv,
        "APPROVED_OPTIONS_PRODUCERS",
        {"self.asserted.producer": frozenset({mcp_srv.OPTIONS_RECEIVING_AUDIENCE})},
    )
    res = read()
    assert res["ok"] is True and res["status"] == "OK" and res["real_data"] is True
    assert res["clock_source"] == "host_clock"
    stale = mcp_srv.project_options_surface_and_gex(
        source, host_now_utc=as_of + timedelta(seconds=181)
    )
    _assert_options_unavailable(stale, "UNAVAILABLE_STALE")
    with pytest.raises(ValueError, match="host clock"):
        mcp_srv.OptionsGexSource("production", source.path, OPTIONS_FIXTURE_CLOCK)
    with pytest.raises(ValueError, match="fixture clock"):
        mcp_srv.OptionsGexSource("synthetic", source.path, None)


BRIDGE_EDGE_TSV_PATH = READONLY_FIXTURES / "SYNTHETIC-STORE-EDGE.tsv"
BRIDGE_EDGE_PLANTED = (
    *(f"FQZ{c}" for c in "ABCDEFGHJK"),
    *(f"00000000000000b{i}" for i in range(1, 10)),
    "00000000000000c1",
    "00000000000000c2",
    "active_staged",
    "TV_BRIDGE",
)


def _tsv_value(raw: str) -> Any:
    if raw == "(null)":
        return None
    if raw == "(empty)":
        return ""
    text = raw.replace("(sp)", " ").replace("(lf)", "\n").replace("(u0669)", "\u0669")
    return {"false": False, "true": True}.get(raw, text)


def _tsv_sections(path: Path) -> tuple[list[list[str]], list[list[str]]]:
    """(presets rows, contract rows) of a 509 store TSV. v1 inlines the contract columns."""
    presets: list[list[str]] = []
    contracts: list[list[str]] = []
    target = presets
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# tv_staged_preset_contracts:"):
            target = contracts
        elif line and not line.startswith("#"):
            target.append(line.split("\t"))
    if not contracts:  # v1 layout: contract columns 7-9 on the presets row
        for cols in presets:
            if cols[7] != "(no contract row)":
                contracts.append([cols[0], cols[7], cols[8], cols[9]])
    return presets, contracts


def _build_synthetic_bridge_store(
    store: Path,
    *,
    contracts: bool = True,
    full_columns: bool = True,
    rows: bool = True,
    tsv: Path = BRIDGE_TSV_PATH,
) -> None:
    """Build a 509 synthetic store with the bridge's DDL constants and raw INSERTs (C25)."""
    import duckdb

    from tier0_sota.tv import bridge

    store.parent.mkdir(parents=True, exist_ok=True)
    preset_rows, contract_rows = _tsv_sections(tsv)
    with duckdb.connect(str(store)) as conn:
        conn.execute(bridge._DUCKDB_BASE_SCHEMA_SQL)
        if full_columns:
            for stmt in bridge._DUCKDB_ALTER_STMTS:
                conn.execute(stmt)
        if contracts:
            conn.execute(bridge._DUCKDB_CONTRACTS_SCHEMA_SQL)
        if not rows:
            return
        for cols in preset_rows:
            alert_id, symbol, qty, confirmed, source, status, staged = cols[:7]
            values: list[Any] = [
                alert_id,
                symbol,
                "BUY",
                None if qty == "(null)" else int(qty),
                "SYNTHVENUE",
                "RTH",
                "LIMIT",
                12.34 if tsv == BRIDGE_TSV_PATH else 123.45,
                12.10 if tsv == BRIDGE_TSV_PATH else 120.10,
                5.0,
                "synthetic-schedule",
                _tsv_value(confirmed),
                "synthetic-data-source",
                _tsv_value(source),
                _tsv_value(staged),
            ]
            if full_columns:
                values += [
                    "synthetic-archetype",
                    0,
                    1.5,
                    0.1,
                    0.1,
                    1.0,
                    False,
                    False,
                    None,
                    "synthetic-gate",
                    "OFF",
                    "synthetic-script",
                    "synthetic-preset",
                    "SYNTHETIC_PROFILE",
                    _tsv_value(status),
                ]
                conn.execute(bridge._DUCKDB_INSERT_SQL, values)
            else:
                conn.execute(
                    "INSERT INTO tv_staged_presets VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    values,
                )
        if contracts:
            for alert_id, form, version, updated in (c[:4] for c in contract_rows):
                conn.execute(
                    bridge._DUCKDB_CONTRACTS_INSERT_SQL,
                    [
                        alert_id,
                        _tsv_value(version),
                        _tsv_value(form),
                        "SYNTHVENUE",
                        "SYNTHETIC_PROFILE",
                        "RTH",
                        "synthetic-mechanism",
                        "synthetic-protection",
                        "{}",
                        "{}",
                        "{}",
                        "{}",
                        _tsv_value(updated),
                    ],
                )


def _bridge_pack_store(data_root: Path) -> Path:
    return data_root / "manifests" / "tv_sota_pack" / "tv_half_auto_audit.duckdb"


def _provided_roots(data_root: Path, engine_root: Path | None = None) -> tuple[Path, Path, Path]:
    """C39: three production roots the test chose and made, in a `.roots` folder beside the
    synthetic root: (a) the engine data root, (b) the built-in default, (c) the bridge root."""
    base = data_root.parent / f"{data_root.name}.roots"
    roots = (
        engine_root if engine_root is not None else base / "engine",
        base / "builtin",
        base / "bridge",
    )
    for root in roots if engine_root is None else roots[1:]:
        root.mkdir(parents=True, exist_ok=True)
    return roots


def _bridge_projection(
    data_root: Any, *, roots: Any = None, release: Any = SYNTHETIC_RELEASE
) -> audit_status.TvBridgeAuditProjection:
    """A projection object in the synthetic class with a replaced roots provider (C39)."""
    fixed: tuple[Any, ...] = ()
    if not callable(roots):
        fixed = tuple(roots) if roots is not None else _provided_roots(Path(data_root))

    def provided() -> tuple[Any, ...]:
        return roots() if callable(roots) else fixed

    return audit_status.TvBridgeAuditProjection(
        audit_status.synthetic_bridge_audit_source(data_root),
        release=release,
        production_roots=provided,
    )


def _bridge_read(
    data_root: Path, *, production_root: Path | None = None, **kwargs: Any
) -> dict[str, Any]:
    """Read in the synthetic class with three made production roots beside it (C26, C39)."""
    roots = kwargs.pop("roots", None) or _provided_roots(data_root, production_root)
    release = kwargs.pop("release", SYNTHETIC_RELEASE)
    return _bridge_projection(data_root, roots=roots, release=release)(**kwargs)


def _bridge_expected(name: str) -> dict[str, Any]:
    matches = sorted(BRIDGE_EXPECTED.glob(f"{name}*.json"))
    assert len(matches) == 1, name
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _without_clock(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in BRIDGE_CLOCK_EXCEPTIONS}


def _assert_matches_expected(res: dict[str, Any], name: str) -> None:
    assert _without_clock(res) == _without_clock(_bridge_expected(name)), name
    _assert_bridge_schema_and_rules(res)


_INSTANT_SPELLING = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}\+00:00"


_BRIDGE_TIME_FIELDS = (
    "observed_at_utc",
    "staged_at_utc_min",
    "staged_at_utc_max",
    "contracts_updated_at_utc_max",
)


def _assert_bridge_schema_and_rules(doc: dict[str, Any]) -> None:
    """The v1 schema, rules A1-A7, Clarifications 01 rules A8-A10 (full matches) and
    Clarifications 02 rule A11 (every returned time is a real instant)."""
    import jsonschema

    jsonschema.validate(doc, json.loads(BRIDGE_SCHEMA_PATH.read_text(encoding="utf-8")))

    def strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return [s for v in value.values() for s in strings(v)]
        return []

    constants = {
        "tier0.tv-bridge-audit-status.v1",
        "ORIGINAL_SYNTHETIC",
        "LOCAL_BRIDGE_AUDIT",
        "UNAVAILABLE_UNAUTHORIZED",
        "UNAVAILABLE_MISSING",
        "UNAVAILABLE_PATH_REFUSED",
        "UNAVAILABLE_INVALID",
        "UNAVAILABLE_UNREADABLE",
        "PACK_DIR",
        "MANIFEST_DIR",
        "RELEASE_DIGEST_UNAVAILABLE",
        "UNAVAILABLE",
        "PARTIAL",
        "AVAILABLE",
        "NO_RECEIPT_SOURCE",
        "PUBLICATION_ONLY",
        "INTAKE_ONLY",
        "RECEIPT_INVALID",
    }
    for text in strings(doc):  # A7 and A10: full matches, no control characters
        assert not any(ord(ch) < 32 or ord(ch) == 127 for ch in text), text
        assert (
            text in constants
            or re.fullmatch(_INSTANT_SPELLING, text)
            or re.fullmatch(r"[0-9a-f]{64}", text)
        ), text
    for field in _BRIDGE_TIME_FIELDS:  # A11: a real date of years 0001-9999, 00-23:59:59
        if doc[field] is not None:
            datetime.strptime(doc[field], "%Y-%m-%dT%H:%M:%S.%f+00:00")
    if doc["unavailable_reason"] == "UNAVAILABLE_INVALID":  # A8
        assert (doc["column_count"] is not None) == doc["tables_present"]["tv_staged_presets"]
    if not doc["ok"]:
        return
    assert doc["column_count"] >= 6  # A8
    total = doc["rows_total"]
    assert sum(doc["rows_by_status"].values()) == total  # A1
    assert sum(doc["rows_by_source"].values()) == total
    with_contract = total - doc["rows_without_contract"]  # A2
    assert sum(doc["rows_by_input_form"].values()) == with_contract
    assert sum(doc["contract_schema_versions"].values()) == with_contract
    assert doc["staged_at_utc_unusable"] <= total  # A3
    lo, hi = doc["staged_at_utc_min"], doc["staged_at_utc_max"]
    assert (lo is None) == (hi is None)
    if lo is not None:
        assert lo <= hi <= doc["observed_at_utc"]
    if total - doc["staged_at_utc_unusable"] == 1:  # A9
        assert lo == hi
    if not doc["tables_present"]["tv_staged_preset_contracts"]:  # A4
        assert doc["rows_without_contract"] == total
        assert doc["contracts_updated_at_utc_max"] is None
    if doc["contracts_updated_at_utc_max"] is not None:  # A5
        assert doc["contracts_updated_at_utc_max"] <= doc["observed_at_utc"]
        assert with_contract >= 1
    assert all(v <= total for v in doc["invariant_violations"].values())  # A6


def _folder_state(root: Path) -> dict[str, str]:
    """Every file and folder under `root` except the made production roots (`*.roots`)."""
    return {
        str(p.relative_to(root)): (_sha256(p) if p.is_file() else "dir")
        for p in sorted(root.rglob("*"))
        if not p.relative_to(root).parts[0].endswith(".roots")
    }


def _assert_no_planted(res: dict[str, Any], planted: tuple[str, ...]) -> None:
    wire = json.dumps(_without_clock(res))
    for text in planted:
        assert text not in wire, text


def test_readonly_bridge_audit_accept_01_synthetic_store(tmp_path: Path) -> None:
    root = tmp_path / "synthetic_root"
    _build_synthetic_bridge_store(_bridge_pack_store(root))
    before = _folder_state(tmp_path)
    clock_before = audit_status._utc_instant(datetime.now(UTC))
    res = _bridge_read(root)
    clock_after = audit_status._utc_instant(datetime.now(UTC))
    assert _folder_state(tmp_path) == before  # same store bytes, no new file anywhere
    assert clock_before <= res["observed_at_utc"] <= clock_after  # C28
    _assert_matches_expected(res, "accept-01")
    _assert_no_planted(res, BRIDGE_PLANTED)
    # An added contract row without a presets row leaves accept-01 unchanged (C12).
    import duckdb

    with duckdb.connect(str(_bridge_pack_store(root))) as conn:
        conn.execute(
            "INSERT INTO tv_staged_preset_contracts (alert_id, input_form, "
            "contract_schema_version, updated_at_utc) VALUES "
            "('00000000000000ff', 'tv_alert_v1', 'tier0.staged-preset-contract.v1', "
            "'2026-12-01T15:01:59+00:00')"
        )
    _assert_matches_expected(_bridge_read(root), "accept-01")


def test_readonly_bridge_audit_accept_04_edge_labels_instants_and_orphan_contract(
    tmp_path: Path,
) -> None:
    root = tmp_path / "synthetic_root"
    _build_synthetic_bridge_store(_bridge_pack_store(root), tsv=BRIDGE_EDGE_TSV_PATH)
    res = _bridge_read(root)  # real clock (C30)
    _assert_matches_expected(res, "accept-04")
    _assert_no_planted(res, BRIDGE_EDGE_PLANTED)
    stored = [cols[6] for cols in _tsv_sections(BRIDGE_EDGE_TSV_PATH)[0]]
    stored += [cols[3] for cols in _tsv_sections(BRIDGE_EDGE_TSV_PATH)[1]]
    wire = json.dumps(_without_clock(res))
    for text in stored:
        value = _tsv_value(text)
        if isinstance(value, str) and value not in {"", " "}:
            assert value not in wire, value


@pytest.mark.parametrize(
    ("text", "usable"),
    [
        ("2026-12-01T15:00:50Z", True),
        ("2026-12-01T15:00:59.5+00:00", True),
        ("2026-12-01T15:01:20+05:30", True),
        ("2026-12-01T10:01:00-05:00", True),
        ("2026-12-01T15:00:10.250000+00:00", True),
        ("2026-12-01 15:00:55+00:00", False),
        ("2026-12-01T15:00:57", False),
        ("2026-12-01T15:00:58.1234567+00:00", False),
        ("2026-12-01T24:00:00+00:00", False),
        ("2026-12-01T15:01:10+0000", False),
        ("2026-12-01T15:01:30+00:60", False),
        ("2026-12-01T15:01:30+24:00", False),
        ("2026-12-01t15:01:30+00:00", False),
        ("2026-12-01T15:01:30z", False),
        ("2026-12-01T15:01:30+00:00\n", False),
        (" 2026-12-01T15:01:30+00:00", False),
        ("2026-02-30T15:01:30+00:00", False),
        ("2026-12-01T15:60:00+00:00", False),
        ("2026-12-01T15:00:60+00:00", False),
        ("0000-12-01T15:00:00+00:00", False),
        ("0001-01-01T00:30:00+01:00", False),
        ("9999-12-31T23:30:00-01:00", False),
        ("２０２６-12-01T15:01:30+00:00", False),
        ("2026-12-01", False),
        ("2099-01-01T00:00:00+00:00", False),
        (None, False),
    ],
)
def test_readonly_bridge_audit_stored_instant_spelling_c18(text: Any, usable: bool) -> None:
    observed = datetime(2026, 12, 4, tzinfo=UTC)
    assert (audit_status._usable_instant(text, observed) is not None) is usable


# C41: the spellings of `validate_clar01.py` (SPELLINGS, 37) and of `validate_clar02.py` step 4.
_C41_SPELLINGS_CLAR01: tuple[tuple[Any, bool], ...] = (
    ("2026-12-01T15:00:10.250000+00:00", True),
    ("2026-12-01T15:00:40+00:00", True),
    ("2026-12-01T10:01:00-05:00", True),
    ("2026-12-01T15:00:50Z", True),
    ("2026-12-01T15:00:59.5+00:00", True),
    ("2026-12-01T15:01:20+05:30", True),
    ("2026-12-01T15:00:00-00:00", True),
    ("2026-02-28T23:59:59.999999+23:59", True),
    ("2024-02-29T00:00:00Z", True),
    ("2026-12-01", False),
    ("2026-12-01 15:00:55+00:00", False),
    ("2026-12-01T15:00:57", False),
    ("2026-12-01T15:00:58.1234567+00:00", False),
    ("2026-12-01T24:00:00+00:00", False),
    ("2026-12-01T15:01:10+0000", False),
    ("2026-12-01T15:01:30+00:60", False),
    ("2026-12-01T15:00:50+24:00", False),
    ("2026-12-01T15:00:60+00:00", False),
    ("2026-12-01T15:60:00+00:00", False),
    ("2026-02-30T15:00:00+00:00", False),
    ("2026-13-01T15:00:00+00:00", False),
    ("2026-12-01t15:00:50z", False),
    ("2026-12-01T15:00:50z", False),
    (" 2026-12-01T15:00:50Z", False),
    ("2026-12-01T15:00:50Z\n", False),
    ("2026-12-01T15:00:50Z ", False),
    ("20261201T150050Z", False),
    ("2026-12-01T15:00:50,5Z", False),
    ("2026-12-01T15:00:50.Z", False),
    ("0001-01-01T00:30:00+01:00", False),
    ("9999-12-31T23:30:00-01:00", False),
    ("0000-01-01T00:00:00Z", False),
    ("2099-01-01T00:00:00+00:00", False),
    ("２０２６-12-01T15:00:50Z", False),
    ("not a time", False),
    ("", False),
    (None, False),
)
_C41_SPELLINGS_CLAR02: tuple[tuple[str, bool], ...] = (
    ("0000-12-31T23:59:59-00:01", False),
    ("0000-12-31T00:01:00-23:59", False),
    ("0001-01-01T00:00:00Z", True),
    ("0001-01-01T00:00:00+00:01", False),
    ("9999-12-31T23:59:59.999999Z", True),
    ("2026-12-01T15:00Z", False),
    ("2026-12-01T15:00+00:00", False),
    ("2026-12-01T15:00:50+00", False),
    ("2026-12-01T15:00:50-05", False),
    ("2026-W49-2T15:00:50+00:00", False),
)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("staged_at_utc_min", "2026-19-01T15:00:00.000000+00:00"),  # month 19
        ("staged_at_utc_min", "2026-12-01T29:00:00.000000+00:00"),  # hour 29
        ("contracts_updated_at_utc_max", "2026-12-01T15:00:61.000000+00:00"),  # second 61
        ("staged_at_utc_min", "0000-12-01T15:00:00.000000+00:00"),  # year 0000
        ("staged_at_utc_max", "2025-02-29T15:00:00.000000+00:00"),  # no leap year
        ("observed_at_utc", "2026-11-31T15:00:00.000000+00:00"),  # 31 November
    ],
)
def test_readonly_bridge_audit_rule_a11_reports_what_a10_lets_through(
    field: str, value: str
) -> None:
    """A11 / Sentinel 564 F4: a time that matches the A10 spelling but is no real instant."""
    doc = _bridge_expected("accept-01")
    _assert_bridge_schema_and_rules(doc)
    doc[field] = value
    assert re.fullmatch(_INSTANT_SPELLING, value)  # A10 alone would accept it
    with pytest.raises(ValueError):
        _assert_bridge_schema_and_rules(doc)


def test_readonly_bridge_audit_c41_one_decider_spellings_instant_and_exact_bounds() -> None:
    """C41 / Sentinel 564 F4: the one function deciding both stored times, called directly on
    all 37 + 10 spellings, the returned UTC instant, and the bound to the microsecond twice."""
    usable = audit_status._usable_instant
    assert len(_C41_SPELLINGS_CLAR01) == 37 and len(_C41_SPELLINGS_CLAR02) == 10
    far = datetime(2098, 12, 31, tzinfo=UTC)
    last = datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)
    for text, want in _C41_SPELLINGS_CLAR01:
        assert (usable(text, far) is not None) is want, text
    for text, want in _C41_SPELLINGS_CLAR02:
        assert (usable(text, last) is not None) is want, text
    returned = usable("2026-12-01T15:00:59.5+00:00", far)
    assert returned is not None
    assert audit_status._utc_instant(returned) == "2026-12-01T15:00:59.500000+00:00"
    at = datetime(2026, 12, 1, 15, 0, 40, tzinfo=UTC)
    micro = timedelta(microseconds=1)
    assert usable("2026-12-01T15:00:40+00:00", at) == at
    assert usable("2026-12-01T15:00:40+00:00", at - micro) is None
    assert usable("2026-12-01T15:00:40.000001+00:00", at + micro) == at + micro
    assert usable("2026-12-01T15:00:40.000001+00:00", at) is None


def test_readonly_bridge_audit_missing_and_pack_folder_without_store(tmp_path: Path) -> None:
    root = tmp_path / "synthetic_root"
    (root / "manifests" / "tv_sota_pack").mkdir(parents=True)
    before = _folder_state(tmp_path)
    _assert_matches_expected(_bridge_read(root), "reject-01")
    assert _folder_state(tmp_path) == before and not _bridge_pack_store(root).exists()
    # A folder at the store path is no store (C8).
    _bridge_pack_store(root).mkdir()
    _assert_matches_expected(_bridge_read(root), "reject-01")
    _bridge_pack_store(root).rmdir()
    # C8 / reject-08: the pack folder without a store while manifests holds one.
    _build_synthetic_bridge_store(root / "manifests" / "tv_half_auto_audit.duckdb")
    before = _folder_state(tmp_path)
    _assert_matches_expected(_bridge_read(root), "reject-08")
    assert _folder_state(tmp_path) == before


def test_readonly_bridge_audit_release_identity_is_the_engine_digest_c37_part_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C37 (1): the module lies under the engine's running code root, and the projection's
    identity is the engine verifier's digest, compared unconditionally (Sentinel 564 F1, F2)."""
    from tier0_sota.live import ranking_contract, stage_manifest

    root = stage_manifest.resolve_running_code_root()
    module = Path(audit_status.__file__).resolve()
    assert module.is_relative_to((root / "src").resolve())  # a checkout: <root>/src/tier0_sota
    assert audit_status.serving_code_root() == root
    digest, failure = ranking_contract.verify_release_code_digest()
    assert failure is None and digest is not None and len(digest) == 64
    served = audit_status.read_release_identity()
    assert served == audit_status.ReleaseIdentity(digest, None)
    projection = audit_status.TvBridgeAuditProjection(
        audit_status.synthetic_bridge_audit_source(tmp_path / "syn"),
        production_roots=lambda: _provided_roots(tmp_path / "syn"),
    )
    res = projection()
    assert (res["release_identity"], res["release_identity_reason"]) == (digest, None)
    unavailable = audit_status.ReleaseIdentity(None, "RELEASE_DIGEST_UNAVAILABLE")
    with monkeypatch.context() as patch:  # mismatched: a module outside the digest's root
        patch.setattr(audit_status, "__file__", str(tmp_path / "elsewhere" / "audit_status.py"))
        assert audit_status.read_release_identity() == unavailable
    with monkeypatch.context() as patch:  # missing: the engine verifier's own refusal
        patch.setattr(
            ranking_contract,
            "verify_release_code_digest",
            lambda: (None, "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"),
        )
        assert audit_status.read_release_identity() == unavailable
        refused = audit_status.TvBridgeAuditProjection(
            audit_status.synthetic_bridge_audit_source(tmp_path / "syn"),
            production_roots=lambda: _provided_roots(tmp_path / "syn"),
        )
        _assert_matches_expected(refused(), "reject-07")  # the build still succeeds
    with monkeypatch.context() as patch:  # a first element that is no digest
        patch.setattr(
            ranking_contract, "verify_release_code_digest", lambda: ("NOT-A-DIGEST", None)
        )
        assert audit_status.read_release_identity() == unavailable


# One independent process of C37 (2)-(4): `-B -I`, the tree under test first on the import path.
_C37_PROBE = """
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import tier0_sota.live
from tier0_sota.live import ranking_contract, stage_manifest
from tier0_sota.tv import audit_status
work = Path(sys.argv[2])
roots = tuple(work / name for name in ("engine", "builtin", "bridge"))
projection = audit_status.TvBridgeAuditProjection(
    audit_status.synthetic_bridge_audit_source(work / "syn"), production_roots=lambda: roots
)
doc = projection()
try:
    root = str(stage_manifest.resolve_running_code_root())
except Exception as exc:
    root = type(exc).__name__
print(json.dumps({
    "audit_status": str(Path(audit_status.__file__).resolve()),
    "stage_manifest": str(Path(stage_manifest.__file__).resolve()),
    "root": root,
    "engine": list(ranking_contract.verify_release_code_digest()),
    "projection": [doc["release_identity"], doc["release_identity_reason"]],
}))
"""


def _c37_process(import_root: Path, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-B", "-I", "-c", _C37_PROBE, str(import_root), str(work)],
        cwd=str(work),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _copy_src(destination: Path, *, layout: str) -> Path:
    """A copy of this tree's `tier0_sota` as real folders and regular files, no `__pycache__`.

    `checkout`: `<destination>/src/tier0_sota` (an editable-style code root, no pyproject or
    `.git` needed). `installed`: `<destination>/site/tier0_sota`, a wheel-style package folder.
    Returns the folder to put first on the import path. Never touches the imported tree.
    """
    import shutil

    parent = destination / ("src" if layout == "checkout" else "site")
    shutil.copytree(
        REPO_ROOT / "src" / "tier0_sota",
        parent / "tier0_sota",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return parent


def _assert_c37_positive(out: dict[str, Any], import_root: Path, code_root: Path) -> str:
    assert Path(out["audit_status"]).is_relative_to(import_root.resolve()), out
    assert Path(out["stage_manifest"]).is_relative_to(import_root.resolve()), out
    assert out["root"] == str(code_root.resolve()), out
    digest, failure = out["engine"]
    assert failure is None and re.fullmatch(r"[0-9a-f]{64}", digest), out
    assert out["projection"] == [digest, None], out
    return digest


def test_readonly_bridge_audit_release_identity_independent_processes_c37_parts_2_to_4(
    tmp_path: Path,
) -> None:
    """C37 (2)-(4) in fresh `-B -I` processes on copies, compared across the stage manifest's
    root, the engine verifier and the TV audit projection, for an editable-style checkout and a
    wheel-style installed package; the changed module is a separate copy from the unchanged one,
    and a genuinely unverifiable installed package fails closed while the server still builds."""
    unchanged = _copy_src(tmp_path / "unchanged", layout="checkout")
    d1 = _assert_c37_positive(  # (2)
        _c37_process(unchanged, tmp_path / "run-unchanged-1"), unchanged, tmp_path / "unchanged"
    )
    again = _c37_process(unchanged, tmp_path / "run-unchanged-2")  # (3)
    assert _assert_c37_positive(again, unchanged, tmp_path / "unchanged") == d1

    changed = _copy_src(tmp_path / "changed", layout="checkout")  # (4), its own copy
    module = changed / "tier0_sota" / "tv" / "audit_status.py"
    module.write_bytes(module.read_bytes() + b"# one synthetic comment byte change\n")
    d2 = _assert_c37_positive(
        _c37_process(changed, tmp_path / "run-changed"), changed, tmp_path / "changed"
    )
    assert d2 != d1
    after = _c37_process(unchanged, tmp_path / "run-unchanged-3")  # still unchanged
    assert _assert_c37_positive(after, unchanged, tmp_path / "unchanged") == d1

    installed = _copy_src(tmp_path / "wheel", layout="installed")  # non-editable layout
    out = _c37_process(installed, tmp_path / "run-installed")
    assert _assert_c37_positive(out, installed, installed / "tier0_sota") == d1

    broken = _copy_src(tmp_path / "unverifiable", layout="installed")
    (broken / "tier0_sota" / "made_up_link.py").symlink_to(broken / "tier0_sota" / "__init__.py")
    out = _c37_process(broken, tmp_path / "run-unverifiable")
    assert out["engine"] == [None, "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"], out
    assert out["projection"] == [None, "RELEASE_DIGEST_UNAVAILABLE"], out
    imported = REPO_ROOT / "src" / "tier0_sota" / "tv" / "audit_status.py"
    pristine = unchanged / "tier0_sota" / "tv" / "audit_status.py"
    assert imported.read_bytes() == pristine.read_bytes()  # the imported tree never changed


def test_readonly_bridge_audit_unauthorized_classes_examine_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C3 and C29: production answers UNAUTHORIZED whatever the store path holds, before any
    store access or presence probe; C2 and reject-09: a synthetic root that is, holds or lies
    in the production root likewise."""
    production = tmp_path / "production_root"
    store = _bridge_pack_store(production)

    def tripwire(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the store or its folder was examined")

    for state in ("nothing", "valid", "damaged"):
        if state == "valid":
            _build_synthetic_bridge_store(store)
        elif state == "damaged":
            store.write_bytes(b"made up, not a database")
        with monkeypatch.context() as patch:
            for name in ("_open_store", "_locate_synthetic_store", "_probe", "_contained_probe"):
                patch.setattr(audit_status, name, tripwire)
            res = audit_status.project_tv_bridge_audit_status(
                audit_status.production_bridge_audit_source(),
                SYNTHETIC_RELEASE,
                production_roots=lambda: (production, production, production),
            )
            _assert_matches_expected(res, "reject-02")
            for synthetic in (production, production / "nested", tmp_path):
                res = _bridge_read(synthetic, production_root=production)
                _assert_matches_expected(res, "reject-09")
    assert audit_status.production_bridge_audit_source().source_class == "LOCAL_BRIDGE_AUDIT"
    assert not hasattr(audit_status, "_LOCAL_BRIDGE_AUDIT_ACTIVATED")  # C3: no switch in v1
    # Through the registered entry, the production root is the engine's data root (C4).
    monkeypatch.setenv("TIER0_DATA_ROOT", str(production))
    assert mcp_srv._resolve_data_root() == production


def test_readonly_bridge_audit_legacy_empty_and_invalid_stores(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy"
    _build_synthetic_bridge_store(
        legacy / "manifests" / "tv_half_auto_audit.duckdb", contracts=False
    )
    _assert_matches_expected(_bridge_read(legacy), "accept-02")

    empty = tmp_path / "empty"
    _build_synthetic_bridge_store(_bridge_pack_store(empty), rows=False)
    _assert_matches_expected(_bridge_read(empty), "accept-03")

    import duckdb

    no_tables = tmp_path / "no_tables"
    _bridge_pack_store(no_tables).parent.mkdir(parents=True)
    duckdb.connect(str(_bridge_pack_store(no_tables))).close()
    _assert_matches_expected(_bridge_read(no_tables), "reject-03")

    short = tmp_path / "short"
    _build_synthetic_bridge_store(_bridge_pack_store(short), contracts=False, full_columns=False)
    _assert_matches_expected(_bridge_read(short), "reject-04")

    # C14 [added]: a view named like the table counts as absent; a needed column of another
    # type is invalid in either table.
    view = tmp_path / "view"
    _bridge_pack_store(view).parent.mkdir(parents=True)
    with duckdb.connect(str(_bridge_pack_store(view))) as conn:
        conn.execute("CREATE TABLE real_rows (alert_id VARCHAR)")
        conn.execute("CREATE VIEW tv_staged_presets AS SELECT * FROM real_rows")
    res = _bridge_read(view)
    assert res["unavailable_reason"] == "UNAVAILABLE_INVALID"
    assert res["tables_present"]["tv_staged_presets"] is False
    _assert_bridge_schema_and_rules(res)
    for table, column, kind in (
        ("tv_staged_presets", "qty", "VARCHAR"),
        ("tv_staged_preset_contracts", "updated_at_utc", "TIMESTAMP"),
    ):
        typed = tmp_path / f"typed_{column}"
        _build_synthetic_bridge_store(_bridge_pack_store(typed), rows=False)
        with duckdb.connect(str(_bridge_pack_store(typed))) as conn:
            conn.execute(f"ALTER TABLE {table} ALTER {column} TYPE {kind}")
        res = _bridge_read(typed)
        assert res["unavailable_reason"] == "UNAVAILABLE_INVALID", column
        assert res["tables_present"] == {
            "tv_staged_presets": True,
            "tv_staged_preset_contracts": True,
        }
        _assert_bridge_schema_and_rules(res)


def test_readonly_bridge_audit_unreadable_held_and_damaged_stores(tmp_path: Path) -> None:
    damaged = tmp_path / "damaged"
    _bridge_pack_store(damaged).parent.mkdir(parents=True)
    _bridge_pack_store(damaged).write_bytes(b"not a duckdb database, made up bytes")
    _assert_matches_expected(_bridge_read(damaged), "reject-05")

    held = tmp_path / "held"
    _build_synthetic_bridge_store(_bridge_pack_store(held))
    holder = subprocess.Popen(  # noqa: S603 (another process holds the store for writing)
        [
            sys.executable,
            "-c",
            "import duckdb, sys, time\n"
            "c = duckdb.connect(sys.argv[1])\n"
            "c.execute('BEGIN TRANSACTION')\n"
            "print('held', flush=True)\n"
            "time.sleep(120)\n",
            str(_bridge_pack_store(held)),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        import time

        started = time.monotonic()
        res = _bridge_read(held)
        assert time.monotonic() - started < 10  # the call's own lock budget (C17)
        _assert_matches_expected(res, "reject-05")
    finally:
        holder.kill()
        holder.wait(timeout=30)


def test_readonly_bridge_audit_path_refused_and_contained_probes(tmp_path: Path) -> None:
    outside = tmp_path / "outside" / "tv_sota_pack"
    _build_synthetic_bridge_store(outside / "tv_half_auto_audit.duckdb")
    linked = tmp_path / "linked"
    (linked / "manifests").mkdir(parents=True)
    (linked / "manifests" / "tv_sota_pack").symlink_to(outside, target_is_directory=True)
    _assert_matches_expected(_bridge_read(linked), "reject-06")
    # Containment before existence: an empty pack folder outside the root is refused too.
    empty_outside = tmp_path / "empty_outside"
    empty_outside.mkdir()
    linked_empty = tmp_path / "linked_empty"
    (linked_empty / "manifests").mkdir(parents=True)
    (linked_empty / "manifests" / "tv_sota_pack").symlink_to(empty_outside)
    _assert_matches_expected(_bridge_read(linked_empty), "reject-06")
    # C7 [added]: probes count only contained regular files; the second store differs.
    root = tmp_path / "probes"
    _build_synthetic_bridge_store(_bridge_pack_store(root))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "tv_half_auto_audit.duckdb").write_bytes(b"made up")
    (elsewhere / "tv_staged_presets.parquet").write_bytes(b"made up")
    (root / "manifests" / "tv_half_auto_audit.duckdb").symlink_to(
        elsewhere / "tv_half_auto_audit.duckdb"
    )
    (root / "manifests" / "tv_sota_pack" / "tv_staged_presets.parquet").symlink_to(
        elsewhere / "tv_staged_presets.parquet"
    )
    res = _bridge_read(root)
    assert res["ok"] is True
    assert (res["second_store_present"], res["parquet_snapshot_present"]) == (False, False)
    (root / "manifests" / "tv_half_auto_audit.duckdb").unlink()
    (root / "manifests" / "tv_half_auto_audit.duckdb").symlink_to(_bridge_pack_store(root))
    assert _bridge_read(root)["second_store_present"] is False  # the same file
    (root / "manifests" / "tv_sota_pack" / "tv_staged_presets.parquet").unlink()
    (root / "manifests" / "tv_sota_pack" / "tv_staged_presets.parquet").write_bytes(b"x")
    assert _bridge_read(root)["parquet_snapshot_present"] is True


def test_readonly_bridge_audit_future_instants_against_an_early_clock(tmp_path: Path) -> None:
    root = tmp_path / "synthetic_root"
    _build_synthetic_bridge_store(_bridge_pack_store(root))
    res = _bridge_read(root, now_utc=datetime(2026, 12, 1, 15, 0, 30, tzinfo=UTC))
    # Only row a1 is usable before 15:00:30; a3's -05:00 offset converts to 15:01:00 UTC.
    assert res["staged_at_utc_min"] == res["staged_at_utc_max"]
    assert res["staged_at_utc_min"] == "2026-12-01T15:00:10.250000+00:00"
    assert res["staged_at_utc_unusable"] == 5
    assert res["contracts_updated_at_utc_max"] == "2026-12-01T15:00:10.300000+00:00"
    _assert_bridge_schema_and_rules(res)


# --- Clarifications 02 (509/e9112): ids, the three-root gate and containment ------------------

BRIDGE_EDGE2_TSV_PATH = READONLY_FIXTURES / "SYNTHETIC-STORE-EDGE-2.tsv"
BRIDGE_EDGE2_PLANTED = (
    *(f"FQZ{c}" for c in "ABCDEFGHJK"),
    *(f"00000000000000e{i}" for i in range(10)),
    "00000000000000f1",
    "00000000000000f2",
    "00000000000000f3",
    "tv_bridge ",
    "ACTIVE_STAGED ",
    "Minimal",
    " minimal",
    "tv_alert_v1 ",
    "TIER0.STAGED-PRESET-CONTRACT.V1",
    "tier0.staged-preset-contract.v1 ",
)
_V1_A1 = "00000000000000a1"
_V1_A2 = "00000000000000a2"
# Each table is re-created from its keyed form without the key (CTAS keeps no constraint).
_DROP_KEY = {
    "tv_staged_presets": (
        "CREATE TABLE _no_key AS SELECT * FROM tv_staged_presets",
        "DROP TABLE tv_staged_presets",
        "ALTER TABLE _no_key RENAME TO tv_staged_presets",
    ),
    "tv_staged_preset_contracts": (
        "CREATE TABLE _no_key AS SELECT * FROM tv_staged_preset_contracts",
        "DROP TABLE tv_staged_preset_contracts",
        "ALTER TABLE _no_key RENAME TO tv_staged_preset_contracts",
    ),
}
# The same, with `alert_id` (and the presets `status`) declared COLLATE NOCASE (C35).
_DROP_KEY_NOCASE = {
    "tv_staged_presets": (
        "CREATE TABLE _no_key AS SELECT * REPLACE (alert_id COLLATE NOCASE AS alert_id, "
        "status COLLATE NOCASE AS status) FROM tv_staged_presets",
        "DROP TABLE tv_staged_presets",
        "ALTER TABLE _no_key RENAME TO tv_staged_presets",
    ),
    "tv_staged_preset_contracts": (
        "CREATE TABLE _no_key AS SELECT * REPLACE (alert_id COLLATE NOCASE AS alert_id) "
        "FROM tv_staged_preset_contracts",
        "DROP TABLE tv_staged_preset_contracts",
        "ALTER TABLE _no_key RENAME TO tv_staged_preset_contracts",
    ),
}
_COPY_PRESET = "INSERT INTO tv_staged_presets SELECT * FROM tv_staged_presets WHERE alert_id = ?"
_COPY_PRESET_AS = (
    "INSERT INTO tv_staged_presets SELECT * REPLACE (?::VARCHAR AS alert_id) "
    "FROM tv_staged_presets WHERE alert_id = ?"
)
_COPY_CONTRACT = (
    "INSERT INTO tv_staged_preset_contracts SELECT * FROM tv_staged_preset_contracts "
    "WHERE alert_id = ?"
)
_COPY_CONTRACT_AS = (
    "INSERT INTO tv_staged_preset_contracts SELECT * REPLACE (?::VARCHAR AS alert_id) "
    "FROM tv_staged_preset_contracts WHERE alert_id = ?"
)
_ADD_CONTRACT = (
    "INSERT INTO tv_staged_preset_contracts (alert_id, input_form, contract_schema_version, "
    "updated_at_utc) VALUES (?, 'tv_alert_v1', 'tier0.staged-preset-contract.v1', ?)"
)
# Section 4 of Clarifications 02: which tables lose their key, then the rows each form adds.
_ID_FORMS: dict[str, tuple[tuple[str, ...], tuple[tuple[str, list[Any]], ...]]] = {
    "F1": (("tv_staged_preset_contracts",), ((_COPY_CONTRACT, [_V1_A2]),)),
    "F2": (
        ("tv_staged_preset_contracts",),
        (
            (_COPY_CONTRACT_AS, ["00000000000000fe", _V1_A1]),
            (_COPY_CONTRACT_AS, ["00000000000000fe", _V1_A1]),
        ),
    ),
    "F3": (("tv_staged_preset_contracts",), ((_COPY_CONTRACT_AS, [None, _V1_A1]),)),
    "F4": (("tv_staged_presets",), ((_COPY_PRESET, [_V1_A1]),)),
    "F5": (("tv_staged_presets",), ((_COPY_PRESET_AS, [None, _V1_A1]),)),
    "F6": (("tv_staged_presets", "tv_staged_preset_contracts"), ()),
    "F7": (
        ("tv_staged_presets", "tv_staged_preset_contracts"),
        (
            (_COPY_PRESET_AS, ["00000000000000A1", _V1_A1]),
            (_ADD_CONTRACT, ["00000000000000A2", "2026-12-01T15:00:20+00:00"]),
        ),
    ),
}
_ID_FORM_EXPECTED = {
    "F1": "reject-11",
    "F2": "reject-11",
    "F3": "reject-11",
    "F4": "reject-12",
    "F5": "reject-12",
    "F6": "accept-01",
    "F7": "accept-01",
}


def _build_id_form_store(store: Path, form: str, *, nocase: bool = False) -> None:
    """A store of Clarifications 02 section 4, F1-F7, from v1's TSV (C34, C35, C39)."""
    import duckdb

    keyless, additions = _ID_FORMS[form]
    _build_synthetic_bridge_store(store, contracts=form not in ("F4", "F5"))
    with duckdb.connect(str(store)) as conn:
        for table in keyless:
            for statement in (_DROP_KEY_NOCASE if nocase else _DROP_KEY)[table]:
                conn.execute(statement)
        for statement, params in additions:
            conn.execute(statement, params)


def _f7_expected() -> dict[str, Any]:
    doc = _bridge_expected("accept-01")
    doc["rows_total"] = 7
    doc["rows_by_status"] = {**doc["rows_by_status"], "ACTIVE_STAGED": 3}
    doc["rows_by_source"] = {**doc["rows_by_source"], "tv_bridge": 2}
    doc["rows_without_contract"] = 3
    return doc


@pytest.mark.parametrize("form", sorted(_ID_FORMS))
def test_readonly_bridge_audit_c34_id_check_on_hand_made_tables(tmp_path: Path, form: str) -> None:
    """C34: a repeated or null alert_id in either table is UNAVAILABLE_INVALID; F6 and F7
    (exact-text ids that differ only in case, C35) read like v1's store."""
    root = tmp_path / "synthetic_root"
    _build_id_form_store(_bridge_pack_store(root), form)
    before = _folder_state(tmp_path)
    res = _bridge_read(root)
    assert _folder_state(tmp_path) == before
    if form == "F7":
        assert _without_clock(res) == _without_clock(_f7_expected())
        _assert_bridge_schema_and_rules(res)
    else:
        _assert_matches_expected(res, _ID_FORM_EXPECTED[form])
    _assert_no_planted(res, (*BRIDGE_PLANTED, "00000000000000A1", "00000000000000A2"))


def test_readonly_bridge_audit_c35_collated_columns_do_not_merge_spellings(tmp_path: Path) -> None:
    """C35 on the pinned DuckDB, where COLLATE NOCASE merges `=`, DISTINCT and joins: a status
    stored as `active_staged` counts under other, and two ids differing only in case are two."""
    import duckdb

    root = tmp_path / "nocase_ids"
    store = _bridge_pack_store(root)
    _build_id_form_store(store, "F7", nocase=True)
    with duckdb.connect(str(store)) as conn:  # the library does merge them (the C35 premise)
        merged = conn.execute("SELECT count(DISTINCT alert_id) FROM tv_staged_presets").fetchone()
        assert merged == (6,)
    _assert_matches_expected_doc(_bridge_read(root), _f7_expected())

    status_root = tmp_path / "nocase_status"
    store = _bridge_pack_store(status_root)
    _build_id_form_store(store, "F6", nocase=True)
    with duckdb.connect(str(store)) as conn:
        conn.execute(
            "UPDATE tv_staged_presets SET status = 'active_staged' WHERE alert_id = ?", [_V1_A1]
        )
        assert conn.execute(
            "SELECT count(*) FROM tv_staged_presets WHERE status = 'ACTIVE_STAGED'"
        ).fetchone() == (2,)
    res = _bridge_read(status_root)
    expected = _bridge_expected("accept-01")
    statuses = dict(expected["rows_by_status"])
    statuses["ACTIVE_STAGED"] -= 1
    statuses["other"] += 1
    _assert_matches_expected_doc(res, expected | {"rows_by_status": statuses})


def _assert_matches_expected_doc(res: dict[str, Any], expected: dict[str, Any]) -> None:
    assert _without_clock(res) == _without_clock(expected)
    _assert_bridge_schema_and_rules(res)


def test_readonly_bridge_audit_accept_05_edge_2_store(tmp_path: Path) -> None:
    root = tmp_path / "synthetic_root"
    _build_synthetic_bridge_store(_bridge_pack_store(root), tsv=BRIDGE_EDGE2_TSV_PATH)
    before = _folder_state(tmp_path)
    res = _bridge_read(root, now_utc=datetime(2026, 12, 1, 15, 2, tzinfo=UTC))
    assert _folder_state(tmp_path) == before
    _assert_matches_expected(res, "accept-05")
    _assert_no_planted(res, BRIDGE_EDGE2_PLANTED)
    assert res == _without_clock(res) | {
        "observed_at_utc": "2026-12-01T15:02:00.000000+00:00",
        "release_identity": SYNTHETIC_RELEASE.digest,
        "release_identity_reason": None,
    }


class _Tripped(BaseException):
    """Raised by a tripwire: a BaseException, so the call's `except Exception` (C33) cannot
    turn it into a refusal."""


class _ProbeSpy:
    """Instruments the probes and the open below the gate (C29, C40)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.probed: list[Path] = []
        self.opened: list[Path] = []
        real_probe = audit_status._probe

        def probe(path: Path) -> Any:
            self.probed.append(Path(path))
            return real_probe(path)

        def open_store(path: Path) -> Any:
            self.opened.append(Path(path))
            raise _Tripped("the store was opened")

        monkeypatch.setattr(audit_status, "_probe", probe)
        monkeypatch.setattr(audit_status, "_open_store", open_store)


def _gate_tripwire(monkeypatch: pytest.MonkeyPatch) -> None:
    def tripwire(*_args: Any, **_kwargs: Any) -> Any:
        raise _Tripped("work below the gate ran")

    for name in ("_locate_synthetic_store", "_probe", "_contained_probe", "_open_store"):
        monkeypatch.setattr(audit_status, name, tripwire)


def _unsearchable(folder: Path) -> None:
    import os

    assert os.geteuid() != 0, "run as a user that file modes bind (C39)"
    folder.chmod(0)


def test_readonly_bridge_audit_c31_gate_forms_of_reject_09(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C31: the eleven further forms of reject-09; nothing below the gate runs (C40)."""
    _gate_tripwire(monkeypatch)
    syn = tmp_path / "syn"
    _build_synthetic_bridge_store(_bridge_pack_store(syn))
    made = _provided_roots(syn)

    def refused(root: Any, roots: Any) -> None:
        _assert_matches_expected(_bridge_projection(root, roots=roots)(), "reject-09")

    link = tmp_path / "link_to_syn"
    link.symlink_to(syn, target_is_directory=True)
    refused(syn, (link, *made[1:]))  # (1) root (a) is a link to the synthetic root
    monkeypatch.chdir(tmp_path)
    refused(syn, (Path("syn"), *made[1:]))  # (2) root (a) is the bare relative name
    holder_b = tmp_path / "builtin_holder"
    inside_b = holder_b / "syn"
    _build_synthetic_bridge_store(_bridge_pack_store(inside_b))
    refused(inside_b, (made[0], holder_b, made[2]))  # (3) inside root (b) only
    refused(inside_b, (made[0], made[1], holder_b))  # (4) inside root (c) only
    (syn / "elsewhere").mkdir()
    refused(syn, (syn / "elsewhere", *made[1:]))  # (5) root (a) inside, outside manifests
    refused(syn, (syn / "not_there", *made[1:]))  # (5) ... as a name that does not exist
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "to_syn").symlink_to(syn, target_is_directory=True)
    _unsearchable(locked)
    try:
        refused(syn, (locked / "to_syn", *made[1:]))  # (6) a link in an unsearchable folder
    finally:
        locked.chmod(0o700)
    refused(syn, (str(made[0]) + "\0x", *made[1:]))  # (7) NUL in root (a)
    refused(str(syn) + "\0x", made)  # (7) NUL in the synthetic root
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    refused(syn, (loop, *made[1:]))  # (8) root (a) is a link to itself
    refused(Path("syn"), made)  # (9) a relative synthetic root
    refused(syn, (None, *made[1:]))  # (10) the provider returns None for a root
    refused(tmp_path / "nothere" / ".." / "loop", made)  # (11) through a missing name

    def raising() -> tuple[Path, ...]:
        raise RuntimeError("provider failure")

    refused(syn, raising)  # a provider that raises is a root that cannot be read
    # By identity (C31 (4)): on a drive that ignores letter case one folder has two spellings.
    upper = tmp_path / "SYN"
    if upper.exists():
        refused(syn, (upper, *made[1:]))
        refused(syn, (upper / "manifests" / "deeper", *made[1:]))
    # A disjoint root still passes the gate (the tripwire then fires below it).
    with pytest.raises(_Tripped, match="below the gate"):
        _bridge_projection(syn, roots=made)()


def _symlink(path: Path, target: Path | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    return path


def test_readonly_bridge_audit_c32_manifests_strictly_inside_before_any_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reject-10: a `manifests` link into root (a)'s manifests, which holds a store built from
    the synthetic TSV, is refused before the first probe; no open, no probe at all."""
    syn = tmp_path / "syn"
    syn.mkdir()
    engine = tmp_path / "engine_root"
    _build_synthetic_bridge_store(_bridge_pack_store(engine))
    _symlink(syn / "manifests", engine / "manifests")
    spy = _ProbeSpy(monkeypatch)
    roots = _provided_roots(syn, engine)
    before = _folder_state(tmp_path)
    _assert_matches_expected(_bridge_read(syn, roots=roots), "reject-10")
    assert (spy.probed, spy.opened) == ([], [])
    assert _folder_state(tmp_path) == before


def test_readonly_bridge_audit_c32_refused_like_reject_06(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Section 4, "Refused like reject-06": each layout on its own; no open, and no probe at or
    below a folder or file outside the allowed folder (C40)."""
    engine = tmp_path / "engine_root"
    _build_synthetic_bridge_store(_bridge_pack_store(engine))
    outside_empty = tmp_path / "outside_empty"
    outside_empty.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "store.duckdb").write_bytes(b"made up")

    def pack_into_engine(syn: Path) -> None:
        _symlink(syn / "manifests" / "tv_sota_pack", engine / "manifests")

    def pack_to_empty(syn: Path) -> None:
        _symlink(syn / "manifests" / "tv_sota_pack", outside_empty)

    def pack_to_nothing_with_store(syn: Path) -> None:
        _build_synthetic_bridge_store(syn / "manifests" / "tv_half_auto_audit.duckdb")
        _symlink(syn / "manifests" / "tv_sota_pack", tmp_path / "nothing_here")

    def manifests_to_root(syn: Path) -> None:
        syn.mkdir()
        _symlink(syn / "manifests", syn)

    def manifests_to_itself(syn: Path) -> None:
        syn.mkdir()
        _symlink(syn / "manifests", syn / "manifests")

    def hard_link_store(syn: Path) -> None:
        _bridge_pack_store(syn).parent.mkdir(parents=True)
        _bridge_pack_store(syn).hardlink_to(elsewhere / "store.duckdb")

    def snapshot_to_itself(syn: Path) -> None:
        _build_synthetic_bridge_store(_bridge_pack_store(syn))
        loop = syn / "manifests" / "tv_sota_pack" / "tv_staged_presets.parquet"
        _symlink(loop, loop)

    def other_store_to_itself(syn: Path) -> None:
        _build_synthetic_bridge_store(_bridge_pack_store(syn))
        loop = syn / "manifests" / "tv_half_auto_audit.duckdb"
        _symlink(loop, loop)

    layouts = (
        pack_into_engine,
        pack_to_empty,
        pack_to_nothing_with_store,
        manifests_to_root,
        manifests_to_itself,
        hard_link_store,
        snapshot_to_itself,
        other_store_to_itself,
    )
    outside = (engine.resolve(), outside_empty.resolve(), elsewhere.resolve())
    for layout in layouts:
        syn = tmp_path / layout.__name__
        layout(syn)
        with monkeypatch.context() as patch:
            spy = _ProbeSpy(patch)
            res = _bridge_read(syn, roots=_provided_roots(syn, engine))
        _assert_matches_expected(res, "reject-06")
        assert spy.opened == [], layout.__name__
        for probed in spy.probed:
            assert not any(probed.is_relative_to(o) for o in outside), (layout.__name__, probed)
    # The `manifests` folder cannot be searched, under the pinned Python (C33).
    syn = tmp_path / "unsearchable"
    _build_synthetic_bridge_store(_bridge_pack_store(syn))
    _unsearchable(syn / "manifests")
    try:
        _assert_matches_expected(_bridge_read(syn), "reject-06")
    finally:
        (syn / "manifests").chmod(0o700)


def test_readonly_bridge_audit_c32_missing_like_reject_01(tmp_path: Path) -> None:
    """Section 4, "Missing like reject-01": a path that does not exist is never probed, so a
    link through a missing name and `..` is absence, not a read."""
    cases: dict[str, Path] = {}

    syn = tmp_path / "folder_at_store_path"
    _bridge_pack_store(syn).mkdir(parents=True)
    cases["folder at the store path"] = syn

    syn = tmp_path / "no_manifests"
    syn.mkdir()
    cases["no manifests folder"] = syn

    syn = tmp_path / "file_as_manifests"
    syn.mkdir()
    (syn / "manifests").write_bytes(b"made up")
    cases["a regular file as manifests"] = syn

    syn = tmp_path / "manifests_via_missing"
    _build_synthetic_bridge_store(syn / "real" / "tv_sota_pack" / "tv_half_auto_audit.duckdb")
    _symlink(syn / "manifests", "nothere/../real")
    cases["manifests -> nothere/../real"] = syn

    holder = tmp_path / "root_holder"
    _build_synthetic_bridge_store(_bridge_pack_store(holder / "root"))
    cases["root named through nothere/.."] = holder / "nothere" / ".." / "root"

    syn = tmp_path / "pack_via_missing"
    _build_synthetic_bridge_store(syn / "manifests" / "alt" / "tv_half_auto_audit.duckdb")
    _symlink(syn / "manifests" / "tv_sota_pack", "nothere/../alt")
    cases["pack -> nothere/../alt"] = syn

    syn = tmp_path / "store_via_missing"
    (syn / "manifests" / "tv_sota_pack").mkdir(parents=True)
    _build_synthetic_bridge_store(syn / "manifests" / "tv_sota_pack" / "x.duckdb")
    _symlink(_bridge_pack_store(syn), "nothere/../x.duckdb")
    cases["store -> nothere/../x.duckdb"] = syn

    for name, root in cases.items():
        res = _bridge_read(root, roots=_provided_roots(tmp_path / f"roots_{len(name)}"))
        assert _without_clock(res) == _without_clock(_bridge_expected("reject-01")), name
    # A synthetic root that does not exist holds no store.
    _assert_matches_expected(_bridge_read(tmp_path / "never_made"), "reject-01")


def test_readonly_bridge_audit_c32_two_other_probes_and_a_link_that_stays_inside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Section 4: the two other probes stay false for links that leave the allowed folder or
    pass through a missing name; a store link that stays inside reads from PACK_DIR."""
    outside = tmp_path / "outside"
    _build_synthetic_bridge_store(outside / "tv_half_auto_audit.duckdb")
    (outside / "snap.parquet").write_bytes(b"made up")

    def other_store_outside(syn: Path) -> None:
        _symlink(
            syn / "manifests" / "tv_half_auto_audit.duckdb", outside / "tv_half_auto_audit.duckdb"
        )

    def snapshot_outside(syn: Path) -> None:
        _symlink(
            syn / "manifests" / "tv_sota_pack" / "tv_staged_presets.parquet",
            outside / "snap.parquet",
        )

    def snapshot_via_missing(syn: Path) -> None:
        pack = syn / "manifests" / "tv_sota_pack"
        (pack / "snap.parquet").write_bytes(b"made up")
        _symlink(pack / "tv_staged_presets.parquet", "nothere/../snap.parquet")

    def other_store_via_missing(syn: Path) -> None:
        (syn / "manifests" / "y.duckdb").write_bytes(b"made up")
        _symlink(syn / "manifests" / "tv_half_auto_audit.duckdb", "nothere/../y.duckdb")

    for layout in (
        other_store_outside,
        snapshot_outside,
        snapshot_via_missing,
        other_store_via_missing,
    ):
        syn = tmp_path / layout.__name__
        _build_synthetic_bridge_store(_bridge_pack_store(syn))
        layout(syn)
        with monkeypatch.context() as patch:
            real_probe = audit_status._probe
            probed: list[Path] = []

            def probe(path: Path, _seen: list[Path] = probed, _real: Any = real_probe) -> Any:
                _seen.append(Path(path))
                return _real(path)

            patch.setattr(audit_status, "_probe", probe)
            res = _bridge_read(syn)
        _assert_matches_expected(res, "accept-01")
        allowed = (syn / "manifests").resolve()
        assert all(p != allowed and p.is_relative_to(allowed) for p in probed), layout.__name__

    syn = tmp_path / "link_inside"
    _build_synthetic_bridge_store(syn / "manifests" / "tv_half_auto_audit.duckdb")
    _symlink(_bridge_pack_store(syn), syn / "manifests" / "tv_half_auto_audit.duckdb")
    res = _bridge_read(syn)
    _assert_matches_expected(res, "accept-01")
    assert (res["store_location"], res["second_store_present"]) == ("PACK_DIR", False)


def test_readonly_bridge_audit_c39_default_roots_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C39: the default provider returns roots (a), (b), (c) unresolved, reading the bridge
    constant at each call; it neither resolves nor probes the built-in default root."""
    from tier0_sota.tv import bridge

    builtin = audit_status.BUILTIN_DATA_ROOT
    third = tmp_path / "third"
    monkeypatch.setattr(bridge, "DEFAULT_MANIFEST_DIR", third / "manifests")
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    assert audit_status.default_production_roots() == (builtin, builtin, third)
    engine = tmp_path / "engine"
    monkeypatch.setenv("TIER0_DATA_ROOT", str(engine))
    assert audit_status.default_production_roots() == (engine, builtin, third)
    monkeypatch.setenv("TIER0_DATA_ROOT", f"  {engine}\t")
    assert audit_status.default_production_roots() == (engine, builtin, third)
    monkeypatch.setattr(bridge, "DEFAULT_MANIFEST_DIR", tmp_path / "fourth" / "manifests")
    roots = audit_status.default_production_roots()
    assert roots == (engine, builtin, tmp_path / "fourth")
    assert len(set(roots)) == 3
    # A projection built with no provider argument holds the default provider.
    projection = audit_status.TvBridgeAuditProjection(
        audit_status.synthetic_bridge_audit_source(tmp_path / "syn"), release=SYNTHETIC_RELEASE
    )
    assert projection.production_roots is audit_status.default_production_roots


@pytest.mark.skipif(not mcp_srv._MCP_SDK_V2, reason="the read-only entry needs MCP SDK 2.x")
def test_readonly_entry_builds_its_projection_with_the_default_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C39: the server the engine script builds holds the default roots provider (no call)."""
    built: list[audit_status.TvBridgeAuditProjection] = []

    class Recording(audit_status.TvBridgeAuditProjection):
        __slots__ = ()

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(mcp_srv, "TvBridgeAuditProjection", Recording)
    mcp_srv.build_readonly_http_server(
        None, mcp_srv.synthetic_bridge_audit_source(tmp_path / "syn"), SYNTHETIC_RELEASE
    )
    assert len(built) == 1
    assert built[0].production_roots is audit_status.default_production_roots
    assert built[0].release == SYNTHETIC_RELEASE


def test_readonly_bridge_audit_digest_provider_failures_and_read_once(tmp_path: Path) -> None:
    """Section 4, the digest provider: failures give reject-07 and the build succeeds; the
    identity is read once when the projection object is built (C37)."""
    syn = tmp_path / "syn"
    syn.mkdir()

    def raising(kind: type[Exception]) -> Any:
        def provider() -> tuple[Any, Any]:
            raise kind("made up")

        return provider

    providers = (
        raising(RuntimeError),
        raising(TypeError),
        raising(OSError),
        lambda: ("not a digest", None),
    )
    for provider in providers:
        projection = audit_status.TvBridgeAuditProjection(
            audit_status.synthetic_bridge_audit_source(syn),
            digest_provider=provider,
            production_roots=lambda: _provided_roots(syn),
        )
        _assert_matches_expected(projection(), "reject-07")
    calls: list[int] = []
    digest = "cd" * 32

    def once() -> tuple[str, None]:
        if calls:
            raise RuntimeError("read twice")
        calls.append(1)
        return digest, None

    projection = audit_status.TvBridgeAuditProjection(
        audit_status.synthetic_bridge_audit_source(syn),
        digest_provider=once,
        production_roots=lambda: _provided_roots(syn),
    )
    first, second = projection(), projection()
    assert (first["release_identity"], second["release_identity"]) == (digest, digest)
    assert first["release_identity_reason"] is None and calls == [1]


def test_readonly_entry_registers_exactly_two_tools_and_keeps_eleven_stdio() -> None:
    assert sorted(mcp_srv.READONLY_TOOL_NAMES) == [
        "get_options_surface_and_gex_snapshot",
        "get_tv_bridge_audit_status",
    ]
    stdio = {t.name for t in asyncio.run(mcp_srv.mcp.list_tools())}
    assert len(stdio) == 11 and "stage_semi_auto_order_preset" not in stdio
    assert not stdio & set(mcp_srv.READONLY_TOOL_NAMES)
    if not mcp_srv._MCP_SDK_V2:
        with pytest.raises(RuntimeError, match="SDK 2"):
            mcp_srv.build_readonly_http_server(None, mcp_srv.production_bridge_audit_source())
        return
    server = mcp_srv.build_readonly_http_server(
        None, mcp_srv.production_bridge_audit_source(), SYNTHETIC_RELEASE
    )
    tools = asyncio.run(server.list_tools())
    assert sorted(t.name for t in tools) == sorted(mcp_srv.READONLY_TOOL_NAMES)
    for tool in tools:
        ann = tool.annotations
        assert ann is not None
        assert (ann.read_only_hint, ann.destructive_hint, ann.open_world_hint) == (
            True,
            False,
            False,
        )
        assert tool.input_schema.get("properties", {}) == {}  # no caller-chosen inputs


def test_readonly_http_cli_refuses_without_sdk2_or_with_half_a_synthetic_opt_in(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert mcp_srv.main(["--readonly-http", "--synthetic-clock", "2026-09-15T15:01:00+00:00"]) == 2
    assert "go together" in capsys.readouterr().err
    if mcp_srv._MCP_SDK_V2:
        return
    assert mcp_srv.main(["--readonly-http", "--list-readonly-tools"]) == 2
    assert json.loads(capsys.readouterr().err)["reason"] == "MCP_SDK_2_REQUIRED"


def _free_loopback_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _modern_post(
    url: str, method: str, params: dict[str, Any], *, req_id: int, host: str | None = None
) -> tuple[int, dict[str, str], dict[str, Any]]:
    """One stateless 2026-07-28 exchange over plain HTTP: no initialize, no session."""
    import urllib.error
    import urllib.request

    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "noesis-505-synthetic", "version": "0"},
    }
    body = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": {**params, "_meta": meta}}
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": method,
    }
    if method == "tools/call":
        headers["Mcp-Name"] = params["name"]
    if host is not None:
        headers["Host"] = host
    request = urllib.request.Request(  # noqa: S310 (loopback http only)
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=30) as resp:
            raw = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, json.loads(raw)
    except urllib.error.HTTPError as err:
        raw = err.read()
        payload = json.loads(raw) if raw.strip().startswith(b"{") else {"raw": raw.decode()}
        return err.code, {k.lower(): v for k, v in err.headers.items()}, payload


@pytest.fixture
def readonly_http_entry(tmp_path: Path) -> Any:
    if not mcp_srv._MCP_SDK_V2:
        pytest.skip("the read-only HTTP entry needs MCP SDK 2.x (readonly-mcp group)")
    import os
    import time

    data_root = tmp_path / "synthetic_root"
    _build_synthetic_bridge_store(_bridge_pack_store(data_root))
    prod_root = tmp_path / "production_root"
    (prod_root / "manifests").mkdir(parents=True)
    port = _free_loopback_port()
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env["TIER0_DATA_ROOT"] = str(prod_root)
    proc = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "scripts/nautilus_mcp_server.py",
            "--readonly-http",
            "--port",
            str(port),
            "--synthetic-options-fixture",
            str(OPTIONS_FIXTURE),
            "--synthetic-clock",
            "2026-09-15T15:01:00+00:00",
            "--synthetic-bridge-data-root",
            str(data_root),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}/mcp"
    deadline = time.monotonic() + 120
    try:
        while True:
            if proc.poll() is not None:
                raise AssertionError(proc.stderr.read().decode() if proc.stderr else "exited")
            try:
                _modern_post(url, "server/discover", {}, req_id=0)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.25)
        yield {"url": url, "port": port, "data_root": data_root, "prod_root": prod_root}
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_readonly_http_modern_stateless_wire(readonly_http_entry: dict[str, Any]) -> None:
    url = readonly_http_entry["url"]
    store = _bridge_pack_store(readonly_http_entry["data_root"])
    store_sha = _sha256(store)
    prod_before = _folder_state(readonly_http_entry["prod_root"])

    status, headers, discover = _modern_post(url, "server/discover", {}, req_id=1)
    assert status == 200 and "mcp-session-id" not in headers
    assert "2026-07-28" in discover["result"]["supportedVersions"]

    status, headers, listed = _modern_post(url, "tools/list", {}, req_id=2)
    assert status == 200 and "mcp-session-id" not in headers
    tools = listed["result"]["tools"]
    assert sorted(t["name"] for t in tools) == sorted(mcp_srv.READONLY_TOOL_NAMES)
    assert all(t["annotations"]["readOnlyHint"] is True for t in tools)

    status, headers, called = _modern_post(
        url,
        "tools/call",
        {"name": "get_options_surface_and_gex_snapshot", "arguments": {}},
        req_id=3,
    )
    assert status == 200 and "mcp-session-id" not in headers
    options = called["result"]["structuredContent"]
    assert options["status"] == "OK_SYNTHETIC" and options["age_seconds"] == 60.0

    status, headers, called = _modern_post(
        url, "tools/call", {"name": "get_tv_bridge_audit_status", "arguments": {}}, req_id=4
    )
    assert status == 200 and "mcp-session-id" not in headers
    bridge_doc = called["result"]["structuredContent"]
    assert _without_clock(bridge_doc) == _without_clock(_bridge_expected("accept-01"))
    _assert_bridge_schema_and_rules(bridge_doc)

    # The stager is not served here: an unknown tool, and no ticket, store or file appears.
    status, _, refused = _modern_post(
        url,
        "tools/call",
        {"name": "stage_semi_auto_order_preset", "arguments": {"symbol": "SYNTH"}},
        req_id=5,
    )
    assert "result" not in refused or refused["result"].get("isError") is True, refused
    assert _sha256(store) == store_sha
    assert _folder_state(readonly_http_entry["prod_root"]) == prod_before

    # DNS-rebinding protection: a foreign Host is refused before dispatch.
    status, _, _ = _modern_post(url, "tools/list", {}, req_id=6, host="evil.example:80")
    assert status in (400, 403, 421)


@contextlib.contextmanager
def _readonly_entry(data_root: Path, engine_root: Path) -> Any:
    """The actual `--readonly-http` entry on an ephemeral loopback port, with the default
    roots provider: `TIER0_DATA_ROOT` names root (a) (C39). Yields the endpoint URL."""
    import os
    import time

    port = _free_loopback_port()
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env["TIER0_DATA_ROOT"] = str(engine_root)
    proc = subprocess.Popen(  # noqa: S603
        [
            sys.executable,
            "scripts/nautilus_mcp_server.py",
            "--readonly-http",
            "--port",
            str(port),
            "--synthetic-bridge-data-root",
            str(data_root),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}/mcp"
    deadline = time.monotonic() + 120
    try:
        while True:
            if proc.poll() is not None:
                raise AssertionError(proc.stderr.read().decode() if proc.stderr else "exited")
            try:
                _modern_post(url, "server/discover", {}, req_id=0)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.25)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def _entry_bridge_call(url: str) -> dict[str, Any]:
    status, headers, called = _modern_post(
        url, "tools/call", {"name": "get_tv_bridge_audit_status", "arguments": {}}, req_id=1
    )
    assert status == 200 and "mcp-session-id" not in headers
    return called["result"]["structuredContent"]


@pytest.mark.skipif(not mcp_srv._MCP_SDK_V2, reason="the read-only entry needs MCP SDK 2.x")
def test_readonly_http_entry_clarifications_02_cases(tmp_path: Path) -> None:
    """Through the native SDK 2 loopback entry: the five invalid-id forms give
    UNAVAILABLE_INVALID, accept-01 and accept-05 stay genuine, and reject-10 refuses a
    `manifests` folder that leaves the synthetic root. Store bytes and roots stay unchanged."""
    engine = tmp_path / "engine_root"
    (engine / "manifests").mkdir(parents=True)
    cases: dict[str, tuple[Path, str]] = {}
    for form in ("F1", "F2", "F3", "F4", "F5"):
        root = tmp_path / form
        _build_id_form_store(_bridge_pack_store(root), form)
        cases[form] = (root, _ID_FORM_EXPECTED[form])
    cases["accept-01"] = (tmp_path / "v1", "accept-01")
    _build_synthetic_bridge_store(_bridge_pack_store(tmp_path / "v1"))
    cases["accept-05"] = (tmp_path / "edge2", "accept-05")
    _build_synthetic_bridge_store(_bridge_pack_store(tmp_path / "edge2"), tsv=BRIDGE_EDGE2_TSV_PATH)
    leaving = tmp_path / "reject10"
    leaving.mkdir()
    linked_engine = tmp_path / "engine_with_store"
    _build_synthetic_bridge_store(_bridge_pack_store(linked_engine))
    _symlink(leaving / "manifests", linked_engine / "manifests")
    cases["reject-10"] = (leaving, "reject-10")
    engine_roots = {"reject-10": linked_engine}  # root (a) holds the store the link reaches
    for name, (root, expected) in cases.items():
        before = _folder_state(tmp_path)  # every store, link and root, reject-10 included
        with _readonly_entry(root, engine_roots.get(name, engine)) as url:
            doc = _entry_bridge_call(url)
        assert _folder_state(tmp_path) == before, name
        _assert_matches_expected(doc, expected)
        assert doc["release_identity"] is not None and doc["release_identity_reason"] is None


def _project_mcp_config_files() -> list[Path]:
    """Every tracked project or lane file that declares MCP servers for a client."""
    files = [
        REPO_ROOT / ".mcp.json",
        REPO_ROOT / ".claude" / "settings.json",
        REPO_ROOT / ".gemini" / "settings.json",
        REPO_ROOT / "opencode.json",
        REPO_ROOT / ".pi" / "mcp.json",
        REPO_ROOT / ".agents" / "mcp_config.json",
    ]
    files += sorted((REPO_ROOT / ".claude" / "mcp-lanes").glob("*.json"))
    files += sorted((REPO_ROOT / ".agents" / "plugins").glob("*/mcp_config.json"))
    return files


def test_readonly_receiving_entry_is_the_native_project_fragment() -> None:
    doc = json.loads((REPO_ROOT / ".agents" / "mcp_config.json").read_text(encoding="utf-8"))
    servers = doc["mcpServers"]
    # Omni 513's original OpenBB entry is preserved unchanged beside the new entry.
    assert servers["noesis-openbb-readonly"] == {
        "url": "http://127.0.0.1:16905/mcp",
        "enabledTools": ["health_health", "tier0_upstream-tearsheets_options"],
    }
    entry = servers["noesis-nautilus-readonly"]
    assert entry == {
        "url": "http://127.0.0.1:16906/mcp",
        "disabled": True,
        "enabledTools": ["get_tv_bridge_audit_status", "get_options_surface_and_gex_snapshot"],
    }
    assert sorted(servers) == ["noesis-nautilus-readonly", "noesis-openbb-readonly"]
    assert mcp_srv.READONLY_SERVER_NAME == "noesis-nautilus-readonly"
    assert entry["url"] == (
        f"http://{mcp_srv.READONLY_LOOPBACK_HOST}:{mcp_srv.READONLY_DEFAULT_PORT}"
        f"{mcp_srv.READONLY_HTTP_PATH}"
    )
    assert sorted(entry["enabledTools"]) == sorted(mcp_srv.READONLY_TOOL_NAMES)


def test_readonly_eager_schemas_stay_within_three_across_project_configs() -> None:
    eager = 0
    for path in _project_mcp_config_files():
        if not path.is_file():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        servers = doc.get("mcpServers") or (doc.get("mcp") or {}).get("servers") or {}
        for server in servers.values():
            tools = server.get("tools") if isinstance(server, dict) else None
            for cfg in (tools or {}).values():
                eager += isinstance(cfg, dict) and cfg.get("eager") is True
    assert eager <= 3
    assert eager == 0  # measured on this head


def test_personal_tradingview_endpoint_left_every_shared_profile_and_launcher() -> None:
    research = json.loads(
        (REPO_ROOT / ".claude" / "mcp-lanes" / "research-plugins.mcp.json").read_text(
            encoding="utf-8"
        )
    )["mcpServers"]
    assert sorted(research) == ["alpaca-paper", "mlflow", "optuna"]
    # alpaca-mcp-server 2.4.1 exposes every toolset when ALPACA_TOOLSETS is unset (72 tools, ten
    # of them write orders or positions). The opt-in entry selects market-data toolsets only, so
    # the server never builds its trading-API client and registers no order-writing tool.
    alpaca = research["alpaca-paper"]
    assert alpaca["args"][alpaca["args"].index("--from") + 1] == "alpaca-mcp-server==2.4.1"
    assert alpaca["env"]["ALPACA_TOOLSETS"].split(",") == [
        "stock-data",
        "crypto-data",
        "options-data",
        "corporate-actions",
        "news",
        "fixed-income-data",
    ]
    shared = [*_project_mcp_config_files(), REPO_ROOT / ".codex" / "config.toml"]
    shared += sorted((REPO_ROOT / ".codex" / "mcp-lanes").glob("*.toml"))
    shared += [
        REPO_ROOT / "justfile",
        REPO_ROOT / "orca.yaml",
        REPO_ROOT / "ops/openbb-mcp/openbb-mcp.json",
    ]
    shared += [
        REPO_ROOT / "scripts" / "launch_clean_lanes.ps1",
        REPO_ROOT / "scripts" / "run_multi_runtime_convergence.py",
    ]
    tv_lane_mcp = REPO_ROOT / ".claude" / "mcp-lanes" / "tv.mcp.json"
    assert tv_lane_mcp in shared and tv_lane_mcp.is_file()

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        assert len(obj) == len(pairs), "Duplicate JSON keys could mask a second endpoint"
        return obj

    def check_shared_profile(path: Path, text: str) -> None:
        if path.suffix == ".json":
            profile = json.loads(text, object_pairs_hook=unique_object)
            text = json.dumps(profile)
        assert "tradingview-official" not in text.lower(), path
        assert "mcp.tradingview.com" not in text.lower(), path
        assert "pinescript-mcp" not in text.lower(), path
        assert "pinescript_mcp" not in text.lower(), path

    for path in shared:
        if path.is_file():
            check_shared_profile(path, path.read_text(encoding="utf-8"))

    profile = json.loads(tv_lane_mcp.read_text(encoding="utf-8"))
    servers = profile["mcpServers"]
    assert set(servers) == {"codebase-memory", "nautilus-engine", "xerj"}
    official = {"type": "http", "url": "https://mcp.tradingview.com/mcp"}
    for override in (
        {"tradingview": official},
        {"tradingview": {**official, "headers": {}}},
        {"tradingview": {**official, "type": "sse"}},
        {"second": official},
        {"second": {"command": "uvx", "env": {"URL": official["url"]}}},
        {"second": {"command": "uvx", "args": ["--from", "pinescript-mcp==0.7.7", "python"]}},
    ):
        with pytest.raises(AssertionError):
            check_shared_profile(
                tv_lane_mcp, json.dumps({**profile, "mcpServers": servers | override})
            )


_BLOCK_PROMETHEUS = """
import importlib.abc, runpy, sys
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "prometheus_client" or name.startswith("prometheus_client."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None
sys.meta_path.insert(0, _Block())
"""
STRICT_WATCHLIST_FIXTURE = READONLY_FIXTURES / "live_watchlist_manifest.strict_synthetic.json"


def test_strict_profile_without_observability_serves_the_manifest_read_natively(
    tmp_path: Path,
) -> None:
    """Without prometheus_client (the strict --no-default-groups selection lacks the
    observability group), the native stdio entry starts, lists all eleven tools and serves
    the original synthetic watchlist JSON with its own content. Only `performance` needs the
    group, and touching it still names the missing module."""
    import os

    root = tmp_path / "synthetic_data_root"
    (root / "manifests").mkdir(parents=True)
    watchlist = root / "manifests" / "live_watchlist_manifest.json"
    watchlist.write_bytes(STRICT_WATCHLIST_FIXTURE.read_bytes())
    env = {**os.environ, "TIER0_DATA_ROOT": str(root), "HOME": str(tmp_path)}
    launcher = [
        "-c",
        _BLOCK_PROMETHEUS
        + "sys.argv = ['scripts/nautilus_mcp_server.py']\n"
        + "runpy.run_path('scripts/nautilus_mcp_server.py', run_name='__main__')\n",
    ]
    tools, (wl,) = asyncio.run(
        _stdio_session_calls(
            [],
            env,
            [("get_live_watchlist_manifest", {"manifest_path": str(watchlist)})],
            launcher=launcher,
        )
    )
    ordinary = {t.name: t for t in asyncio.run(mcp_srv.mcp.list_tools())}
    assert sorted(t.name for t in tools) == sorted(ordinary) and len(tools) == 11
    assert not _call_is_error(wl)
    served = _call_payload(wl)
    fixture = json.loads(STRICT_WATCHLIST_FIXTURE.read_text(encoding="utf-8"))
    assert served["ok"] is True
    assert served["fixture_id"] == fixture["fixture_id"]
    assert served["entries"] == fixture["entries"]
    # In the same kind of process, `performance` still names the missing dependency.
    probe = _BLOCK_PROMETHEUS + (
        "import json\n"
        "sys.path[:0] = ['src']\n"
        "import tier0_sota.live as live\n"
        "from tier0_sota.live.compounding_feedback import read_json_retry\n"
        "out = {'all': len(live.__all__), 'perf_loaded': 'tier0_sota.live.performance' in "
        "sys.modules}\n"
        "for name in ('performance', 'PaperPerformanceAggregator'):\n"
        "    try:\n"
        "        getattr(live, name)\n"
        "        out[name] = None\n"
        "    except ModuleNotFoundError as exc:\n"
        "        out[name] = exc.name\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {
        "all": 16,
        "perf_loaded": False,
        "performance": "prometheus_client",
        "PaperPerformanceAggregator": "prometheus_client",
    }


async def _stdio_session_calls(
    args: list[str],
    env: dict[str, str],
    calls: list[tuple[str, dict[str, Any]]],
    *,
    launcher: list[str] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Native stdio: list the tools and make the calls with this SDK's own client."""
    from mcp import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=launcher if launcher is not None else ["scripts/nautilus_mcp_server.py", *args],
        env=env,
        cwd=str(REPO_ROOT),
    )
    if mcp_srv._MCP_SDK_V2:
        from mcp import Client  # ty: ignore[missing-module-member]

        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            return tools, [await client.call_tool(n, a) for n, a in calls]
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        tools = (await client.list_tools()).tools
        return tools, [await client.call_tool(n, a) for n, a in calls]


def _call_is_error(result: Any) -> bool:
    return bool(getattr(result, "is_error", getattr(result, "isError", False)))


def _call_payload(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
    if isinstance(structured, dict):
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    return json.loads(result.content[0].text)


def _tool_schema(tool: Any) -> Any:
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)


@pytest.mark.parametrize("args", [[], ["--read-only"]], ids=["default", "read-only"])
def test_read_only_stdio_omits_the_stager_server_side(tmp_path: Path, args: list[str]) -> None:
    """Hygiene 448/e7940: `--read-only` stdio lists the eleven read tools with their ordinary
    schemas, serves a permitted read, and answers a direct stager call as an unknown tool
    with zero ticket or audit writes in an isolated synthetic root."""
    import os

    root = tmp_path / "synthetic_data_root"
    (root / "manifests").mkdir(parents=True)
    watchlist = root / "manifests" / "live_watchlist_manifest.json"
    watchlist.write_text(
        json.dumps({"schema_version": "tier0.watchlist-manifest.v1", "entries": []}),
        encoding="utf-8",
    )
    env = {**os.environ, "TIER0_DATA_ROOT": str(root), "HOME": str(tmp_path)}
    staged = root / "manifests" / "staged_tv_presets.json"
    stager_args = {
        "payload": {"symbol": "SYNTH", "side": "BUY", "session": "RTH"},
        "qty": 1,
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "staged_path": str(staged),
    }
    before = _folder_state(tmp_path)
    tools, results = asyncio.run(
        _stdio_session_calls(
            args,
            env,
            [
                ("check_prewall_pit_session", {"day": "2026-10-15"}),
                ("get_live_watchlist_manifest", {"manifest_path": str(watchlist)}),
                ("stage_semi_auto_order_preset", stager_args),
                ("stage_semi_auto_order_preset", {"symbol": "SYNTH", "side": "BUY"}),
            ],
        )
    )
    ordinary = {t.name: t for t in asyncio.run(mcp_srv.mcp.list_tools())}
    assert len(ordinary) == 11 and "stage_semi_auto_order_preset" not in ordinary
    assert sorted(t.name for t in tools) == sorted(ordinary)
    for tool in tools:  # the same schemas the ordinary entry serves
        assert _tool_schema(tool) == _tool_schema(ordinary[tool.name]), tool.name
    pit, wl, stage_full, stage_minimal = results
    assert not _call_is_error(pit) and _call_payload(pit)["pre_wall_ok"] is True
    assert not _call_is_error(wl) and _call_payload(wl)["ok"] is True
    for refused in (stage_full, stage_minimal):
        assert _call_is_error(refused)
        assert "Unknown tool" in refused.content[0].text
    assert _folder_state(tmp_path) == before  # no ticket, store, Parquet or lock file
    assert not staged.exists()
    assert not (root / "manifests" / "tv_half_auto_audit.duckdb").exists()


def test_read_only_flag_selects_stdio_only(capsys: pytest.CaptureFixture[str]) -> None:
    for extra in (["--readonly-http"], ["--smoke"], ["--self-check"]):
        with pytest.raises(SystemExit) as exc:
            mcp_srv.main(["--read-only", *extra])
        assert exc.value.code == 2
    assert "--read-only selects the stdio transport" in capsys.readouterr().err
