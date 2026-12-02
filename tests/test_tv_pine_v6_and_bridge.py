"""Tests for Wave 11 Pine v6 First-Hint Screener, MTF HUD, TvAlertV1, and bridge/console."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest

from tier0_sota.tv.bridge import (
    TvAlertV1,
    stage_first_hint_top_candidates,
    validate_tv_alert_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PINE_DIR = REPO_ROOT / "pine"
CONSOLE_SH = REPO_ROOT / "scripts" / "tv_console.sh"


def _render_pine_function_json(pine_src: str, fn_name: str, subs: dict[str, str]) -> dict[str, Any]:
    """Render a concatenated Pine JSON builder function into a Python dict."""
    m = re.search(rf"{re.escape(fn_name)}\([^)]*\)\s*=>.*?\(\n(.*?)\n\s*\)", pine_src, re.DOTALL)
    assert m is not None, f"{fn_name} block not found"
    parts: list[str] = []
    for raw_line in m.group(1).splitlines():
        line = raw_line.strip().rstrip("+").strip()
        if not line:
            continue
        for tok in re.findall(r'"(?:\\.|[^"\\])*"|[^+]+', line):
            t = tok.strip()
            if not t:
                continue
            if t.startswith('"') and t.endswith('"'):
                parts.append(json.loads(t))
            else:
                assert t in subs, f"Unmapped Pine expression in {fn_name}: {t}"
                parts.append(subs[t])
    parsed = json.loads("".join(parts))
    assert isinstance(parsed, dict)
    return parsed


def test_pine_v6_first_hint_screener_plots_and_invariants() -> None:
    """All 4 Pine v6 scripts obey non-repainting & Screener plot invariants."""
    for name in (
        "tier0_darkpool_uv_buildup.pine",
        "tier0_market_regime.pine",
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
    ):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        assert src.startswith("//@version=6"), name
        assert "barmerge.lookahead_on" not in src, name
        assert "barmerge.lookahead_off" in src, name
        assert "barmerge.gaps_off" in src, name
        assert "barstate.isconfirmed" in src, name
        assert re.search(r"^import\s+TradingView/", src, re.MULTILINE), name

    for screener_name in (
        "tier0_darkpool_uv_buildup.pine",
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
    ):
        src = (PINE_DIR / screener_name).read_text(encoding="utf-8")
        assert "first_hint_uv_ignition" in src, screener_name
        assert 'title="T0_PINE_SCREENER_FIRST_HINT"' in src, screener_name
        assert 'title="T0_PINE_SCREENER_DP_ABSORB"' in src, screener_name
        assert 'title="T0_PINE_SCREENER_PEAK_REV"' in src, screener_name
        assert "display=display.data_window" in src, screener_name

    for pine_name in (
        "tier0_darkpool_uv_buildup.pine",
        "tier0_market_regime.pine",
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
    ):
        src = (PINE_DIR / pine_name).read_text(encoding="utf-8")
        assert "i_disarm_low_quality_alerts" in src, pine_name
        assert "i_decisive_min_score" in src, pine_name
        assert "i_alert_cooldown_bars" in src, pine_name
        assert "ta.barssince" in src, pine_name
        assert 'title="T0_PINE_SCREENER_DECISIVE_SCORE"' in src, pine_name
        assert 'title="T0_PINE_SCREENER_DECISIVE_SIGNAL"' in src, pine_name
        assert "display=display.data_window" in src, pine_name

    for ind_name in ("tier0_omni_sota_24x5.pine", "tier0_darkpool_uv_buildup.pine"):
        ind_src = (PINE_DIR / ind_name).read_text(encoding="utf-8")
        for title in (
            "Tier-0 DECISIVE Extreme Mover LONG",
            "Tier-0 DECISIVE Extreme Mover SHORT",
            "Tier-0 DECISIVE Reverse Point LONG",
            "Tier-0 DECISIVE Reverse Point SHORT",
        ):
            assert title in ind_src, f"{ind_name} missing {title}"

    strat_src = (PINE_DIR / "tier0_sota_strategy_24x5.pine").read_text(encoding="utf-8")
    assert "alertcondition(" not in strat_src
    decl_match = re.search(r"bool\s+dec_gate_ok\s*=", strat_src)
    use_match = re.search(r"dec_gate_ok\)", strat_src)
    assert decl_match is not None and use_match is not None
    assert decl_match.start() < use_match.start()

    reg_src = (PINE_DIR / "tier0_market_regime.pine").read_text(encoding="utf-8")
    assert "(not i_disarm_low_quality_alerts or reg_cooldown_ok)" in reg_src


def _estimate_pine_plot_slots(src: str) -> int:
    """Count TradingView Pine v6 runtime plot slots (calls + dynamic series colors)."""
    slot_weights = {
        "plot": 1,
        "plotshape": 1,
        "plotchar": 1,
        "plotbar": 4,
        "plotcandle": 4,
        "bgcolor": 1,
        "barcolor": 1,
        "fill": 1,
        "alertcondition": 1,
    }
    total = 0
    for raw_line in src.splitlines():
        code = raw_line.split("//", 1)[0].strip()
        if not code:
            continue
        m = re.match(
            r"^(plot|plotshape|plotchar|plotbar|plotcandle|bgcolor|barcolor|fill|alertcondition)\s*\(",
            code,
        )
        if not m:
            continue
        fn = m.group(1)
        total += slot_weights[fn]
        if fn in {"plot", "plotshape", "plotchar", "plotbar", "plotcandle"}:
            cm = re.search(r"\bcolor\s*=\s*([^,)]+(?:\([^)]*\))?)", code)
            if cm:
                c_expr = cm.group(1).strip()
                if not c_expr.startswith("color.") or "?" in c_expr:
                    total += 1
    return total


def test_pine_v6_plot_slot_budget_le_64() -> None:
    """Every Pine v6 script stays within TradingView's hard 64-plot runtime limit."""
    for p in sorted(PINE_DIR.glob("*.pine")):
        src = p.read_text(encoding="utf-8")
        slots = _estimate_pine_plot_slots(src)
        assert slots <= 64, f"{p.name} exceeds TradingView 64-plot limit ({slots} > 64)"

    omni_src = (PINE_DIR / "tier0_omni_sota_24x5.pine").read_text(encoding="utf-8")
    assert _estimate_pine_plot_slots(omni_src) <= 64
    for badge in ('"H"', '"PRE"', '"FH"', '"PK"'):
        assert "label.new(bar_index, " in omni_src and badge in omni_src


def test_pine_v6_zero_self_invention_upstream_entry_gates() -> None:
    """Strategies & Omni purge LOSSLESS_TIGHT_SCALP and gate entries on TV upstreams + dec_gate."""
    for p in sorted(PINE_DIR.glob("*.pine")):
        txt = p.read_text(encoding="utf-8")
        assert "LOSSLESS_TIGHT_SCALP" not in txt, p.name
        assert "long_tight_scalp" not in txt, p.name
        assert "short_tight_scalp" not in txt, p.name

    strat_src = (PINE_DIR / "tier0_sota_strategy_24x5.pine").read_text(encoding="utf-8")
    assert "UPSTREAM_TR_VWAP_MOMENTUM" in strat_src
    assert "ta.supertrend(" in strat_src
    assert "tvtr.calcRatingAll()" in strat_src
    assert 'i_exec_mode        = input.string("OVERLAY_TELEMETRY_ONLY"' in strat_src
    assert "i_min_rr_vwap_tp      = input.float(1.5," in strat_src
    assert "OVERLAY_TELEMETRY_ONLY [RESEARCH_NOT_PROMOTED]" in strat_src
    assert "STRATEGY_RESEARCH [RESEARCH_NOT_PROMOTED]" in strat_src
    # tv_rating_all & dec_gate_ok must mechanically gate strategy.entry(...), not just alert().
    assert "tv_rating_long_ok  = tv_rating_all >= 0.1" in strat_src
    assert "tv_rating_short_ok = tv_rating_all <= -0.1" in strat_src
    assert "bool  tv_gate_long      = not i_req_tv_rating or tv_rating_long_ok" in strat_src
    assert "bool  tv_gate_short     = not i_req_tv_rating or tv_rating_short_ok" in strat_src
    assert "bool  strat_dec_gate_ok = not i_disarm_low_quality_alerts or dec_gate_ok" in strat_src
    assert 'bool  strat_orders_enabled = i_exec_mode == "STRATEGY_RESEARCH_PAPER_ONLY"' in strat_src
    assert (
        "bool can_signal_long  = eff_signal == 1  and tv_gate_long  "
        "and htf_long_ok  and strat_dec_gate_ok" in strat_src
    )
    assert (
        "bool can_signal_short = eff_signal == -1 and can_direct_short "
        "and tv_gate_short and htf_short_ok and strat_dec_gate_ok" in strat_src
    )
    assert "bool can_enter_long   = strat_orders_enabled and can_signal_long" in strat_src
    assert "bool can_enter_short  = strat_orders_enabled and can_signal_short" in strat_src
    assert re.search(r"if\s+can_enter_long\b[\s\S]{1,400}strategy\.entry\(\"T0_LONG\"", strat_src)
    assert re.search(
        r"else\s+if\s+can_enter_short\b[\s\S]{1,400}strategy\.entry\(\"T0_SHORT\"", strat_src
    )
    assert "cur_r_mult >= i_min_rr_vwap_tp and cur_fav_move >= fee_buf" in strat_src
    assert 'comment="VWAP_RECONCILE_TP"' in strat_src
    assert 'comment="RTH_EOD_RECONCILE_FLAT"' in strat_src

    omni_src = (PINE_DIR / "tier0_omni_sota_24x5.pine").read_text(encoding="utf-8")
    assert "UPSTREAM_TR_VWAP_MOMENTUM" in omni_src
    assert "ta.supertrend(" in omni_src
    assert "i_min_rr_vwap_tp      = input.float(1.5," in omni_src
    assert "OVERLAY_TELEMETRY_ONLY [RESEARCH_NOT_PROMOTED]" in omni_src
    assert "tv_gate_long" in omni_src and "alert_disarm_ok" in omni_src
    assert "vwap_reconcile_tp" in omni_src and "rth_eod_reconcile" in omni_src
    assert "cur_r_mult >= i_min_rr_vwap_tp and cur_fav_move >= fee_buf" in omni_src


def test_pine_v6_builtins_match_osi_pinescript_mcp_catalog() -> None:
    """When TIER0_PINE_V6_FUNCTIONS_JSON is set (just pine-ci), validate every Pine builtin."""
    catalog_env = os.environ.get("TIER0_PINE_V6_FUNCTIONS_JSON", "").strip()
    if not catalog_env:
        pytest.skip("TIER0_PINE_V6_FUNCTIONS_JSON unset (verified cleanly inside just pine-ci)")
    catalog_path = Path(catalog_env)
    assert catalog_path.is_file(), f"Missing MIT pinescript-mcp catalog: {catalog_path}"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    funcs = set(catalog["functions"])
    namespaces = sorted((str(x) for x in catalog["namespaces"]), key=len, reverse=True)
    ns_pat = "|".join(re.escape(ns) for ns in namespaces)
    call_re = re.compile(rf"(?<![A-Za-z0-9_.])((?:{ns_pat})\.[A-Za-z_][A-Za-z0-9_]*)\s*\(")

    missing_by_file: dict[str, list[str]] = {}
    checked_total = 0
    for pine_path in sorted(PINE_DIR.glob("*.pine")):
        stripped = "\n".join(
            line.split("//", 1)[0] for line in pine_path.read_text(encoding="utf-8").splitlines()
        )
        calls = sorted(set(call_re.findall(stripped)))
        assert calls, f"No builtin calls extracted from {pine_path.name}"
        checked_total += len(calls)
        bad = [c for c in calls if c not in funcs]
        if bad:
            missing_by_file[pine_path.name] = bad
    assert checked_total >= 50
    assert missing_by_file == {}, f"Unknown Pine v6 builtins: {missing_by_file}"


def test_pine_v6_mtf_1m_to_1d_sync_hud() -> None:
    """Both Omni and Market Regime scripts render causal 1m/5m/15m/1h/1D MTF sync HUD rows."""
    for name in ("tier0_omni_sota_24x5.pine", "tier0_market_regime.pine"):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        for tf in ('"5"', '"15"', '"60"', '"D"'):
            assert tf in src, f"{name} missing timeframe {tf}"
        for tok in (
            "1m",
            "5m",
            "15m",
            "1h",
            "1D",
            "gaps=barmerge.gaps_off",
            "lookahead=barmerge.lookahead_off",
        ):
            assert tok in src, f"{name} missing {tok}"


def test_pine_v6_alertcondition_and_darkpool_json_templates() -> None:
    """Alertcondition templates and emit_dp_alert_json produce valid TvAlertV1-compatible JSON."""
    for name in ("tier0_omni_sota_24x5.pine", "tier0_darkpool_uv_buildup.pine"):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"', src)
        assert msgs, f"{name} missing alertcondition templates"
        assert any("First-Hint UV Ignition" in line for line in src.splitlines()), name
        for raw_msg in msgs:
            expanded = json.loads(f'"{raw_msg}"')
            expanded = expanded.replace("{{ticker}}", "NVDA").replace("{{close}}", "138.45")
            doc = json.loads(expanded)
            assert doc["schema_version"] == "tier0.tv-alert.v1"
            assert doc["symbol"] == "NVDA"
            assert doc["side"] in {"BUY", "SELL"}
            assert doc["qty"] == 1
            assert doc["semi_auto_confirmed"] is False
            assert doc["bar_confirmed"] is True
            assert doc["trigger_price"] == pytest.approx(138.45)

    dp_payload = _render_darkpool_rth_payload("emit_dp_alert_json", {})
    TvAlertV1.model_validate(dp_payload)
    staged = validate_tv_alert_payload(dp_payload, venue="IBKR")
    assert staged["calibrated_category"] == "FIRST_HINT_UV_IGNITION"
    assert staged["semi_auto_confirmed"] is False
    assert staged["qty"] == 1


def _render_darkpool_rth_payload(emitter: str, overrides: dict[str, str]) -> dict[str, Any]:
    dp_src = (PINE_DIR / "tier0_darkpool_uv_buildup.pine").read_text(encoding="utf-8")
    return _render_pine_function_json(
        dp_src,
        emitter,
        {
            "str.upper(syminfo.ticker)": "NVDA",
            'str.tostring(time_close, "0")': "1760542200000",
            "sig_side": "BUY",
            "dp_sess": "RTH",
            "dp_otype": "STOP_MARKET",
            'str.tostring(trig_px, "0.####")': "138.45",
            'str.tostring(stp_px, "0.####")': "136.37",
            'str.tostring(stp_d, "0.######")': "0.015023",
            'str.tostring(dp_collar, "0")': "0",
            "dp_sched": "tight_near_lossless",
            'str.tostring(dp_natr, "0.######")': "0.012",
            "setup_arch": "EARLY_EP_MOMENTUM_BURST",
            "cal_cat": "FIRST_HINT_UV_IGNITION",
            'str.tostring(math.max(0.0, nz(rvol, 1.0)), "0.##")': "2.65",
            'str.tostring(math.max(0.0, nz(hidden_vol_ratio, 0.0)), "0.##")': "2.1",
            'str.tostring(math.max(0.0, nz(vol_buildup_ratio, 1.0)), "0.##")': "2.05",
            "str.tostring(uv_ramp or first_hint_uv_ignition)": "true",
            "str.tostring(peak_rev_proxy)": "false",
            **overrides,
        },
    )


def _write_sample_movers_manifest(path: Path) -> None:
    """Write a deterministic movers manifest with first_hint_unusual_volume_movers."""
    bar_iso = "2026-10-15T14:30:00+00:00"
    doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": datetime(2026, 10, 15, 14, 30, 5, tzinfo=UTC).isoformat(),
        "macro_regime": {"regime": 1, "regime_label": "RISK_ON"},
        "first_hint_unusual_volume_movers": [
            {
                "symbol": "MU",
                "side": "BUY",
                "last_price": 108.50,
                "natr_pct": 0.014,
                "rvol_normalized": 3.1,
                "vol_buildup_ratio": 2.4,
                "hidden_volume_ratio": 2.2,
                "darkpool_trf_ratio": 0.42,
                "cum_dollar_volume_m": 25.0,
                "session_move_pct": 2.8,
                "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
                "calibrated_category": "FIRST_HINT_UV_IGNITION",
                "bar_close_utc": bar_iso,
            },
            {
                "symbol": "ANET",
                "side": "BUY",
                "last_price": 402.10,
                "natr_pct": 0.012,
                "rvol_normalized": 2.4,
                "vol_buildup_ratio": 1.95,
                "hidden_volume_ratio": 1.8,
                "darkpool_trf_ratio": 0.38,
                "cum_dollar_volume_m": 18.0,
                "session_move_pct": 2.1,
                "bar_close_utc": bar_iso,
            },
            {
                "symbol": "AMD",
                "side": "BUY",
                "last_price": 156.25,
                "natr_pct": 0.015,
                "rvol_normalized": 1.9,
                "vol_buildup_ratio": 1.85,
                "cum_dollar_volume_m": 12.0,
                "session_move_pct": 1.6,
                "bar_close_utc": bar_iso,
            },
        ],
        "entries": [],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def test_bridge_stage_first_hint_top_cli_and_duckdb(tmp_path: Path) -> None:
    """CLI --stage-first-hint-top validates via TvAlertV1 and persists staged JSON + DuckDB."""
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    staged_path = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    _write_sample_movers_manifest(movers_path)

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tier0_sota.tv.bridge",
            "--stage-first-hint-top",
            "2",
            "--staged-path",
            str(staged_path),
            "--watchlist-path",
            str(movers_path),
            "--venue",
            "IBKR",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["staged_count"] == 2
    assert out["paper_only"] is True
    assert out["semi_auto_confirmed"] is False
    assert [p["symbol"] for p in out["presets"]] == ["MU", "ANET"]
    for preset in out["presets"]:
        assert preset["qty"] == 1
        assert preset["semi_auto_confirmed"] is False
        TvAlertV1.model_validate({k: v for k, v in preset.items() if k in TvAlertV1.model_fields})

    staged_doc = json.loads(staged_path.read_text(encoding="utf-8"))
    assert staged_doc["paper_only"] is True
    assert staged_doc["semi_auto_confirmed"] is False
    assert staged_doc["live_execution_enabled"] is False
    assert len(staged_doc["presets"]) == 2

    db_path = staged_path.parent / "tv_half_auto_audit.duckdb"
    assert db_path.is_file()
    with duckdb.connect(str(db_path), read_only=True) as conn:
        rows = conn.execute(
            "SELECT symbol, qty, semi_auto_confirmed, status FROM tv_staged_presets ORDER BY symbol"
        ).fetchall()
    assert rows == [("ANET", 1, False, "ACTIVE_STAGED"), ("MU", 1, False, "ACTIVE_STAGED")]

    with pytest.raises(ValueError, match="top_n must be >= 1"):
        stage_first_hint_top_candidates(
            top_n=0, staged_path=staged_path, watchlist_path=movers_path
        )


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell subcommands")
def test_tv_console_sh_alerts_screener_convergence(tmp_path: Path) -> None:
    """tv_console.sh exposes working alerts, screener, and convergence subcommands."""
    bash = shutil.which("bash")
    assert bash is not None
    subprocess.run([bash, "-n", str(CONSOLE_SH)], check=True, capture_output=True, text=True)
    sc = shutil.which("shellcheck")
    if sc is not None:
        subprocess.run([sc, str(CONSOLE_SH)], check=True, capture_output=True, text=True)

    data_root = tmp_path / "data"
    manifests = data_root / "manifests"
    manifests.mkdir(parents=True)
    _write_sample_movers_manifest(manifests / "live_whole_market_movers_manifest.json")

    env = {
        **os.environ,
        "TIER0_DATA_ROOT": str(data_root),
        "UV_PROJECT_ENVIRONMENT": sys.prefix,
    }

    conv = subprocess.run(
        [bash, str(CONSOLE_SH), "convergence"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    conv_doc = json.loads(conv.stdout)
    assert conv_doc["ok"] is True
    assert len(conv_doc["scripts"]) == 4

    scr = subprocess.run(
        [bash, str(CONSOLE_SH), "screener", "--top", "2"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    scr_doc = json.loads(scr.stdout)
    assert "T0_PINE_SCREENER_FIRST_HINT" in scr_doc["native_pine_screener_plots"]
    assert [c["symbol"] for c in scr_doc["candidates"]] == ["MU", "ANET"]

    staged_res = subprocess.run(
        [bash, str(CONSOLE_SH), "alerts", "--stage-first-hint-top", "2", "IBKR"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(staged_res.stdout)["staged_count"] == 2

    listed = subprocess.run(
        [bash, str(CONSOLE_SH), "alerts"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    listed_doc = json.loads(listed.stdout)
    assert listed_doc["staged_count"] == 2
    assert listed_doc["semi_auto_confirmed"] is False


def test_bridge_stage_first_hint_disarms_false_alarms_and_dedups(tmp_path: Path) -> None:
    """Bridge first-hint staging disarms noise/wide-spread/duplicate alerts."""
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    staged_path = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    bar_iso = "2026-10-15T14:30:00+00:00"
    movers_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-whole-market-movers.v1",
                "generated_at_utc": bar_iso,
                "first_hint_unusual_volume_movers": [
                    {
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 135.0,
                        "daily_change_pct": 4.2,
                        "tod_rvol": 4.5,
                        "dollar_vol": 450_000_000.0,
                        "spread_bps": 4.0,
                        "darkpool_trf_ratio": 0.48,
                        "ignition_triggers": ["tod_rvol>=2.5", "darkpool_trf>=0.45"],
                        "bar_close_utc": bar_iso,
                        "vwap_dist_pct": 1.1,
                        "technical_alignment_score": 82.0,
                        "mtf_summary": {
                            "intervals_aligned_long": 5,
                            "mtf_alignment_score": 92.0,
                        },
                    },
                    {
                        "symbol": "NVDA",
                        "tv_symbol": "NASDAQ:NVDA",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 135.2,
                        "daily_change_pct": 4.3,
                        "tod_rvol": 4.6,
                        "dollar_vol": 455_000_000.0,
                        "spread_bps": 4.0,
                        "ignition_triggers": ["tod_rvol>=2.5"],
                        "bar_close_utc": bar_iso,
                    },
                    {
                        "symbol": "NOISE",
                        "tv_symbol": "NASDAQ:NOISE",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 18.0,
                        "daily_change_pct": 0.9,
                        "tod_rvol": 1.05,
                        "dollar_vol": 8_000_000.0,
                        "spread_bps": 12.0,
                        "bar_close_utc": bar_iso,
                        "mtf_summary": {
                            "intervals_aligned_long": 1,
                            "mtf_alignment_score": 30.0,
                        },
                    },
                    {
                        "symbol": "WIDESPR",
                        "tv_symbol": "NASDAQ:WIDESPR",
                        "exchange": "NASDAQ",
                        "side": "BUY",
                        "last_price": 22.0,
                        "daily_change_pct": 5.0,
                        "tod_rvol": 4.0,
                        "dollar_vol": 30_000_000.0,
                        "spread_bps": 55.0,
                        "bar_close_utc": bar_iso,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out = stage_first_hint_top_candidates(
        watchlist_path=movers_path,
        staged_path=staged_path,
        top_n=5,
        venue="ALPACA",
        now_utc=datetime(2026, 10, 15, 14, 31, tzinfo=UTC),
    )
    assert out["staged_count"] == 1
    assert [r["symbol"] for r in out["presets"]] == ["NVDA"]
    assert out["semi_auto_confirmed"] is False
    assert out["decisive_min_score"] == 70.0
    assert out["disarmed_false_alarms_count"] == 2
    disarm_syms = {d["symbol"]: d["reasons"] for d in out["disarm_reasons"]}
    assert any("WIDE_SPREAD_NOISE" in r for r in disarm_syms["WIDESPR"])
    assert any("MTF_CONFLUENCE_WEAK" in r for r in disarm_syms["NOISE"])
    staged_doc = json.loads(staged_path.read_text(encoding="utf-8"))
    rec = staged_doc["presets"][0]
    assert rec["qty"] == 1
    assert rec["semi_auto_confirmed"] is False
    assert isinstance(rec["momentum_trigger_reason"], dict)
    assert rec["momentum_trigger_reason"]["decisive_confidence_score"] >= 70.0
