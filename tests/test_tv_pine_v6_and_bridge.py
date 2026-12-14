"""Tests for Wave 11 Pine v6 First-Hint Screener, MTF HUD, TvAlertV1, and bridge/console."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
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
    """Display-only alertcondition uses display label; emit_dp_alert_json is TvAlertV1."""
    for name in ("tier0_omni_sota_24x5.pine", "tier0_darkpool_uv_buildup.pine"):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"', src)
        assert msgs, f"{name} missing alertcondition templates"
        assert any("First-Hint UV Ignition" in line for line in src.splitlines()), name
        for raw_msg in msgs:
            expanded = json.loads(f'"{raw_msg}"')
            expanded = expanded.replace("{{ticker}}", "NVDA").replace("{{close}}", "138.45")
            doc = json.loads(expanded)
            assert doc["schema_version"] == "tier0.tv-display-alert.v1"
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


def _split_top_level_and(expr: str) -> list[str]:
    """Split a Pine boolean expression on top-level `and` tokens outside parentheses."""
    terms: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            depth -= 1
            buf.append(ch)
            i += 1
        elif depth == 0 and expr[i : i + 5] == " and ":
            terms.append("".join(buf).strip())
            buf = []
            i += 5
        else:
            buf.append(ch)
            i += 1
    tail = "".join(buf).strip()
    if tail:
        terms.append(tail)
    return terms


def _has_top_level_or(expr: str) -> bool:
    depth = 0
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and expr[i : i + 4] == " or ":
            return True
    return False


def _has_and_term(cond: str, target: str) -> bool:
    if _has_top_level_or(cond):
        return False
    return target in _split_top_level_and(cond)


def _iter_pine_lines_with_if_stack(src: str) -> list[tuple[int, str, list[str]]]:
    """Return (lineno, stripped_code, enclosing_if_conditions) for each Pine code line."""
    stack: list[tuple[int, str]] = []
    out: list[tuple[int, str, list[str]]] = []
    for lineno, raw_line in enumerate(src.splitlines(), start=1):
        code = raw_line.split("//", 1)[0].rstrip()
        stripped = code.strip()
        if not stripped:
            continue
        indent = len(code) - len(code.lstrip(" "))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        out.append((lineno, stripped, [c for _, c in stack]))
        if stripped.startswith("if "):
            stack.append((indent, stripped[3:].strip()))
        elif stripped.startswith("else if "):
            stack.append((indent, stripped[8:].strip()))
    return out


def test_item400_f1_pine_alerts_gated_on_is_24x5_open_and_four_sessions_preserved() -> None:
    """Finding 1: Every alert() in omni & strategy is gated by is_24x5_open; 4 sessions kept."""
    for name in ("tier0_omni_sota_24x5.pine", "tier0_sota_strategy_24x5.pine"):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        rows = _iter_pine_lines_with_if_stack(src)
        alert_rows = [(ln, st, conds) for ln, st, conds in rows if re.match(r"^alert\s*\(", st)]
        assert alert_rows, f"{name} must contain alert() calls"
        for ln, st, conds in alert_rows:
            gated_direct = any(_has_and_term(c, "is_24x5_open") for c in conds)
            gated_entry_flag = any(
                not _has_top_level_or(c)
                and (
                    "entered_long" in _split_top_level_and(c)
                    or "entered_short" in _split_top_level_and(c)
                )
                for c in conds
            )
            assert gated_direct or gated_entry_flag, (
                f"{name}:{ln} alert() is not gated by is_24x5_open: {conds!r} ({st})"
            )

    # In omni, verify entered_long / entered_short assign only at reset or inside is_24x5_open.
    omni_src = (PINE_DIR / "tier0_omni_sota_24x5.pine").read_text(encoding="utf-8")
    for ln, st, conds in _iter_pine_lines_with_if_stack(omni_src):
        if re.match(r"^(?:bool\s+)?entered_(?:long|short)\s*(?::=|=)", st):
            is_reset = st.endswith("= false") and not conds
            in_window = any(_has_and_term(c, "is_24x5_open") for c in conds)
            assert is_reset or in_window, (
                f"tier0_omni_sota_24x5.pine:{ln} entered flag assigned outside is_24x5_open: {st}"
            )

    schema_v1 = json.loads(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(encoding="utf-8")
    )
    expected_sessions = ["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"]
    assert schema_v1["properties"]["session"]["enum"] == expected_sessions
    assert TvAlertV1.model_json_schema()["properties"]["session"]["enum"] == expected_sessions


def _pine_hard_stop(entry: Decimal, cap: Decimal, side_int: int) -> Decimal | None:
    """Exact integer mirror of Pine hard_stop(ref_px, side, cap)."""
    ref_ticks = int((entry * Decimal("10000")).to_integral_value())
    cap_bps = min(200, max(1, int((cap * Decimal("10000")).to_integral_value())))
    numerator = ref_ticks * (10000 - side_int * cap_bps)
    raw_ticks = max(1, (numerator + (9999 if side_int == 1 else 0)) // 10000)
    step_ticks = 100 if raw_ticks >= 10000 else 1
    inward_offset = step_ticks - 1 if side_int == 1 else 0
    stop_ticks = ((raw_ticks + inward_offset) // step_ticks) * step_ticks
    if side_int == 1 and stop_ticks >= ref_ticks:
        back_step = 100 if ref_ticks > 10000 else 1
        cand = max(1, ref_ticks - back_step)
        cs = 100 if cand >= 10000 else 1
        stop_ticks = ((cand + cs - 1) // cs) * cs
    elif side_int == -1 and stop_ticks <= ref_ticks:
        fwd_step = 100 if ref_ticks >= 10000 else 1
        cand = ref_ticks + fwd_step
        cs = 100 if cand >= 10000 else 1
        stop_ticks = (cand // cs) * cs
    distance = side_int * (ref_ticks - stop_ticks)
    if stop_ticks > 0 and distance > 0 and distance * 10000 <= cap_bps * ref_ticks:
        return Decimal(stop_ticks) / Decimal("10000")
    return None


def _pine_session_initial_stop(
    entry: Decimal, cap: Decimal, side_int: int, *, venue: str, session: str
) -> Decimal | None:
    """Exact integer mirror of Pine session_initial_stop(ref_px, side, cap, venue_str, sess_str)."""
    base_stp = _pine_hard_stop(entry, cap, side_int)
    if venue != "ALPACA" or session != "RTH" or base_stp is None:
        return base_stp
    ref_ticks = int((entry * Decimal("10000")).to_integral_value())
    lim_num = ref_ticks * (10000 + side_int * 5)
    lim_raw = max(1, (lim_num + (0 if side_int == 1 else 9999)) // 10000)
    lim_step = 100 if lim_raw >= 10000 else 1
    lim_ticks = (
        (lim_raw // lim_step) * lim_step
        if side_int == 1
        else ((lim_raw + lim_step - 1) // lim_step) * lim_step
    )
    lim_px = max(Decimal("0.0001"), Decimal(lim_ticks) / Decimal("10000"))
    lim_stp = _pine_hard_stop(lim_px, cap, side_int)
    if lim_stp is None:
        return None
    return max(base_stp, lim_stp) if side_int == 1 else min(base_stp, lim_stp)


def _render_omni_or_strategy_rth_template(
    pine_name: str,
    fn_name: str,
    *,
    symbol: str,
    side: str,
    venue: str,
    venue_profile: str,
    trigger_px: Decimal,
    natr_pct: Decimal,
    bar_ms: int,
) -> dict[str, Any]:
    """Render one of the 4 omni/strategy alert() templates from Pine source using Pine stop math."""
    from tier0_sota.engine import get_session_protection_profile, select_pooled_trailing_schedule

    src = (PINE_DIR / pine_name).read_text(encoding="utf-8")
    sched, profiles = select_pooled_trailing_schedule(natr_pct)
    cap = get_session_protection_profile("RTH", profiles).initial_max_loss_pct
    side_int = 1 if side == "BUY" else -1
    stop_dec = _pine_session_initial_stop(trigger_px, cap, side_int, venue=venue, session="RTH")
    assert stop_dec is not None
    stop_dist = min(0.02, max(0.0, round(float(abs(trigger_px - stop_dec) / trigger_px), 6)))
    subs: dict[str, str] = {
        "tkr": symbol,
        'str.tostring(time_close, "0")': str(bar_ms),
        "sig_side": side,
        "eff_venue": venue,
        "eff_venue_profile": venue_profile,
        "sess_label": "RTH",
        "order_type": "STOP_MARKET",
        'str.tostring(safe_trig, "0.####")': f"{float(trigger_px):.4f}".rstrip("0").rstrip("."),
        'str.tostring(bridge_stp, "0.####")': f"{float(stop_dec):.4f}".rstrip("0").rstrip("."),
        'str.tostring(stp_dist, "0.######")': f"{stop_dist:.6f}",
        'str.tostring(collar_bps, "0")': "0",
        "auto_sched": sched,
        'str.tostring(natr_out, "0.######")': f"{float(natr_pct):.6f}",
        'str.tostring(nn_trail_out, "0.######")': "0.0035",
        "exec_mech_str": "NATIVE_BROKER_STOP_MARKET_RATCHET",
        "str.tostring(i_auto_reverse)": "true",
        "str.tostring(i_auto_reentry)": "true",
        'str.tostring(i_cooldown_sec, "0")': "60",
        "setup_archetype": "EARLY_EP_MOMENTUM_BURST",
        "setup_arch": "EARLY_EP_MOMENTUM_BURST" if side == "BUY" else "PEAK_REVERSAL",
        "cal_cat": "EARLY_EXTREME_VOL_BREAKPOINT"
        if side == "BUY"
        else "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
        'str.tostring(eff_regime, "0")': "1",
        'str.tostring(math.max(0.0, nz(rvol, 1.0)), "0.##")': "2.8",
        'str.tostring(math.max(0.0, nz(hidden_vol_ratio, 0.0)), "0.##")': "1.9",
        'str.tostring(math.max(0.0, nz(vol_buildup_ratio, 1.0)), "0.##")': "2.4",
        "str.tostring(vol_buildup)": "true",
        "str.tostring(peak_confirmed)": "false",
        "str.tostring(reconcile_rev_sig != 0)": "true" if side == "SELL" else "false",
        "str.tostring(is_lev_or_inv)": "false",
        "pair_json": "",
        "resolved_mode": "AUTO_REGIME_ADAPTIVE",
        "rev_stage": "NONE" if side == "BUY" else "AT_DECISIVE_REVERSAL",
        'str.tostring(rec_px, "0.####")': f"{float(trigger_px):.4f}".rstrip("0").rstrip("."),
        'str.tostring(omni_vwap_dist_natr, "0.##")': "1.25",
        'str.tostring(strat_vwap_dist_natr, "0.##")': "1.25",
    }
    return _render_pine_function_json(src, fn_name, subs)


def test_item400_f3_all_six_pine_templates_pass_wire_and_staged_schemas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3: All 6 Pine alert() templates pass schema_v1, TvAlertV1, and staged schema."""
    import jsonschema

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

    bar_ms = 1760542200000  # 2025-10-15 15:30:00Z, inside XNYS RTH
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bar_ms + 5_000) * 1_000_000)

    rendered_six: list[tuple[str, dict[str, Any]]] = [
        (
            "omni:emit_alert_json",
            _render_omni_or_strategy_rth_template(
                "tier0_omni_sota_24x5.pine",
                "emit_alert_json",
                symbol="FQZA",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
            ),
        ),
        (
            "omni:emit_grand_rank_alert_json",
            _render_omni_or_strategy_rth_template(
                "tier0_omni_sota_24x5.pine",
                "emit_grand_rank_alert_json",
                symbol="FQZB",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
            ),
        ),
        (
            "strategy:emit_alert_json",
            _render_omni_or_strategy_rth_template(
                "tier0_sota_strategy_24x5.pine",
                "emit_alert_json",
                symbol="FQZC",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
            ),
        ),
        (
            "strategy:emit_grand_rank_alert_json",
            _render_omni_or_strategy_rth_template(
                "tier0_sota_strategy_24x5.pine",
                "emit_grand_rank_alert_json",
                symbol="FQZD",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
            ),
        ),
        (
            "darkpool:emit_dp_alert_json",
            _render_darkpool_rth_payload(
                "emit_dp_alert_json",
                {
                    "str.upper(syminfo.ticker)": "FQZE",
                    'str.tostring(time_close, "0")': str(bar_ms),
                    'str.tostring(trig_px, "0.####")': "100",
                    'str.tostring(stp_px, "0.####")': "98.5",
                    'str.tostring(stp_d, "0.######")': "0.015",
                },
            ),
        ),
        (
            "darkpool:emit_dp_grand_alert_json",
            _render_darkpool_rth_payload(
                "emit_dp_grand_alert_json",
                {
                    "str.upper(syminfo.ticker)": "FQZF",
                    'str.tostring(time_close, "0")': str(bar_ms),
                    'str.tostring(trig_px, "0.####")': "100",
                    'str.tostring(stp_px, "0.####")': "98.5",
                    'str.tostring(stp_d, "0.######")': "0.015",
                    "cal_cat": "EARLY_EXTREME_VOL_BREAKPOINT",
                    "rev_stage": "NONE",
                    "str.tostring(reconcile_rev_sig != 0)": "false",
                    'str.tostring(rec_px, "0.####")': "101",
                    'str.tostring(dp_vwap_dist_natr, "0.##")': "0.75",
                },
            ),
        ),
    ]
    assert len(rendered_six) == 6
    for label, wire in rendered_six:
        wire_errors = list(wire_validator.iter_errors(wire))
        assert wire_errors == [], f"{label} failed schema_v1.json: {wire_errors}"
        TvAlertV1.model_validate(wire)
        staged = validate_tv_alert_payload(wire, venue="IBKR", live_intake=True)
        staged_errors = list(staged_validator.iter_errors(staged))
        assert staged_errors == [], f"{label} failed staged schema: {staged_errors}"


def test_item400_f4_explicit_null_refused_on_all_28_optional_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: Explicit null on each of the 28 optional wire fields is refused; absent passes."""
    import jsonschema
    from pydantic import ValidationError

    schema_v1 = json.loads(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(encoding="utf-8")
    )
    wire_validator = jsonschema.Draft202012Validator(schema_v1)
    optional_28 = sorted(
        set(schema_v1["properties"].keys()) - set(schema_v1["required"]) - {"semi_auto_confirmed"}
    )
    assert len(optional_28) == 28

    bar_ms = 1760542200000  # 2025-10-15 15:30:00Z, inside XNYS RTH
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bar_ms + 5_000) * 1_000_000)

    base_wire = _render_omni_or_strategy_rth_template(
        "tier0_omni_sota_24x5.pine",
        "emit_alert_json",
        symbol="FQZG",
        side="BUY",
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        trigger_px=Decimal("100"),
        natr_pct=Decimal("0.012"),
        bar_ms=bar_ms,
    )
    for field in optional_28:
        with_null = {**base_wire, field: None}
        assert list(wire_validator.iter_errors(with_null)), (
            f"schema_v1.json unexpectedly accepted explicit null on {field}"
        )
        with pytest.raises(ValidationError, match="Explicit null is not allowed"):
            TvAlertV1.model_validate(with_null)
        with pytest.raises(ValueError, match="Invalid TV alert schema"):
            validate_tv_alert_payload(with_null, venue="IBKR", live_intake=True)
        with pytest.raises(ValueError, match="Invalid TV alert schema"):
            validate_tv_alert_payload(with_null, venue="IBKR", live_intake=False)

        without_key = {k: v for k, v in base_wire.items() if k != field}
        assert list(wire_validator.iter_errors(without_key)) == [], (
            f"schema_v1.json rejected absent optional field {field}"
        )
        validate_tv_alert_payload(without_key, venue="IBKR", live_intake=False)
        if field != "data_source":
            validate_tv_alert_payload(without_key, venue="IBKR", live_intake=True)


def test_item400_f5_alpaca_rth_tighter_stop_parity_and_six_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 5: ALPACA RTH templates match compute_session_initial_stop across 6 cases."""
    from tier0_sota import engine as _eng
    from tier0_sota.tv.bridge import _RTH_ENTRY_COLLAR_PCT, compute_session_initial_stop

    # Both omni and strategy must define identical session_initial_stop kernels and call them
    # in both emit_alert_json and emit_grand_rank_alert_json.
    kernels: list[str] = []
    for name in ("tier0_omni_sota_24x5.pine", "tier0_sota_strategy_24x5.pine"):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        (body,) = re.findall(r"^session_initial_stop\([^\n]+\n((?:    [^\n]*\n)+)", src, re.M)
        kernels.append(body)
        for fn in ("emit_alert_json", "emit_grand_rank_alert_json"):
            (fn_body,) = re.findall(rf"^{fn}\([^\n]+\n((?:    [^\n]*\n)+)", src, re.M)
            assert (
                "session_initial_stop(safe_trig, side_int, auto_init_cap, eff_venue, sess_label)"
                in fn_body
            )
    assert kernels[0] == kernels[1]

    # Exact parity with compute_session_initial_stop (pinning cap & RTH 5 bps entry collar).
    for natr_str in ("0.012", "0.022", "0.040"):
        _, profiles = _eng.select_pooled_trailing_schedule(Decimal(natr_str))
        for session in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
            prof = _eng.get_session_protection_profile(session, profiles)
            cap = prof.initial_max_loss_pct
            for venue in ("ALPACA", "IBKR"):
                for side_name, side_int in (("LONG", 1), ("SHORT", -1)):
                    for px_str in (
                        "100",
                        "10.03",
                        "10.01",
                        "1.01",
                        "1.0006",
                        "1.0005",
                        "1.00",
                        "0.9999",
                        "0.9996",
                        "0.9995",
                        "0.69",
                        "0.68",
                        "0.67",
                    ):
                        px = Decimal(px_str)
                        expected = compute_session_initial_stop(
                            px,
                            side_name,
                            venue=venue,
                            session=session,
                            max_loss_pct=cap,
                        )
                        got = _pine_session_initial_stop(
                            px, cap, side_int, venue=venue, session=session
                        )
                        assert got == expected, (
                            f"Mismatch for {venue}/{session}/{side_name}/natr={natr_str}/px={px}: "
                            f"{got} != {expected}"
                        )
                        if venue == "ALPACA" and session == "RTH":
                            lim = _eng.compute_collared_entry_limit_price(
                                px, side_name, _RTH_ENTRY_COLLAR_PCT
                            )
                            assert abs(lim - expected) / lim <= cap
                            assert abs(px - expected) / px <= cap

    # Six cases (trigger 100.0, both sides, 3 schedules) across all 4 omni/strategy templates.
    bar_ms = 1760542200000  # 2025-10-15 15:30:00Z, inside XNYS RTH
    monkeypatch.setattr("tier0_sota.tv.bridge.time.time_ns", lambda: (bar_ms + 5_000) * 1_000_000)
    fresh_borrow_iso = datetime.fromtimestamp((bar_ms + 1_000) / 1000, tz=UTC).isoformat()

    def _borrow_wl(sym: str, venue: str) -> dict[str, Any]:
        return {
            "entries": [
                {
                    "symbol": sym,
                    "shortable": True,
                    "easy_to_borrow": True,
                    "borrow_source": (
                        "alpaca_paper_asset" if venue == "ALPACA" else "ibkr_paper_4002"
                    ),
                    "borrow_as_of_utc": fresh_borrow_iso,
                }
            ]
        }

    templates = (
        ("tier0_omni_sota_24x5.pine", "emit_alert_json"),
        ("tier0_omni_sota_24x5.pine", "emit_grand_rank_alert_json"),
        ("tier0_sota_strategy_24x5.pine", "emit_alert_json"),
        ("tier0_sota_strategy_24x5.pine", "emit_grand_rank_alert_json"),
    )
    for pine_name, fn_name in templates:
        for side in ("BUY", "SELL"):
            for natr_str in ("0.012", "0.022", "0.040"):
                sym = "FQZH"
                alp_wire = _render_omni_or_strategy_rth_template(
                    pine_name,
                    fn_name,
                    symbol=sym,
                    side=side,
                    venue="ALPACA",
                    venue_profile="ALPACA_PAPER_1000",
                    trigger_px=Decimal("100"),
                    natr_pct=Decimal(natr_str),
                    bar_ms=bar_ms,
                )
                validate_tv_alert_payload(alp_wire, venue="ALPACA", live_intake=False)
                validate_tv_alert_payload(
                    alp_wire,
                    venue="ALPACA",
                    live_intake=True,
                    watchlist_manifest=_borrow_wl(sym, "ALPACA") if side == "SELL" else None,
                )

                ibkr_wire = _render_omni_or_strategy_rth_template(
                    pine_name,
                    fn_name,
                    symbol=sym,
                    side=side,
                    venue="IBKR",
                    venue_profile="IBKR_PAPER_4002",
                    trigger_px=Decimal("100"),
                    natr_pct=Decimal(natr_str),
                    bar_ms=bar_ms,
                )
                validate_tv_alert_payload(ibkr_wire, venue="IBKR", live_intake=False)
                validate_tv_alert_payload(
                    ibkr_wire,
                    venue="IBKR",
                    live_intake=True,
                    watchlist_manifest=_borrow_wl(sym, "IBKR") if side == "SELL" else None,
                )

    # Live profile and SELL without borrow evidence remain refused on live intake.
    live_wire = _render_omni_or_strategy_rth_template(
        "tier0_omni_sota_24x5.pine",
        "emit_alert_json",
        symbol="FQZI",
        side="BUY",
        venue="ALPACA",
        venue_profile="ALPACA_LIVE_PRO_LINE_1000",
        trigger_px=Decimal("100"),
        natr_pct=Decimal("0.012"),
        bar_ms=bar_ms,
    )
    with pytest.raises(ValueError, match="Refused Stage-5 LIVE venue_profile"):
        validate_tv_alert_payload(live_wire, venue="ALPACA", live_intake=True)

    sell_no_borrow = _render_omni_or_strategy_rth_template(
        "tier0_omni_sota_24x5.pine",
        "emit_alert_json",
        symbol="FQZJ",
        side="SELL",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        trigger_px=Decimal("100"),
        natr_pct=Decimal("0.012"),
        bar_ms=bar_ms,
    )
    with pytest.raises(ValueError, match="No affirmative ALPACA watchlist borrow evidence"):
        validate_tv_alert_payload(sell_no_borrow, venue="ALPACA", live_intake=True)

    # Low-priced BUY (0.68 on 1.5% tight schedule): tighter stop 0.6701 < $0.01 -> refused.
    low_px_wire = _render_omni_or_strategy_rth_template(
        "tier0_omni_sota_24x5.pine",
        "emit_alert_json",
        symbol="FQZK",
        side="BUY",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        trigger_px=Decimal("0.68"),
        natr_pct=Decimal("0.012"),
        bar_ms=bar_ms,
    )
    assert low_px_wire["stop_price"] == pytest.approx(0.6701)
    with pytest.raises(ValueError, match=r"violates Alpaca minimum \$0\.01 distance"):
        validate_tv_alert_payload(low_px_wire, venue="ALPACA", live_intake=False)


def test_item400_f6_alertcondition_display_only_contract() -> None:
    """Finding 6: No alertcondition claims tier0.tv-alert.v1; 44 relabeled display-only."""
    import jsonschema

    from tier0_sota.tv.tickets import render_tv_alerts_and_screener_playbook_markdown

    schema_v1 = json.loads(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(encoding="utf-8")
    )
    wire_validator = jsonschema.Draft202012Validator(schema_v1)

    display_json_count = 0
    for name in (
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
        "tier0_darkpool_uv_buildup.pine",
        "tier0_market_regime.pine",
    ):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        raw_msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"', src)
        if name == "tier0_sota_strategy_24x5.pine":
            assert raw_msgs == []
            continue
        assert raw_msgs, f"{name} missing alertcondition() calls"
        for raw_msg in raw_msgs:
            expanded = json.loads(f'"{raw_msg}"')
            expanded = re.sub(
                r"\{\{[^}]+\}\}",
                lambda m: "100.0" if "close" in m.group(0) else "FQZL",
                expanded,
            )
            try:
                doc = json.loads(expanded)
            except json.JSONDecodeError:
                # Non-JSON plain text (market regime) does not name the wire schema.
                continue
            assert isinstance(doc, dict)
            if doc.get("schema_version") == "tier0.tv-alert.v1":
                TvAlertV1.model_validate(doc)
                assert list(wire_validator.iter_errors(doc)) == []
            else:
                assert doc["schema_version"] == "tier0.tv-display-alert.v1"
                display_json_count += 1
                with pytest.raises(ValueError, match="Invalid TV alert schema"):
                    validate_tv_alert_payload(doc, venue="IBKR", live_intake=False)

    assert display_json_count == 44

    # Both alertcondition block comments and the playbook explicitly mark them display-only.
    for name in ("tier0_omni_sota_24x5.pine", "tier0_darkpool_uv_buildup.pine"):
        lines = (PINE_DIR / name).read_text(encoding="utf-8").splitlines()
        first_ac = next(
            i for i, line in enumerate(lines) if line.lstrip().startswith("alertcondition(")
        )
        block_header = "\n".join(lines[max(0, first_ac - 3) : first_ac])
        assert "display-only" in block_header, f"{name} missing display-only block comment"

    playbook = render_tv_alerts_and_screener_playbook_markdown(
        {
            "generated_at_et": "2025-10-15T11:30:00-04:00",
            "active_session": "RTH",
            "primary_focus_symbol": "NASDAQ:FQZL",
            "decisive_min_score": 70,
            "decisive_candidates": [],
            "disarmed_false_alarms_count": 0,
            "tv_alert_v1_templates": [],
            "pine_screener_plot_flags": [],
            "native_stock_screener_2_0": {"filters": {}},
        }
    )
    assert "display-only" in playbook
    assert "alertcondition()" in playbook
    assert "alert()" in playbook


def test_wave1b_pine_v6_parity_collars_htf_idx_1t_aggressor_hud_and_screener() -> None:
    """Wave 1B Pine v6 parity: stop-limit collars, 5m [htf_idx], 1T aggressor, HUDs & screener."""
    strat_src = (PINE_DIR / "tier0_sota_strategy_24x5.pine").read_text(encoding="utf-8")
    # 1. Off-hours collared STOP_LIMIT parity (35 bps PM/AH, 50 bps ON) via strategy.order
    #    with calc_on_order_fills=true, pending-entry cancellation, and cancel-before-close DD fuse.
    assert "calc_on_order_fills=true" in strat_src
    assert "varip int last_fill_events" in strat_src
    assert "2 * strategy.closedtrades + strategy.opentrades" in strat_src
    assert "bool fill_recalc" in strat_src
    assert "if not fill_recalc and sess_dd_pct >= i_max_dd_pct" in strat_src
    assert "else if barstate.isconfirmed and not fill_recalc and is_24x5_open" in strat_src
    assert "bool exited_leg =" in strat_src
    assert "collar_bps = is_rth ? 0 : is_ext ? 35 : 50" in strat_src
    assert 'strategy.order("T0_L_SL_LMT", strategy.short' in strat_src
    assert 'strategy.order("T0_S_SL_LMT", strategy.long' in strat_src
    assert "collared_stop_limit(stop_px, 1, collar_bps)" in strat_src
    assert "collared_stop_limit(stop_px, -1, collar_bps)" in strat_src
    assert "oca_type=strategy.oca.cancel" in strat_src
    assert "cancel_active_stops()" in strat_src
    assert "cancel_pending_entries()" in strat_src
    assert "bool sess_changed =" in strat_src
    assert "eff_ord_pos" in strat_src
    dd_block = re.search(r"if dd_tripped\b[\s\S]{1,260}", strat_src)
    assert dd_block is not None
    assert dd_block.group(0).index("strategy.cancel_all()") < dd_block.group(0).index(
        "strategy.close_all("
    )
    strat_code = "\n".join(line.split("//", 1)[0] for line in strat_src.splitlines())
    for exit_line in re.findall(r"strategy\.exit\([^\n]+\)", strat_code):
        assert "limit=" not in exit_line, (
            f"strategy.exit(limit=...) is take-profit, not stop-limit collar: {exit_line}"
        )

    # 2. tier0_market_regime.pine applies [htf_idx] offset on 5m tvtr.calcRatingAll().
    regime_src = (PINE_DIR / "tier0_market_regime.pine").read_text(encoding="utf-8")
    assert "f_rating_all_nr() =>" in regime_src
    assert "[r_tot[htf_idx], r_osc[htf_idx], r_ma[htf_idx]]" in regime_src
    assert (
        re.search(
            r'request\.security\([^,\n]+,\s*"5",\s*tvtr\.calcRatingAll\(\)',
            regime_src,
        )
        is None
    ), "Bare non-offset tvtr.calcRatingAll() inside 5m request.security repaints!"
    assert regime_src.count("f_rating_all_nr()") >= 4  # def + 3x 5m request.security calls

    # 3. tier0_darkpool_uv_buildup.pine gates 1T aggressor_side behind i_use_1t_agg (default false
    #    for Pine Screener compatibility via dynamic_requests=true) with full na-safety.
    dp_src = (PINE_DIR / "tier0_darkpool_uv_buildup.pine").read_text(encoding="utf-8")
    assert "dynamic_requests=true" in dp_src
    assert "i_use_1t_agg = input.bool(false," in dp_src
    assert "i_use_1t_agg ? request.security_lower_tf(" in dp_src
    assert '"1T"' in dp_src
    assert "aggressor_side" in dp_src
    assert "aggressor.buy" in dp_src and "aggressor.sell" in dp_src
    assert "ignore_invalid_symbol=true" in dp_src and "ignore_invalid_timeframe=true" in dp_src
    assert "not na(agg_1t_arr)" in dp_src and "not na(agg_v)" in dp_src
    assert 'title="T0_PINE_SCREENER_1T_AGG_BUY_RATIO"' in dp_src

    # 4. All 4 Pine scripts cleanly support bottom-panel HUD placement + barstate.islast clear.
    # 5. All 4 scripts stay within TradingView's 4,000-symbol Index Pine Screener limits
    #    (<= 64 plot slots and <= 40 request.* calls) and export T0_PINE_SCREENER_* plots.
    for name in (
        "tier0_darkpool_uv_buildup.pine",
        "tier0_market_regime.pine",
        "tier0_omni_sota_24x5.pine",
        "tier0_sota_strategy_24x5.pine",
    ):
        src = (PINE_DIR / name).read_text(encoding="utf-8")
        assert "resolve_hud_pos(" in src, f"{name} missing configurable HUD position helper"
        assert "position.bottom_right" in src and "position.bottom_center" in src, name
        assert "table.clear(" in src, f"{name} missing table.clear() for bottom-panel refresh"
        assert _estimate_pine_plot_slots(src) <= 64, name
        req_calls = len(re.findall(r"\brequest\.[a-z_]+\s*\(", src))
        assert req_calls <= 40, f"{name} exceeds 40 request.* limit ({req_calls})"
        screener_plots = re.findall(
            r'plot\([^\n]*title="(T0_PINE_SCREENER_[A-Z0-9_]+)"[^\n]*display=display\.data_window',
            src,
        )
        assert len(screener_plots) >= 2, f"{name} missing T0_PINE_SCREENER_* data_window exports"
