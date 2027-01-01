"""Tests for Wave 11 Pine v6 First-Hint Screener, MTF HUD, TvAlertV1, and bridge/console."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest
from tests.tv_pack_fixtures import PINE_V6_FUNCTIONS_JSON, available_scan, scan_json

from tier0_sota import risk as risk_kernel
from tier0_sota.provenance import EXPECTED_RISK_SHA256
from tier0_sota.tv.bridge import (
    TvAlertV1,
    stage_first_hint_top_candidates,
    validate_tv_alert_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PINE_DIR = REPO_ROOT / "pine"
PURE_UPSTREAM_PINE = PINE_DIR / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
RETIRED_LEGACY_PINES = (
    "tier0_darkpool_uv_buildup.pine",
    "tier0_market_regime.pine",
    "tier0_omni_sota_24x5.pine",
    "tier0_sota_strategy_24x5.pine",
)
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
    """Only the canonical pure-upstream Pine v6 companion exists and obeys all invariants."""
    for legacy_name in RETIRED_LEGACY_PINES:
        assert not (PINE_DIR / legacy_name).exists(), (
            f"Retired legacy monolith exists: {legacy_name}"
        )
    assert sorted(PINE_DIR.rglob("*.pine")) == [PURE_UPSTREAM_PINE]

    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    assert src.startswith("//@version=6")
    assert "barmerge.lookahead_on" not in src
    assert "barmerge.lookahead_off" in src
    assert "barmerge.gaps_off" in src
    assert "barstate.isconfirmed" in src
    for lib_id in (
        "TradingView/ta/14",
        "TradingView/TechnicalRating/3",
        "TradingView/RelativeValue/3",
        "PineCoders/Time/5",
    ):
        assert re.search(rf"^import\s+{re.escape(lib_id)}\s+as\s+[A-Za-z_]\w*$", src, re.M), lib_id

    for title in (
        "T0_TA14_EARLY_TURN_SIG",
        "T0_TA14_VOL_DELTA",
        "T0_TA14_RVOL_BURST",
        "T0_TA14_VWAP_Z_DIST",
        "T0_TA14_TRACK_BADGE",
    ):
        assert f'title="{title}"' in src, f"Missing Screener plot {title}"
    assert "display=display.data_window" in src
    assert "i_cooldown_bars" in src
    assert "ta.barssince" in src
    assert "strategy(" not in src
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    assert not re.search(r"\balert\s*\(", code_only)
    for title in (
        "PURE_UPSTREAM_EARLY_IGNITION_LONG",
        "PURE_UPSTREAM_EARLY_IGNITION_SHORT",
        "PURE_UPSTREAM_CHASE_EXHAUSTION_WARN",
    ):
        assert title in src, f"Missing display-only alertcondition {title}"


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


def test_pure_upstream_pine_v6_companion_contract_loc_plots_and_alerts() -> None:
    """Verify pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine strict Wave 34 invariants."""
    assert PURE_UPSTREAM_PINE.is_file(), f"Missing {PURE_UPSTREAM_PINE}"
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    lines = src.splitlines()
    code_only = "\n".join(line.split("//", 1)[0] for line in lines)

    assert len(lines) < 150, f"Expected <150 LOC consolidated ceiling, got {len(lines)}"
    inputs = re.findall(r"\binput\.[a-z]+\(", code_only)
    assert len(inputs) <= 9, f"Expected <=9 clean inputs, got {len(inputs)}"
    assert "i_show_card     = input.bool(false," in code_only
    assert "i_plot_vwap     = input.bool(false," in code_only
    slots = _estimate_pine_plot_slots(src)
    assert slots == 13 and slots <= 16, f"Expected exact 13/16 plot slots, got {slots}"

    assert src.startswith("//@version=6\n")
    imports = re.findall(r"^\s*import\s+([^\s]+)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)", code_only, re.M)
    assert imports == [
        ("TradingView/ta/14", "tvta"),
        ("TradingView/TechnicalRating/3", "tvtr"),
        ("TradingView/RelativeValue/3", "tvrv"),
        ("PineCoders/Time/5", "pctime"),
    ]
    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    admitted = {
        entry.split(" ", 1)[0].strip()
        for entry in upstream_doc["official_upstream_org_audit"]["tradingview_active_admitted"]
    }
    for lib_id, _ in imports:
        assert lib_id in admitted, f"Unadmitted library: {lib_id}"

    for legacy_name in RETIRED_LEGACY_PINES:
        legacy_path = PINE_DIR / legacy_name
        assert not legacy_path.exists(), f"Retired legacy monolith must stay deleted: {legacy_path}"
    assert "tvta.relativeVolume(" in code_only and "tvta.requestVolumeDelta(" in code_only
    assert re.search(
        r"\[tv_cur_vol,\s*tv_past_vol,\s*_\]\s*=\s*tvta\.relativeVolume\(20,\s*\"1D\",\s*true,\s*false\)",
        code_only,
    )
    assert re.search(
        r"\[_,\s*_,\s*_,\s*tv_cvd\]\s*=\s*tvta\.requestVolumeDelta\([^,]+,\s*\"1D\"\)",
        code_only,
    )
    assert re.search(r"\[tv_rating_all,\s*_,\s*_\]\s*=\s*tvtr\.calcRatingAll\(\)", code_only)
    assert "tvtr.ratingStatus(tv_rating_all)" in code_only
    for required_call in ("ta.vwap(", "ta.supertrend(", "ta.atr(", "ta.roc(", "ta.barssince("):
        assert required_call in code_only, f"Missing native Pine v6 call: {required_call}"

    for forbidden in (
        "MINERVINI",
        "STOCKBEE",
        "LOSSLESS_TIGHT_SCALP",
        "vcp_breakout",
        "ep_momentum_burst",
        "exhaustion_hammer",
        "parabolic_top",
        "hidden_vol_ratio",
        "vol_buildup_ratio",
        "avwap_anchor_pv",
        "fallback_cvd",
        "barmerge.lookahead_on",
        "strategy(",
        "20261206",
        "hard_stop(",
        "inward_stop(",
        "outward_limit(",
        "rule612_tick(",
        "collared_stop_limit(",
        "ny_open_mins",
        "ny_open_dow",
    ):
        assert forbidden not in src, f"Forbidden self-invented/duplicated token: {forbidden}"

    assert "int idx_htf = barstate.isrealtime ? 1 : 0" in code_only
    assert "int idx_cur = barstate.isrealtime ? 0 : 1" in code_only
    assert "[r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]" in code_only
    assert "htf_rating_s[idx_cur]" in code_only
    assert "htf_st_dir_s[idx_cur]" in code_only
    assert "htf_roc_s[idx_cur]" in code_only
    assert "barmerge.gaps_off" in code_only
    assert "barmerge.lookahead_off" in code_only
    assert "barstate.isconfirmed" in code_only

    # Pure native Pine v6 session booleans (zero hand-coded clock math)
    assert "session.ismarket" in code_only
    assert "session.ispremarket" in code_only
    assert "session.ispostmarket" in code_only
    assert 'hour(time, "America/New_York")' not in code_only
    assert 'hour(time_close, "America/New_York")' not in code_only
    assert "not na(htf_roc) and htf_roc > 0.0" in code_only
    assert "not na(htf_roc) and htf_roc < 0.0" in code_only

    # Critical non-delaying ignition invariant: MTF/SuperTrend/TR strictly agreement/sizing-only
    assert "mtf_delays_ignition=false" in src
    ign_lines = re.findall(r"^\s*(?:bool\s+)?raw_ign_(?:long|short)\s*=(.+)$", code_only, re.M)
    assert len(ign_lines) == 2
    for ign_expr in ign_lines:
        assert not re.search(r"\b(?:htf_[A-Za-z0-9_]+|st_dir|tv_rating_all)\b", ign_expr), (
            f"Lagging MTF/SuperTrend/TechnicalRating hard-gate leaked into ignition: {ign_expr}"
        )

    # Track-aware session execution label & cited blueprint reference (W34 P2)
    assert 'is_track2 ? "TV_NATIVE_STOP_LIMIT_50BP"' in code_only
    assert "w34_tv_sota_upstream_landscape_blueprint.md" in src
    assert "identical in verified /14" not in src

    # Compact <=6-row read-only native preset card
    assert "table.new(position.bottom_right, 2, 6," in code_only
    assert len(re.findall(r"\bf_row\(card,", code_only)) == 6

    for op, cl in (("(", ")"), ("[", "]"), ("{", "}")):
        assert code_only.count(op) == code_only.count(cl), f"Unbalanced {op}{cl}"

    for card_tok in (
        "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
        "TRACK_2_SMALL_CAP_EARLY_EXTREME",
        "TV_PRESET_1_RTH_TRACK1",
        "TV_PRESET_2_RTH_TRACK2",
        "STOP_LIMIT",
        "risk.py",
        "semi_auto_confirmed=false",
        "order_eligible=False",
        "paper_only=True",
        "qty=1",
    ):
        assert card_tok in src, f"Missing Rule-612 card contract token: {card_tok}"

    screener_plots = re.findall(
        r'plot\([^\n]*title="(T0_TA14_[A-Z0-9_]+)"[^\n]*display=display\.data_window',
        code_only,
    )
    assert len(screener_plots) == 5, f"Expected 5 screener plots, got {screener_plots}"

    ac_matches = re.findall(
        r'^\s*alertcondition\([^,\n]+,\s*title="([^"]+)",\s*message="((?:\\.|[^"\\])*)"\)',
        code_only,
        re.M,
    )
    titles = [title for title, _ in ac_matches]
    assert titles == [
        "PURE_UPSTREAM_EARLY_IGNITION_LONG",
        "PURE_UPSTREAM_EARLY_IGNITION_SHORT",
        "PURE_UPSTREAM_CHASE_EXHAUSTION_WARN",
    ]
    for title, raw_msg in ac_matches:
        expanded = json.loads(f'"{raw_msg}"')
        expanded = expanded.replace("{{ticker}}", "NVDA").replace("{{close}}", "142.50")
        doc = json.loads(expanded)
        assert doc["schema_version"] == "tier0.tv-display-alert.v1"
        assert doc["signal"] == title
        assert doc["bar_confirmed"] is True
        assert doc["qty"] == 1
        assert doc["paper_only"] is True
        assert doc["semi_auto_confirmed"] is False
        assert doc["order_eligible"] is False
        assert doc["trigger_price"] == pytest.approx(142.50)


def test_pure_upstream_pine_delegates_rule612_math_to_immutable_risk_kernel() -> None:
    """Pine companion stays display-only; immutable src/tier0_sota/risk.py owns Rule-612 math."""
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    assert "Rule-612 stop authority: src/tier0_sota/risk.py" in src
    assert (
        hashlib.sha256(Path(risk_kernel.__file__).read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
    )
    # Verify risk.py Rule-612 boundary quantization still operates cleanly
    assert risk_kernel.compute_capped_stop_price(Decimal("142.50"), "LONG") == Decimal("139.65")
    assert risk_kernel.compute_capped_stop_price(Decimal("0.5000"), "LONG") == Decimal("0.4900")
    with pytest.raises(ValueError):
        risk_kernel.compute_capped_stop_price(Decimal("0.0001"), "LONG")


def test_pine_v6_plot_slot_budget_le_64() -> None:
    """Every Pine v6 script stays within TV's 64-plot limit & <150-LOC companion cap."""
    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    assert pine_files == [PURE_UPSTREAM_PINE]
    for p in pine_files:
        src = p.read_text(encoding="utf-8")
        slots = _estimate_pine_plot_slots(src)
        assert slots <= 16 <= 64, f"{p.name} exceeds pure-upstream slot budget ({slots} > 16)"
        assert len(src.splitlines()) < 150, f"{p.name} exceeds <150 LOC cap"

    assert _estimate_pine_plot_slots(PURE_UPSTREAM_PINE.read_text(encoding="utf-8")) == 13


def test_pine_v6_zero_self_invention_upstream_entry_gates() -> None:
    """Pure-upstream companion purges legacy blocks and relies strictly on official libs."""
    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    assert pine_files == [PURE_UPSTREAM_PINE]
    for p in pine_files:
        txt = p.read_text(encoding="utf-8")
        for forbidden in (
            "LOSSLESS_TIGHT_SCALP",
            "long_tight_scalp",
            "short_tight_scalp",
            "MINERVINI",
            "STOCKBEE",
            "strategy.entry(",
            "hard_stop(",
            "session_initial_stop(",
        ):
            assert forbidden not in txt, f"{p.name} leaked retired token {forbidden}"

    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    for required in (
        "tvta.relativeVolume(",
        "tvta.requestVolumeDelta(",
        "tvta.er(",
        "tvta.kama(",
        "tvtr.calcRatingAll()",
        "tvrv.calcCumulativeSeries(",
        "tvrv.averageAtTime(",
        "pctime.formattedNoOfPeriods(",
        "ta.vwap(",
        "ta.supertrend(",
        "mtf_delays_ignition=false",
        "paper_only=True",
        "order_eligible=False",
    ):
        assert required in src, f"Missing required pure-upstream primitive: {required}"


def test_pine_v6_builtins_match_osi_pinescript_mcp_catalog() -> None:
    """Use the MIT reference data directly, including in a standalone pytest run."""
    # https://github.com/paulieb89/pinescript-mcp/tree/f1edba9bbe7b42f3d0ce2ce40644d256ea70b1f0
    assert hashlib.sha256(PINE_V6_FUNCTIONS_JSON).hexdigest() == (
        "8173b7b961274e9d5393f7fced16a08b0e81e5f0d4e1d30423c8530dba85ecf9"
    )
    catalog = json.loads(PINE_V6_FUNCTIONS_JSON)
    funcs = set(catalog["functions"])
    namespaces = sorted((str(x) for x in catalog["namespaces"]), key=len, reverse=True)
    ns_pat = "|".join(re.escape(ns) for ns in namespaces)
    call_re = re.compile(rf"(?<![A-Za-z0-9_.])((?:{ns_pat})\.[A-Za-z_][A-Za-z0-9_]*)\s*\(")

    missing_by_file: dict[str, list[str]] = {}
    checked_total = 0
    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    assert pine_files == [PURE_UPSTREAM_PINE]
    for pine_path in pine_files:
        stripped = "\n".join(
            line.split("//", 1)[0] for line in pine_path.read_text(encoding="utf-8").splitlines()
        )
        calls = sorted(set(call_re.findall(stripped)))
        assert calls, f"No builtin calls extracted from {pine_path.name}"
        checked_total += len(calls)
        bad = [c for c in calls if c not in funcs]
        if bad:
            missing_by_file[pine_path.name] = bad
    assert checked_total >= 15
    assert missing_by_file == {}, f"Unknown Pine v6 builtins: {missing_by_file}"


def test_pine_v6_mtf_1m_to_1d_sync_hud() -> None:
    """Pure-upstream companion uses non-repainting two-index HTF agreement/sizing telemetry only."""
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    for tok in (
        "idx_htf = barstate.isrealtime ? 1 : 0",
        "idx_cur = barstate.isrealtime ? 0 : 1",
        "f_htf_confirm() =>",
        "gaps=barmerge.gaps_off",
        "lookahead=barmerge.lookahead_off",
        "htf_agree_long",
        "htf_agree_short",
        "mtf_size_tag",
    ):
        assert tok in src, f"Pure-upstream companion missing {tok}"
    # HTF telemetry must never hard-gate raw chart-TF ignition.
    for raw_name in ("raw_ign_long", "raw_ign_short"):
        (rhs,) = re.findall(rf"^bool\s+{raw_name}\s*=\s*(.+)$", src, re.M)
        assert "htf_" not in rhs and "st_dir" not in rhs and "tv_rating" not in rhs


def test_pine_v6_alertcondition_and_darkpool_json_templates() -> None:
    """All 3 display-only alertcondition templates are valid; bridge TvAlertV1 stays enforced."""
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"', src)
    assert len(msgs) == 3
    for raw_msg in msgs:
        expanded = json.loads(f'"{raw_msg}"')
        expanded = expanded.replace("{{ticker}}", "NVDA").replace("{{close}}", "138.45")
        doc = json.loads(expanded)
        assert doc["schema_version"] == "tier0.tv-display-alert.v1"
        assert doc["symbol"] == "NVDA"
        assert doc["side"] in {"BUY", "SELL", "NONE"}
        assert doc["qty"] == 1
        assert doc["paper_only"] is True
        assert doc["semi_auto_confirmed"] is False
        assert doc["order_eligible"] is False
        assert doc["bar_confirmed"] is True
        assert doc["trigger_price"] == pytest.approx(138.45)

    dp_payload = _build_canonical_rth_wire_payload(
        symbol="NVDA",
        side="BUY",
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        trigger_px=Decimal("138.45"),
        natr_pct=Decimal("0.012"),
        bar_ms=1760542200000,
        calibrated_category="FIRST_HINT_UV_IGNITION",
    )
    TvAlertV1.model_validate(dp_payload)
    staged = validate_tv_alert_payload(dp_payload, venue="IBKR")
    assert staged["calibrated_category"] == "FIRST_HINT_UV_IGNITION"
    assert staged["semi_auto_confirmed"] is False
    assert staged["qty"] == 1


def _build_canonical_rth_wire_payload(
    *,
    symbol: str,
    side: str,
    venue: str,
    venue_profile: str,
    trigger_px: Decimal,
    natr_pct: Decimal,
    bar_ms: int,
    script_kind: str = "indicator",
    calibrated_category: str = "EARLY_EXTREME_VOL_BREAKPOINT",
    include_momentum_reason: bool = False,
) -> dict[str, Any]:
    """Construct a canonical RTH TvAlertV1 wire payload using exact Rule-612 session stop math."""
    from tier0_sota.engine import get_session_protection_profile, select_pooled_trailing_schedule

    sched, profiles = select_pooled_trailing_schedule(natr_pct)
    cap = get_session_protection_profile("RTH", profiles).initial_max_loss_pct
    side_int = 1 if side == "BUY" else -1
    stop_dec = _pine_session_initial_stop(trigger_px, cap, side_int, venue=venue, session="RTH")
    assert stop_dec is not None
    stop_dist = min(0.02, max(0.0, round(float(abs(trigger_px - stop_dec) / trigger_px), 6)))
    payload: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "alert_id": hashlib.sha256(
            f"{symbol}:{side}:{venue}:{script_kind}:{bar_ms}:{natr_pct}".encode()
        ).hexdigest()[:16],
        "symbol": symbol,
        "ts_utc_ms": bar_ms,
        "bar_confirmed": True,
        "side": side,
        "qty": 1,
        "venue": venue,
        "venue_profile": venue_profile,
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "trigger_price": float(trigger_px),
        "stop_price": float(stop_dec),
        "stop_distance_pct": stop_dist,
        "limit_collar_bps": 0,
        "trailing_schedule": sched,
        "natr_pct": float(natr_pct),
        "min_trailing_pct": 0.0035,
        "execution_mechanism": "NATIVE_BROKER_STOP_MARKET_RATCHET",
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "setup_archetype": "EARLY_EP_MOMENTUM_BURST" if side == "BUY" else "PEAK_REVERSAL",
        "calibrated_category": calibrated_category,
        "macro_regime": 1,
        "script_kind": script_kind,
        "order_preset_id": "AUTO_REGIME_ADAPTIVE",
        "rvol": 2.8,
        "hidden_volume_ratio": 1.9,
        "vol_buildup_ratio": 2.4,
        "unusual_volume_buildup": True,
        "peak_confirmed": False,
        "is_leveraged_or_inverse": False,
        "data_source": "tradingview_pine_v6",
    }
    if side == "SELL":
        payload["shortable"] = True
        payload["easy_to_borrow"] = True
    if include_momentum_reason:
        payload["momentum_trigger_reason"] = {
            "trigger_type": calibrated_category,
            "reversal_stage": "NONE" if side == "BUY" else "AT_DECISIVE_REVERSAL",
            "reconcile_reversal": side == "SELL",
            "reconcile_target_price": float(trigger_px),
            "vwap_distance_natr": 1.25,
        }
    return payload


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
                "spread_bps": 3.0,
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
                "spread_bps": 3.0,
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
                "spread_bps": 3.0,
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
    doc["entries"] = doc["first_hint_unusual_volume_movers"]
    path.write_text(json.dumps(available_scan(doc, datetime.now(UTC)), indent=2), encoding="utf-8")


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
    from tier0_sota.live.execution import _load_staged_tv_preset

    for row in staged_doc["presets"]:
        assert staged_doc["preset_contracts_by_alert_id"][row["alert_id"]]["origin"] == "scan"
        assert _load_staged_tv_preset(tmp_path, row["alert_id"], for_confirmation=True)[0] == row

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
    assert len(conv_doc["scripts"]) == 1
    assert conv_doc["legacy_monoliths_present"] == []

    scr = subprocess.run(
        [bash, str(CONSOLE_SH), "screener", "--top", "2"],
        cwd=str(REPO_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    scr_doc = json.loads(scr.stdout)
    assert "T0_TA14_EARLY_TURN_SIG" in scr_doc["native_pine_screener_plots"]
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
        scan_json(
            {
                "entries": [],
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
    """Finding 1: Zero raw alert() calls remain in Pine; confirmed display alerts & 4 sessions."""
    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    assert pine_files == [PURE_UPSTREAM_PINE]
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    rows = _iter_pine_lines_with_if_stack(src)
    assert not [r for r in rows if re.match(r"^alert\s*\(", r[1])], "Raw alert() prohibited in Pine"
    for raw_sig in ("raw_ign_long", "raw_ign_short", "raw_chase_warn"):
        (rhs,) = re.findall(rf"^bool\s+{raw_sig}\s*=\s*(.+)$", src, re.M)
        assert _has_and_term(rhs, "barstate.isconfirmed"), f"{raw_sig} missing barstate.isconfirmed"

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


def test_item400_f3_all_six_pine_templates_pass_wire_and_staged_schemas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3: All 6 canonical TvAlertV1 bridge wire variants pass wire & staged schemas."""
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
            "indicator:standard",
            _build_canonical_rth_wire_payload(
                symbol="FQZA",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
                script_kind="indicator",
            ),
        ),
        (
            "indicator:grand_rank",
            _build_canonical_rth_wire_payload(
                symbol="FQZB",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
                script_kind="indicator",
                include_momentum_reason=True,
            ),
        ),
        (
            "strategy:standard",
            _build_canonical_rth_wire_payload(
                symbol="FQZC",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
                script_kind="strategy",
            ),
        ),
        (
            "strategy:grand_rank",
            _build_canonical_rth_wire_payload(
                symbol="FQZD",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
                script_kind="strategy",
                include_momentum_reason=True,
            ),
        ),
        (
            "first_hint:standard",
            _build_canonical_rth_wire_payload(
                symbol="FQZE",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
                calibrated_category="FIRST_HINT_UV_IGNITION",
            ),
        ),
        (
            "first_hint:grand_rank",
            _build_canonical_rth_wire_payload(
                symbol="FQZF",
                side="BUY",
                venue="IBKR",
                venue_profile="IBKR_PAPER_4002",
                trigger_px=Decimal("100"),
                natr_pct=Decimal("0.012"),
                bar_ms=bar_ms,
                calibrated_category="EARLY_EXTREME_VOL_BREAKPOINT",
                include_momentum_reason=True,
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

    base_wire = _build_canonical_rth_wire_payload(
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
    """Finding 5: ALPACA RTH tighter stops match compute_session_initial_stop across 6 cases."""
    from tier0_sota import engine as _eng
    from tier0_sota.tv.bridge import _RTH_ENTRY_COLLAR_PCT, compute_session_initial_stop

    # Zero duplicated stop math remains in Pine (delegated exclusively to risk.py / bridge.py).
    pure_code = "\n".join(
        line.split("//", 1)[0]
        for line in PURE_UPSTREAM_PINE.read_text(encoding="utf-8").splitlines()
    )
    assert "session_initial_stop(" not in pure_code and "hard_stop(" not in pure_code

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

    # Six cases (trigger 100.0, both sides, 3 schedules) across indicator/strategy wire kinds.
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

    for script_kind, include_mr in (
        ("indicator", False),
        ("indicator", True),
        ("strategy", False),
        ("strategy", True),
    ):
        for side in ("BUY", "SELL"):
            for natr_str in ("0.012", "0.022", "0.040"):
                sym = "FQZH"
                alp_wire = _build_canonical_rth_wire_payload(
                    symbol=sym,
                    side=side,
                    venue="ALPACA",
                    venue_profile="ALPACA_PAPER_1000",
                    trigger_px=Decimal("100"),
                    natr_pct=Decimal(natr_str),
                    bar_ms=bar_ms,
                    script_kind=script_kind,
                    include_momentum_reason=include_mr,
                )
                validate_tv_alert_payload(alp_wire, venue="ALPACA", live_intake=False)
                validate_tv_alert_payload(
                    alp_wire,
                    venue="ALPACA",
                    live_intake=True,
                    watchlist_manifest=_borrow_wl(sym, "ALPACA") if side == "SELL" else None,
                )

                ibkr_wire = _build_canonical_rth_wire_payload(
                    symbol=sym,
                    side=side,
                    venue="IBKR",
                    venue_profile="IBKR_PAPER_4002",
                    trigger_px=Decimal("100"),
                    natr_pct=Decimal(natr_str),
                    bar_ms=bar_ms,
                    script_kind=script_kind,
                    include_momentum_reason=include_mr,
                )
                validate_tv_alert_payload(ibkr_wire, venue="IBKR", live_intake=False)
                validate_tv_alert_payload(
                    ibkr_wire,
                    venue="IBKR",
                    live_intake=True,
                    watchlist_manifest=_borrow_wl(sym, "IBKR") if side == "SELL" else None,
                )

    # Live profile and SELL without borrow evidence remain refused on live intake.
    live_wire = _build_canonical_rth_wire_payload(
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

    sell_no_borrow = _build_canonical_rth_wire_payload(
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
    low_px_wire = _build_canonical_rth_wire_payload(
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
    """Finding 6: No alertcondition claims tier0.tv-alert.v1; all 3 hooks stay display-only."""
    import jsonschema

    from tier0_sota.tv.tickets import render_tv_alerts_and_screener_playbook_markdown

    schema_v1 = json.loads(
        (REPO_ROOT / "src" / "tier0_sota" / "tv" / "schema_v1.json").read_text(encoding="utf-8")
    )
    wire_validator = jsonschema.Draft202012Validator(schema_v1)

    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    assert pine_files == [PURE_UPSTREAM_PINE]
    display_json_count = 0
    for pine_path in pine_files:
        src = pine_path.read_text(encoding="utf-8")
        raw_msgs = re.findall(r'alertcondition\([^\n]*message="((?:\\.|[^"\\])*)"', src)
        assert len(raw_msgs) == 3, (
            f"{pine_path.name} expected 3 display-only alertcondition() calls"
        )
        for raw_msg in raw_msgs:
            expanded = json.loads(f'"{raw_msg}"')
            expanded = re.sub(
                r"\{\{[^}]+\}\}",
                lambda m: "100.0" if "close" in m.group(0) else "FQZL",
                expanded,
            )
            doc = json.loads(expanded)
            assert isinstance(doc, dict)
            if doc.get("schema_version") == "tier0.tv-alert.v1":
                TvAlertV1.model_validate(doc)
                assert list(wire_validator.iter_errors(doc)) == []
            else:
                assert doc["schema_version"] == "tier0.tv-display-alert.v1"
                assert doc["paper_only"] is True
                assert doc["semi_auto_confirmed"] is False
                assert doc["order_eligible"] is False
                display_json_count += 1
                with pytest.raises(ValueError, match="Invalid TV alert schema"):
                    validate_tv_alert_payload(doc, venue="IBKR", live_intake=False)

    assert display_json_count == 3

    lines = PURE_UPSTREAM_PINE.read_text(encoding="utf-8").splitlines()
    first_ac = next(
        i for i, line in enumerate(lines) if line.lstrip().startswith("alertcondition(")
    )
    block_header = "\n".join(lines[max(0, first_ac - 3) : first_ac])
    assert "display-only" in block_header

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
    assert "alert()" not in playbook
    assert "Only scan-backed presets can be confirmed" in playbook

    from tier0_sota.tv.tickets import (
        build_tv_alert_and_screener_blueprints,
        build_tv_layout_blueprints,
    )

    layout_bp = build_tv_layout_blueprints({"active_session": "RTH"})
    preset_names = {p["preset_name"] for p in layout_bp["native_tv_order_panel_presets"]}
    for layout in layout_bp["tradingview_layouts"]:
        for pane in layout["panes"]:
            assert "STD;Technical%1Ratings" not in pane["scripts"]
            if "order_preset" in pane:
                assert pane["order_preset"] in preset_names
            if "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine" in pane["scripts"] and (
                pane.get("timeframe") == "1m"
            ):
                assert "STD;Volume%1Delta" in pane["scripts"]
                assert "Session Volume Profile (SVP)" in pane["scripts"]
                assert "STD;Volume" in pane["scripts"]
                assert pane["pane_layout"] == {
                    "pane0_min_height_pct": 65,
                    "svp_placement": "right",
                    "svp_max_width_pct": 20,
                    "volume_role": "pane0_overlay",
                    "volume_placement": "pane_0_bottom_overlay",
                    "volume_height_pct": 15,
                    "volume_max_height_pct": 20,
                    "lower_subpane": "STD;Volume%1Delta",
                }
    layout_a = next(
        lyt
        for lyt in layout_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_A_OMNI_4PANE_ACTIVE"
    )
    assert layout_a["panes"][0]["scripts"] == ["STD;VWAP", "STD;Volume%1Delta"]
    assert layout_a["panes"][2]["scripts"] == [
        "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine",
        "STD;VWAP",
    ]
    layout_c = next(
        lyt
        for lyt in layout_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
    )
    assert layout_c["panes"][0]["scripts"] == [
        "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine",
        "STD;VWAP",
        "Session Volume Profile (SVP)",
        "STD;Volume",
        "STD;Volume%1Delta",
    ]
    assert layout_c["panes"][1]["scripts"] == ["STD;VWAP", "STD;Volume%1Delta"]
    assert "order_preset" not in layout_c["panes"][0]
    alp_empty_bp = build_tv_layout_blueprints(
        {"active_session": "OVERNIGHT", "venue": "ALPACA", "venue_profile": "ALPACA_PAPER_1000"}
    )
    assert (
        "order_preset"
        not in next(
            lyt
            for lyt in alp_empty_bp["tradingview_layouts"]
            if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
        )["panes"][0]
    )
    ibkr_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "IBKR",
            "venue_profile": "IBKR_PAPER_4002",
            "tickets": [{"symbol": "NVDA", "side": "BUY"}],
        }
    )
    ibkr_c = next(
        lyt
        for lyt in ibkr_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
    )
    assert ibkr_c["panes"][0]["order_preset"] == "T0_OVERNIGHT_24X5_50BP"
    gr_sell_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "tickets": [],
        },
        grand_ranking={
            "top_candidates": [
                {
                    "symbol": "NVDA",
                    "side": "SELL",
                    "tier": "DECISIVE_TIER_S",
                    "last_price": 140.0,
                    "spread_bps": 4.0,
                }
            ]
        },
    )
    gr_sell_c = next(
        lyt
        for lyt in gr_sell_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
    )
    assert "order_preset" not in gr_sell_c["panes"][0]
    assert gr_sell_c["panes"][0]["order_preset_incompatible_for_venue"] == "ALPACA_PAPER_1000:SELL"
    incompat_bp = build_tv_layout_blueprints(
        {"active_session": "OVERNIGHT", "venue": "ALPACA", "venue_profile": "ALPACA_PAPER_200"}
    )
    incompat_c = next(
        lyt
        for lyt in incompat_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
    )
    assert "order_preset" not in incompat_c["panes"][0]
    assert incompat_c["panes"][0]["order_preset_incompatible_for_venue"] == "ALPACA_PAPER_200"
    sell_ovn_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "tickets": [{"symbol": "NVDA", "side": "SELL"}],
        }
    )
    sell_c = next(
        lyt
        for lyt in sell_ovn_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
    )
    assert "order_preset" not in sell_c["panes"][0]
    assert sell_c["panes"][0]["order_preset_incompatible_for_venue"] == "ALPACA_PAPER_1000:SELL"
    # Phase-4 P1 #1: held BUY ticket must not mask a selected grand_ranking SELL (incl. via movers).
    _sell_cand = {
        "symbol": "NVDA",
        "side": "SELL",
        "confidence_tier": "DECISIVE_TIER_S",
        "last_price": 140.0,
        "spread_bps": 4.0,
    }
    _mixed_doc = {
        "active_session": "OVERNIGHT",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "tickets": [{"symbol": "NVDA", "side": "BUY"}],
    }
    for mixed_bp in (
        build_tv_layout_blueprints(_mixed_doc, grand_ranking={"top_candidates": [_sell_cand]}),
        build_tv_layout_blueprints(
            _mixed_doc, movers={"grand_market_ranking": {"top_candidates": [_sell_cand]}}
        ),
    ):
        mixed_c = next(
            lyt
            for lyt in mixed_bp["tradingview_layouts"]
            if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
        )
        assert "order_preset" not in mixed_c["panes"][0]
        assert mixed_c["panes"][0]["order_preset_incompatible_for_venue"] == (
            "ALPACA_PAPER_1000:SELL"
        )
    # Phase-6 P1 #5: disarmed or symbol-less BUY row must NOT enable Alpaca overnight preset.
    for _bad_ticket in (
        {"symbol": "NVDA", "side": "BUY", "disarmed": True},
        {"side": "BUY"},
    ):
        dis_bp = build_tv_layout_blueprints(
            {
                "active_session": "OVERNIGHT",
                "venue": "ALPACA",
                "venue_profile": "ALPACA_PAPER_1000",
                "tickets": [_bad_ticket],
            }
        )
        dis_c = next(
            lyt
            for lyt in dis_bp["tradingview_layouts"]
            if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
        )
        assert "order_preset" not in dis_c["panes"][0]
        assert dis_c["panes"][0]["order_preset_incompatible_for_venue"] == "ALPACA_PAPER_1000"
    # P1-2: mismatched symbol/tv_symbol referencing disarmed AAPL must not emit BUY preset.
    dis_mm_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "tickets": [{"symbol": "NVDA", "tv_symbol": "NASDAQ:AAPL", "side": "BUY"}],
        },
        grand_ranking={"disarmed_symbols": ["AAPL"]},
    )
    dis_mm_c = next(
        lyt
        for lyt in dis_mm_bp["tradingview_layouts"]
        if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
    )
    assert "order_preset" not in dis_mm_c["panes"][0]
    # Phase-7 P1-2/3/4/5: empty focus suppresses presets/templates; qualified disarms;
    # empty ticker component; mismatched row never mutates shared exchange map.
    empty_ibkr = build_tv_layout_blueprints(
        {"active_session": "OVERNIGHT", "venue": "IBKR", "venue_profile": "IBKR_PAPER_4002"}
    )
    assert empty_ibkr["primary_focus_symbol"] == ""
    assert (
        "order_preset"
        not in next(
            lyt
            for lyt in empty_ibkr["tradingview_layouts"]
            if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
        )["panes"][0]
    )
    empty_scr = build_tv_alert_and_screener_blueprints({"active_session": "RTH"})
    assert empty_scr["tv_alert_v1_templates"] == []
    dis_q_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "tickets": [
                {"symbol": "AAPL", "tv_symbol": "NASDAQ:AAPL", "side": "BUY"},
                {"symbol": "MSFT", "tv_symbol": "NASDAQ:MSFT", "side": "BUY"},
            ],
        },
        grand_ranking={"disarmed_symbols": ["NASDAQ:AAPL"]},
    )
    assert dis_q_bp["primary_focus_symbol"] == "NASDAQ:MSFT"
    empty_tok_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "tickets": [{"symbol": "AAPL", "tv_symbol": "NASDAQ:", "side": "BUY"}],
        }
    )
    assert empty_tok_bp["primary_focus_symbol"] == ""
    assert (
        "order_preset"
        not in next(
            lyt
            for lyt in empty_tok_bp["tradingview_layouts"]
            if lyt["layout_id"] == "LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE"
        )["panes"][0]
    )
    mm_ex_bp = build_tv_layout_blueprints(
        {
            "active_session": "OVERNIGHT",
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "tickets": [
                {"symbol": "AAPL", "tv_symbol": "NYSE:IBM", "side": "SELL"},
                {"symbol": "AAPL", "side": "BUY"},
            ],
        },
        exchange_map={"AAPL": "NASDAQ"},
    )
    assert mm_ex_bp["primary_focus_symbol"] == "NASDAQ:AAPL"
    scr_bp = build_tv_alert_and_screener_blueprints({"active_session": "RTH"})
    z_flag = next(
        f for f in scr_bp["pine_screener_plot_flags"] if f["plot_title"] == "T0_TA14_VWAP_Z_DIST"
    )
    assert z_flag["condition"] == "abs(z) <= 2.0 (anti-chase ceiling)"
    full_pb = render_tv_alerts_and_screener_playbook_markdown(scr_bp)
    z_line = next(ln for ln in full_pb.splitlines() if "T0_TA14_VWAP_Z_DIST" in ln)
    assert z_line.count("|") == 5
    # P1-13/14: retired alias, conflicting, and duplicate watchlist destinations rejected.
    from tier0_sota.tv.tickets import (
        _resolve_authorized_watchlist_id,
        _summarize_tv_cloud_mcp_sync,
        build_tv_upstream_sota_convergence_manifest,
        build_tv_watchlist_sync_payload,
        run_preset_setup_automation,
    )

    assert _resolve_authorized_watchlist_id("357504680", label="test") == "357504680"
    assert _resolve_authorized_watchlist_id("357553990", label="test") == "357553990"
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        _resolve_authorized_watchlist_id("357054653", label="test")
    with pytest.raises(ValueError, match="Conflicting watchlist IDs"):
        _resolve_authorized_watchlist_id("357504680", "357553990", label="test")
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        _summarize_tv_cloud_mcp_sync(
            {"cloud_watchlist": {"id": "357504680"}, "watchlist": {"id": "357054653"}}
        )
    with pytest.raises(ValueError, match="Duplicate watchlist destination"):
        build_tv_watchlist_sync_payload(
            {"active_session": "RTH", "tickets": [], "standby_presets": []},
            sync_receipt={
                "watchlists": {
                    "active": {"watchlist_id": "357504680"},
                    "alert_bound": {"watchlist_id": "357504680"},
                }
            },
        )
    with pytest.raises(ValueError, match="Duplicate watchlist destination"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            watchlist_payload={
                "watchlists": {
                    "active": {"watchlist_id": "357504680"},
                    "alert_bound": {"watchlist_id": "357504680"},
                }
            },
            tv_cloud_sync={"authenticated": True},
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_watchlist_sync_payload(
            {"active_session": "RTH", "tickets": [], "standby_presets": []},
            sync_receipt={
                "watchlists": {"active": {"watchlist_id": "357504680", "id": "357054653"}}
            },
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            watchlist_payload={
                "watchlists": {
                    "active": {"watchlist_id": "357504680"},
                    "alert_bound": {"watchlist_id": "357553990"},
                }
            },
            tv_cloud_sync={"authenticated": True, "cloud_watchlist": {"id": "357054653"}},
        )
    # Phase-4 P1 #2: contradictory aliases rejected in convergence, screener, and layout summary.
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            watchlist_payload={
                "watchlists": {
                    "active": {"watchlist_id": "357504680", "id": "357054653"},
                    "alert_bound": {"watchlist_id": "357553990"},
                }
            },
            tv_cloud_sync={"authenticated": True},
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            watchlist_payload={
                "watchlists": {
                    "active": {"watchlist_id": "357504680"},
                    "alert_bound": {"watchlist_id": "357553990", "id": "357054653"},
                }
            },
            tv_cloud_sync={"authenticated": True},
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_alert_and_screener_blueprints(
            {"active_session": "RTH"},
            watchlist_payload={
                "watchlists": {"active": {"watchlist_id": "357504680", "id": "357054653"}}
            },
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        _summarize_tv_cloud_mcp_sync(
            {
                "cloud_watchlist": {"id": "357504680"},
                "watchlists": {"active": {"cloud_watchlist_id": "357054653"}},
            }
        )
    # Phase-5 P1 #2/#3 & P2 #6: nested alert_bound aliases, paired role checks & active metadata.
    _nested_alert_bad = {
        "authenticated": True,
        "watchlists": {
            "active": {"id": "357504680"},
            "alert_bound": {"id": "357553990"},
        },
        "watchlist_sync_payload": {
            "watchlists": {"alert_bound": {"id": "357054653"}},
        },
    }
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_watchlist_sync_payload(
            {"active_session": "RTH", "tickets": [], "standby_presets": []},
            sync_receipt=_nested_alert_bad,
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            tv_cloud_sync=_nested_alert_bad,
        )
    _pair_bad_wls = {
        "watchlists": {
            "active": {"watchlist_id": "357504680"},
            "alert_bound": {"watchlist_id": "357553990", "id": "357054653"},
        }
    }
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        _summarize_tv_cloud_mcp_sync(_pair_bad_wls)
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_alert_and_screener_blueprints(
            {"active_session": "RTH"}, watchlist_payload=_pair_bad_wls
        )
    _active_meta = _summarize_tv_cloud_mcp_sync(
        {
            "watchlists": {
                "active": {
                    "id": "357504680",
                    "name": "Example",
                    "symbols": ["NASDAQ:NVDA", "AMEX:SPY"],
                }
            }
        }
    )
    assert _active_meta["cloud_watchlist_id"] == "357504680"
    assert _active_meta["cloud_watchlist_name"] is None
    assert _active_meta["cloud_watchlist_symbol_count"] is None
    # Phase-6 P1 #1/#2 & P2 #6: embedded sync/flat nested alert IDs, both payload paths, backfill.
    _embedded_bad_payload = {
        "watchlists": {
            "active": {"id": "357504680"},
            "alert_bound": {"id": "357553990"},
        },
        "tv_cloud_mcp_sync": {"cloud_watchlist_id": "357054653"},
    }
    _embedded_bad_receipt = {
        "authenticated": True,
        "watchlist_sync_payload": _embedded_bad_payload,
    }
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        _summarize_tv_cloud_mcp_sync(_embedded_bad_receipt)
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_watchlist_sync_payload(
            {"active_session": "RTH", "tickets": [], "standby_presets": []},
            sync_receipt=_embedded_bad_receipt,
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_alert_and_screener_blueprints(
            {"active_session": "RTH"}, watchlist_payload=_embedded_bad_payload
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_alert_and_screener_blueprints(
            {"active_session": "RTH"}, watchlist_payload=_nested_alert_bad
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            watchlist_payload=_embedded_bad_payload,
            tv_cloud_sync={"authenticated": True},
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            watchlist_payload=_nested_alert_bad,
            tv_cloud_sync={"authenticated": True},
        )
    with pytest.raises(ValueError, match="Retired watchlist ID"):
        build_tv_upstream_sota_convergence_manifest(
            {"active_session": "RTH", "tickets": []},
            tv_cloud_sync=_embedded_bad_receipt,
        )
    _flat_nested_retired = {
        "watchlist_sync_payload": {
            "watchlist_id": "357504680",
            "alert_bound_watchlist_id": "357054653",
        }
    }
    _flat_nested_dup = {
        "watchlist_sync_payload": {
            "watchlist_id": "357504680",
            "alert_bound_watchlist_id": "357504680",
        }
    }
    _flat_nested_ok = {
        "official_tv_mcp": {
            "endpoint": "https://mcp.tradingview.com/mcp",
            "authenticated": True,
            "status": "OK",
        },
        "watchlist_sync_payload": {
            "watchlist_id": "357504680",
            "alert_bound_watchlist_id": "357553990",
        },
    }
    for _fn_bad in (_flat_nested_retired, _flat_nested_dup):
        _exc = (
            "Retired watchlist ID"
            if _fn_bad is _flat_nested_retired
            else "Duplicate watchlist destination"
        )
        with pytest.raises(ValueError, match=_exc):
            _summarize_tv_cloud_mcp_sync(_fn_bad)
        with pytest.raises(ValueError, match=_exc):
            build_tv_watchlist_sync_payload(
                {"active_session": "RTH", "tickets": [], "standby_presets": []},
                sync_receipt=_fn_bad,
            )
        with pytest.raises(ValueError, match=_exc):
            build_tv_upstream_sota_convergence_manifest(
                {"active_session": "RTH", "tickets": []}, tv_cloud_sync=_fn_bad
            )
    _sync_ok = build_tv_watchlist_sync_payload(
        {"active_session": "RTH", "tickets": [], "standby_presets": []},
        sync_receipt=_flat_nested_ok,
    )
    assert _sync_ok["watchlists"]["active"]["watchlist_id"] == "357504680"
    assert _sync_ok["watchlists"]["alert_bound"]["watchlist_id"] == "357553990"
    _conv_ok = build_tv_upstream_sota_convergence_manifest(
        {"active_session": "RTH", "tickets": []}, tv_cloud_sync=_flat_nested_ok
    )
    _official = _conv_ok["official_tradingview_upstreams"]["tradingview_official_mcp"]
    assert _official["authenticated"] is True
    assert _official["verified_cloud_watchlists"] == {}
    # Only the local destination survives nested input. Never republish personal list contents,
    # names or counts, even when the supplied observation represents an empty list.
    _backfill_meta = _summarize_tv_cloud_mcp_sync(
        {
            "cloud_watchlist": {"id": "357504680"},
            "watchlists": {
                "active": {
                    "id": "357504680",
                    "name": "Example",
                    "symbols": ["NASDAQ:NVDA", "AMEX:SPY"],
                }
            },
        }
    )
    assert _backfill_meta["cloud_watchlist_id"] == "357504680"
    assert _backfill_meta["cloud_watchlist_name"] is None
    assert _backfill_meta["cloud_watchlist_symbol_count"] is None
    _zero_meta = _summarize_tv_cloud_mcp_sync(
        {
            "cloud_watchlist": {"id": "357504680", "symbol_count": 0},
            "watchlists": {
                "active": {"id": "357504680", "name": "Empty", "symbols": ["NASDAQ:NVDA"]}
            },
        }
    )
    assert _zero_meta["cloud_watchlist_id"] == "357504680"
    assert _zero_meta["cloud_watchlist_name"] is None
    assert _zero_meta["cloud_watchlist_symbol_count"] is None
    _empty_list_meta = _summarize_tv_cloud_mcp_sync(
        {
            "cloud_watchlist": {"id": "357504680", "symbols": []},
            "watchlists": {
                "active": {"id": "357504680", "name": "Empty", "symbols": ["NASDAQ:NVDA"]}
            },
        }
    )
    assert _empty_list_meta["cloud_watchlist_id"] == "357504680"
    assert _empty_list_meta["cloud_watchlist_name"] is None
    assert _empty_list_meta["cloud_watchlist_symbol_count"] is None
    # Preserve the destination role while rejecting conflicting nested IDs.
    for _role_doc, _match in (
        (
            {
                "watchlists": {
                    "active": {"id": "357504680"},
                    "alert_bound": {
                        "watchlist_id": "357553990",
                        "alert_bound_watchlist_id": "357054653",
                    },
                }
            },
            "Retired watchlist ID",
        ),
        (
            {
                "watchlists": {
                    "active": {"id": "357504680"},
                    "alert_bound": {"alert_bound_watchlist_id": "357504680"},
                }
            },
            "Duplicate watchlist destination",
        ),
        (
            {
                "watchlists": {
                    "active": {
                        "id": "357504680",
                        "tv_cloud_sync": {"alert_bound_watchlist_id": "357054653"},
                    }
                }
            },
            "Retired watchlist ID",
        ),
    ):
        with pytest.raises(ValueError, match=_match):
            build_tv_upstream_sota_convergence_manifest(
                {"active_session": "RTH", "tickets": []},
                watchlist_payload=_role_doc,
                tv_cloud_sync={"authenticated": True},
            )
        with pytest.raises(ValueError, match=_match):
            build_tv_upstream_sota_convergence_manifest(
                {"active_session": "RTH", "tickets": []},
                tv_cloud_sync={"authenticated": True, "watchlist_sync_payload": _role_doc},
            )
    _deep_meta = _summarize_tv_cloud_mcp_sync(
        {
            "cloud_watchlist": {"id": "357504680"},
            "watchlist_symbols": ["NVDA"],
            "watchlist_sync_payload": {
                "cloud_watchlist": {"id": "357504680", "name": "Desk", "symbols": ["NVDA", "AAPL"]}
            },
        }
    )
    assert _deep_meta["cloud_watchlist_id"] == "357504680"
    assert _deep_meta["cloud_watchlist_name"] is None
    assert _deep_meta["cloud_watchlist_symbol_count"] is None
    _nested_zero = _summarize_tv_cloud_mcp_sync(
        {
            "cloud_watchlist": {"id": "357504680"},
            "watchlist_symbols": ["NVDA"],
            "watchlist_sync_payload": {"cloud_watchlist": {"id": "357504680", "symbols": []}},
        }
    )
    assert _nested_zero["cloud_watchlist_id"] == "357504680"
    assert _nested_zero["cloud_watchlist_name"] is None
    assert _nested_zero["cloud_watchlist_symbol_count"] is None
    # Nested wrappers cannot promote an alert-bound destination into the active role.
    for _wrap_bad in (
        {"cloud_watchlist": {"id": "357504680"}},
        {"watchlist": {"id": "357504680"}},
        {"watchlist_sync_payload": {"watchlist_id": "357504680"}},
        {"tv_cloud_mcp_sync": {"cloud_watchlist_id": "357504680"}},
        {"tv_cloud_sync": {"watchlist_id": "357504680"}},
    ):
        _dup_wrapped = {"watchlists": {"active": {"id": "357504680"}, "alert_bound": _wrap_bad}}
        with pytest.raises(ValueError, match="Duplicate watchlist destination"):
            build_tv_upstream_sota_convergence_manifest(
                {"active_session": "RTH", "tickets": []},
                watchlist_payload=_dup_wrapped,
                tv_cloud_sync={"authenticated": True},
            )
        with pytest.raises(ValueError, match="Duplicate watchlist destination"):
            build_tv_upstream_sota_convergence_manifest(
                {"active_session": "RTH", "tickets": []},
                tv_cloud_sync={"authenticated": True, "watchlist_sync_payload": _dup_wrapped},
            )
    _alert_only_scr = build_tv_alert_and_screener_blueprints(
        {"active_session": "RTH"},
        watchlist_payload={"watchlists": {"alert_bound": {"watchlist": {"id": "357553990"}}}},
    )
    assert _alert_only_scr["native_stock_screener_2_0"]["active_cloud_watchlist_id"] == "unknown"
    for _wrap_key in ("tv_cloud_sync", "tv_cloud_mcp_sync"):
        _deep_flat = _summarize_tv_cloud_mcp_sync(
            {
                "cloud_watchlist": {"id": "357504680"},
                "watchlist_symbols": ["SPY"],
                _wrap_key: {
                    "watchlist_sync_payload": {
                        "watchlist_id": "357504680",
                        "name": "Desk",
                        "symbols": [],
                    }
                },
            }
        )
        assert _deep_flat["cloud_watchlist_id"] == "357504680"
        assert _deep_flat["cloud_watchlist_name"] is None
        assert _deep_flat["cloud_watchlist_symbol_count"] is None
    # P1-12: live_intake=True rejects injected clock before mkdir/pruning.
    import tempfile

    with tempfile.TemporaryDirectory() as _td:
        _guard_dir = Path(_td) / "should_not_exist"
        with pytest.raises(ValueError, match="refuses injected replay clock"):
            run_preset_setup_automation(
                manifest_dir=_guard_dir,
                now_utc=datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
                live_intake=True,
            )
        assert not _guard_dir.exists()


def test_wave1b_pine_v6_parity_collars_htf_idx_1t_aggressor_hud_and_screener() -> None:
    """Pure-upstream companion bans varip/1T hacks and enforces two-index HTF, card & Screener."""
    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    assert pine_files == [PURE_UPSTREAM_PINE]
    src = PURE_UPSTREAM_PINE.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())

    # 1. Zero legacy calc_on_order_fills / varip / 1T tick / strategy.order hacks remain.
    for retired in (
        "calc_on_order_fills",
        "varip ",
        '"1T"',
        "request.security_lower_tf(",
        "strategy.order(",
        "strategy.exit(",
    ):
        assert retired not in code_only, f"Retired Pine hack leaked: {retired}"

    # 2. Pure-upstream two-index non-repainting HTF helper (zero bare unshifted calcRatingAll).
    assert "f_htf_confirm() =>" in src
    assert "[r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]" in src
    assert (
        re.search(
            r'request\.security\([^,\n]+,\s*"5",\s*tvtr\.calcRatingAll\(\)',
            src,
        )
        is None
    )

    # 3. Compact 6-row read-only card + barstate.islast clear + Screener/request budget.
    assert "position.bottom_right" in src
    assert "table.clear(" in src
    assert _estimate_pine_plot_slots(src) == 13 <= 16 <= 64
    req_calls = len(re.findall(r"\brequest\.[a-z_]+\s*\(", code_only))
    assert req_calls == 1 <= 40
    screener_plots = re.findall(
        r'plot\([^\n]*title="(T0_TA14_[A-Z0-9_]+)"[^\n]*display=display\.data_window',
        src,
    )
    assert len(screener_plots) == 5
