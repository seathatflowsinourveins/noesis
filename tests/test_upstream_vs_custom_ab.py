"""Tests for Wave 34 Pure-Upstream Pine v6 Companion & Strict-PIT Causal A/B Pruning Engine."""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
import re
import tomllib
from datetime import UTC, datetime, timedelta
from decimal import Context, Decimal, Inexact, localcontext
from pathlib import Path
from typing import Any

import pytest

from tier0_sota import risk as risk_kernel
from tier0_sota.tv import upstream_vs_custom_ab as ab_mod
from tier0_sota.tv.upstream_vs_custom_ab import (
    ARM_A_PURE_UPSTREAM,
    ARM_B_LEGACY_CUSTOM,
    EXPECTED_RISK_KERNEL_SHA256,
    INSUFFICIENT_SAMPLE,
    KEEP_CUSTOM_PROVEN_EDGE,
    LIVE_EXECUTION_ENABLED,
    MAC_BROKER_PORTS,
    MIN_INDEPENDENT_CLUSTERS,
    ORDER_ELIGIBLE,
    OUTCOME_EXPIRED_UNRESOLVED,
    OUTCOME_MATURE,
    OUTCOME_PENDING,
    PAPER_ONLY,
    PRUNE_CUSTOM_USE_PURE_UPSTREAM,
    SCHEMA_VERSION,
    SEMI_AUTO_CONFIRMED,
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    ArmObservation,
    CausalABValidationError,
    PairedSignalRecord,
    RiskKernelImmutabilityError,
    clustered_paired_bootstrap_ci_95,
    compute_manifest_hmac_sha256,
    compute_manifest_sha256,
    evaluate_upstream_vs_custom_ab,
    paired_bootstrap_ci_95,
    verify_manifest_against_records,
    verify_manifest_sha256,
    verify_risk_kernel_sha256,
    wilson_ci_95,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PURE_UPSTREAM_PINE = REPO_ROOT / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
RETIRED_LEGACY_PINES = (
    REPO_ROOT / "pine" / "tier0_omni_sota_24x5.pine",
    REPO_ROOT / "pine" / "tier0_sota_strategy_24x5.pine",
    REPO_ROOT / "pine" / "tier0_darkpool_uv_buildup.pine",
    REPO_ROOT / "pine" / "tier0_market_regime.pine",
)
UPSTREAM_MAP_TOML = REPO_ROOT / "upstream-map.toml"

AS_OF_UTC = datetime(2026, 12, 16, 20, 0, 0, tzinfo=UTC)
TEST_HMAC_KEY = b"external-w34-audit-hmac-key-01"
_NYSE_DAYS_BEFORE_AS_OF = tuple(
    d for d in ab_mod._nyse_valid_days_span(2025, 2027) if d <= AS_OF_UTC.date()
)


@pytest.fixture(autouse=True)
def _pin_wall_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin private wall clock to AS_OF_UTC for deterministic offline verification."""
    monkeypatch.setattr(ab_mod, "_wall_clock_utc", lambda: AS_OF_UTC)


def _estimate_pine_plot_slots(src: str) -> int:
    """Mirror TradingView Pine v6 runtime plot-slot budget counter."""
    weights = {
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
        match = re.match(
            r"^(plot|plotshape|plotchar|plotbar|plotcandle|bgcolor|barcolor|fill|alertcondition)\s*\(",
            code,
        )
        if not match:
            continue
        fn = match.group(1)
        total += weights[fn]
        if fn in {"plot", "plotshape", "plotchar", "plotbar", "plotcandle"}:
            cm = re.search(r"\bcolor\s*=\s*([^,)]+(?:\([^)]*\))?)", code)
            if cm:
                c_expr = cm.group(1).strip()
                if not c_expr.startswith("color.") or "?" in c_expr:
                    total += 1
    return total


def _discover_pinescript_mcp_catalog() -> Path | None:
    env_path = os.environ.get("TIER0_PINE_V6_FUNCTIONS_JSON", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    uv_cache = Path.home() / ".cache" / "uv" / "archive-v0"
    if uv_cache.is_dir():
        matches = sorted(
            uv_cache.glob(
                "*/lib/python*/site-packages/pinescript_mcp/docs/reference/pine_v6_functions.json"
            )
        )
        if matches:
            return matches[-1]
    return None


def _make_pair(
    idx: int,
    *,
    track: str = TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    side: str = "LONG",
    symbol: str = "NVDA",
    arm_a_gross: str = "40.0",
    arm_a_spread: str = "4.0",
    arm_a_borrow: str = "0.0",
    arm_a_label: str = "EARLY_IGNITION",
    arm_a_triggered: bool = True,
    arm_b_gross: str = "65.0",
    arm_b_spread: str = "4.0",
    arm_b_borrow: str = "0.0",
    arm_b_label: str = "EARLY_IGNITION",
    arm_b_triggered: bool = True,
    mature: bool = True,
    outcome_status: str | None = None,
    decision_ts: datetime | None = None,
    horizon_min: int = 15,
    is_synthetic_duplicate: bool = False,
) -> dict[str, Any]:
    """Construct a strict-PIT, non-overlapping causal paired A/B observation dict."""
    resolved_status = (
        outcome_status
        if outcome_status is not None
        else (OUTCOME_MATURE if mature else OUTCOME_PENDING)
    )
    if decision_ts is None:
        if resolved_status == OUTCOME_MATURE:
            # Space mature pairs across distinct valid NYSE trading days (15:00 UTC = 10:00 EST)
            trade_day = _NYSE_DAYS_BEFORE_AS_OF[-(idx + 1)]
            decision_ts = datetime(
                trade_day.year, trade_day.month, trade_day.day, 15, 0, tzinfo=UTC
            )
        elif resolved_status == OUTCOME_EXPIRED_UNRESOLVED:
            # Past-due unresolved signal (e.g. LULD halt / delisting / feed gap) at 16:00 UTC
            trade_day = _NYSE_DAYS_BEFORE_AS_OF[-(idx + 1)]
            decision_ts = datetime(
                trade_day.year, trade_day.month, trade_day.day, 16, 0, tzinfo=UTC
            )
        else:
            # Fresh pending pair: decision just occurred; outcome_due strictly > AS_OF_UTC
            decision_ts = AS_OF_UTC - timedelta(seconds=(idx + 1) * 5)
    bar_close_ts = decision_ts - timedelta(seconds=1)
    outcome_due_ts = decision_ts + timedelta(minutes=horizon_min)
    is_mat = resolved_status == OUTCOME_MATURE
    outcome_ts = outcome_due_ts if is_mat else None

    def _arm_doc(
        arm_name: str,
        triggered: bool,
        gross: str,
        spread: str,
        borrow: str,
        label: str,
    ) -> dict[str, Any]:
        if not is_mat:
            return {
                "arm": arm_name,
                "triggered": triggered,
                "gross_return_bps": None,
                "spread_bps": "0",
                "borrow_bps": "0",
                "fee_slippage_bps": "0",
                "outcome_label": None,
            }
        if not triggered:
            return {
                "arm": arm_name,
                "triggered": False,
                "gross_return_bps": "0",
                "spread_bps": "0",
                "borrow_bps": "0",
                "fee_slippage_bps": "0",
                "outcome_label": "ABSTAINED",
            }
        return {
            "arm": arm_name,
            "triggered": True,
            "gross_return_bps": gross,
            "spread_bps": spread,
            "borrow_bps": borrow,
            "fee_slippage_bps": "0",
            "outcome_label": label,
        }

    return {
        "pair_id": f"{track[:7]}-{resolved_status[:3]}-{idx:04d}",
        "symbol": symbol,
        "track": track,
        "side": side,
        "bar_close_ts_utc": bar_close_ts.isoformat(),
        "decision_ts_utc": decision_ts.isoformat(),
        "outcome_due_ts_utc": outcome_due_ts.isoformat(),
        "mature": is_mat,
        "outcome_status": resolved_status,
        "outcome_ts_utc": outcome_ts.isoformat() if outcome_ts is not None else None,
        "is_synthetic_duplicate": is_synthetic_duplicate,
        "arm_a": _arm_doc(
            ARM_A_PURE_UPSTREAM,
            arm_a_triggered,
            arm_a_gross,
            arm_a_spread,
            arm_a_borrow,
            arm_a_label,
        ),
        "arm_b": _arm_doc(
            ARM_B_LEGACY_CUSTOM,
            arm_b_triggered,
            arm_b_gross,
            arm_b_spread,
            arm_b_borrow,
            arm_b_label,
        ),
    }


# ── 1. Pure-Upstream Pine v6 Companion Invariants & Rule-612 Golden Parity ──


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
    upstream_doc = tomllib.loads(UPSTREAM_MAP_TOML.read_text(encoding="utf-8"))
    admitted = {
        entry.split(" ", 1)[0].strip()
        for entry in upstream_doc["official_upstream_org_audit"]["tradingview_active_admitted"]
    }
    for lib_id, _ in imports:
        assert lib_id in admitted, f"Unadmitted library: {lib_id}"

    for legacy_path in RETIRED_LEGACY_PINES:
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
    assert verify_risk_kernel_sha256() == EXPECTED_RISK_KERNEL_SHA256
    # Verify risk.py Rule-612 boundary quantization still operates cleanly
    assert risk_kernel.compute_capped_stop_price(Decimal("142.50"), "LONG") == Decimal("139.65")
    assert risk_kernel.compute_capped_stop_price(Decimal("0.5000"), "LONG") == Decimal("0.4900")
    with pytest.raises(ValueError):
        risk_kernel.compute_capped_stop_price(Decimal("0.0001"), "LONG")


def test_pure_upstream_pine_builtins_against_pinescript_mcp_catalog() -> None:
    """Validate every Pine v6 builtin call against MIT pinescript-mcp==0.7.7 catalog."""
    catalog_path = _discover_pinescript_mcp_catalog()
    if catalog_path is None:
        pytest.skip("MIT pinescript-mcp==0.7.7 catalog unavailable in offline environment")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    funcs = set(catalog["functions"])
    namespaces = sorted((str(x) for x in catalog["namespaces"]), key=len, reverse=True)
    ns_pat = "|".join(re.escape(ns) for ns in namespaces)
    call_re = re.compile(rf"(?<![A-Za-z0-9_.])((?:{ns_pat})\.[A-Za-z_][A-Za-z0-9_]*)\s*\(")

    stripped = "\n".join(
        line.split("//", 1)[0]
        for line in PURE_UPSTREAM_PINE.read_text(encoding="utf-8").splitlines()
    )
    calls = sorted(set(call_re.findall(stripped)))
    assert len(calls) >= 15
    bad = [c for c in calls if c not in funcs]
    assert bad == [], f"Unknown Pine v6 builtins in pure_upstream companion: {bad}"


# ── 2. Statistical Primitives (Wilson 95% CI & Clustered Paired Bootstrap) ──


def test_wilson_ci_95_exact_bounds_and_edge_cases() -> None:
    """Wilson 95% CI matches closed-form bounds and stays strictly within [0, 1]."""
    assert wilson_ci_95(0, 0) == (None, None)

    lo_zero, hi_zero = wilson_ci_95(0, 30)
    assert lo_zero == Decimal("0.000000")
    assert hi_zero is not None and Decimal("0.11") < hi_zero < Decimal("0.12")

    lo_full, hi_full = wilson_ci_95(30, 30)
    assert hi_full == Decimal("1.000000")
    assert lo_full is not None and Decimal("0.88") < lo_full < Decimal("0.89")

    lo_half, hi_half = wilson_ci_95(50, 100)
    assert lo_half is not None and hi_half is not None
    assert Decimal("0.40") < lo_half < Decimal("0.41")
    assert Decimal("0.59") < hi_half < Decimal("0.60")

    with pytest.raises(CausalABValidationError):
        wilson_ci_95(-1, 10)
    with pytest.raises(CausalABValidationError):
        wilson_ci_95(11, 10)


def test_paired_and_clustered_bootstrap_ci_95_determinism_and_cluster_floor() -> None:
    """Bootstrap enforces >=20 independent clusters, is deterministic, and exact on constants."""
    assert paired_bootstrap_ci_95([], n_resamples=1000, seed=42) == (None, None)
    assert paired_bootstrap_ci_95([Decimal("50")] * 19, n_resamples=1000) == (None, None)
    assert clustered_paired_bootstrap_ci_95([[Decimal("50")] * 15] * 2, n_resamples=1000) == (
        None,
        None,
    )

    const_deltas = [Decimal("12.50")] * 35
    lo_c, hi_c = paired_bootstrap_ci_95(const_deltas, n_resamples=1000, seed=42)
    assert lo_c == Decimal("12.5000")
    assert hi_c == Decimal("12.5000")

    zero_deltas = [Decimal("0")] * 35
    lo_z, hi_z = paired_bootstrap_ci_95(zero_deltas, n_resamples=1000, seed=42)
    assert lo_z == Decimal("0.0000")
    assert hi_z == Decimal("0.0000")

    mixed = [Decimal(str((i % 5) * 10 - 15)) for i in range(40)]
    r1 = paired_bootstrap_ci_95(mixed, n_resamples=1500, seed=20261216)
    r2 = paired_bootstrap_ci_95(mixed, n_resamples=1500, seed=20261216)
    assert r1 == r2
    assert r1[0] is not None and r1[1] is not None and r1[0] < r1[1]


# ── 3. Governance Verdict Decision Table & EXPIRED_UNRESOLVED Attrition ─────


def test_verdict_insufficient_sample_below_30_mature() -> None:
    """Fails closed to INSUFFICIENT_SAMPLE when mature_n < 30 even with strong edge."""
    records = [_make_pair(i, arm_a_gross="20", arm_b_gross="120") for i in range(29)]
    manifest = evaluate_upstream_vs_custom_ab(
        records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1 = manifest["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    t2 = manifest["tracks"][TRACK_2_SMALL_CAP_EARLY_EXTREME]

    assert t1["mature_n"] == 29
    assert t1["verdict"] == INSUFFICIENT_SAMPLE
    assert "MATURE_N_BELOW_30" in t1["verdict_reasons"]
    assert t2["mature_n"] == 0
    assert t2["verdict"] == INSUFFICIENT_SAMPLE
    assert verify_manifest_sha256(manifest, hmac_key=TEST_HMAC_KEY) is True
    assert verify_manifest_against_records(manifest, records, hmac_key=TEST_HMAC_KEY) is True


def test_verdict_coverage_gate_with_fresh_pending_and_historical_expired_unresolved() -> None:
    """Coverage gate fires on both fresh PENDING and historical EXPIRED_UNRESOLVED attrition."""
    # Case A: 30 mature + 21 EXPIRED_UNRESOLVED (e.g. LULD halts/delistings) -> 30/51 = 58.82% < 60%
    mature_30 = [_make_pair(i, arm_a_gross="20", arm_b_gross="120") for i in range(30)]
    expired_21 = [
        _make_pair(
            j,
            symbol=f"HALT{j:02d}",
            outcome_status=OUTCOME_EXPIRED_UNRESOLVED,
            mature=False,
        )
        for j in range(21)
    ]
    manifest_exp = evaluate_upstream_vs_custom_ab(
        [*mature_30, *expired_21], evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_exp = manifest_exp["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_exp["mature_n"] == 30
    assert t1_exp["expired_unresolved_n"] == 21
    assert Decimal(t1_exp["coverage_ratio"]) < Decimal("0.60")
    assert t1_exp["verdict"] == INSUFFICIENT_SAMPLE
    assert "COVERAGE_BELOW_60_PCT" in t1_exp["verdict_reasons"]
    assert verify_manifest_against_records(
        manifest_exp, [*mature_30, *expired_21], hmac_key=TEST_HMAC_KEY
    )

    # Case B: exact 60% boundary with balanced attrition (both arms triggered equally on expired)
    boundary_records = [*mature_30, *expired_21[:-1]]  # 30/50 = 0.600000
    manifest_ok = evaluate_upstream_vs_custom_ab(
        boundary_records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_ok = manifest_ok["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_ok["coverage_ratio"] == "0.600000"
    assert t1_ok["verdict"] == KEEP_CUSTOM_PROVEN_EDGE

    # Case C: survivorship-bias guard — Arm B triggers on MORE unresolved halted tickers than Arm A!
    biased_expired = [
        _make_pair(
            j,
            symbol=f"DLST{j:02d}",
            outcome_status=OUTCOME_EXPIRED_UNRESOLVED,
            mature=False,
            arm_a_triggered=False,
            arm_b_triggered=True,
        )
        for j in range(3)
    ]
    manifest_bias = evaluate_upstream_vs_custom_ab(
        [*mature_30, *biased_expired], evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_bias = manifest_bias["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_bias["arm_a_expired_triggered_n"] == 0
    assert t1_bias["arm_b_expired_triggered_n"] == 3
    assert t1_bias["verdict"] == PRUNE_CUSTOM_USE_PURE_UPSTREAM
    assert "CUSTOM_INCREASES_UNRESOLVED_ATTRITION" in t1_bias["verdict_reasons"]

    # Case D: fresh PENDING records also lower coverage below 60%
    fresh_pending_21 = [_make_pair(30 + j, symbol=f"PEND{j:02d}", mature=False) for j in range(21)]
    manifest_pend = evaluate_upstream_vs_custom_ab(
        [*mature_30, *fresh_pending_21], evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    assert manifest_pend["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["verdict"] == (
        INSUFFICIENT_SAMPLE
    )


def test_verdict_prune_when_ci_low_non_positive() -> None:
    """Emits PRUNE_CUSTOM_USE_PURE_UPSTREAM when paired 95% CI lower bound <= 0."""
    records: list[dict[str, Any]] = []
    for i in range(36):
        b_gross = "82" if i % 2 == 0 else "2"
        records.append(
            _make_pair(
                i,
                track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                arm_a_gross="40",
                arm_b_gross=b_gross,
                arm_a_label="EARLY_IGNITION",
                arm_b_label="EARLY_IGNITION" if i % 2 == 0 else "NEUTRAL_FLAT",
            )
        )
    manifest = evaluate_upstream_vs_custom_ab(
        records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1 = manifest["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1["mature_n"] == 36
    assert Decimal(t1["paired_delta"]["ci_low_bps"]) <= Decimal("0")
    assert t1["verdict"] == PRUNE_CUSTOM_USE_PURE_UPSTREAM
    assert "PAIRED_DELTA_CI_LOW_NON_POSITIVE" in t1["verdict_reasons"]


def test_verdict_prune_when_custom_increases_chase_trap_rate_despite_positive_ci() -> None:
    """Emits PRUNE_CUSTOM_USE_PURE_UPSTREAM if Arm B raises chase-trap rate even if ci_low > 0."""
    records: list[dict[str, Any]] = []
    for i in range(35):
        a_is_trap = i == 0
        b_is_trap = i < 3
        records.append(
            _make_pair(
                i,
                track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
                symbol="SMCP",
                arm_a_gross="-15" if a_is_trap else "30",
                arm_a_spread="8",
                arm_a_borrow="2",
                arm_a_label="CHASE_TRAP" if a_is_trap else "EARLY_IGNITION",
                arm_b_gross="-10" if b_is_trap else "130",
                arm_b_spread="8",
                arm_b_borrow="2",
                arm_b_label="CHASE_TRAP" if b_is_trap else "EARLY_IGNITION",
            )
        )
    manifest = evaluate_upstream_vs_custom_ab(
        records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t2 = manifest["tracks"][TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert Decimal(t2["paired_delta"]["ci_low_bps"]) > Decimal("0")
    assert Decimal(t2["arm_b"]["chase_trap_rate"]) > Decimal(t2["arm_a"]["chase_trap_rate"])
    assert t2["verdict"] == PRUNE_CUSTOM_USE_PURE_UPSTREAM
    assert "CUSTOM_INCREASES_CHASE_TRAP_RATE" in t2["verdict_reasons"]


def test_verdict_keep_custom_tracks_isolated_canonical_decimals_and_context_independence() -> None:
    """Tracks evaluate independently; input hash normalizes decimal scales & ignores ambient ctx."""
    t1_records = [
        _make_pair(
            i,
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            symbol="AMD",
            side="SHORT",
            arm_a_gross="-5" if i < 6 else ("-10" if i < 9 else "50.0"),
            arm_a_spread="5",
            arm_a_borrow="10",
            arm_a_label="FALSE_ALARM" if i < 6 else ("CHASE_TRAP" if i < 9 else "EARLY_IGNITION"),
            arm_b_gross="0" if i < 3 else ("-5" if i < 5 else "95.0"),
            arm_b_spread="5",
            arm_b_borrow="10",
            arm_b_label="FALSE_ALARM" if i < 3 else ("CHASE_TRAP" if i < 5 else "EARLY_IGNITION"),
        )
        for i in range(32)
    ]
    t2_records = [
        _make_pair(
            i,
            track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
            symbol="SMCP",
            arm_a_gross="90",
            arm_a_spread="12",
            arm_a_borrow="0",
            arm_a_label="EARLY_IGNITION",
            arm_b_gross="60",
            arm_b_spread="12",
            arm_b_borrow="0",
            arm_b_label="NEUTRAL_FLAT" if i < 10 else "EARLY_IGNITION",
        )
        for i in range(30)
    ]

    all_recs = [*t1_records, *t2_records]
    manifest = evaluate_upstream_vs_custom_ab(
        all_recs, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    assert verify_manifest_sha256(manifest, hmac_key=TEST_HMAC_KEY) is True
    assert verify_manifest_against_records(manifest, all_recs, hmac_key=TEST_HMAC_KEY) is True
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["paper_only"] is PAPER_ONLY
    assert manifest["live_execution_enabled"] is LIVE_EXECUTION_ENABLED
    assert manifest["order_eligible"] is ORDER_ELIGIBLE
    assert manifest["semi_auto_confirmed"] is SEMI_AUTO_CONFIRMED
    assert manifest["mac_broker_ports"] == MAC_BROKER_PORTS

    t1 = manifest["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1["verdict"] == KEEP_CUSTOM_PROVEN_EDGE
    assert Decimal(t1["paired_delta"]["ci_low_bps"]) > Decimal("0")
    assert t1["arm_a"]["false_alarm_rate"] == "0.187500"
    assert t1["arm_b"]["false_alarm_rate"] == "0.093750"
    assert Decimal(t1["arm_b"]["chase_trap_rate"]) <= Decimal(t1["arm_a"]["chase_trap_rate"])

    t2 = manifest["tracks"][TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert t2["verdict"] == PRUNE_CUSTOM_USE_PURE_UPSTREAM
    assert t2["arm_a"]["mean_net_bps"] == "78.0000"
    assert t2["arm_b"]["mean_net_bps"] == "48.0000"
    assert t2["paired_delta"]["mean_delta_bps"] == "-30.0000"

    # Scale-invariant input_records_sha256: "50.000" hashes identically to "50.0"
    rescaled_recs = copy.deepcopy(all_recs)
    rescaled_recs[10]["arm_a"]["gross_return_bps"] = "50.000"
    rescaled_recs[10]["arm_b"]["gross_return_bps"] = "95.0000"
    manifest_rescaled = evaluate_upstream_vs_custom_ab(
        list(reversed(rescaled_recs)), evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    assert manifest_rescaled["input_records_sha256"] == manifest["input_records_sha256"]
    assert manifest_rescaled["manifest_sha256"] == manifest["manifest_sha256"]

    # Ambient Decimal context sabotage (low prec + Inexact trap) yields bit-identical seal
    with localcontext(Context(prec=4, traps=[Inexact])):
        manifest_sabotaged = evaluate_upstream_vs_custom_ab(
            all_recs, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
        )
    assert manifest_sabotaged["manifest_sha256"] == manifest["manifest_sha256"]


def test_borrow_and_spread_costs_can_flip_custom_gross_edge_to_prune() -> None:
    """Higher spread/borrow cost on Arm B turns positive gross edge into negative net expectancy."""
    records = [
        _make_pair(
            i,
            side="SHORT",
            arm_a_gross="60",
            arm_a_spread="4",
            arm_a_borrow="6",
            arm_b_gross="75",
            arm_b_spread="15",
            arm_b_borrow="25",
        )
        for i in range(30)
    ]
    manifest = evaluate_upstream_vs_custom_ab(
        records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1 = manifest["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1["arm_a"]["mean_net_bps"] == "50.0000"
    assert t1["arm_b"]["mean_net_bps"] == "35.0000"
    assert t1["paired_delta"]["mean_delta_bps"] == "-15.0000"
    assert t1["verdict"] == PRUNE_CUSTOM_USE_PURE_UPSTREAM


def test_cluster_floor_20_blocks_intraday_inflation_and_uses_nyse_calendar() -> None:
    """P1-3 & P2: always cluster by NYSE 24x5 session date; strictly monotone; zero holiday bugs."""
    # Exact P1-3 repro #1: 30 consecutive 5-min windows in ONE session -> G=1, INSUFFICIENT_SAMPLE!
    one_day_t0 = datetime(2026, 12, 16, 14, 30, 0, tzinfo=UTC)
    intraday_30 = [
        _make_pair(
            i,
            symbol=f"INT{i:02d}",
            decision_ts=one_day_t0 + timedelta(minutes=i * 6),
            horizon_min=5,
            arm_a_gross="20",
            arm_b_gross="65",
        )
        for i in range(30)
    ]
    manifest_1d = evaluate_upstream_vs_custom_ab(
        intraday_30, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_1d = manifest_1d["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_1d["bootstrap_mode"] == "session_date_cluster"
    assert t1_1d["cluster_count"] == 1
    assert t1_1d["verdict"] == INSUFFICIENT_SAMPLE
    assert f"INDEPENDENT_CLUSTERS_BELOW_{MIN_INDEPENDENT_CLUSTERS}" in t1_1d["verdict_reasons"]
    assert verify_manifest_sha256(manifest_1d, hmac_key=TEST_HMAC_KEY) is True

    # Exact P1-3 repro #2: monotonicity (19 NYSE days -> G=19 INSUFFICIENT; 20 days -> G=20)
    def _multi_day_pairs(num_days: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx_d in range(num_days):
            d = _NYSE_DAYS_BEFORE_AS_OF[-(idx_d + 1)]
            out.append(
                _make_pair(
                    idx_d * 2,
                    symbol="NVDA",
                    decision_ts=datetime(d.year, d.month, d.day, 15, 0, tzinfo=UTC),
                    arm_a_gross="30",
                    arm_b_gross="80",
                )
            )
            out.append(
                _make_pair(
                    idx_d * 2 + 1,
                    symbol="AMD",
                    decision_ts=datetime(d.year, d.month, d.day, 16, 0, tzinfo=UTC),
                    arm_a_gross="30",
                    arm_b_gross="80",
                )
            )
        return out

    m19 = evaluate_upstream_vs_custom_ab(
        _multi_day_pairs(19), evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_19 = m19["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_19["bootstrap_mode"] == "session_date_cluster"
    assert t1_19["cluster_count"] == 19
    assert t1_19["verdict"] == INSUFFICIENT_SAMPLE
    assert f"INDEPENDENT_CLUSTERS_BELOW_{MIN_INDEPENDENT_CLUSTERS}" in t1_19["verdict_reasons"]

    m20 = evaluate_upstream_vs_custom_ab(
        _multi_day_pairs(20), evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_20 = m20["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_20["bootstrap_mode"] == "session_date_cluster"
    assert t1_20["cluster_count"] == 20
    assert t1_20["verdict"] == KEEP_CUSTOM_PROVEN_EDGE
    assert t1_20["paired_delta"]["confidence_level"] == "0.975"
    assert verify_manifest_against_records(m20, _multi_day_pairs(20), hmac_key=TEST_HMAC_KEY)

    # UTC-midnight crossing (18:55 ET = 23:55 UTC & 19:05 ET = 00:05 UTC) stays 1 NYSE session
    ny_utc_cross: list[dict[str, Any]] = []
    for idx_d in range(20):
        d = _NYSE_DAYS_BEFORE_AS_OF[-(idx_d + 2)]  # strictly before AS_OF_UTC (20:00 UTC Dec 16)
        base_1855_et = datetime(d.year, d.month, d.day, 23, 55, 0, tzinfo=UTC)
        ny_utc_cross.append(
            _make_pair(
                idx_d * 2,
                symbol="NVDA",
                decision_ts=base_1855_et,
                arm_a_gross="30",
                arm_b_gross="80",
            )
        )
        ny_utc_cross.append(
            _make_pair(
                idx_d * 2 + 1,
                symbol="AMD",
                decision_ts=base_1855_et + timedelta(minutes=10),
                arm_a_gross="30",
                arm_b_gross="80",
            )
        )
    m_utc = evaluate_upstream_vs_custom_ab(
        ny_utc_cross, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    assert m_utc["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["cluster_count"] == 20

    # P2 NYSE calendar rollover: Fri >=20:00 ET -> Mon; Thu Dec 24 20:05 ET -> Mon Dec 28
    fri_2005_et = datetime(2026, 12, 19, 1, 5, 0, tzinfo=UTC)  # Fri Dec 18 20:05 EST
    mon_1000_et = datetime(2026, 12, 21, 15, 0, 0, tzinfo=UTC)  # Mon Dec 21 10:00 EST
    assert ab_mod._ny_24x5_session_date(fri_2005_et) == ab_mod._ny_24x5_session_date(mon_1000_et)
    assert ab_mod._ny_24x5_session_date(fri_2005_et).isoformat() == "2026-12-21"
    xmas_eve_2005_et = datetime(2026, 12, 25, 1, 5, 0, tzinfo=UTC)  # Thu Dec 24 20:05 EST
    assert ab_mod._ny_24x5_session_date(xmas_eve_2005_et).isoformat() == "2026-12-28"

    # Cross-day overlapping forward windows (26h horizon across 30 days) union into G=1 via SciPy!
    chained_cross_day = [
        _make_pair(
            d,
            symbol=f"SWG{d:02d}",
            decision_ts=AS_OF_UTC - timedelta(days=d + 2),
            horizon_min=26 * 60,
            arm_a_gross="20",
            arm_b_gross="70" if d % 3 else "45",
        )
        for d in range(30)
    ]
    manifest_chained = evaluate_upstream_vs_custom_ab(
        chained_cross_day, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1_chained = manifest_chained["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_chained["bootstrap_mode"] == "session_date_cluster"
    assert t1_chained["cluster_count"] == 1
    assert t1_chained["verdict"] == INSUFFICIENT_SAMPLE
    assert f"INDEPENDENT_CLUSTERS_BELOW_{MIN_INDEPENDENT_CLUSTERS}" in t1_chained["verdict_reasons"]
    assert verify_manifest_against_records(
        manifest_chained, chained_cross_day, hmac_key=TEST_HMAC_KEY
    )


# ── 4. Strict-PIT Causal, Horizon-Bound, Overlap, Duplicate & Wall-Clock Guards


@pytest.mark.parametrize(
    ("label", "mutator", "expected_match"),
    [
        ("missing_decision_ts", lambda r: {**r, "decision_ts_utc": None}, "decision_ts_utc"),
        (
            "naive_decision_ts",
            lambda r: {**r, "decision_ts_utc": "2026-12-16T15:00:00"},
            "timezone-aware",
        ),
        ("missing_bar_close_ts", lambda r: {**r, "bar_close_ts_utc": None}, "bar_close_ts_utc"),
        (
            "missing_outcome_due_ts",
            lambda r: {**r, "outcome_due_ts_utc": None},
            "outcome_due_ts_utc",
        ),
        (
            "outcome_due_le_decision",
            lambda r: {**r, "outcome_due_ts_utc": r["decision_ts_utc"]},
            "outcome_due_ts_utc",
        ),
        (
            "bar_close_after_decision",
            lambda r: {
                **r,
                "bar_close_ts_utc": (
                    datetime.fromisoformat(r["decision_ts_utc"]) + timedelta(seconds=10)
                ).isoformat(),
            },
            "bar_close_ts_utc",
        ),
        (
            "decision_in_future",
            lambda r: {
                **r,
                "decision_ts_utc": (AS_OF_UTC + timedelta(minutes=1)).isoformat(),
                "bar_close_ts_utc": (AS_OF_UTC + timedelta(seconds=30)).isoformat(),
                "outcome_due_ts_utc": (AS_OF_UTC + timedelta(minutes=16)).isoformat(),
                "outcome_ts_utc": (AS_OF_UTC + timedelta(minutes=16)).isoformat(),
            },
            "future",
        ),
        ("mature_missing_outcome_ts", lambda r: {**r, "outcome_ts_utc": None}, "outcome_ts_utc"),
        (
            "non_causal_outcome_le_decision",
            lambda r: {**r, "outcome_ts_utc": r["decision_ts_utc"]},
            "strictly after",
        ),
        (
            "outcome_before_due_horizon_truncation",
            lambda r: {
                **r,
                "outcome_ts_utc": (
                    datetime.fromisoformat(r["decision_ts_utc"]) + timedelta(seconds=30)
                ).isoformat(),
            },
            "outcome_due_ts_utc",
        ),
        (
            "outcome_in_future",
            lambda r: {**r, "outcome_ts_utc": (AS_OF_UTC + timedelta(seconds=1)).isoformat()},
            "future",
        ),
        (
            "synthetic_duplicate_flag",
            lambda r: {**r, "is_synthetic_duplicate": True},
            "synthetic duplicate",
        ),
        (
            "negative_spread",
            lambda r: {**r, "arm_a": {**r["arm_a"], "spread_bps": "-1"}},
            "spread_bps",
        ),
        (
            "negative_borrow",
            lambda r: {**r, "arm_b": {**r["arm_b"], "borrow_bps": "-0.5"}},
            "borrow_bps",
        ),
        (
            "bool_as_return",
            lambda r: {**r, "arm_a": {**r["arm_a"], "gross_return_bps": True}},
            "bool",
        ),
        (
            "nan_return",
            lambda r: {**r, "arm_b": {**r["arm_b"], "gross_return_bps": "NaN"}},
            "finite",
        ),
        (
            "underscore_decimal",
            lambda r: {**r, "arm_b": {**r["arm_b"], "gross_return_bps": "1_000"}},
            "canonical decimal",
        ),
        (
            "excessive_scale_decimal",
            lambda r: {**r, "arm_a": {**r["arm_a"], "gross_return_bps": "1.1234567890123"}},
            "precision exceeds",
        ),
        (
            "early_ignition_negative_return",
            lambda r: {
                **r,
                "arm_a": {
                    **r["arm_a"],
                    "gross_return_bps": "-500",
                    "outcome_label": "EARLY_IGNITION",
                },
            },
            "EARLY_IGNITION",
        ),
        (
            "chase_trap_positive_net",
            lambda r: {
                **r,
                "arm_b": {
                    **r["arm_b"],
                    "gross_return_bps": "200",
                    "spread_bps": "4",
                    "outcome_label": "CHASE_TRAP",
                },
            },
            "CHASE_TRAP",
        ),
        (
            "swapped_arm_tags",
            lambda r: {**r, "arm_a": {**r["arm_a"], "arm": ARM_B_LEGACY_CUSTOM}},
            "ARM_A_PURE_UPSTREAM",
        ),
        (
            "untriggered_nonzero_return",
            lambda r: {
                **r,
                "arm_a": {
                    **r["arm_a"],
                    "triggered": False,
                    "gross_return_bps": "10",
                    "outcome_label": "ABSTAINED",
                },
            },
            "untriggered",
        ),
        (
            "pending_with_outcome_ts",
            lambda r: {**r, "mature": False, "outcome_status": OUTCOME_PENDING},
            "PENDING",
        ),
        (
            "mature_status_conflict",
            lambda r: {**r, "mature": True, "outcome_status": OUTCOME_EXPIRED_UNRESOLVED},
            "conflicts",
        ),
        (
            "float_return_rejected",
            lambda r: {**r, "arm_a": {**r["arm_a"], "gross_return_bps": 0.1}},
            "cannot be float",
        ),
        (
            "early_ignition_negative_net_rejected",
            lambda r: {
                **r,
                "arm_a": {
                    **r["arm_a"],
                    "gross_return_bps": "1",
                    "spread_bps": "50",
                    "outcome_label": "EARLY_IGNITION",
                },
            },
            "EARLY_IGNITION",
        ),
        (
            "false_alarm_positive_net_rejected",
            lambda r: {
                **r,
                "arm_a": {
                    **r["arm_a"],
                    "gross_return_bps": "500",
                    "spread_bps": "4",
                    "outcome_label": "FALSE_ALARM",
                },
            },
            "FALSE_ALARM",
        ),
        (
            "stale_30d_bar_rejected",
            lambda r: {
                **r,
                "bar_close_ts_utc": (
                    datetime.fromisoformat(r["decision_ts_utc"]) - timedelta(days=30)
                ).isoformat(),
            },
            "MAX_BAR_DECISION_LAG_SEC",
        ),
    ],
)
def test_fail_closed_rejects_non_causal_synthetic_or_malformed_record(
    label: str,
    mutator: Any,
    expected_match: str,
) -> None:
    """Any non-causal, synthetic-duplicate, missing-timestamp, or malformed record fails closed."""
    bad_rec = mutator(_make_pair(0))
    with pytest.raises(CausalABValidationError, match=expected_match):
        evaluate_upstream_vs_custom_ab([bad_rec], evaluation_as_of_utc=AS_OF_UTC)


def test_fail_closed_rejects_stale_pending_premature_expired_overlap_nested_and_future_wall() -> (
    None
):
    """Regression coverage for R2 P1-1, P1-4, R1 P1-4/P1-5/P1-6/P1-7, and cross-track duplicates."""
    # Stale PENDING with outcome_due <= as_of is rejected (must be EXPIRED_UNRESOLVED or MATURE)
    stale_pending = _make_pair(
        0,
        mature=False,
        outcome_status=OUTCOME_PENDING,
        decision_ts=AS_OF_UTC - timedelta(hours=2),
        horizon_min=15,
    )
    with pytest.raises(CausalABValidationError, match="stale PENDING"):
        evaluate_upstream_vs_custom_ab([stale_pending], evaluation_as_of_utc=AS_OF_UTC)

    # Premature EXPIRED_UNRESOLVED with outcome_due > as_of is rejected fail-closed
    premature_exp = _make_pair(
        0,
        mature=False,
        outcome_status=OUTCOME_EXPIRED_UNRESOLVED,
        decision_ts=AS_OF_UTC - timedelta(seconds=30),
        horizon_min=15,
    )
    with pytest.raises(CausalABValidationError, match="premature EXPIRED_UNRESOLVED"):
        evaluate_upstream_vs_custom_ab([premature_exp], evaluation_as_of_utc=AS_OF_UTC)

    # R2 P1-1: overlapping mature windows on same (symbol, track, side) are rejected!
    t0 = AS_OF_UTC - timedelta(minutes=60)
    ov0 = _make_pair(0, symbol="NVDA", decision_ts=t0, horizon_min=15)
    ov1 = _make_pair(1, symbol="NVDA", decision_ts=t0 + timedelta(minutes=5), horizon_min=15)
    with pytest.raises(CausalABValidationError, match="overlapping forward outcome window"):
        evaluate_upstream_vs_custom_ab([ov0, ov1], evaluation_as_of_utc=AS_OF_UTC)

    # P2: overlap guard covers EXPIRED_UNRESOLVED & PENDING records too (no attrition inflation)
    ov_exp = _make_pair(
        2,
        symbol="NVDA",
        mature=False,
        outcome_status=OUTCOME_EXPIRED_UNRESOLVED,
        decision_ts=t0 + timedelta(minutes=5),
        horizon_min=15,
    )
    with pytest.raises(CausalABValidationError, match="overlapping forward outcome window"):
        evaluate_upstream_vs_custom_ab([ov0, ov_exp], evaluation_as_of_utc=AS_OF_UTC)
    ov_p0 = _make_pair(
        3,
        symbol="NVDA",
        mature=False,
        outcome_status=OUTCOME_PENDING,
        decision_ts=AS_OF_UTC - timedelta(minutes=2),
        horizon_min=15,
    )
    ov_p1 = _make_pair(
        4,
        symbol="NVDA",
        mature=False,
        outcome_status=OUTCOME_PENDING,
        decision_ts=AS_OF_UTC - timedelta(minutes=1),
        horizon_min=15,
    )
    with pytest.raises(CausalABValidationError, match="overlapping forward outcome window"):
        evaluate_upstream_vs_custom_ab([ov_p0, ov_p1], evaluation_as_of_utc=AS_OF_UTC)

    # Nested ArmObservation.model_construct inside plain dict cannot bypass validators
    r0 = _make_pair(0)
    forged_arm_b = ArmObservation.model_construct(
        None,
        arm=ARM_B_LEGACY_CUSTOM,
        triggered=True,
        gross_return_bps=Decimal("10"),
        spread_bps=Decimal("-500"),
        borrow_bps=Decimal("0"),
        fee_slippage_bps=Decimal("0"),
        outcome_label="EARLY_IGNITION",
    )
    with pytest.raises(CausalABValidationError, match="spread_bps"):
        evaluate_upstream_vs_custom_ab(
            [{**r0, "arm_b": forged_arm_b}], evaluation_as_of_utc=AS_OF_UTC
        )

    # Future evaluation_as_of_utc beyond wall clock + skew is rejected
    with pytest.raises(CausalABValidationError, match="exceeds wall clock"):
        evaluate_upstream_vs_custom_ab(
            [_make_pair(0)],
            evaluation_as_of_utc=datetime(2030, 1, 1, 0, 0, tzinfo=UTC),
        )

    # Cross-track duplicate of the same (symbol, side, decision_ts_utc) is rejected
    r_track2_same_event = {
        **copy.deepcopy(r0),
        "pair_id": "TRACK_2-CLONE",
        "track": TRACK_2_SMALL_CAP_EARLY_EXTREME,
    }
    with pytest.raises(CausalABValidationError, match="synthetic duplicate event"):
        evaluate_upstream_vs_custom_ab([r0, r_track2_same_event], evaluation_as_of_utc=AS_OF_UTC)


def test_fail_closed_rejects_duplicate_pair_id_and_duplicate_causal_keys() -> None:
    """Duplicate pair_id, cross-TZ event key, bar replay, and double-abstention fail closed."""
    r0 = _make_pair(0, symbol="NVDA")
    with pytest.raises(CausalABValidationError, match="duplicate pair_id"):
        evaluate_upstream_vs_custom_ab([r0, copy.deepcopy(r0)], evaluation_as_of_utc=AS_OF_UTC)

    # P2: exchange prefix is preserved so NASDAQ:ABC and NYSE:ABC stay distinct, while case collides
    r_nasdaq = {**copy.deepcopy(r0), "pair_id": "TRACK_1-NASD", "symbol": "NASDAQ:ABC"}
    r_nyse = {**copy.deepcopy(r0), "pair_id": "TRACK_1-NYSE", "symbol": "NYSE:ABC"}
    m_exch = evaluate_upstream_vs_custom_ab(
        [r_nasdaq, r_nyse], evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    assert m_exch["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["mature_n"] == 2
    r_nasdaq_lower = {**copy.deepcopy(r_nasdaq), "pair_id": "TRACK_1-NASD2", "symbol": "nasdaq:abc"}
    with pytest.raises(CausalABValidationError, match="synthetic duplicate event"):
        evaluate_upstream_vs_custom_ab([r_nasdaq, r_nasdaq_lower], evaluation_as_of_utc=AS_OF_UTC)

    r0_tz = copy.deepcopy(r0)
    dt_est = datetime.fromisoformat(r0["decision_ts_utc"]).astimezone(
        datetime.fromisoformat("2026-12-16T15:00:00-05:00").tzinfo
    )
    r0_tz["pair_id"] = "TRACK_1-TZ-ALT"
    r0_tz["decision_ts_utc"] = dt_est.isoformat()
    with pytest.raises(CausalABValidationError, match="synthetic duplicate event"):
        evaluate_upstream_vs_custom_ab([r0, r0_tz], evaluation_as_of_utc=AS_OF_UTC)

    # Same bar_close_ts_utc replayed with 2s-shifted decision_ts_utc is rejected fail-closed
    r_bar_replay = copy.deepcopy(r0)
    r_bar_replay["pair_id"] = "TRACK_1-BAR-REPLAY"
    r_bar_replay["decision_ts_utc"] = (
        datetime.fromisoformat(r0["decision_ts_utc"]) + timedelta(seconds=2)
    ).isoformat()
    with pytest.raises(CausalABValidationError, match="synthetic duplicate bar replay"):
        evaluate_upstream_vs_custom_ab([r0, r_bar_replay], evaluation_as_of_utc=AS_OF_UTC)

    both_abstained = _make_pair(0, arm_a_triggered=False, arm_b_triggered=False)
    with pytest.raises(CausalABValidationError, match="at least one arm triggered"):
        evaluate_upstream_vs_custom_ab([both_abstained], evaluation_as_of_utc=AS_OF_UTC)

    valid_rec = PairedSignalRecord.model_validate(r0)
    bypass_fields: dict[str, Any] = dict(valid_rec.__dict__)
    bypass_fields["is_synthetic_duplicate"] = True
    bypassed = PairedSignalRecord.model_construct(None, **bypass_fields)
    with pytest.raises(CausalABValidationError, match="synthetic duplicate"):
        evaluate_upstream_vs_custom_ab([bypassed], evaluation_as_of_utc=AS_OF_UTC)


def test_abstention_accounting_and_naive_as_of_rejection() -> None:
    """Arm A abstentions count cleanly; naive evaluation_as_of_utc and extra fields fail closed."""
    records = [
        _make_pair(
            i,
            track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
            symbol="SMCP",
            arm_a_triggered=i >= 4,
            arm_a_gross="35",
            arm_a_spread="5",
            arm_a_label="EARLY_IGNITION",
            arm_b_triggered=True,
            arm_b_gross="-40" if i < 4 else "120",
            arm_b_spread="5",
            arm_b_label="CHASE_TRAP" if i < 4 else "EARLY_IGNITION",
        )
        for i in range(32)
    ]
    manifest = evaluate_upstream_vs_custom_ab(
        [PairedSignalRecord.model_validate(r) for r in records],
        evaluation_as_of_utc="2026-12-16T20:00:00Z",
        hmac_key=TEST_HMAC_KEY,
    )
    t2 = manifest["tracks"][TRACK_2_SMALL_CAP_EARLY_EXTREME]
    assert t2["arm_a"]["abstained_count"] == 4
    assert t2["arm_a"]["triggered_n"] == 28
    assert t2["arm_a"]["chase_trap_count"] == 0
    assert t2["arm_b"]["chase_trap_count"] == 4
    assert t2["verdict"] == PRUNE_CUSTOM_USE_PURE_UPSTREAM
    assert "CUSTOM_INCREASES_CHASE_TRAP_RATE" in t2["verdict_reasons"]
    assert verify_manifest_sha256(manifest, hmac_key=TEST_HMAC_KEY) is True

    with pytest.raises(Exception):  # noqa: B017
        ArmObservation.model_validate({**_make_pair(0)["arm_a"], "unexpected_field": 1})
    with pytest.raises(Exception):  # noqa: B017
        PairedSignalRecord.model_validate({**_make_pair(0), "extra_flag": True})

    naive_as_of = datetime(2026, 12, 16, 20, 0, 0)
    with pytest.raises(CausalABValidationError, match="timezone-aware"):
        evaluate_upstream_vs_custom_ab([_make_pair(0)], evaluation_as_of_utc=naive_as_of)


# ── 5. Fail-Closed Keyed HMAC, Replay Verification & Risk Kernel Lock ───────


def test_manifest_fail_closed_hmac_strip_defense_replay_verification_and_risk_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 P1-3 + P2-1: default require_hmac=True blocks HMAC stripping; replay catches forgeries."""
    # Neither risk_kernel_path nor now_utc_fn is exposed on the public API
    params = inspect.signature(evaluate_upstream_vs_custom_ab).parameters
    assert "risk_kernel_path" not in params
    assert "now_utc_fn" not in params

    records = [_make_pair(i, arm_a_gross="30", arm_b_gross="80") for i in range(30)]
    manifest = evaluate_upstream_vs_custom_ab(
        records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    roundtripped = json.loads(json.dumps(manifest))
    assert verify_manifest_sha256(roundtripped, hmac_key=TEST_HMAC_KEY) is True
    assert verify_manifest_against_records(roundtripped, records, hmac_key=TEST_HMAC_KEY) is True
    assert compute_manifest_sha256(roundtripped) == manifest["manifest_sha256"]
    assert (
        compute_manifest_hmac_sha256(roundtripped, TEST_HMAC_KEY)
        == manifest["manifest_hmac_sha256"]
    )

    # Exact R2 P1-3 repro: strip manifest_hmac_sha256, forge consistent PRUNE, re-hash SHA-256!
    stripped_forged = copy.deepcopy(roundtripped)
    stripped_forged.pop("manifest_hmac_sha256")
    stripped_forged["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["paired_delta"]["ci_low_bps"] = (
        "-10.0000"
    )
    stripped_forged["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["verdict"] = (
        PRUNE_CUSTOM_USE_PURE_UPSTREAM
    )
    stripped_forged["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["verdict_reasons"] = [
        "PAIRED_DELTA_CI_LOW_NON_POSITIVE"
    ]
    stripped_forged["manifest_sha256"] = compute_manifest_sha256(stripped_forged)
    # Default fail-closed verify_manifest_sha256 (require_hmac=True) REJECTS it!
    assert verify_manifest_sha256(stripped_forged) is False
    # Even under explicit require_hmac=False, replay verification against records CATCHES it!
    assert verify_manifest_against_records(stripped_forged, records, require_hmac=False) is False

    # Missing or wrong hmac_key on keyed manifest fails closed even with require_hmac=False
    assert verify_manifest_sha256(roundtripped) is False
    assert verify_manifest_sha256(roundtripped, require_hmac=False) is False
    assert verify_manifest_sha256(roundtripped, hmac_key=b"wrong-key") is False

    # Unkeyed manifest fails default require_hmac=True; passes explicit require_hmac=False
    unkeyed = evaluate_upstream_vs_custom_ab(records[:5], evaluation_as_of_utc=AS_OF_UTC)
    assert verify_manifest_sha256(unkeyed) is False
    assert verify_manifest_sha256(unkeyed, require_hmac=False) is True
    assert verify_manifest_against_records(unkeyed, records[:5], require_hmac=False) is True

    # Inconsistent forged verdict fails even under require_hmac=False
    forged_inconsistent = copy.deepcopy(unkeyed)
    forged_inconsistent["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["verdict"] = (
        KEEP_CUSTOM_PROVEN_EDGE
    )
    forged_inconsistent["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["verdict_reasons"] = [
        "PROVEN_POSITIVE_NET_EDGE_AND_NON_INCREASING_CHASE_TRAPS"
    ]
    forged_inconsistent["manifest_sha256"] = compute_manifest_sha256(forged_inconsistent)
    assert verify_manifest_sha256(forged_inconsistent, require_hmac=False) is False

    # Future observed_wall_utc in manifest fails verification fail-closed
    future_wall = copy.deepcopy(unkeyed)
    future_wall["observed_wall_utc"] = "2099-01-01T00:00:00+00:00"
    future_wall["manifest_sha256"] = compute_manifest_sha256(future_wall)
    assert verify_manifest_sha256(future_wall, require_hmac=False) is False

    # Safety-lock & threshold tamper re-seal attempts fail closed
    for mut in (
        lambda d: d.__setitem__("order_eligible", True),
        lambda d: d.__setitem__("mac_broker_ports", False),
        lambda d: d["safety_guards"].__setitem__("semi_auto_confirmed", True),
        lambda d: d.__setitem__("schema_version", "tier0.fake.v99"),
        lambda d: d["governance_thresholds"].__setitem__("min_mature_n", 5),
    ):
        bad = copy.deepcopy(unkeyed)
        mut(bad)
        bad["manifest_sha256"] = compute_manifest_sha256(bad)
        assert verify_manifest_sha256(bad, require_hmac=False) is False

    assert verify_manifest_sha256("not-a-mapping", require_hmac=False) is False  # ty: ignore[invalid-argument-type]
    assert verify_manifest_sha256({}, require_hmac=False) is False
    assert (
        verify_manifest_sha256({**unkeyed, "extra_nan": float("nan")}, require_hmac=False) is False
    )

    # Risk kernel SHA-256 & loaded-module constant immutability checks
    assert verify_risk_kernel_sha256() == EXPECTED_RISK_KERNEL_SHA256
    actual_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert actual_sha == EXPECTED_RISK_KERNEL_SHA256

    fake_risk = tmp_path / "risk.py"
    fake_risk.write_text("# tampered\n", encoding="utf-8")
    monkeypatch.setattr(risk_kernel, "__file__", str(fake_risk))
    with pytest.raises(RiskKernelImmutabilityError, match="SHA-256 mismatch"):
        evaluate_upstream_vs_custom_ab(records, evaluation_as_of_utc=AS_OF_UTC)
    monkeypatch.undo()

    monkeypatch.setattr(risk_kernel, "MAX_STOP_LOSS_PCT", Decimal("0.0500"))
    with pytest.raises(RiskKernelImmutabilityError, match="constants diverged"):
        evaluate_upstream_vs_custom_ab(records, evaluation_as_of_utc=AS_OF_UTC)
    monkeypatch.undo()

    # Parameter guards
    with pytest.raises(CausalABValidationError, match="n_resamples"):
        evaluate_upstream_vs_custom_ab(records[:5], evaluation_as_of_utc=AS_OF_UTC, n_resamples=10)
    with pytest.raises(CausalABValidationError, match="n_resamples"):
        evaluate_upstream_vs_custom_ab(
            records[:5], evaluation_as_of_utc=AS_OF_UTC, n_resamples=True
        )
    with pytest.raises(CausalABValidationError, match="seed"):
        evaluate_upstream_vs_custom_ab(
            records[:5], evaluation_as_of_utc=AS_OF_UTC, bootstrap_seed=False
        )
    with pytest.raises(CausalABValidationError, match="hmac_key"):
        evaluate_upstream_vs_custom_ab(records[:5], evaluation_as_of_utc=AS_OF_UTC, hmac_key=b"")


def test_extreme_5e9_delta_self_verifies_and_bootstrap_work_cap_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P2-1 & P3: ±5e9 paired delta passes manifest self-verification; work cap fails closed."""
    records = [
        _make_pair(
            i,
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            arm_a_gross="-1000000000",
            arm_a_spread="1000000000",
            arm_a_borrow="1000000000",
            arm_a_label="CHASE_TRAP",
            arm_b_gross="1000000000",
            arm_b_spread="0",
            arm_b_borrow="0",
            arm_b_label="EARLY_IGNITION",
        )
        for i in range(30)
    ]
    for rec in records:
        rec["arm_a"]["fee_slippage_bps"] = "1000000000"

    manifest = evaluate_upstream_vs_custom_ab(
        records, evaluation_as_of_utc=AS_OF_UTC, hmac_key=TEST_HMAC_KEY
    )
    t1 = manifest["tracks"][TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1["paired_delta"]["mean_delta_bps"] == "5000000000.0000"
    assert t1["paired_delta"]["ci_low_bps"] == "5000000000.0000"
    assert t1["paired_delta"]["ci_high_bps"] == "5000000000.0000"
    assert verify_manifest_sha256(manifest, hmac_key=TEST_HMAC_KEY) is True
    assert verify_manifest_against_records(manifest, records, hmac_key=TEST_HMAC_KEY) is True

    # MAX_BOOTSTRAP_ITERATIONS cap fails closed cleanly
    monkeypatch.setattr(ab_mod, "MAX_BOOTSTRAP_ITERATIONS", 10_000)
    with pytest.raises(CausalABValidationError, match="MAX_BOOTSTRAP_ITERATIONS"):
        clustered_paired_bootstrap_ci_95(
            [[Decimal("10")]] * 25,
            n_resamples=1000,
            seed=42,
        )


def test_ab_engine_uses_pinned_upstreams_zero_handrolled_stats_and_zero_asserts() -> None:
    """P1-4 (Q1/Q2): verify pinned SciPy/NumPy/NYSE upstreams & zero hand-rolled stats."""
    ab_file = REPO_ROOT / "src" / "tier0_sota" / "tv" / "upstream_vs_custom_ab.py"
    source = ab_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ab_file))

    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)

    assert "numpy" in imports
    assert "scipy" in imports or "scipy.stats" in imports
    assert "scipy.sparse.csgraph" in imports
    assert "pandas_market_calendars" in imports

    for banned_symbol in (
        "_SplitMix64",
        "_bootstrap_percentile_indices",
        "_WILSON_Z_95",
        "disjoint_interval_cluster",
    ):
        assert banned_symbol not in source, (
            f"Legacy hand-rolled symbol still present: {banned_symbol}"
        )
