"""Deterministic offline & -O tests for Wave 48B Pure-Upstream TurningPointMetaTrendManifest."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from tier0_sota import risk as _risk
from tier0_sota.tv import subsecond_ignition as ssi
from tier0_sota.tv import turning_point_meta_trend_manifest as tpm

_NS = 1_000_000_000
_OPEN_DRIVE_UTC = datetime(2026, 7, 2, 13, 45, 0, tzinfo=UTC)  # 09:45 EDT (RTH Open Drive)
_OPEN_DRIVE_NS = int(_OPEN_DRIVE_UTC.timestamp()) * _NS
_INTRADAY_UTC = datetime(2026, 7, 2, 15, 30, 0, tzinfo=UTC)  # 11:30 EDT (RTH Intraday Trend)
_INTRADAY_NS = int(_INTRADAY_UTC.timestamp()) * _NS


def _make_ignition_tape(
    *,
    as_of_ns: int,
    base_price: float,
    spread: float = 0.01,
    direction: int = 1,
    n_pre_trades: int = 14,
    n_burst_trades: int = 8,
    pre_size: float = 100.0,
    burst_size: float = 1_200.0,
    flip_sign_for_changepoint: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build strictly causal SIP trades + NBBO quotes (quote_ts_ns < trade_ts_ns)."""
    q_rows: list[dict[str, Any]] = []
    t_rows: list[dict[str, Any]] = []

    # Pre-burst regime in [-45s, -10s]
    pre_sign = -direction if flip_sign_for_changepoint else direction
    for i in range(n_pre_trades):
        t_ns = as_of_ns - (45 - i * 2) * _NS
        q_ns = t_ns - 200_000_000
        bid = base_price
        ask = base_price + spread
        q_rows.append(
            {
                "ts_ns": q_ns,
                "bid": bid,
                "ask": ask,
                "bid_size": 500.0,
                "ask_size": 500.0,
            }
        )
        px = (ask + 0.001) if pre_sign > 0 else (bid - 0.001)
        t_rows.append({"ts_ns": t_ns, "price": px, "size": pre_size})

    # Burst regime strictly inside (as_of_ns - 5s, as_of_ns] with strong CKS OFI & sweeps
    for j in range(n_burst_trades):
        t_ns = as_of_ns - (4_500_000_000 - j * 500_000_000)
        q_ns = t_ns - 150_000_000
        step = j * 0.005 * direction
        bid = max(0.05, base_price + step)
        ask = bid + spread
        bid_sz = 2_000.0 + j * 400.0 if direction > 0 else 200.0
        ask_sz = 200.0 if direction > 0 else 2_000.0 + j * 400.0
        q_rows.append(
            {
                "ts_ns": q_ns,
                "bid": bid,
                "ask": ask,
                "bid_size": bid_sz,
                "ask_size": ask_sz,
            }
        )
        px = (ask + 0.001) if direction > 0 else max(0.01, bid - 0.001)
        t_rows.append({"ts_ns": t_ns, "price": px, "size": burst_size})

    return pl.DataFrame(t_rows), pl.DataFrame(q_rows)


def test_build_turning_point_manifest_scenarios_regimes_and_rule612_parity(tmp_path: Path) -> None:
    # 1. Track 1 Open Drive (>= $10, early-RTH TOD-normalized $vol >= $15M, spread <= 18bp)
    t_nvda, q_nvda = _make_ignition_tape(
        as_of_ns=_OPEN_DRIVE_NS,
        base_price=120.00,
        spread=0.05,
        direction=1,
        flip_sign_for_changepoint=True,
    )
    in_t1_open = tpm.TurningPointSymbolInput(
        symbol="nvda",
        trades=t_nvda,
        quotes=q_nvda,
        as_of_ns=_OPEN_DRIVE_NS,
        baseline_5s_volume=1_000.0,
        session_dollar_vol=1_500_000.0,  # 15m elapsed / 390m -> ~$39M TOD annualized -> Track 1!
        daily_change_pct=3.5,
        vwap_z=0.9,
        session="RTH",
        mtf_direction=1,
    )

    # 2. Track 1 Intraday Trend (11:30 ET) with DIVERGENT MTF (proves mtf_delays_ignition=False!)
    t_amd, q_amd = _make_ignition_tape(
        as_of_ns=_INTRADAY_NS,
        base_price=150.00,
        spread=0.05,
        direction=1,
        n_pre_trades=2,  # <10 trades -> skchange skipped, no changepoint -> META_TREND_PRESSURE_UP
        n_burst_trades=5,
        flip_sign_for_changepoint=False,
    )
    in_t1_trend = tpm.TurningPointSymbolInput(
        symbol="AMD",
        trades=t_amd,
        quotes=q_amd,
        as_of_ns=_INTRADAY_NS,
        baseline_5s_volume=800.0,
        adv_dollar_vol=80_000_000.0,
        daily_change_pct=2.2,
        vwap_z=0.6,
        session="RTH",
        mtf_direction=-1,
    )

    # 3. Track 2 Small-Cap Turning Point (< $10, strong changepoint inflection!)
    t_smcp, q_smcp = _make_ignition_tape(
        as_of_ns=_OPEN_DRIVE_NS,
        base_price=4.20,
        spread=0.02,
        direction=1,
        flip_sign_for_changepoint=True,
    )
    in_t2_tp = tpm.TurningPointSymbolInput(
        symbol="SMCP",
        trades=t_smcp,
        quotes=q_smcp,
        as_of_ns=_OPEN_DRIVE_NS,
        baseline_5s_volume=1_000.0,
        session_dollar_vol=400_000.0,
        daily_change_pct=7.5,
        vwap_z=0.8,
        session="RTH",
        mtf_direction=None,
    )

    # 4. Track 2 Short Meta-Trend Pressure Down
    t_shrt, q_shrt = _make_ignition_tape(
        as_of_ns=_INTRADAY_NS,
        base_price=6.50,
        spread=0.02,
        direction=-1,
        n_pre_trades=2,
        n_burst_trades=5,
        flip_sign_for_changepoint=False,
    )
    in_t2_down = tpm.TurningPointSymbolInput(
        symbol="SHRT",
        trades=t_shrt,
        quotes=q_shrt,
        as_of_ns=_INTRADAY_NS,
        baseline_5s_volume=1_000.0,
        session_dollar_vol=250_000.0,
        daily_change_pct=-5.0,
        vwap_z=-0.8,
        session="RTH",
    )

    # 5. Post-Incentive Chase Reject (counterfactual negative control; dollar_vol_5s >= $35k)
    t_chas, q_chas = _make_ignition_tape(
        as_of_ns=_OPEN_DRIVE_NS,
        base_price=3.10,
        spread=0.02,
        direction=1,
        burst_size=2_000.0,
    )
    in_chase = tpm.TurningPointSymbolInput(
        symbol="CHAS",
        trades=t_chas,
        quotes=q_chas,
        as_of_ns=_OPEN_DRIVE_NS,
        baseline_5s_volume=1_000.0,
        session_dollar_vol=300_000.0,
        daily_change_pct=35.0,
        vwap_z=3.8,
        session="RTH",
    )

    manifest = tpm.build_turning_point_meta_trend_manifest(
        [in_t1_open, in_t1_trend, in_t2_tp, in_t2_down, in_chase],
        generated_at_utc=_INTRADAY_UTC,
    )

    assert manifest.schema_version == tpm.SCHEMA_VERSION
    assert manifest.risk_kernel_sha256 == tpm.EXPECTED_RISK_KERNEL_SHA256
    assert manifest.pandera_schema_validated is True
    assert manifest.holdout_rows_opened == 0
    assert manifest.mtf_delays_ignition is False
    assert manifest.paper_only is True
    assert manifest.live_execution_enabled is False
    assert manifest.semi_auto_confirmed is False
    assert manifest.order_eligible is False
    assert manifest.mac_broker_ports == 0
    assert manifest.polars_duckdb_rank_parity_max_abs_diff < 1e-9
    assert len(manifest.scenario_preset_routing_table) == 5

    # Official TV surface verified against live 141-LOC ta/14 companion
    assert manifest.tv_surface.companion_loc <= 150
    assert manifest.tv_surface.companion_plot_slots <= 16
    assert manifest.tv_surface.companion_passes_v2_contract is True
    assert manifest.tv_surface.clean_status_line is True
    assert "TradingView/ta/14" in manifest.tv_surface.admitted_pine_libraries
    assert "requestUpAndDownVolume" in manifest.tv_surface.verified_ta14_turning_point_exports
    assert "STD;Volume%1Delta" in manifest.tv_surface.official_panes

    by_sym = {e.symbol: e for e in manifest.entries}
    assert set(by_sym) == {"NVDA", "AMD", "SMCP", "SHRT", "CHAS"}

    # NVDA: Track 1 Open Drive, aggressive-only, Rule-612 stop <= 1.50%
    nvda = by_sym["NVDA"]
    assert nvda.track == ssi.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert nvda.ignition_fired is True
    assert nvda.pressure.skchange_backend_status == "RAN_SKCHANGE"
    assert nvda.pressure.changepoint_confirmed is True
    assert nvda.turning_point_regime == "IGNITION_INFLECTION"
    assert nvda.mtf.mtf_agreement == "MTF_ALIGNED"
    assert nvda.mtf.mtf_sizing_tag == "1.0x_FULL_AGREE"
    assert nvda.mtf.mtf_delays_ignition is False
    assert nvda.preset_route.scenario_id == "SCEN_T1_TECH_OPEN_DRIVE"
    assert nvda.preset_route.action == "STAGE_ADVISORY_PRESET"
    assert nvda.preset_route.passive_midpoint_allowed is False
    assert nvda.preset_route.entry_price_ref is not None
    assert nvda.preset_route.rule612_stop_price == _risk.compute_capped_stop_price(
        nvda.preset_route.entry_price_ref, "LONG", max_loss_pct=Decimal("0.0150")
    )

    # AMD: Track 1 Intraday Trend, divergent MTF NEVER delays ignition
    amd = by_sym["AMD"]
    assert amd.track == ssi.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert amd.ignition_fired is True
    assert amd.turning_point_regime == "META_TREND_PRESSURE_UP"
    assert amd.mtf.mtf_agreement == "MTF_DIVERGENT_NONBLOCK"
    assert amd.mtf.mtf_sizing_tag == "0.5x_BASE_EARLY"
    assert amd.mtf.mtf_delays_ignition is False
    assert amd.preset_route.scenario_id == "SCEN_T1_TECH_INTRADAY_TREND"
    assert amd.preset_route.passive_midpoint_allowed is False

    # SMCP: Track 2 Turning Point (changepoint confirmed -> passive shadow eligible!)
    smcp = by_sym["SMCP"]
    assert smcp.track == ssi.TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert smcp.turning_point_regime == "IGNITION_INFLECTION"
    assert smcp.preset_route.scenario_id == "SCEN_T2_SMALLCAP_TURNING_POINT"
    assert smcp.preset_route.passive_midpoint_allowed is True
    assert smcp.preset_route.entry_price_ref is not None
    assert smcp.preset_route.rule612_stop_price == _risk.compute_capped_stop_price(
        smcp.preset_route.entry_price_ref, "LONG"
    )

    # SHRT: Track 2 Short pressure down -> Rule-612 SHORT stop strictly > entry!
    shrt = by_sym["SHRT"]
    assert shrt.turning_point_regime == "META_TREND_PRESSURE_DOWN"
    assert shrt.pressure.dominant_side == "SELL"
    assert shrt.preset_route.scenario_id == "SCEN_T2_SMALLCAP_EARLY_IGNITION"
    assert shrt.preset_route.entry_price_ref is not None
    assert shrt.preset_route.rule612_stop_price is not None
    assert shrt.preset_route.rule612_stop_price > shrt.preset_route.entry_price_ref
    assert shrt.preset_route.rule612_stop_price == _risk.compute_capped_stop_price(
        shrt.preset_route.entry_price_ref, "SHORT"
    )

    # CHAS: Blocked chase counterfactual -> rank last, action=BLOCK_NO_ORDER, null entry/stop
    chas = by_sym["CHAS"]
    assert chas.turning_point_regime == "POST_INCENTIVE_CHASE_REJECT"
    assert chas.preset_route.scenario_id == "SCEN_POST_INCENTIVE_CHASE_REJECT"
    assert chas.preset_route.action == "BLOCK_NO_ORDER"
    assert chas.preset_route.entry_price_ref is None
    assert chas.preset_route.rule612_stop_price is None
    assert chas.rank == 5

    # Pandera-validated Polars export + atomic JSON roundtrip + symlink refusal
    df = tpm.manifest_entries_to_polars(manifest)
    assert df.height == 5
    out_file = tmp_path / "turning_point_manifest.json"
    written = tpm.write_turning_point_meta_trend_manifest(manifest, out_file)
    assert written == out_file
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == tpm.SCHEMA_VERSION
    assert loaded["order_eligible"] is False

    sym_link = tmp_path / "evil_link.json"
    sym_link.symlink_to(out_file)
    with pytest.raises(ValueError, match="symlink"):
        tpm.write_turning_point_meta_trend_manifest(manifest, sym_link)


def test_exhaustion_reversal_warn_and_neutral_regimes_never_stage_orders() -> None:
    base_snap = ssi.SubSecondIgnitionSnapshot(
        symbol="EXH",
        as_of_ns=_INTRADAY_NS,
        as_of_utc=_INTRADAY_UTC.isoformat(),
        track=ssi.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        session="RTH",
        last_price=85.50,
        spread_bps=6.0,
        daily_change_pct=5.0,
        vwap_z=1.85,
        ofi_1s=-100.0,
        ofi_5s=-400.0,
        ofi_15s=-200.0,
        ofi_60s=500.0,
        ofi_norm_5s=-0.4,
        one_sided_pressure=-0.65,
        max_buy_sweep_streak=1,
        max_sell_sweep_streak=4,
        valid_lee_ready_trades_5s=10,
        rejected_quote_trades_5s=0,
        rvol_5s=4.0,
        dollar_vol_5s=300_000.0,
        volume_burst_ratio_5s_vs_60s=2.5,
        vpin=0.82,
        river_adwin_changepoint=True,
        skchange_regime_break=False,
        skchange_backend_status="RAN_SKCHANGE",
        signal_side="LONG",
        ignition_fired=True,
        chase_status="EARLY_IGNITION_PASS",
    )
    regime, reasons = tpm.classify_turning_point_regime(base_snap)
    assert regime == "EXHAUSTION_REVERSAL_WARN"
    assert "STRETCHED_VWAP_Z_EXHAUSTION_REVERSAL" in reasons
    route = tpm.resolve_scenario_order_preset_route(base_snap, regime)
    assert route.action == "WATCH_ONLY_NO_ENTRY"
    assert route.entry_price_ref is None
    assert route.rule612_stop_price is None

    neutral_snap = base_snap.model_copy(
        update={
            "vwap_z": 0.2,
            "vpin": 0.2,
            "ignition_fired": False,
            "signal_side": "NONE",
            "chase_status": "NO_IGNITION",
            "river_adwin_changepoint": False,
        }
    )
    n_regime, _ = tpm.classify_turning_point_regime(neutral_snap)
    assert n_regime == "NEUTRAL"
    n_route = tpm.resolve_scenario_order_preset_route(neutral_snap, n_regime)
    assert n_route.action == "WATCH_ONLY_NO_ENTRY"
    assert n_route.entry_price_ref is None


def test_sealed_holdout_utc_and_et_and_pandera_fail_closed() -> None:
    # 1. Holdout UTC start (2026-10-02 00:00:00Z) & ET end (2026-10-16 03:59:59Z == Oct 15 23:59 ET)
    ho_utc_ns = int(datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC).timestamp()) * _NS
    ho_et_ns = int(datetime(2026, 10, 16, 3, 59, 59, tzinfo=UTC).timestamp()) * _NS
    post_ok_ns = int(datetime(2026, 10, 16, 4, 0, 0, tzinfo=UTC).timestamp()) * _NS

    assert tpm.is_in_sealed_holdout(datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC)) is True
    assert tpm.is_in_sealed_holdout(datetime(2026, 10, 16, 3, 59, 59, tzinfo=UTC)) is True
    assert tpm.is_in_sealed_holdout(datetime(2026, 10, 16, 4, 0, 0, tzinfo=UTC)) is False
    tpm.assert_not_in_sealed_holdout_ns(post_ok_ns)

    t_ok, q_ok = _make_ignition_tape(as_of_ns=_OPEN_DRIVE_NS, base_price=5.0)
    with pytest.raises(tpm.SealedHoldoutFirewallError):
        tpm.build_turning_point_meta_trend_manifest(
            [
                tpm.TurningPointSymbolInput(
                    symbol="HO1",
                    trades=t_ok,
                    quotes=q_ok,
                    as_of_ns=ho_utc_ns,
                    baseline_5s_volume=100.0,
                )
            ]
        )

    # Trade timestamp inside ET holdout even when as_of_ns is outside -> MUST fail closed!
    t_ho = pl.DataFrame({"ts_ns": [ho_et_ns], "price": [5.0], "size": [100.0]})
    with pytest.raises(tpm.SealedHoldoutFirewallError):
        tpm.build_turning_point_meta_trend_manifest(
            [
                tpm.TurningPointSymbolInput(
                    symbol="HO2",
                    trades=t_ho,
                    quotes=q_ok,
                    as_of_ns=post_ok_ns,
                    baseline_5s_volume=100.0,
                )
            ]
        )

    # 2. Pandera Polars rejects missing/null/non-positive columns fail-closed
    with pytest.raises(ValueError, match="Pandera SIP trades schema validation failed"):
        tpm.validate_sip_inputs_pandera(
            pl.DataFrame({"ts_ns": [_OPEN_DRIVE_NS], "price": [5.0]}),
            q_ok,
        )
    with pytest.raises(ValueError, match="Pandera SIP trades schema validation failed"):
        tpm.validate_sip_inputs_pandera(
            pl.DataFrame({"ts_ns": [0], "price": [5.0], "size": [10.0]}),
            q_ok,
        )
    with pytest.raises(ValueError, match="Pandera NBBO quotes schema validation failed"):
        tpm.validate_sip_inputs_pandera(
            t_ok,
            pl.DataFrame(
                {
                    "ts_ns": [_OPEN_DRIVE_NS],
                    "bid": [None],
                    "ask": [5.1],
                    "bid_size": [10.0],
                    "ask_size": [10.0],
                }
            ),
        )

    # 3. Model locks forbid Track 1 passive midpoint, >2.00% stop cap, or live/order toggles
    with pytest.raises(ValidationError):
        tpm.ScenarioOrderPresetRule(
            scenario_id="SCEN_T1_TECH_OPEN_DRIVE",
            track=ssi.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            trigger_summary="bad",
            preset_id="BAD",
            execution_style="E2",
            passive_midpoint_allowed=True,
            breakeven_mode="B0",
            initial_stop_cap_pct=Decimal("0.0150"),
            time_stop_sec=900,
        )
    with pytest.raises(ValidationError):
        tpm.ScenarioOrderPresetRule(
            scenario_id="SCEN_T2_SMALLCAP_EARLY_IGNITION",
            track=ssi.TRACK_2_SMALL_CAP_EARLY_EXTREME,
            trigger_summary="bad cap",
            preset_id="BAD",
            execution_style="STOP",
            passive_midpoint_allowed=True,
            breakeven_mode="B0",
            initial_stop_cap_pct=Decimal("0.0300"),
            time_stop_sec=900,
        )


def test_adr0026_cold_import_and_zero_src_asserts() -> None:
    """ADR-0026: importing turning_point_meta_trend_manifest must stay cold & assert-free."""
    src_path = Path(tpm.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_nodes == [], f"Forbidden ast.Assert nodes in {src_path}: {assert_nodes}"

    code = (
        "import sys; "
        "import tier0_sota.tv.turning_point_meta_trend_manifest; "
        "pkgs = ('pandera', 'river', 'skchange', 'hftbacktest'); "
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in pkgs); "
        "print(','.join(loaded))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == ""
