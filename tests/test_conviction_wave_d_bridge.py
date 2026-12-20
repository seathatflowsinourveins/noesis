"""Wave D bridge tests: conviction file loader, dossier writer, Dagster asset, merit & DSPy."""

from __future__ import annotations

import json
import pathlib
from decimal import Decimal
from unittest.mock import patch

import dspy
import pytest
from dagster import AssetsDefinition
from evals import dspy_self_reflect
from pydantic import ValidationError
from tests.fixed_horizon_l1_fixtures import fixed_horizon_l1_receipt

from tier0_sota import conviction as conv
from tier0_sota import definitions as defs_mod
from tier0_sota import research as res_mod
from tier0_sota.live import merit as merit_mod

PREWALL_NS = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000
POSTWALL_NS = conv.PREWALL_CUTOFF_UTC_NS + 10_000_000_000


def _sample_rank_payload() -> conv.ConvictionUniverseRankV1:
    # Mirrors noesis-atelier/compounding-research/scripts/export_conviction_rank.py
    sig = conv.ConvictionSignalInput.model_validate(
        {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "as_of_ns": PREWALL_NS,
            "sec_accepted_ns": PREWALL_NS - 600_000_000_000,
            "prewall_cutoff_date": "2026-10-15",
            "enforce_prewall": True,
            "research_conviction_score": Decimal("91.50"),
            "thesis_horizon": "LONG_TERM_COMPOUNDER",
            "side": "LONG",
            "realized_vol_annual": Decimal("0.32"),
            "target_vol_annual": Decimal("0.30"),
            "macro_regime": 1,
            "crash_detected": False,
            "etb_available": True,
            "session": "RTH",
            "natr_pct": Decimal("0.015"),
            "entry_price": Decimal("130.00"),
            "equity_usd": Decimal("100000"),
            "hold_days_estimate": 5,
        }
    )
    return conv.rank_conviction_universe([sig])


def test_dspy_configure_safe_cache_disables_diskcache() -> None:
    with patch.object(dspy, "configure_cache", wraps=dspy.configure_cache) as spy_cfg:
        cfg = dspy_self_reflect.configure_safe_dspy_cache()
        assert cfg == {"enable_disk_cache": False, "enable_memory_cache": True}
        spy_cfg.assert_called_once_with(enable_disk_cache=False, enable_memory_cache=True)

        spy_cfg.reset_mock()
        optimizer = dspy_self_reflect.build_gepa_reflection_optimizer()
        assert isinstance(optimizer, dspy.GEPA)
        spy_cfg.assert_called_once_with(enable_disk_cache=False, enable_memory_cache=True)


def test_load_conviction_universe_file_roundtrip_and_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    rank = _sample_rank_payload()
    assert isinstance(rank, conv.ConvictionUniverseRank)
    out_file = tmp_path / "conviction_potential_universe.json"
    out_file.write_text(rank.model_dump_json(), encoding="utf-8")

    loaded = conv.load_conviction_universe_file(out_file)
    assert loaded.schema_version == "tier0.conviction-universe-rank.v1"
    assert loaded.ranked_count == 1
    assert loaded.entries[0].resolved_symbol == "NVDL"
    assert loaded.paper_only is True
    assert loaded.live_execution_enabled is False
    assert loaded.unprotected_shares_count == 0

    # Fail-closed rejections
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    for mut in (
        {"paper_only": False},
        {"live_execution_enabled": True},
        {"unprotected_shares_count": 1},
        {"enforce_prewall": False},
        {"generated_at_ns": POSTWALL_NS},
        {"risk_kernel_sha256": "0" * 64},
        {"risk_kernel_sha256": ""},
        {"rule_612_max_stop_loss_pct": "0.0201"},
        {"rule_612_max_stop_loss_pct": "0"},
        {"daily_drawdown_fuse_pct": "-0.99"},
        {"daily_drawdown_fuse_pct": "0.0200"},
        {"exit_rate_reserve_fraction": "0.09"},
        {"exit_rate_reserve_fraction": "1.01"},
    ):
        bad = {**raw, **mut}
        bad_path = tmp_path / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            conv.load_conviction_universe_file(bad_path)

    omitted_sha = dict(raw)
    omitted_sha.pop("risk_kernel_sha256")
    omitted_sha_path = tmp_path / "omitted_sha.json"
    omitted_sha_path.write_text(json.dumps(omitted_sha), encoding="utf-8")
    with pytest.raises(ValueError):
        conv.load_conviction_universe_file(omitted_sha_path)

    bad_rank = json.loads(out_file.read_text(encoding="utf-8"))
    bad_rank["entries"][0]["rank"] = 2
    bad_rank_path = tmp_path / "bad_rank.json"
    bad_rank_path.write_text(json.dumps(bad_rank), encoding="utf-8")
    with pytest.raises(ValueError, match="non-sequential rank"):
        conv.load_conviction_universe_file(bad_rank_path)

    bad_entry_ts = json.loads(out_file.read_text(encoding="utf-8"))
    bad_entry_ts["generated_at_ns"] = PREWALL_NS - 1
    bad_entry_ts_path = tmp_path / "bad_entry_ts.json"
    bad_entry_ts_path.write_text(json.dumps(bad_entry_ts), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds generated_at_ns"):
        conv.load_conviction_universe_file(bad_entry_ts_path)

    bad_pit = json.loads(out_file.read_text(encoding="utf-8"))
    bad_pit["entries"][0]["sec_accepted_ns"] = PREWALL_NS + 1
    bad_pit_path = tmp_path / "bad_pit.json"
    bad_pit_path.write_text(json.dumps(bad_pit), encoding="utf-8")
    with pytest.raises(ValueError, match="PIT lookahead violation"):
        conv.load_conviction_universe_file(bad_pit_path)

    # Strict int rejection for JSON booleans (true/false)
    all_bools = json.loads(out_file.read_text(encoding="utf-8"))
    all_bools["generated_at_ns"] = True
    all_bools["ranked_count"] = True
    all_bools["unprotected_shares_count"] = False
    all_bools["entries"][0]["rank"] = True
    all_bools["entries"][0]["as_of_ns"] = True
    all_bools["entries"][0]["sec_accepted_ns"] = True
    all_bools["entries"][0]["leverage_resolution"]["sized_shares"] = True
    all_bools["entries"][0]["leverage_resolution"]["unprotected_shares_count"] = False
    all_bools["entries"][0]["leverage_resolution"]["cost_model"]["hold_days_estimate"] = True
    all_bools_path = tmp_path / "all_bools.json"
    all_bools_path.write_text(json.dumps(all_bools), encoding="utf-8")
    with pytest.raises(ValidationError) as exc_info:
        conv.load_conviction_universe_file(all_bools_path)
    err_types = {err["type"] for err in exc_info.value.errors()}
    assert "int_type" in err_types


def test_write_conviction_leverage_prewall_dossier_atomic(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank = _sample_rank_payload()
    resolved = rank.entries[0].leverage_resolution

    def _fake_falsify(rets: object, *, n_trials_total: int, **kwargs: object) -> dict[str, object]:
        del rets, n_trials_total, kwargs
        return {
            "promoted": True,
            "verdict": "PROMOTE",
            "hac_t_raw": 4.5,
            "dsr": 0.97,
            "pbo": 0.12,
            "gate_checks": {
                "2_return_positive": True,
                "3_cpcv_oos_positive": True,
                "4_dsr_pbo_credible": True,
                "5_hansen_spa_significant": True,
                "6_hac_t_stat_significant": True,
            },
        }

    monkeypatch.setattr(res_mod, "falsify_trade_returns", _fake_falsify)
    dossier = res_mod.write_conviction_leverage_prewall_dossier(
        unlevered_trade_returns=[0.012] * 60,
        resolution=resolved,
        n_trials_total=12,
        data_root=tmp_path,
        precomputed_l1_markout=fixed_horizon_l1_receipt("BUY", fills=24, markout_bps=2.1),
    )
    expected_path = tmp_path / "manifests" / "dossiers" / "conviction_leverage_prewall_dossier.json"
    assert expected_path.is_file()
    assert dossier["schema_version"] == "tier0.conviction-leverage-prewall-dossier.v1"
    assert dossier["paper_only"] is True
    assert dossier["live_execution_enabled"] is False
    assert dossier["risk_kernel_sha256"] == conv.RISK_KERNEL_SHA256
    assert dossier["promoted_1x_and_2x"] is True
    assert dossier["holdout_six_gate"]["LONG"]["promoted"] is True
    assert dossier["holdout_six_gate"]["LONG"]["gates"]["1_hftbacktest_l1_markout"] is True
    assert dossier["holdout_six_gate"]["LONG"]["gates"]["2_cost_1x_2x_survival"] is True

    with pytest.raises(ValueError, match="post-wall"):
        res_mod.write_conviction_leverage_prewall_dossier(
            unlevered_trade_returns=[0.012] * 60,
            resolution=resolved,
            n_trials_total=12,
            data_root=tmp_path,
            prewall_cutoff_iso="2026-10-16",
        )


def test_dagster_conviction_universe_bridge_snapshot_asset(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asset_names = {
        a.key.to_user_string()
        for a in (defs_mod.defs.assets or [])
        if isinstance(a, AssetsDefinition)
    }
    assert "conviction_universe_bridge_snapshot" in asset_names

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    absent = defs_mod.conviction_universe_bridge_snapshot()
    assert isinstance(absent, dict)
    assert absent["status"] == "absent"
    assert absent["paper_only"] is True
    assert absent["live_execution_enabled"] is False
    assert absent["unprotected_shares_count"] == 0
    assert absent["ranked_count"] == 0

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)
    rank = _sample_rank_payload()
    (manifests_dir / "conviction_potential_universe.json").write_text(
        rank.model_dump_json(), encoding="utf-8"
    )
    loaded = defs_mod.conviction_universe_bridge_snapshot()
    assert isinstance(loaded, dict)
    assert loaded["status"] == "loaded"
    assert loaded["ranked_count"] == 1
    assert loaded["paper_only"] is True
    assert loaded["live_execution_enabled"] is False
    assert loaded["unprotected_shares_count"] == 0
    overlay = loaded["tv_watchlist_overlay"]
    assert isinstance(overlay, dict)
    assert "NASDAQ:NVDL" in overlay["tv_symbols"]


def test_merit_conviction_dossier_constant_and_leg_entry_origins() -> None:
    assert merit_mod.CONVICTION_DOSSIER_FILE == "dossiers/conviction_leverage_prewall_dossier.json"
    assert merit_mod.CANONICAL_DOSSIER_FILE == "dossiers/h109_prewall_dossier.json"
    for origin in ("conviction_rank", "conviction_etf_proxy", "conviction_vol_margin"):
        assert origin in merit_mod.LEG_ENTRY_ORIGINS["LONG"]
        assert merit_mod.leg_of_entry("LONG", origin) == "LONG"
    for origin in ("conviction_inverse_hedge", "conviction_short"):
        assert origin in merit_mod.LEG_ENTRY_ORIGINS["SHORT"]
        assert merit_mod.leg_of_entry("SHORT", origin) == "SHORT"
    # Existing H109 invariant preserved: INVERSE_HEDGE_* remains unattributed
    assert merit_mod.leg_of_entry("LONG", "INVERSE_HEDGE_SOXS") is None
