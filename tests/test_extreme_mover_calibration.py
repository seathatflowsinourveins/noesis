"""Deterministic unit, causal PIT, taxonomy, Nautilus v2 replay & DuckDB tests."""

from __future__ import annotations

import ast
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
import pytest
from scripts import build_persymbol_e2e_manifest as e2e
from scripts import build_persymbol_mtf_playback_manifest as mtf
from scripts import generate_ledger_broker_reconciliation as reconciliation

from tier0_sota import discovery as disc
from tier0_sota import research as res
from tier0_sota import risk as rk

NY = ZoneInfo("America/New_York")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_session_bars(
    *,
    symbol: str,
    day: date,
    prior_close: float = 100.0,
    extreme_surge: bool = True,
    peak_reversal: bool = True,
) -> pl.DataFrame:
    """Build deterministic synthetic 1-min PRE_MARKET + RTH bars (04:00..15:59 ET)."""
    start_et = datetime(day.year, day.month, day.day, 4, 0, tzinfo=NY)
    rows: list[dict[str, Any]] = []
    px = prior_close * (1.06 if extreme_surge else 1.002)
    for m in range(720):  # 04:00 -> 15:59 ET
        et = start_et + timedelta(minutes=m)
        ts_ns = int(et.astimezone(UTC).timestamp()) * 1_000_000_000
        o = px
        if extreme_surge:
            if m < 10:
                delta = 0.0025
                vol = 220_000.0 if m < 5 else 80_000.0
            elif 295 <= m <= 325:  # 08:55..09:25 premarket catalyst surge
                delta = 0.0085
                vol = 950_000.0
            elif peak_reversal and 326 <= m <= 345:  # 09:26..09:45 climax reversal
                delta = -0.0045
                vol = 1_100_000.0
            elif 346 <= m <= 390:  # 09:46..10:30 secondary rally / re-entry
                delta = 0.0022
                vol = 750_000.0
            elif peak_reversal and 391 <= m <= 420:  # 10:31..11:00 second peak breakdown
                delta = -0.0025
                vol = 520_000.0
            else:
                delta = 0.0001 if (m % 2 == 0) else -0.0001
                vol = 45_000.0
        else:
            delta = 0.0002 if (m % 2 == 0) else -0.0002
            vol = 18_000.0
        c = max(1.0, o * (1.0 + delta))
        h = max(o, c) * 1.0012
        lo = min(o, c) * 0.9988
        rows.append(
            {
                "symbol": symbol,
                "t_ns": ts_ns,
                "o": round(o, 4),
                "h": round(h, 4),
                "l": round(lo, 4),
                "c": round(c, 4),
                "v": vol,
            }
        )
        px = c
    return pl.DataFrame(rows)


def test_prewall_pit_wall_enforced_on_feature_extraction_and_optuna() -> None:
    """Calibration paths MUST fail closed on post-wall (> 2026-10-15) timestamps."""
    postwall_bars = _make_synthetic_session_bars(
        symbol="NVDA", day=date(2026, 11, 23), prior_close=125.81, extreme_surge=True
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.extract_causal_intraday_mover_features(postwall_bars, enforce_prewall=True)

    # Observational-only path explicitly opts out of pre-wall rejection while preserving t_ns+60s.
    obs_feat = disc.extract_causal_intraday_mover_features(
        postwall_bars,
        prior_close_by_sym={"NVDA": 125.81},
        baseline_vol_by_sym={"NVDA": 40_000_000.0},
        enforce_prewall=False,
    )
    assert obs_feat.height == postwall_bars.height
    assert (obs_feat["t_close_ns"] - obs_feat["t_ns"] == disc.BAR_DURATION_NS).all()

    # Optuna calibration MUST fail closed if post-wall features are passed.
    prewall_bars = _make_synthetic_session_bars(
        symbol="NVDA", day=date(2026, 10, 12), prior_close=125.0, extreme_surge=True
    )
    pre_feat = disc.extract_causal_intraday_mover_features(prewall_bars, enforce_prewall=True)
    with pytest.raises(disc.PreWallViolationError):
        res.calibrate_extreme_mover_weights_optuna(pre_feat, obs_feat, n_trials=4)


def test_categorized_mover_taxonomy_and_scanner_weight_projection() -> None:
    """All 5 canonical categories classify cleanly and project into scanner.py weights."""
    cases: list[tuple[str, dict[str, Any]]] = [
        (
            "PREMARKET_CATALYST_LEADER",
            dict(
                session="PRE_MARKET",
                move_pct=7.8,
                rvol=2.1,
                vbr=1.4,
                hvr=1.2,
                trf_darkpool_ratio=0.25,
                range_expansion=1.3,
                momentum_roc=0.9,
                peak_climax_confirmed=False,
                above_vwap=True,
            ),
        ),
        (
            "SUDDEN_VOLUME_IGNITION",
            dict(
                session="RTH",
                move_pct=4.5,
                rvol=3.4,
                vbr=2.8,
                hvr=1.5,
                trf_darkpool_ratio=0.28,
                range_expansion=2.2,
                momentum_roc=1.4,
                peak_climax_confirmed=False,
                above_vwap=True,
            ),
        ),
        (
            "DARKPOOL_ACCUMULATION_BREAKOUT",
            dict(
                session="RTH",
                move_pct=2.8,
                rvol=1.4,
                vbr=1.3,
                hvr=1.8,
                trf_darkpool_ratio=0.44,
                range_expansion=1.1,
                momentum_roc=0.6,
                peak_climax_confirmed=False,
                above_vwap=True,
            ),
        ),
        (
            "PARABOLIC_CLIMAX_SHORT_REVERSAL",
            dict(
                session="RTH",
                move_pct=28.0,
                rvol=4.0,
                vbr=2.5,
                hvr=1.0,
                trf_darkpool_ratio=0.30,
                range_expansion=3.0,
                momentum_roc=-1.2,
                peak_climax_confirmed=True,
                above_vwap=True,
            ),
        ),
        (
            "EXTREME_MOVER_CONTINUATION",
            dict(
                session="RTH",
                move_pct=6.1,
                rvol=1.6,
                vbr=1.2,
                hvr=0.9,
                trf_darkpool_ratio=0.20,
                range_expansion=1.2,
                momentum_roc=0.8,
                peak_climax_confirmed=False,
                above_vwap=True,
            ),
        ),
    ]
    seen_cats: set[str] = set()
    for expected_cat, kwargs in cases:
        out = disc.classify_extreme_mover_category(**kwargs)
        assert out["category"] == expected_cat
        assert out["archetype"] == disc.CATEGORY_TO_ENGINE_ARCHETYPE[expected_cat]
        seen_cats.add(out["category"])
    assert seen_cats == set(disc.EXTREME_MOVER_CATEGORIES)

    projected = disc.project_calibrated_weights_to_scanner(disc.DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS)
    assert set(projected.keys()) == {
        "move_weight",
        "rvol_weight",
        "trf_weight",
        "trf_block_weight",
        "vol_buildup_weight",
        "lit_iso_weight",
        "breakout_leader_bonus",
    }
    assert all(0.5 <= v <= 25.0 for v in projected.values())


def _optuna_feature_panel(days: list[date]) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for d in days:
        bars = pl.concat(
            [
                _make_synthetic_session_bars(
                    symbol="NVDA", day=d, prior_close=130.0, extreme_surge=True
                ),
                _make_synthetic_session_bars(
                    symbol="FLAT", day=d, prior_close=55.0, extreme_surge=False
                ),
            ],
            how="vertical",
        )
        parts.append(
            disc.extract_causal_intraday_mover_features(
                bars,
                prior_close_by_sym={"NVDA": 130.0, "FLAT": 55.0},
                baseline_vol_by_sym={"NVDA": 40_000_000.0, "FLAT": 30_000_000.0},
                short_vol_ratio_by_sym={"NVDA": 0.41, "FLAT": 0.22},
                enforce_prewall=True,
            )
        )
    return pl.concat(parts, how="vertical")


def test_optuna_calibration_storage_from_env_records_every_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset TIER0_OPTUNA_STORAGE keeps Optuna in memory; set, each call gets its own study."""
    import optuna

    tr_feat = _optuna_feature_panel([date(2026, 10, 6), date(2026, 10, 7)])
    ho_feat = _optuna_feature_panel([date(2026, 10, 12)])

    monkeypatch.delenv(res.OPTUNA_STORAGE_ENV, raising=False)
    in_memory = res.calibrate_extreme_mover_weights_optuna(tr_feat, ho_feat, n_trials=4, top_k=5)
    assert in_memory["optuna"]["storage"] == "in_memory"
    assert in_memory["optuna"]["study_name"] is None

    storage_url = f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}"
    monkeypatch.setenv(res.OPTUNA_STORAGE_ENV, storage_url)
    first = res.calibrate_extreme_mover_weights_optuna(tr_feat, ho_feat, n_trials=4, top_k=5)
    second = res.calibrate_extreme_mover_weights_optuna(tr_feat, ho_feat, n_trials=4, top_k=5)
    assert first["optuna"]["storage"] == second["optuna"]["storage"] == "rdb"
    assert first["optuna"]["study_name"] != second["optuna"]["study_name"]
    assert first["optuna"]["n_trials"] == second["optuna"]["n_trials"] == 4

    stored = {
        name: len(optuna.load_study(study_name=name, storage=storage_url).trials)
        for name in optuna.get_all_study_names(storage=storage_url)
    }
    assert stored == {first["optuna"]["study_name"]: 4, second["optuna"]["study_name"]: 4}


def test_optuna_prewall_calibration_nautilus_v2_replay_and_duckdb(tmp_path: Path) -> None:
    """Verify pre-wall Optuna calibration, Nautilus v2 replay, min-trail & DuckDB persistence."""
    train_days = [date(2026, 10, 6), date(2026, 10, 7), date(2026, 10, 8)]
    holdout_days = [date(2026, 10, 12), date(2026, 10, 13)]

    def _build_panel(days: list[date]) -> pl.DataFrame:
        parts: list[pl.DataFrame] = []
        for d in days:
            bars = pl.concat(
                [
                    _make_synthetic_session_bars(
                        symbol="NVDA", day=d, prior_close=130.0, extreme_surge=True
                    ),
                    _make_synthetic_session_bars(
                        symbol="SOXL", day=d, prior_close=35.0, extreme_surge=True
                    ),
                    _make_synthetic_session_bars(
                        symbol="FLAT", day=d, prior_close=55.0, extreme_surge=False
                    ),
                ],
                how="vertical",
            )
            parts.append(
                disc.extract_causal_intraday_mover_features(
                    bars,
                    prior_close_by_sym={"NVDA": 130.0, "SOXL": 35.0, "FLAT": 55.0},
                    baseline_vol_by_sym={
                        "NVDA": 40_000_000.0,
                        "SOXL": 25_000_000.0,
                        "FLAT": 30_000_000.0,
                    },
                    short_vol_ratio_by_sym={"NVDA": 0.41, "SOXL": 0.38, "FLAT": 0.22},
                    enforce_prewall=True,
                )
            )
        return pl.concat(parts, how="vertical")

    tr_feat = _build_panel(train_days)
    ho_feat = _build_panel(holdout_days)
    cal = res.calibrate_extreme_mover_weights_optuna(tr_feat, ho_feat, n_trials=6, top_k=5)
    assert cal["prewall_wall_date"] == disc.DISCOVERY_WALL_ISO
    assert cal["optuna"]["n_trials"] == 6
    assert abs(sum(cal["calibrated_simplex_weights"].values()) - 1.0) < 1e-4
    assert cal["holdout_calibrated"]["recall_at_k"] > 0.0
    assert cal["holdout_calibrated"]["premarket_early_hits"] >= 1

    # Replay NVDA observational Monday bars inside real NautilusTrader v2 BacktestEngine.
    obs_bars = _make_synthetic_session_bars(
        symbol="NVDA", day=date(2026, 11, 23), prior_close=125.81, extreme_surge=True
    )
    replay = res.replay_mover_with_nautilus_v2(
        obs_bars,
        symbol="NVDA",
        weights=cal["calibrated_simplex_weights"],
        score_threshold=cal["calibrated_score_threshold"],
        prior_close=125.81,
        baseline_vol=40_000_000.0,
        venue_profile="ALPACA_PAPER_1000",
        postwall_observational_only=True,
    )
    assert replay["engine"] == "NautilusTrader v2 BacktestEngine"
    assert replay["paper_only"] is True
    assert replay["live_execution_enabled"] is False
    assert replay["postwall_observational_only"] is True
    assert replay["excluded_from_calibration"] is True
    assert replay["nautilus_v2_replay_date_mapped_for_pit_guard"] == "2026-10-12"
    assert replay["nautilus_1x_4bps"]["bars_processed"] == obs_bars.height
    assert replay["nautilus_1x_4bps"]["stops_attached"] >= 1
    assert replay["nautilus_1x_4bps"]["outside_rth_market_entries"] == 0
    assert replay["nautilus_1x_4bps"]["session_transitions"] >= 1

    # Per-symbol min trailing table strictly bounded by immutable risk.py <= 2.00%.
    mt_table = res.compute_per_symbol_min_trailing_table(
        cal["holdout_calibrated"]["latency_table"], venue_profile="ALPACA_PAPER_1000"
    )
    assert len(mt_table) >= 2
    for row in mt_table:
        for sess_name, spec in row["sessions"].items():
            assert 0.0 < spec["min_trailing_pct"] <= float(rk.MAX_STOP_LOSS_PCT), (
                f"{row['symbol']} {sess_name} exceeded MAX_STOP_LOSS_PCT"
            )
            if sess_name == "OVERNIGHT":
                assert spec["min_trailing_pct"] <= 0.01

    # Bounded DuckDB persistence round-trip.
    dummy_manifest: dict[str, Any] = {
        "schema_version": "tier0.historical-extreme-mover-calibration.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prewall_wall_date": disc.DISCOVERY_WALL_ISO,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": res._EXPECTED_RISK_SHA256,
        "optuna": cal["optuna"],
        "categorized_mover_taxonomy": res._build_categorized_taxonomy_spec(),
        "per_symbol_min_trailing_floor": mt_table,
        "holdout_metrics": {"calibrated": cal["holdout_calibrated"]},
        "postwall_observational_current_week": {
            "early_detection_latency_table": [replay["detection_summary"]]
            if replay["detection_summary"]
            else []
        },
        "nvda_monday_premarket_e2e_replay": replay,
        "mlflow": {"logged": False, "run_id": None},
    }
    db_path = tmp_path / "calibration.duckdb"
    counts = res.persist_calibration_to_duckdb(dummy_manifest, db_path)
    assert db_path.is_file()
    assert counts["mover_taxonomy_rows"] == 5
    assert counts["per_symbol_min_trailing_rows"] == len(mt_table)

    # Verify scanner.load_extreme_mover_calibration consumes our manifest schema cleanly.
    from tier0_sota.live.scanner import load_extreme_mover_calibration

    cal_json = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    cal_json.write_text(
        json.dumps(
            {
                "prewall_wall_date": disc.FIT_END_ISO,
                "fit_cutoff_iso": disc.FIT_END_ISO,
                "calibrated_weights": cal["calibrated_weights"],
                "per_symbol_min_trailing_pct": {
                    row["symbol"]: row["rth_min_trailing_pct"] for row in mt_table
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_w, loaded_mt, loaded_meta = load_extreme_mover_calibration(cal_json)
    assert loaded_meta["manifest_loaded"] is True
    assert loaded_meta["applied_weight_count"] == 7
    assert loaded_meta["calibrated_symbols_count"] == len(mt_table)
    assert loaded_w["move_weight"] == cal["calibrated_scanner_weights"]["move_weight"]
    assert "NVDA" in loaded_mt and 0.0 < loaded_mt["NVDA"] <= float(rk.MAX_STOP_LOSS_PCT)


def test_discovery_and_research_preserve_adr0026_lazy_imports() -> None:
    """Importing discovery & research MUST keep heavy ML/Optuna/MLflow/DuckDB modules lazy."""
    probe = (
        "import json, sys; "
        "import tier0_sota.discovery, tier0_sota.research; "
        "heavy = ['optuna', 'mlflow', 'duckdb', 'lightgbm', 'catboost', 'shap', 'skfolio']; "
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_discovery_session_rvol_matches_live_scanner_bb0eb23_semantics() -> None:
    """discovery.py RVOL == live scanner (09:30 auction exclusion + ToD pace RVOL + blend)."""
    from types import SimpleNamespace

    from tier0_sota.live import scanner as sc

    for const in (
        "TOD_RVOL_RTH_CDF_ONE_MINUS_B",
        "TOD_RVOL_RTH_CDF_B",
        "TOD_RVOL_RTH_CDF_P",
        "TOD_RVOL_RTH_SHARE_OF_FULLDAY",
        "TOD_RVOL_PM_SHARE_OF_FULLDAY",
        "TOD_RVOL_EARLY_CLOSE_SCALE",
    ):
        assert getattr(disc, const) == getattr(sc, const), const
        assert getattr(sc, const) is getattr(disc, const), (
            f"{const} must be imported from discovery"
        )
    assert sc._xnys_rth_close_hm is disc.xnys_rth_close_minute_et
    assert disc.xnys_rth_close_minute_et(date(2026, 10, 15)) == 960
    assert disc.xnys_rth_close_minute_et(date(2025, 11, 28)) == 780

    baseline_20d = 2_000_000.0
    # Regular session (2026-10-15) and pre-wall XNYS 13:00 ET early close (2025-11-28).
    for day in (date(2026, 10, 15), date(2025, 11, 28)):
        rth_close_m = disc.xnys_rth_close_minute_et(day)
        starts_et = [
            datetime(day.year, day.month, day.day, 9, 0, tzinfo=NY) + timedelta(minutes=m)
            for m in (*range(0, 90), *range(235, 250))  # 09:00-10:29 & 12:55-13:09 ET
        ]
        vols: list[float] = []
        for k, st_et in enumerate(starts_et):
            if st_et.hour == 9 and st_et.minute == 30:
                vols.append(250_000.0)  # opening-auction bar
            elif st_et.hour < 9 or (st_et.hour == 9 and st_et.minute < 30):
                vols.append(1_000.0 + 37.0 * k)
            else:
                vols.append(
                    20_000.0 + float((k * 7_919) % 13_000) + (40_000.0 if k % 17 == 0 else 0.0)
                )
        close_ms = [(s.hour * 60 + s.minute) + 1 for s in starts_et]
        sess_lbl = [
            "PRE_MARKET" if cm <= 570 else ("RTH" if cm <= rth_close_m else "AFTER_HOURS")
            for cm in close_ms
        ]
        df = pl.DataFrame(
            {
                "symbol": ["SOXS"] * len(starts_et),
                "t_ns": [int(s.astimezone(UTC).timestamp()) * 1_000_000_000 for s in starts_et],
                "v": vols,
                "close_m": close_ms,
                "sess": sess_lbl,
                "mean_20d_vol": [baseline_20d] * len(starts_et),
            }
        )
        out = disc.compute_causal_session_rvol_frame(df, rth_close_m=rth_close_m)
        assert out.height == df.height
        sc_bars = [
            SimpleNamespace(timestamp=s.astimezone(UTC), volume=v)
            for s, v in zip(starts_et, vols, strict=True)
        ]
        checked_open_exclusion = False
        for i, row in enumerate(out.iter_rows(named=True)):
            sess_i = str(row["sess"])
            assert sc._bar_session(sc_bars[i]) == sess_i
            exp_same = sc._compute_same_session_rvol(
                sc_bars[: i + 1], sess_i, early_fallback_rvol=1.5
            )
            now_utc = sc_bars[i].timestamp + timedelta(minutes=1)
            exp_tod = sc.compute_tod_rvol(sum(vols[: i + 1]), baseline_20d, now_utc, sess_i)
            elapsed_rth = float(row["close_m"]) - 570.0
            exp_blend = (
                exp_tod
                if sess_i == "RTH" and exp_tod > 0.0 and 0.0 <= elapsed_rth < 60.0
                else max(exp_same, exp_tod)
            )
            assert row["rvol_same_session"] == pytest.approx(exp_same, rel=1e-9, abs=1e-12)
            assert row["tod_rvol"] == pytest.approx(exp_tod, rel=1e-9, abs=1e-12)
            assert row["rvol_blend"] == pytest.approx(exp_blend, rel=1e-9, abs=1e-12)
            if sess_i == "RTH" and int(row["close_m"]) == 586:  # 09:45 ET bar close
                rth_v = [
                    v for v, s in zip(vols[: i + 1], sess_lbl[: i + 1], strict=True) if s == "RTH"
                ]
                naive = (sum(rth_v[-5:]) / 5.0) / (sum(rth_v[:-5]) / len(rth_v[:-5]))
                assert row["rvol_same_session"] > naive  # 09:30 auction excluded from prior
                checked_open_exclusion = True
        assert checked_open_exclusion
        if rth_close_m < 960:
            assert "AFTER_HOURS" in set(out["sess"].to_list())


def test_per_symbol_indicator_interval_profiles_and_nautilus_parity_replay(
    tmp_path: Path,
) -> None:
    """Verify per-symbol indicator/interval calibration, DuckDB persistence & Nautilus parity."""
    from decimal import Decimal

    import duckdb

    rows = [
        {
            "symbol": "SOXL",
            "category": "PREMARKET_CATALYST_LEADER",
            "archetype": "PREMARKET_EARLY_IGNITION",
            "preferred_side": "LONG",
            "first_detect_price": 36.50,
            "natr_pct_at_detect": 0.0085,
            "spread_bps": 2.5,
            "session_peak_move_pct": 9.4,
        },
        {
            "symbol": "SMCI",
            "category": "EXTREME_MOVER_CONTINUATION",
            "archetype": "EARLY_EP_MOMENTUM_BURST",
            "preferred_side": "SHORT",
            "first_detect_price": 48.20,
            "natr_pct_at_detect": 0.0320,
            "spread_bps": 12.0,
            "session_peak_move_pct": -11.2,
        },
    ]
    tbl = res.compute_per_symbol_min_trailing_table(rows, venue_profile="ALPACA_PAPER_1000")
    assert len(tbl) == 2
    by_sym = {r["symbol"]: r for r in tbl}
    assert by_sym["SOXL"]["spread_bps"] == pytest.approx(2.5)
    assert by_sym["SMCI"]["spread_bps"] == pytest.approx(12.0)
    assert by_sym["SOXL"]["rth_min_trailing_pct"] < by_sym["SMCI"]["rth_min_trailing_pct"]

    for sym, r in by_sym.items():
        ip = r["indicator_interval_profile"]
        assert ip["schema_version"] == "tier0.symbol-indicator-interval-profile.v1"
        assert ip["symbol"] == sym
        assert ip["confirmation_bar_interval"] == "5m"
        assert ip["rth_entry_mode"] == "COLLARED_LIMIT_OTO"
        assert ip["emulate_oto_stop"] is False
        assert ip["min_reentry_lock_tier"] == 2
        assert ip["reentry_cooldown_secs"] == 60
        for sess_spec in r["sessions"].values():
            assert "adaptive_breakeven_trigger_pct" in sess_spec
            assert "fast_sell_non_noise_reversal_pct" in sess_spec
            assert "fee_and_spread_noise_floor" in sess_spec
            assert "peak_climax_reverse_trigger_pct" in sess_spec
            assert "ultra_liquid_tier" in sess_spec

    assert by_sym["SOXL"]["indicator_interval_profile"]["primary_bar_interval"] == "1m"
    assert by_sym["SOXL"]["indicator_interval_profile"]["r_lock_preset"] == "default_tight"
    assert by_sym["SMCI"]["indicator_interval_profile"]["primary_bar_interval"] == "5m"
    assert by_sym["SMCI"]["indicator_interval_profile"]["r_lock_preset"] == "breathing_compound"

    db_path = tmp_path / "ind_profiles.duckdb"
    counts = res.persist_calibration_to_duckdb(
        {
            "schema_version": "tier0.historical-extreme-mover-calibration.v1",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "prewall_wall_date": disc.DISCOVERY_WALL_ISO,
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": res._EXPECTED_RISK_SHA256,
            "optuna": {"n_trials": 4},
            "categorized_mover_taxonomy": res._build_categorized_taxonomy_spec(),
            "per_symbol_min_trailing_floor": tbl,
            "holdout_metrics": {"calibrated": {"latency_table": []}},
            "postwall_observational_current_week": {"early_detection_latency_table": []},
            "nvda_monday_premarket_e2e_replay": {"milestones": []},
            "mlflow": {"logged": False, "run_id": None},
        },
        db_path,
    )
    assert counts["per_symbol_indicator_profiles_rows"] == 2
    with duckdb.connect(str(db_path), read_only=True) as con:
        stored_syms = [
            row[0]
            for row in con.execute(
                "SELECT symbol FROM per_symbol_indicator_profiles ORDER BY symbol"
            ).fetchall()
        ]
    assert stored_syms == ["SMCI", "SOXL"]

    bars = _make_synthetic_session_bars(
        symbol="SOXL", day=date(2026, 10, 12), prior_close=36.50, extreme_surge=True
    )
    rep = res.replay_mover_with_nautilus_v2(
        bars,
        symbol="SOXL",
        prior_close=36.50,
        baseline_vol=25_000_000.0,
        rth_entry_mode="COLLARED_LIMIT_OTO",
        emulate_oto_stop=False,
        min_reentry_lock_tier=2,
        min_trailing_pct_override=Decimal(str(by_sym["SOXL"]["rth_min_trailing_pct"])),
        archetype="PREMARKET_EARLY_IGNITION",
        enable_non_noise_fast_sell=True,
    )
    assert rep["nautilus_1x_4bps"]["unprotected_shares_count"] == 0
    assert "reentry_loser_blocks" in rep["nautilus_1x_4bps"]
    assert "fast_sell_exits" in rep["nautilus_1x_4bps"]


THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
    "TIER0_DUCKDB_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def test_duckdb_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("TIER0_DUCKDB_THREADS", "TIER0_DUCKDB_MEMORY_LIMIT", "DUCKDB_TEMP_DIRECTORY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    spill = tmp_path / ".cache" / "duckdb-tmp"
    assert res.duckdb_runtime_config() == {
        "threads": 4,
        "memory_limit": "2GB",
        "temp_directory": str(spill),
        "preserve_insertion_order": False,
    }
    assert spill.is_dir()
    assert res.duckdb_runtime_config(default_threads=99)["threads"] == 16
    assert res.duckdb_runtime_config(default_threads=0)["threads"] == 1
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "-1")
    assert res.duckdb_runtime_config()["threads"] == 1
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "invalid")
    assert res.duckdb_runtime_config(default_threads=3)["threads"] == 3
    assert res.duckdb_runtime_config(default_threads=99)["threads"] == 16


@pytest.mark.parametrize("value, expected", [(None, 4), ("-1", 4), ("0", 4), ("2", 2), ("100", 16)])
def test_study_thread_count(value: str | None, expected: int) -> None:
    assert res.study_thread_count(value) == expected


def test_shared_duckdb_evidence_readers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.run_h114_prewall_study import _read_disk_z_calibration_audit

    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_path / "spill"))
    cfg = res.duckdb_runtime_config(preserve_insertion_order=True)
    manifests = tmp_path / "manifests"
    audit = manifests / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    audit.parent.mkdir(parents=True)
    cal = manifests / "historical_extreme_mover_calibration.duckdb"
    with duckdb.connect(cal, config=dict(cfg)) as db:
        db.execute("""CREATE TABLE per_symbol_min_trailing AS SELECT 'NVDA' AS symbol,
            'A' AS category, 'B' AS archetype, 'LONG' AS preferred_side, 1 AS natr_pct,
            2 AS rth_min_trailing_pct, 2 AS premarket_min_trailing_pct,
            2 AS afterhours_min_trailing_pct, 2 AS overnight_min_trailing_pct""")
    with duckdb.connect(audit, config=dict(cfg)) as db:
        db.execute("CREATE TABLE evidence(i INT)")

    with duckdb.connect(cal, read_only=True, config=dict(cfg)):
        assert e2e.load_per_symbol_trailing_and_catalog(tmp_path)["NVDA"]["in_calibrated_27"]
        assert _read_disk_z_calibration_audit(cal)["latest_per_symbol_min_trailing_rows"] == 1
    with duckdb.connect(audit, read_only=True, config=dict(cfg)):
        links = e2e.discover_upstream_deep_links(tmp_path, mlflow_meta_by_strategy={})
        assert links["sim_prewall_audit_duckdb"]["tables"] == ["evidence"]

    # With an incompatible external reader the error must reach the caller, not become no evidence.
    with duckdb.connect(cal, read_only=True, config=dict(res.duckdb_runtime_config())):
        with pytest.raises(duckdb.ConnectionException, match="different configuration"):
            _read_disk_z_calibration_audit(cal)
        with pytest.raises(duckdb.ConnectionException, match="different configuration"):
            e2e.load_per_symbol_trailing_and_catalog(tmp_path)
    with (
        duckdb.connect(audit, read_only=True, config=dict(res.duckdb_runtime_config())),
        pytest.raises(duckdb.ConnectionException, match="different configuration"),
    ):
        e2e.discover_upstream_deep_links(tmp_path, mlflow_meta_by_strategy={})
    lane = manifests / "paper_lane_pa1.duckdb"
    with duckdb.connect(lane, config=dict(cfg)) as db:
        db.execute("CREATE TABLE evidence(i INT)")
    with (
        duckdb.connect(
            f"duckdb:{lane.resolve()}", read_only=True, config=dict(res.duckdb_runtime_config())
        ),
        pytest.raises(duckdb.ConnectionException, match="different configuration"),
    ):
        e2e.load_postwall_paper_tca_by_symbol(tmp_path)


@pytest.fixture
def paper_lane(tmp_path: Path) -> Path:
    lane = tmp_path / "manifests" / "paper_lane_pa1.duckdb"
    lane.parent.mkdir()
    with duckdb.connect(lane) as db:
        db.execute("CREATE TABLE paper_daily_fuse AS SELECT 'owner' AS account_id")
        db.execute("""CREATE TABLE paper_entry_decisions (
            symbol VARCHAR, side VARCHAR, entry_qty INT, closed_at TIMESTAMP)""")
        db.execute("""CREATE TABLE paper_supervised_stops AS SELECT 'NVDA' AS symbol,
            'id' AS broker_order_id, 'RTH' AS session, 'native' AS protective_stop_mode,
            10 AS collar_bps, 1 AS max_loss_pct, 'OPEN' AS status""")
    return lane


@pytest.mark.parametrize("explicit_spill", [False, True])
def test_paper_lane_readers_share_canonical_connection(
    paper_lane: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_spill: bool
) -> None:
    from tests.test_w15_ledger_lost_rows import another_program_can_write

    from tier0_sota.live.paper_farm import open_bounded_duckdb
    from tier0_sota.openbb_backend import main as cockpit

    monkeypatch.setattr(cockpit, "MANIFEST_DIR", tmp_path / "manifests")
    with duckdb.connect(paper_lane) as db:
        db.execute("""CREATE TABLE paper_tca_fills AS SELECT 'NVDA' AS symbol, 'BUY' AS side,
            'RTH' AS session, 'native' AS protective_stop_mode, 1 AS filled_qty, 9 AS fill_price,
            3 AS implementation_shortfall_bps, 4 AS total_net_cost_bps, 5 AS markout_60s_bps,
            0 AS commission_usd, 0 AS borrow_fee_usd, '2026-12-09T15:00:00Z' AS ts_utc""")
    if explicit_spill:
        monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_path / "spill"))
    else:
        monkeypatch.delenv("DUCKDB_TEMP_DIRECTORY", raising=False)
    with open_bounded_duckdb(paper_lane, read_only=True) as held:
        evidence = e2e.load_postwall_paper_tca_by_symbol(tmp_path)
        assert evidence["NVDA"]["supervised_stops"]["stops_count"] == 1
        assert reconciliation._snapshot(paper_lane) == (
            held.execute("SELECT sha256('owner')").fetchall()[0][0],
            {},
            0,
            [],
        )
        assert cockpit.sim_vs_paper_tca_reconciliation()[0]["fills_count"] == 1
        assert [r["source"] for r in cockpit.persymbol_tca_parity_strata()] == ["DUCKDB_PA1"]
        # If one of them had opened the file a second time, closing it would have released the lock.
        assert not another_program_can_write(paper_lane)
    assert another_program_can_write(paper_lane)


@contextmanager
def _deny_duckdb_open(fault: str, *paths: Path):
    with ExitStack() as stack:
        if fault == "mode000":
            if os.name != "posix" or os.geteuid() == 0:
                pytest.skip("mode 000 requires a non-root POSIX process")
            for path in paths:
                stack.callback(path.chmod, path.stat().st_mode)
                path.chmod(0)
        else:
            # Keep all write connections alive until the parent closes stdin.
            code = (
                "import duckdb, sys; "
                "dbs = [duckdb.connect(p, config={'threads': 1}) for p in sys.argv[1:]]; "
                "print('locked', flush=True); sys.stdin.read()"
            )
            writer = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-c", code, *map(str, paths)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            assert writer.stdin is not None and writer.stdout is not None
            stack.callback(writer.stdin.close)
            assert writer.stdout.readline().strip() == "locked"
        yield


@pytest.mark.parametrize(
    "fault", ["invalid_memory", "connect_oserror", "mode000", "writer_lock", "binder", "spill"]
)
def test_negative_controls_mode000_lock_parser_binder_spill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from scripts.run_h114_prewall_study import _read_disk_z_calibration_audit

    manifests = tmp_path / "manifests"
    audit = manifests / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    audit.parent.mkdir(parents=True)
    cal = manifests / "historical_extreme_mover_calibration.duckdb"
    paths = (cal, audit, manifests / "paper_lane_pa1.duckdb")
    for path in paths:
        with duckdb.connect(path, config={"threads": 1}) as db:
            for table in ("per_symbol_min_trailing", "paper_tca_fills", "calibration_runs"):
                db.execute(f"CREATE TABLE {table}(i INTEGER)")  # noqa: S608 - fixed names
    spill = tmp_path / "spill"
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(spill))
    if fault == "invalid_memory":
        monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", "not-a-size")
        error = duckdb.ParserException
    elif fault == "connect_oserror":

        def denied(*args, **kwargs):
            raise OSError("connect denied")

        monkeypatch.setattr(duckdb, "connect", denied)
        error = OSError
    elif fault == "binder":
        error = duckdb.BinderException
    elif fault == "spill":
        error = PermissionError
    else:
        error = duckdb.IOException
    with ExitStack() as stack:
        if fault in ("mode000", "writer_lock"):
            stack.enter_context(_deny_duckdb_open(fault, *paths))
        if fault == "spill":
            spill.mkdir(mode=0o500)
            stack.callback(spill.chmod, 0o700)
            if os.access(spill, os.W_OK):
                pytest.skip("effective user bypasses directory write permissions")
        for read_evidence in (
            lambda: e2e.load_per_symbol_trailing_and_catalog(tmp_path),
            lambda: e2e.load_postwall_paper_tca_by_symbol(tmp_path),
            lambda: _read_disk_z_calibration_audit(cal),
        ):
            with pytest.raises(error):
                read_evidence()
        if fault == "binder":
            # SHOW TABLES has no user columns to misbind. Exercise a real failing
            # catalog query on this connection instead of synthesizing the exception.
            execute = duckdb.DuckDBPyConnection.execute

            def missing_column(con, query, *args, **kwargs):
                if query == "SHOW TABLES":
                    query = "SELECT absent FROM calibration_runs"
                return execute(con, query, *args, **kwargs)

            monkeypatch.setattr(duckdb.DuckDBPyConnection, "execute", missing_column)
        with pytest.raises(error):
            e2e.discover_upstream_deep_links(tmp_path, mlflow_meta_by_strategy={})


def test_optional_paper_lane_incompatible_schema(paper_lane: Path, tmp_path: Path) -> None:
    with duckdb.connect(paper_lane) as db:
        db.execute("CREATE TABLE paper_tca_fills AS SELECT 'NVDA' AS symbol")
    with pytest.raises(duckdb.BinderException, match="implementation_shortfall_bps"):
        e2e.load_postwall_paper_tca_by_symbol(tmp_path)


def test_read2_malformed_replaces_clean_receipt_and_merit_fails(tmp_path: Path) -> None:
    clients = {}
    for lane, name in reconciliation.merit.PAPER_LEDGERS.items():
        uid = uuid4()
        with duckdb.connect(tmp_path / name, config={"threads": 1}) as db:
            db.execute("CREATE TABLE paper_daily_fuse AS SELECT ?::UUID AS account_id", [uid])
            db.execute("""CREATE TABLE paper_entry_decisions (
                symbol VARCHAR, side VARCHAR, entry_qty INT, closed_at TIMESTAMP,
                decided_at TIMESTAMP)""")
        clients[lane] = SimpleNamespace(
            get_account=lambda uid=uid: SimpleNamespace(id=uid), get_all_positions=list
        )

    receipt = tmp_path / reconciliation.merit.RECONCILIATION_FILE
    reconciliation.generate_ledger_broker_reconciliation(tmp_path, clients)
    assert json.loads(receipt.read_bytes())["all_reconciled"] is True
    assert reconciliation.summarize_merit_blockers(tmp_path)["reconciliation"]["status"] == "pass"

    def commit_invalid_position():
        path = tmp_path / reconciliation.merit.PAPER_LEDGERS["ALPACA_PA1"]
        with duckdb.connect(path, config={"threads": 1}) as db:
            db.execute("INSERT INTO paper_entry_decisions VALUES ('NVDA', 'LONG', 0, NULL, now())")
        return []

    clients["ALPACA_PA1"].get_all_positions = commit_invalid_position
    reconciliation.generate_ledger_broker_reconciliation(tmp_path, clients)
    delta = json.loads(receipt.read_bytes())
    assert delta["all_reconciled"] is False
    lane_result = delta["accounts"]["ALPACA_PA1"]
    assert lane_result["status"] == reconciliation.DELTA
    assert lane_result["deltas"] == [{"kind": "LEDGER_UNREADABLE_OR_POSITION_INVALID"}]
    assert reconciliation.summarize_merit_blockers(tmp_path)["reconciliation"]["status"] == "fail"


@pytest.mark.parametrize("read_number", [1, 2])
@pytest.mark.parametrize(
    "fault", ["spill", "config_mismatch", "invalid_memory", "mode000", "writer_lock"]
)
def test_local_snapshot_errors_escape_reconciliation(
    paper_lane: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, read_number: int
) -> None:
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_path / "spill"))
    error = {
        "spill": OSError,
        "config_mismatch": duckdb.ConnectionException,
        "invalid_memory": duckdb.ParserException,
        "mode000": duckdb.IOException,
        "writer_lock": duckdb.IOException,
    }[fault]
    with ExitStack() as stack:

        def trigger():
            if fault == "spill":
                monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(paper_lane / "spill"))
            elif fault == "invalid_memory":
                monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", "not-a-size")
            elif fault in ("mode000", "writer_lock"):
                stack.enter_context(_deny_duckdb_open(fault, paper_lane))
            else:
                name = f"duckdb:{paper_lane.resolve()}"
                stack.enter_context(duckdb.connect(name, read_only=True, config={"threads": 1}))

        def positions():
            assert read_number == 2
            trigger()
            return []

        if read_number == 1:
            trigger()
        client = SimpleNamespace(
            get_account=lambda: SimpleNamespace(id="00000000-0000-0000-0000-000000000001"),
            get_all_positions=positions,
        )
        with pytest.raises(error):
            reconciliation._reconcile_lane("PA1", paper_lane, {"PA1": client})


def test_bounded_native_lgbm_shap_under_ambient_two_threads() -> None:
    # Read LightGBM's own OpenMP team-size accessor, not the host libgomp default.
    probe = """
import lightgbm as lgb
import numpy as np
import shap
from lightgbm.basic import _LIB
from tier0_sota.research import lgbm_shap_contributions

x = np.arange(96, dtype=float).reshape(32, 3)
m = lgb.LGBMRegressor(n_jobs=1, n_estimators=4, min_child_samples=2, verbosity=-1).fit(x, x[:, 0])
reference = shap.TreeExplainer(m)(x)
pred = m.booster_.predict(x, num_threads=2)
assert _LIB.OMP_NUM_THREADS() == 2
c = lgbm_shap_contributions(m, x, 1)
assert _LIB.OMP_NUM_THREADS() == 1
np.testing.assert_allclose(c[:, :-1], reference.values)
np.testing.assert_allclose(c[:, -1], reference.base_values)
np.testing.assert_allclose(c.sum(axis=1), pred)
"""
    subprocess.run(
        [sys.executable, "-c", probe], env={**os.environ, "OMP_NUM_THREADS": "2"}, check=True
    )


def test_downstream_ml4t_catboost_zero_uncapped_pool_builds(tmp_path: Path) -> None:
    # Start a fresh OpenMP runtime; changing os.environ in the test runner is too late.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_extreme_mover_calibration import _probe_attribution; "
            "import sys; from pathlib import Path; _probe_attribution(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "OMP_NUM_THREADS": "2",
            "TIER0_LGBM_THREADS": "1",
            "TIER0_CATBOOST_THREAD_COUNT": "1",
            "TIER0_CATBOOST_TASK_TYPE": "CPU",
        },
        check=True,
    )


def _probe_attribution(tmp_path: Path) -> None:
    from collections import Counter

    import lightgbm as lgb
    import ml4t.diagnostic.api as api
    import numpy as np
    import shap
    from catboost import CatBoostRegressor, Pool
    from lightgbm.basic import _LIB
    from scripts import generate_ml4t_and_shap_tearsheets as sheets
    from scripts import run_h119_prewall_study as h119
    from scripts import run_h120_prewall_study as h120

    assert _LIB.OMP_NUM_THREADS() == 2
    phase = ""
    calls = Counter()
    predict = lgb.Booster.predict
    fit = lgb.LGBMRegressor.fit
    cat_fi = CatBoostRegressor.get_feature_importance
    cat_predict = CatBoostRegressor._base_predict
    analyze = api.analyze_ml_importance
    init_pool = Pool._init_pool
    shap_values = shap.TreeExplainer.shap_values
    pool_threads = []
    native_contrib = []

    def record_pool(pool, *args, **kwargs):
        # CatBoost 1.2.10 Pool._init passes thread_count last to its Cython boundary.
        pool_threads.append(kwargs["thread_count"] if "thread_count" in kwargs else args[-1])
        calls[phase, "pool"] += 1
        return init_pool(pool, *args, **kwargs)

    def record_fit(model, *args, **kwargs):
        assert model.get_params()["n_jobs"] == 1
        return fit(model, *args, **kwargs)

    def record_predict(model, *args, **kwargs):
        out = predict(model, *args, **kwargs)
        assert _LIB.OMP_NUM_THREADS() == 1
        calls[phase, "shap" if kwargs.get("pred_contrib") else "predict"] += 1
        return out

    def record_fi(model, *args, **kwargs):
        assert kwargs["thread_count"] == 1
        values = cat_fi(model, *args, **kwargs)
        if "ShapValues" in (kwargs.get("type"), kwargs.get("fstr_type")):
            calls[phase, "cat_shap"] += 1
            if phase == "direct":
                native_contrib.append(values)
        return values

    def record_cat_predict(
        model, pool, prediction_type, ntree_start, ntree_end, thread_count, verbose, task_type
    ):
        assert thread_count == 1
        calls[phase, "cat_predict"] += 1
        return cat_predict(
            model, pool, prediction_type, ntree_start, ntree_end, thread_count, verbose, task_type
        )

    def record_analysis(model, *args, **kwargs):
        nonlocal phase
        phase = type(model).__name__
        result = analyze(model, *args, **kwargs)
        assert set(result["methods_run"]) == {"mdi", "pfi", "shap"}, result["methods_failed"]
        if isinstance(model, CatBoostRegressor):
            # Unmodified upstream TreeExplainer, with the supported bounded Pool input.
            ref = shap.TreeExplainer(model)
            expected = shap_values(ref, Pool(args[0], thread_count=1))
            actual = result["method_results"]["shap"]
            np.testing.assert_array_equal(actual["shap_values"], expected)
            np.testing.assert_array_equal(native_contrib[0][:, :-1], expected)
            np.testing.assert_array_equal(native_contrib[0][:, -1], ref.expected_value)
            assert actual["base_value"] == ref.expected_value
        return result

    class AttributionRendered(Exception):
        pass

    def rendered(*args):
        raise AttributionRendered

    x = np.random.default_rng(42).normal(size=(96, len(sheets.CAUSAL_FEATURE_COLUMNS)))
    panel = pl.DataFrame({name: x[:, i] for i, name in enumerate(h119.FEATURES)}).with_columns(
        pl.lit("NVDA").alias("symbol"),
        pl.Series("ts", np.arange(96) * h119.MINUTE),
        pl.Series("day", ["2025-06-30"] * 64 + ["2025-07-01"] * 32),
        pl.Series("c", 50 + x[:, 0]),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lgb.LGBMRegressor, "fit", record_fit)
        mp.setattr(lgb.Booster, "predict", record_predict)
        mp.setattr(h119, "load_panel", lambda *_: SimpleNamespace(x=panel))
        mp.setattr(shap, "save_html", rendered)
        for study in (h119, h120):
            phase = study.__name__
            mp.setattr(study, "SHEETS", tmp_path)
            with pytest.raises(AttributionRendered):
                study.attribution()
            assert calls[phase, "shap"] > 0
        phase = "direct"
        mp.setattr(Pool, "_init_pool", record_pool)
        mp.setattr(CatBoostRegressor, "get_feature_importance", record_fi)
        mp.setattr(CatBoostRegressor, "_base_predict", record_cat_predict)
        mp.setattr(api, "analyze_ml_importance", record_analysis)
        df = pl.DataFrame(x, schema=list(sheets.CAUSAL_FEATURE_COLUMNS)).with_columns(
            pl.Series("next1_mfe_pct", x[:, 0]), pl.lit("2025-01-02").alias("trade_date")
        )
        report = sheets.generate_prewall_attribution_reports(
            df, output_dir=tmp_path, max_eval_rows=12, shapiq_eval_rows=2
        )
    assert shap.TreeExplainer.shap_values is shap_values
    assert set(pool_threads) == {1}, pool_threads
    assert max(report[f"{name}_additivity_max_error"] for name in ("lgbm", "catboost")) < 1e-10
    for stage, methods in (
        ("direct", ("shap", "cat_shap", "cat_predict", "pool")),
        ("LGBMRegressor", ("predict", "shap")),
        ("CatBoostRegressor", ("cat_predict", "cat_shap", "pool")),
    ):
        assert all(calls[stage, method] for method in methods), calls


@pytest.mark.parametrize(
    "damage", ["bad_magic", "empty", 16, 4096, 12288, "checksum", "half", "last"]
)
def test_truncation_16_4096_12288_checksum_and_last_byte_warn_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], damage
) -> None:
    from scripts.run_h114_prewall_study import _read_disk_z_calibration_audit

    manifests = tmp_path / "manifests"
    audit = manifests / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    audit.parent.mkdir(parents=True)
    cal = manifests / "historical_extreme_mover_calibration.duckdb"
    lane = manifests / "paper_lane_pa1.duckdb"
    fixture = tmp_path / "healthy.duckdb"
    with duckdb.connect(fixture, config={"threads": 1}) as db:
        db.execute("""CREATE TABLE per_symbol_min_trailing AS SELECT 'NVDA' AS symbol,
            md5(i::VARCHAR) AS category, 'B' AS archetype, 'LONG' AS preferred_side, 1 AS natr_pct,
            2 AS rth_min_trailing_pct, 2 AS premarket_min_trailing_pct,
            2 AS afterhours_min_trailing_pct, 2 AS overnight_min_trailing_pct
            FROM range(50000) t(i)""")
    data = bytearray(fixture.read_bytes())
    if damage == "checksum":
        data[0] ^= 1
    elif damage == "bad_magic":
        data = b"not a DuckDB database"
    elif damage == "empty":
        data = b""
    else:
        end = {"half": len(data) // 2, "last": -1}.get(damage, damage)
        del data[end:]
    for path in (audit, cal, lane):
        path.write_bytes(data)
    if damage in ("half", "last"):
        with duckdb.connect(cal, read_only=True, config={"threads": 1}) as db:
            assert db.execute("SHOW TABLES").fetchall()
            with pytest.raises(duckdb.IOException, match="Could not read enough bytes"):
                db.execute("SELECT category FROM per_symbol_min_trailing").fetchall()
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_path / "spill"))
    (manifests / "historical_extreme_mover_calibration_manifest.json").write_text(
        json.dumps(
            {
                "prewall_wall_date": disc.FIT_END_ISO,
                "fit_cutoff_iso": disc.FIT_END_ISO,
                "per_symbol_min_trailing_floor": [{"symbol": "NVDA", "natr_pct": 1.5}],
            }
        ),
        encoding="utf-8",
    )
    assert e2e.load_per_symbol_trailing_and_catalog(tmp_path)["NVDA"]["natr_pct"] == 1.5
    assert e2e.load_postwall_paper_tca_by_symbol(tmp_path) == {}
    links = e2e.discover_upstream_deep_links(tmp_path, mlflow_meta_by_strategy={})
    assert links["sim_prewall_audit_duckdb"]["tables"] == []
    assert _read_disk_z_calibration_audit(cal)["available"] is False
    warnings = [line for line in capsys.readouterr().err.splitlines() if "[WARN]" in line]
    for path, count in ((audit, 1), (cal, 2), (lane, 1)):
        assert sum(str(path) in line for line in warnings) == count


def test_uncreatable_spill_directory_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = tmp_path / "manifests" / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    audit.parent.mkdir(parents=True)
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_path / "spill"))
    with duckdb.connect(audit, config=dict(res.duckdb_runtime_config())) as db:
        db.execute("CREATE TABLE evidence(i INT)")
    invalid = audit / "not-a-directory"
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(invalid))
    with pytest.raises(OSError) as exc:
        e2e.discover_upstream_deep_links(tmp_path, mlflow_meta_by_strategy={})
    assert exc.value.filename == str(invalid)
    # Even a broken optional database must not mask the independently invalid runtime config.
    manifests = tmp_path / "manifests"
    cal = manifests / "historical_extreme_mover_calibration.duckdb"
    cal.touch()
    (manifests / "paper_lane_pa1.duckdb").touch()
    from scripts.run_h114_prewall_study import _read_disk_z_calibration_audit

    for reader, path in (
        (e2e.load_postwall_paper_tca_by_symbol, tmp_path),
        (e2e.load_per_symbol_trailing_and_catalog, tmp_path),
        (_read_disk_z_calibration_audit, cal),
    ):
        with pytest.raises(OSError) as exc:
            reader(path)
        assert exc.value.filename == str(invalid)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX directory permissions")
def test_existing_unwritable_spill_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spill = tmp_path / "spill"
    spill.mkdir(mode=0o500)
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(spill))
    try:
        if os.access(spill, os.W_OK):
            pytest.skip("effective user bypasses directory write permissions")
        with pytest.raises(PermissionError) as exc:
            res.duckdb_runtime_config()
        assert exc.value.filename == str(spill)
    finally:
        spill.chmod(0o700)


@pytest.mark.parametrize("read_only", [False, True])
def test_duckdb_current_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
) -> None:
    spill = tmp_path / "spill"
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(spill))
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "3")
    monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", "128MiB")
    cfg = res.duckdb_runtime_config(preserve_insertion_order=read_only)
    path = str(tmp_path / "fixture.duckdb") if read_only else ":memory:"
    if read_only:
        with duckdb.connect(path, config=dict(cfg)) as con:
            con.execute("CREATE TABLE fixture(i INTEGER)")
    with duckdb.connect(path, read_only=read_only, config=dict(cfg)) as con:
        assert con.execute(
            "SELECT current_setting('threads'), current_setting('memory_limit'), "
            "current_setting('temp_directory'), current_setting('preserve_insertion_order')"
        ).fetchone() == (3, "128.0 MiB", str(spill), read_only)
    assert spill.is_dir()


def test_worker_limits_override_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in THREAD_VARS:
        monkeypatch.setenv(key, "12")
    monkeypatch.delenv("VECLIB_MAXIMUM_THREADS")
    assert pickle.dumps(res.configure_worker_thread_limits)
    with res.study_pool_environment():
        assert all(os.environ[key] == "1" for key in THREAD_VARS)
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=res.configure_worker_thread_limits,
        ) as pool:
            assert pool.submit(pl.thread_pool_size).result(timeout=60) == 1
    assert "VECLIB_MAXIMUM_THREADS" not in os.environ
    assert all(os.environ[key] == "12" for key in THREAD_VARS[:-1])


def test_streaming_parquet_plans(tmp_path: Path) -> None:
    table = pl.DataFrame(
        {
            "day": ["2026-10-15", "2026-10-15", "2026-10-16"],
            "symbol": ["NVDA", "AMD", "NVDA"],
            "t_ns": [2, 1, 3],
            **{col: [1, 2, 3] for col in "ohlcv"},
        }
    )
    path = tmp_path / "bars.parquet"
    table.write_parquet(path, row_group_size=1)
    days, symbols, post = e2e._scan_parquet_dates_and_symbols_by_year(
        path,
        date_col="day",
        symbol_col="symbol",
        cutoff_date=date(2026, 10, 15),
    )
    assert (days[2026], symbols[2026], post) == (1, 2, 1)
    assert set(mtf._discover_lake_symbols([tmp_path], None)) == {"AMD", "NVDA"}
    frames = mtf._load_symbol_frames_from_lake(
        [tmp_path], ["NVDA"], cutoff_ns=mtf.BAR_DURATION_NS + 2
    )
    assert list(frames) == ["NVDA"]
    assert frames["NVDA"]["t_ns"].to_list() == [2]


STUDIES = [
    f"run_h{n}_prewall_study" for n in (109, 111, 112, 113, 114, 118, 119, 120, 121, 122)
] + [
    "run_h123_upstream_tv_parity_study",
    "run_h124_h126_positive_skew_study",
]
PIPELINES = [
    "build_persymbol_e2e_manifest",
    "build_persymbol_mtf_playback_manifest",
    "generate_ledger_broker_reconciliation",
    "generate_ml4t_and_shap_tearsheets",
    "run_stage4_drills",
]


@pytest.mark.parametrize(
    "path", ["src/tier0_sota/research.py", *(f"scripts/{s}.py" for s in STUDIES + PIPELINES)]
)
def test_compute_call_contract(path: str) -> None:
    tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    streaming_plans = {
        "build_persymbol_e2e_manifest": 4,
        "build_persymbol_mtf_playback_manifest": 2,
    }
    expected_collects = streaming_plans.get(Path(path).stem)
    collects = 0
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        name = ast.unparse(call.func)
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        where = f"{path}:{call.lineno}"
        if name == "duckdb.connect":
            config = kwargs["config"]
            if isinstance(config, ast.Call) and ast.unparse(config.func) == "dict":
                assert len(config.args) == 1 and not config.keywords, where
                config = config.args[0]
            if isinstance(config, ast.Name):
                # The calibration writer narrows the threads in its local config before opening.
                scope: ast.AST = call
                while not isinstance(scope, ast.FunctionDef):
                    scope = parents[scope]
                assignments = [
                    node.value
                    for node in ast.walk(scope)
                    if isinstance(node, ast.Assign)
                    and node.lineno < call.lineno
                    and any(isinstance(t, ast.Name) and t.id == config.id for t in node.targets)
                ]
                assert len(assignments) == 1, where
                config = assignments[0]
            assert isinstance(config, ast.Call) and ast.unparse(config.func) in (
                "duckdb_runtime_config",
                "res.duckdb_runtime_config",
            ), where
        elif name == "ProcessPoolExecutor":
            assert (
                ast.unparse(kwargs["initializer"]) == "research.configure_worker_thread_limits"
            ), where
            pool_item = parents[call]
            assert isinstance(pool_item, ast.withitem), where
            owner = parents[pool_item]
            assert isinstance(owner, ast.With), where
            before = owner.items[: owner.items.index(pool_item)]
            assert any(
                ast.unparse(item.context_expr) == "research.study_pool_environment()"
                for item in before
            ), where
        elif (
            expected_collects is not None
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "collect"
        ):
            assert ast.literal_eval(kwargs["engine"]) == "streaming", where
            collects += 1
        elif (
            name == "os.environ.get"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value in ("TIER0_LGBM_THREADS", "TIER0_CATBOOST_THREAD_COUNT")
        ):
            parent = parents[call]
            assert isinstance(parent, ast.Call) and ast.unparse(parent.func) in (
                "res.study_thread_count",
                "research.study_thread_count",
            ), where
    if expected_collects is not None:
        assert collects == expected_collects, path
