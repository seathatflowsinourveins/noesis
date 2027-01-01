"""Item 667 tests: strict FIT <= 2026-10-01 boundary guards & scanner truthfulness."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_persymbol_e2e_manifest as e2e_manifest  # noqa: E402
from scripts import nautilus_mcp_server as mcp_srv  # noqa: E402
from scripts import run_early_mover_compounding as emc  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota.live import scanner  # noqa: E402
from tier0_sota.tv import audit_status  # noqa: E402


def _make_bar(
    ts_utc: datetime, o: float, h: float, lo: float, c: float, v: float
) -> SimpleNamespace:
    return SimpleNamespace(timestamp=ts_utc, open=o, high=h, low=lo, close=c, volume=v)


def _valid_tuning_payload(
    now_utc: datetime,
    *,
    cutoff: str = "2026-10-01",
    train_days: list[str] | None = None,
    val_days: list[str] | None = None,
    weights: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": "tier0.early-mover-tuning.v1",
        "generated_at_utc": now_utc.isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "prewall_cutoff_iso": cutoff,
        "fit_cutoff_iso": cutoff,
        "tuning_run_id": "item667-fit-run-1",
        "weights": (
            weights
            if weights is not None
            else {
                "w_move": 3.5,
                "w_rvol": 12.0,
                "w_vol_buildup": 5.0,
                "w_trf_darkpool": 9.0,
                "w_hvr": 3.2,
                "w_tech_breakout": 0.2,
                "w_premarket_ignition": 20.0,
            }
        ),
        "prewall_split": {
            "train_days": (
                train_days if train_days is not None else ["2026-09-24", "2026-09-25", "2026-09-28"]
            ),
            "purge_gap_days": ["2026-09-29"],
            "val_days": val_days if val_days is not None else ["2026-09-30", "2026-10-01"],
        },
        "validation_metrics": {
            "recall_at_top15": 0.88,
            "median_time_to_first_detect_mins": 9.5,
        },
    }
    if extra:
        doc.update(extra)
    return doc


def test_tuning_manifest_pass_and_truthful_applied_weight_count(tmp_path: Path) -> None:
    now_utc = datetime(2026, 12, 7, 14, 0, tzinfo=UTC)

    full_path = tmp_path / "tuning_full.json"
    full_path.write_text(json.dumps(_valid_tuning_payload(now_utc)), encoding="utf-8")
    loaded_full = scanner.load_early_mover_tuning_manifest(full_path, now_utc=now_utc)
    assert loaded_full["loaded"] is True
    assert loaded_full["tuning_run_id"] == "item667-fit-run-1"
    assert loaded_full["prewall_cutoff_iso"] == "2026-10-01"
    assert loaded_full["applied_weight_count"] == 7
    assert len(loaded_full["applied_weight_keys"]) == 7
    assert loaded_full["rejected_reason"] is None

    subset_path = tmp_path / "tuning_subset.json"
    subset_path.write_text(
        json.dumps(
            _valid_tuning_payload(
                now_utc,
                weights={"w_move": 4.0, "w_rvol": 14.0, "w_hvr": 4.5, "unknown_key": 99.0},
            )
        ),
        encoding="utf-8",
    )
    loaded_sub = scanner.load_early_mover_tuning_manifest(subset_path, now_utc=now_utc)
    assert loaded_sub["loaded"] is True
    assert loaded_sub["applied_weight_count"] == 3
    assert loaded_sub["applied_weight_keys"] == ["w_hvr", "w_move", "w_rvol"]


@pytest.mark.parametrize(
    ("case_name", "mutator", "expected_reason_substr"),
    [
        (
            "cutoff_2026_10_15",
            lambda d: d.update({"prewall_cutoff_iso": "2026-10-15"}),
            "post_fit_cutoff",
        ),
        (
            "cutoff_missing",
            lambda d: (d.pop("prewall_cutoff_iso", None), d.pop("fit_cutoff_iso", None)),
            "invalid_or_missing_cutoff",
        ),
        (
            "fit_cutoff_iso_missing",
            lambda d: d.pop("fit_cutoff_iso", None),
            "missing_fit_cutoff_or_floor_provenance",
        ),
        (
            "cutoff_malformed",
            lambda d: d.update({"prewall_cutoff_iso": "2026-02-31"}),
            "invalid_or_missing_cutoff",
        ),
        (
            "val_days_leak_2026_10_09",
            lambda d: d["prewall_split"].update({"val_days": ["2026-09-30", "2026-10-09"]}),
            "split_bound_exceeds_fit_cutoff",
        ),
        (
            "train_days_leak_2026_10_02",
            lambda d: d["prewall_split"].update({"train_days": ["2026-09-28", "2026-10-02"]}),
            "split_bound_exceeds_fit_cutoff",
        ),
        (
            "val_days_malformed",
            lambda d: d["prewall_split"].update({"val_days": ["not-a-date"]}),
            "malformed_split_bound",
        ),
        (
            "missing_split_bounds",
            lambda d: d.pop("prewall_split"),
            "missing_split_bounds",
        ),
        (
            "empty_val_days",
            lambda d: d["prewall_split"].update({"val_days": []}),
            "missing_split_bounds",
        ),
        (
            "quarantined_status",
            lambda d: d.update({"status": "QUARANTINED_HOLDOUT_LEAK"}),
            "quarantined_manifest",
        ),
        (
            "quarantined_bool",
            lambda d: d.update({"quarantined": True}),
            "quarantined_manifest",
        ),
    ],
)
def test_tuning_manifest_fail_closed_rejects_and_falls_back(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    case_name: str,
    mutator: Any,
    expected_reason_substr: str,
) -> None:
    now_utc = datetime(2026, 12, 7, 14, 0, tzinfo=UTC)
    payload = _valid_tuning_payload(now_utc)
    mutator(payload)
    p = tmp_path / f"{case_name}.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        out = scanner.load_early_mover_tuning_manifest(p, now_utc=now_utc)

    assert out["loaded"] is False
    assert out["tuning_run_id"] == "default_causal_v1"
    assert out["source"] == "default_causal_fallback"
    assert out["weights"] == disc.DEFAULT_EARLY_MOVER_WEIGHTS
    assert out["applied_weight_count"] == 0
    assert out["applied_weight_keys"] == []
    assert expected_reason_substr in str(out["rejected_reason"])
    assert any(expected_reason_substr in rec.message for rec in caplog.records)


def test_calibration_manifest_fail_closed_on_post_fit_and_holdout_split_bounds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Clean FIT calibration manifest <= 2026-10-01 loads cleanly.
    ok_cal = tmp_path / "ok_cal.json"
    ok_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "sessions": {
                    "train_start": "2026-09-08",
                    "train_end": "2026-09-25",
                    "holdout_start": "2026-09-28",
                    "holdout_end": "2026-10-01",
                },
                "calibrated_weights": {
                    "move_weight": 3.2,
                    "rvol_weight": 8.5,
                    "lit_iso_weight": 4.5,
                    "breakout_leader_bonus": 10.0,
                },
            }
        ),
        encoding="utf-8",
    )
    w_ok, _, meta_ok = scanner.load_extreme_mover_calibration(ok_cal)
    assert meta_ok["manifest_loaded"] is True
    assert meta_ok["wall_date"] == "2026-10-01"
    assert meta_ok["applied_weight_count"] == 4
    assert w_ok["move_weight"] == 3.2

    # Synthetic b0ba8d1c-like shape: wall_date=2026-10-15 and holdout_end=2026-10-15 -> fail closed.
    post_fit_cal = tmp_path / "b0ba_like.json"
    post_fit_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-15",
                "prewall_cutoff_iso": "2026-10-15",
                "sessions": {
                    "train_start": "2026-09-08",
                    "train_end": "2026-10-01",
                    "holdout_start": "2026-10-02",
                    "holdout_end": "2026-10-15",
                },
                "calibrated_weights": {"move_weight": 3.6},
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        w_rej, _, meta_rej = scanner.load_extreme_mover_calibration(post_fit_cal)
    assert meta_rej["manifest_loaded"] is False
    assert meta_rej["applied_weight_count"] == 0
    assert w_rej == scanner.DEFAULT_EARLY_MOVER_WEIGHTS
    assert "post_fit_cutoff" in str(meta_rej.get("rejected_reason"))

    # Even if wall_date says 2026-10-01, holdout_end=2026-10-15 MUST fail closed.
    split_leak_cal = tmp_path / "split_leak_cal.json"
    split_leak_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "sessions": {"train_end": "2026-10-01", "holdout_end": "2026-10-15"},
                "calibrated_weights": {"move_weight": 3.6},
            }
        ),
        encoding="utf-8",
    )
    _, _, meta_leak = scanner.load_extreme_mover_calibration(split_leak_cal)
    assert meta_leak["manifest_loaded"] is False
    assert "split_bound_exceeds_fit_cutoff" in str(meta_leak.get("rejected_reason"))

    # Quarantined calibration manifest fails closed.
    quar_cal = tmp_path / "quar_cal.json"
    quar_cal.write_text(
        json.dumps(
            {
                "status": "QUARANTINED_FIT_AUDIT",
                "prewall_wall_date": "2026-10-01",
                "calibrated_weights": {"move_weight": 3.6},
            }
        ),
        encoding="utf-8",
    )
    _, _, meta_quar = scanner.load_extreme_mover_calibration(quar_cal)
    assert meta_quar["manifest_loaded"] is False
    assert "quarantined_manifest" in str(meta_quar.get("rejected_reason"))


def test_scanner_live_scoring_reports_truthful_applied_weight_count_and_vwap_labels(
    tmp_path: Path,
) -> None:
    now_utc = datetime(2026, 11, 23, 14, 30, tzinfo=UTC)  # 09:30 ET RTH
    start_ts = now_utc - timedelta(minutes=20)

    cal_path = tmp_path / "cal.json"
    cal_path.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "calibrated_weights": {
                    "move_weight": 3.1,
                    "rvol_weight": 9.0,
                    "trf_weight": 7.5,
                    "trf_block_weight": 5.5,
                    "vol_buildup_weight": 4.2,
                    "lit_iso_weight": 4.8,
                    "breakout_leader_bonus": 11.0,
                },
            }
        ),
        encoding="utf-8",
    )
    tuning_ok = tmp_path / "tuning_ok.json"
    tuning_ok.write_text(
        json.dumps(
            _valid_tuning_payload(
                now_utc,
                weights={
                    "w_move": 3.9,
                    "w_rvol": 13.0,
                    "w_vol_buildup": 5.2,
                    "w_premarket_ignition": 22.0,
                },
            )
        ),
        encoding="utf-8",
    )
    tuning_bad = tmp_path / "tuning_bad.json"
    tuning_bad.write_text(
        json.dumps(_valid_tuning_payload(now_utc, cutoff="2026-10-15")),
        encoding="utf-8",
    )

    bars_nvda = [
        _make_bar(
            start_ts + timedelta(minutes=i),
            120.0 + i * 0.25,
            120.4 + i * 0.25,
            119.8 + i * 0.25,
            120.2 + i * 0.25,
            300_000.0 + i * 25_000.0,
        )
        for i in range(20)
    ]
    snaps = {
        "NVDA": SimpleNamespace(
            latest_trade=SimpleNamespace(price=125.0, size=200, timestamp=now_utc),
            latest_quote=SimpleNamespace(timestamp=now_utc, bid_price=124.95, ask_price=125.05),
            minute_bar=bars_nvda[-1],
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=120.0, close=125.0, volume=18_000_000, vwap=122.75
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=3), close=118.0, volume=8_000_000
            ),
        ),
        "AMD": SimpleNamespace(
            latest_trade=SimpleNamespace(price=152.0, size=200, timestamp=now_utc),
            latest_quote=SimpleNamespace(timestamp=now_utc, bid_price=151.95, ask_price=152.05),
            minute_bar=None,
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=148.0, close=152.0, volume=12_000_000, vwap=150.25
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=3), close=146.0, volume=7_000_000
            ),
        ),
    }

    class _Screener:
        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(
                        symbol="NVDA", price=125.0, volume=18_000_000, percent_change=5.93
                    ),
                    SimpleNamespace(
                        symbol="AMD", price=152.0, volume=12_000_000, percent_change=4.10
                    ),
                ]
            )

        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _Data:
        def get_stock_snapshot(self, _req: Any) -> dict[str, Any]:
            return snaps

        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={"NVDA": bars_nvda})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading:
        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym,
                tradable=True,
                status="active",
                asset_class="us_equity",
                shortable=True,
                easy_to_borrow=True,
                exchange=SimpleNamespace(value="NASDAQ"),
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self.get_asset("NVDA"), self.get_asset("AMD")]

    # Case A: tuning_ok loaded (4 weights) -> calibration only applies 2 add-on weights.
    doc_tuned = scanner.ExtremeMoverScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        calibration_manifest_path=cal_path,
        tuning_manifest_path=tuning_ok,
        pin_symbols=("NVDA",),
        universe_cache_path=tmp_path / "u1.json",
    ).scan(top_k=5, now_utc=now_utc)
    assert doc_tuned["early_mover_tuning"]["loaded"] is True
    assert doc_tuned["early_mover_tuning"]["applied_weight_count"] == 4
    assert doc_tuned["early_weights_calibration"]["loaded_weight_count"] == 7
    assert doc_tuned["early_weights_calibration"]["applied_weight_count"] == 2
    assert doc_tuned["early_weights_calibration"]["applied_weight_keys"] == [
        "breakout_leader_bonus",
        "lit_iso_weight",
    ]

    # Truthful VWAP provenance: a sweep row with 20 attested closed 1m bars upgrades to a
    # swing-extreme AVWAP while keeping the daily-bar session VWAP as its own field.
    sweep_nvda = next(r for r in doc_tuned["full_market_top_movers"] if r["symbol"] == "NVDA")
    assert sweep_nvda["session_vwap"] == pytest.approx(122.75)
    assert sweep_nvda["session_vwap_trigger_price"] == pytest.approx(122.75)
    assert sweep_nvda["vwap_anchor_kind"] == "SWING_EXTREME_AVWAP_CLOSED_1M"
    assert sweep_nvda["is_true_anchored_vwap"] is True
    assert sweep_nvda["avwap_price"] is not None
    assert sweep_nvda["avwap_trigger_price"] == pytest.approx(sweep_nvda["avwap_price"])
    assert sweep_nvda["avwap_price"] != pytest.approx(122.75)

    # Negative control: a barless sweep row (zero 1m bars) stays SESSION_VWAP_DAILY_BAR.
    sweep_amd = next(r for r in doc_tuned["full_market_top_movers"] if r["symbol"] == "AMD")
    assert sweep_amd["session_vwap"] == pytest.approx(150.25)
    assert sweep_amd["session_vwap_trigger_price"] == pytest.approx(150.25)
    assert sweep_amd["avwap_trigger_price"] == pytest.approx(150.25)
    assert sweep_amd["vwap_anchor_kind"] == "SESSION_VWAP_DAILY_BAR"
    assert sweep_amd["is_true_anchored_vwap"] is False

    entry_nvda = next(r for r in doc_tuned["entries"] if r["symbol"] == "NVDA")
    assert entry_nvda["vwap_anchor_kind"] == "ANCHORED_VWAP_1M_BARS"
    assert entry_nvda["is_true_anchored_vwap"] is True
    assert entry_nvda["avwap_price"] is not None

    # Case B: tuning_bad rejected (2026-10-15) -> fallback applies all 7 calibration weights.
    doc_fb = scanner.ExtremeMoverScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        calibration_manifest_path=cal_path,
        tuning_manifest_path=tuning_bad,
        pin_symbols=("NVDA",),
        universe_cache_path=tmp_path / "u2.json",
    ).scan(top_k=5, now_utc=now_utc)
    assert doc_fb["early_mover_tuning"]["loaded"] is False
    assert doc_fb["early_mover_tuning"]["tuning_run_id"] == "default_causal_v1"
    assert doc_fb["early_mover_tuning"]["applied_weight_count"] == 0
    assert doc_fb["early_weights_calibration"]["applied_weight_count"] == 7


def test_compounding_and_research_exclude_holdout_dirs_before_reading(tmp_path: Path) -> None:
    lake = tmp_path / "lake"
    bars_root = lake / "alpaca-sip" / "raw" / "bars-1min"
    derived_dir = lake / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)

    fit_days = [
        "2026-09-24",
        "2026-09-25",
        "2026-09-28",
        "2026-09-29",
        "2026-09-30",
        "2026-10-01",
    ]
    holdout_days = ["2026-10-02", "2026-10-09", "2026-10-15"]

    b20_rows: list[dict[str, Any]] = []
    for d_iso in fit_days:
        d_dir = bars_root / d_iso
        d_dir.mkdir(parents=True, exist_ok=True)
        day_dt = datetime.fromisoformat(f"{d_iso}T13:30:00+00:00")
        t_ns_vals = [
            int((day_dt + timedelta(minutes=m)).timestamp()) * 1_000_000_000 for m in range(60)
        ]
        rows = []
        for sym, base_px in (("NVDA", 120.0), ("SPY", 580.0), ("QQQ", 495.0), ("SOXX", 220.0)):
            for idx, tns in enumerate(t_ns_vals):
                px = base_px + idx * 0.12
                rows.append(
                    {
                        "symbol": sym,
                        "t_ns": tns,
                        "o": px,
                        "h": px + 0.15,
                        "l": px - 0.10,
                        "c": px + 0.05,
                        "v": 120_000.0 + idx * 500.0,
                    }
                )
            b20_rows.append(
                {
                    "trade_date": d_iso,
                    "symbol": sym,
                    "prev_raw_close": base_px - 2.0,
                    "mean_20d_vol": 20_000_000.0,
                    "mean_20d_dvol": 2_000_000_000.0,
                }
            )
        pl.DataFrame(rows).write_parquet(d_dir / "part-0.parquet")

    # Place deliberately corrupt parquet files inside sealed holdout directories:
    # if any loader attempts to read them, Polars raises immediately!
    for h_iso in holdout_days:
        h_dir = bars_root / h_iso
        h_dir.mkdir(parents=True, exist_ok=True)
        (h_dir / "part-0.parquet").write_bytes(b"NOT_A_VALID_PARQUET_FILE_SEALED_HOLDOUT")
        b20_rows.append(
            {
                "trade_date": h_iso,
                "symbol": "NVDA",
                "prev_raw_close": 120.0,
                "mean_20d_vol": 20_000_000.0,
                "mean_20d_dvol": 2_000_000_000.0,
            }
        )
    pl.DataFrame(b20_rows).write_parquet(derived_dir / "df10_daily_20d_baselines.parquet")

    # 1. run_early_mover_compounding: list_strict_fit_bar_days & fail-closed cutoff guards.
    listed = emc.list_strict_fit_bar_days(lake, max_days=15)
    assert [d.isoformat() for d in listed] == fit_days
    assert max(d.isoformat() for d in listed) <= "2026-10-01"

    with pytest.raises(disc.PreWallViolationError):
        emc.list_strict_fit_bar_days(lake, fit_cutoff_iso="2026-10-15")
    with pytest.raises(disc.PreWallViolationError):
        emc.split_prewall_days_purged(["2026-09-30", "2026-10-01", "2026-10-02"])
    with pytest.raises(disc.PreWallViolationError):
        emc.run_early_mover_compounding(
            trials=1, manifest_dir=tmp_path / "m_rej", offline=True, fit_cutoff_iso="2026-10-15"
        )

    # 2. research.load_prewall_mover_feature_panel excludes 2026-10-02..2026-10-15 BEFORE reading.
    tr_df, ho_df, tr_days, ho_days, _ = res.load_prewall_mover_feature_panel(
        lake_root=lake, max_sessions=20
    )
    assert tr_df.height > 0 and ho_df.height > 0
    assert max(tr_days) <= "2026-10-01"
    assert max(ho_days) <= "2026-10-01"
    assert all(d not in holdout_days for d in (*tr_days, *ho_days))
    with pytest.raises(disc.PreWallViolationError):
        res.load_prewall_mover_feature_panel(lake_root=lake, fit_cutoff_iso="2026-10-15")

    # 3. research.run_starred_frontier_landscape_benchmark excludes holdout dirs & timeline rows.
    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    # Include FIT rows (<= 2026-10-01) and a leaked holdout row (2026-10-09) in synthetic audit.
    synth_tl = [
        {
            "date": fit_days[i % len(fit_days)],
            "symbol": "NVDA",
            "daily_move_pct": 4.0 + (i % 5),
            "rvol": 2.5 + (i % 3) * 0.4,
            "vol_buildup_ratio": 1.8 + (i % 4) * 0.2,
            "technical_alignment_score": 65.0 + (i % 10),
            "detect_rank": 1 + (i % 5),
            "time_to_first_detect_mins": 5.0 + i,
            "post_detect_mfe_pct": 3.5 + (i % 4),
        }
        for i in range(28)
    ] + [
        {
            "date": "2026-10-09",
            "symbol": "NVDA",
            "daily_move_pct": 99.0,
            "rvol": 99.0,
            "vol_buildup_ratio": 99.0,
            "technical_alignment_score": 100.0,
            "detect_rank": 1,
            "time_to_first_detect_mins": 1.0,
            "post_detect_mfe_pct": 50.0,
        }
    ]
    (m_dir / "historical_early_mover_audit_manifest.json").write_text(
        json.dumps({"prewall_benchmark": {"timeline": synth_tl}}),
        encoding="utf-8",
    )
    starred = res.run_starred_frontier_landscape_benchmark(
        lake_root=lake, manifest_dir=m_dir, write_manifest=True
    )
    assert starred["prewall_cutoff"] == "2026-10-01"
    assert starred["fit_cutoff_iso"] == "2026-10-01"
    sk_used = starred["engines"]["skchange_regime_anomalies"]["prewall_sessions_used"]
    assert sk_used and max(sk_used) <= "2026-10-01"
    assert all(d not in holdout_days for d in sk_used)
    shapiq_sec = starred["engines"]["shapiq_gbdt_interactions"]
    assert shapiq_sec["prewall_cutoff"] == "2026-10-01"
    # 28 FIT rows (the 2026-10-09 row was filtered out) -> train_rows = int(28 * 0.70) = 19.
    assert shapiq_sec["train_rows"] == 19
    assert shapiq_sec["package"] == "shap"
    assert starred["versions"]["shap"] == shapiq_sec["version"]
    with pytest.raises(disc.PreWallViolationError):
        res.run_starred_frontier_landscape_benchmark(
            lake_root=lake, manifest_dir=m_dir, write_manifest=False, fit_cutoff_iso="2026-10-15"
        )


def test_historical_trade_count_and_grand_ranking_entry_obj_preservation(tmp_path: Path) -> None:
    pq_path = tmp_path / "persymbol_unified_summary.parquet"
    pl.DataFrame(
        {
            "symbol": ["NVDA", "AMD", "WEAK"],
            "category": ["EP_MOMENTUM_BURST", "LARGE_CAP_LIQUID", "EP_MOMENTUM_BURST"],
            "sim_prewall_only": [True, True, True],
            "sim_nautilus_60d_win_rate": [0.64, 0.48, 0.30],
            "sim_nautilus_60d_profit_factor": [2.15, 1.05, 0.60],
            "sim_trades_count": [42, 17, 9],
            "rth_min_trailing_pct": [0.008, 0.011, 0.012],
        }
    ).write_parquet(pq_path)

    by_hist, _ = scanner.load_historical_edge_bridge(
        parquet_path=pq_path, calibration_manifest_path=tmp_path / "missing_cal.json"
    )
    assert by_hist["NVDA"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert by_hist["NVDA"]["historical_trade_count"] == 42
    assert by_hist["AMD"]["historical_edge_tier"] == "MIXED_POSITIVE_WINRATE"
    assert by_hist["AMD"]["historical_trade_count"] == 17
    assert by_hist["WEAK"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    assert by_hist["WEAK"]["historical_trade_count"] == 9

    ranking = scanner.build_grand_market_ranking(
        [
            {
                "symbol": "NVDA",
                "exchange": "NASDAQ",
                "side": "BUY",
                "last_price": 140.0,
                "daily_change_pct": 6.5,
                "dollar_vol": 250_000_000.0,
                "spread_bps": 4.0,
                "tod_rvol": 3.5,
                "vol_buildup_ratio": 2.4,
                "score": 88.0,
                "mtf_summary": {
                    "mtf_alignment_score": 92.0,
                    "mtf_sync_state": "TREND_BULL_ALIGNED",
                    "intervals_aligned_long": 5,
                    "intervals_aligned_short": 0,
                    "recommended_side": "BUY",
                },
            }
        ],
        historical_edge_by_symbol=by_hist,
        active_session="RTH",
        macro_regime=1,
        generated_at_utc="2026-10-16T15:00:00+00:00",
        top_n=5,
    )
    all_entries = ranking["top_candidates"] + ranking["disarmed_candidates"]
    nvda_entry = next(e for e in all_entries if e["symbol"] == "NVDA")
    assert nvda_entry["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert nvda_entry["historical_win_rate"] == pytest.approx(0.64)
    assert nvda_entry["historical_profit_factor"] == pytest.approx(2.15)
    assert nvda_entry["historical_sharpe"] == pytest.approx(by_hist["NVDA"]["historical_sharpe"])
    assert nvda_entry["historical_trade_count"] == 42


def test_native_ext4_default_data_roots_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TIER0_DATA_ROOT", raising=False)
    expected_default = Path("Z:/sota-data") if os.name == "nt" else (Path.home() / "sota-data")
    assert scanner._resolve_scanner_data_root() == expected_default
    assert mcp_srv._resolve_data_root() == expected_default
    assert expected_default == audit_status.BUILTIN_DATA_ROOT
    if os.name != "nt":
        assert "/mnt/z/" not in str(mcp_srv._resolve_data_root())
        assert "/mnt/z/" not in str(mcp_srv._DEFAULT_LAKE_ROOT)
        assert "/mnt/z/" not in str(audit_status.BUILTIN_DATA_ROOT)

    override = tmp_path / "custom-data-root"
    monkeypatch.setenv("TIER0_DATA_ROOT", str(override))
    assert scanner._resolve_scanner_data_root() == override
    assert mcp_srv._resolve_data_root() == override


@pytest.mark.parametrize(
    ("case_name", "payload", "expected_reason_substr"),
    [
        (
            "fallback_9769c83d_oct15_wall",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-10-15",
                "calibrated_weights": {"move_weight": 3.8, "rvol_weight": 11.2},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
            },
            "post_fit_cutoff",
        ),
        (
            "fallback_missing_cutoff",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
            },
            "invalid_or_missing_cutoff",
        ),
        (
            "fallback_oct09_fit_cutoff_leak",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-09",
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
            },
            "post_fit_cutoff",
        ),
        (
            "fallback_holdout_split_leak",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-10-01",
                "prewall_cutoff_iso": "2026-10-01",
                "sessions": {
                    "train_start": "2026-09-08",
                    "train_end": "2026-10-01",
                    "holdout_start": "2026-10-02",
                    "holdout_end": "2026-10-15",
                },
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
            },
            "split_bound_exceeds_fit_cutoff",
        ),
        (
            "fallback_postwall_nov23_wall",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-11-23",
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
            },
            "post_fit_cutoff",
        ),
        (
            "fallback_embedded_postwall_row_date",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-10-01",
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
                "per_symbol_min_trailing_floor": [
                    {"symbol": "NVDA", "trade_date": "2026-11-23", "rth_min_trailing_pct": 0.009}
                ],
            },
            "split_bound_exceeds_fit_cutoff",
        ),
        (
            "fallback_quarantined_marker",
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "status": "QUARANTINED_9769C83D",
                "prewall_wall_date": "2026-10-01",
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.009},
            },
            "quarantined_manifest",
        ),
    ],
)
def test_prewall_fallback_9769c83d_manifest_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case_name: str,
    payload: dict[str, Any],
    expected_reason_substr: str,
) -> None:
    """When primary calibration manifest is absent, fallback prewall manifest MUST fail closed."""
    missing_primary = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    fallback_path = tmp_path / "prewall_early_mover_calibration_manifest.json"
    fallback_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(scanner, "DEFAULT_HISTORICAL_CALIBRATION_MANIFEST", missing_primary)
    monkeypatch.setattr(scanner, "DEFAULT_PREWALL_CALIBRATION_MANIFEST", fallback_path)

    with caplog.at_level(logging.WARNING):
        w_cal, trails_cal, meta_cal = scanner.load_extreme_mover_calibration(None)
        w_pw, meta_pw = scanner.load_prewall_early_mover_weights(None)
        by_hist, prov = scanner.load_historical_edge_bridge(
            parquet_path=tmp_path / "missing_summary.parquet",
            calibration_manifest_path=None,
        )

    assert meta_cal["manifest_loaded"] is False
    assert meta_cal["applied_weight_count"] == 0
    assert w_cal == scanner.DEFAULT_EARLY_MOVER_WEIGHTS
    assert trails_cal == {}
    assert expected_reason_substr in str(meta_cal.get("rejected_reason")), case_name

    assert meta_pw["manifest_loaded"] is False
    assert w_pw == scanner.DEFAULT_EARLY_MOVER_WEIGHTS
    assert expected_reason_substr in str(meta_pw.get("rejected_reason")), case_name

    assert prov["calibration_loaded"] is False
    assert by_hist == {}
    assert expected_reason_substr in str(prov.get("calibration_rejected_reason")), case_name
    assert any(expected_reason_substr in rec.message for rec in caplog.records)


def test_prewall_fallback_9769c83d_manifest_passing_control(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict-FIT (<= 2026-10-01) fallback prewall manifest loads cleanly across all loaders."""
    missing_primary = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    fallback_path = tmp_path / "prewall_early_mover_calibration_manifest.json"
    fallback_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-10-01",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "sessions": {
                    "train_start": "2026-09-14",
                    "train_end": "2026-09-25",
                    "holdout_start": "2026-09-28",
                    "holdout_end": "2026-10-01",
                },
                "calibrated_weights": {
                    "move_weight": 3.4,
                    "rvol_weight": 11.0,
                    "lit_iso_weight": 5.5,
                },
                "per_symbol_min_trailing_pct": {"NVDA": 0.0085},
                "per_symbol_indicator_interval_profiles": {
                    "NVDA": {"category": "PREMARKET_CATALYST_LEADER"}
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(scanner, "DEFAULT_HISTORICAL_CALIBRATION_MANIFEST", missing_primary)
    monkeypatch.setattr(scanner, "DEFAULT_PREWALL_CALIBRATION_MANIFEST", fallback_path)

    w_cal, trails_cal, meta_cal = scanner.load_extreme_mover_calibration(None)
    assert meta_cal["manifest_loaded"] is True
    assert meta_cal["source"] == str(fallback_path)
    assert meta_cal["wall_date"] == "2026-10-01"
    assert meta_cal["applied_weight_count"] == 3
    assert w_cal["move_weight"] == pytest.approx(3.4)
    assert trails_cal == {"NVDA": 0.0085}

    w_pw, meta_pw = scanner.load_prewall_early_mover_weights(None)
    assert meta_pw["manifest_loaded"] is True
    assert w_pw["rvol_weight"] == pytest.approx(11.0)

    by_hist, prov = scanner.load_historical_edge_bridge(
        parquet_path=tmp_path / "missing_summary.parquet",
        calibration_manifest_path=None,
    )
    assert prov["calibration_loaded"] is True
    assert "calibration_rejected_reason" not in prov
    assert by_hist["NVDA"]["calibrated_min_trailing_pct"] == pytest.approx(0.0085)
    assert by_hist["NVDA"]["calibrated_category"] == "PREMARKET_CATALYST_LEADER"


def test_research_calibration_builder_strict_fit_excludes_holdout_and_postwall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """research.py calibration builder enforces FIT <= 2026-10-01 & isolates post-wall audit."""
    lake = tmp_path / "lake"
    bars_root = lake / "alpaca-sip" / "raw" / "bars-1min"
    derived_dir = lake / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)

    fit_days = [
        "2026-09-24",
        "2026-09-25",
        "2026-09-28",
        "2026-09-29",
        "2026-09-30",
        "2026-10-01",
    ]
    excluded_days = ["2026-10-02", "2026-10-09", "2026-10-15", "2026-11-23"]

    b20_rows: list[dict[str, Any]] = []
    for d_iso in fit_days:
        d_dir = bars_root / d_iso
        d_dir.mkdir(parents=True, exist_ok=True)
        start_utc = datetime.fromisoformat(f"{d_iso}T12:30:00+00:00")  # 08:30 ET premarket -> RTH
        rows: list[dict[str, Any]] = []
        for sym, base_px, surge in (("NVDA", 120.0, True), ("FLAT", 60.0, False)):
            px = base_px * (1.05 if surge else 1.001)
            for m in range(120):
                t_ns = int((start_utc + timedelta(minutes=m)).timestamp()) * 1_000_000_000
                delta = 0.0015 if surge and m < 75 else (0.0001 if m % 2 == 0 else -0.0001)
                c = px * (1.0 + delta)
                rows.append(
                    {
                        "symbol": sym,
                        "t_ns": t_ns,
                        "o": round(px, 4),
                        "h": round(max(px, c) * 1.001, 4),
                        "l": round(min(px, c) * 0.999, 4),
                        "c": round(c, 4),
                        "v": 450_000.0 if surge else 30_000.0,
                    }
                )
                px = c
            b20_rows.append(
                {
                    "trade_date": d_iso,
                    "symbol": sym,
                    "prev_raw_close": base_px,
                    "mean_20d_vol": 20_000_000.0,
                    "mean_20d_dvol": 2_000_000_000.0,
                }
            )
        pl.DataFrame(rows).write_parquet(d_dir / "part-0.parquet")

    # Corrupt Oct 2-15 holdout & post-wall parquet directories: must NEVER be opened.
    for ex_iso in excluded_days:
        ex_dir = bars_root / ex_iso
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / "part-0.parquet").write_bytes(b"CORRUPT_SEALED_HOLDOUT_OR_POSTWALL_PARQUET")
        b20_rows.append(
            {
                "trade_date": ex_iso,
                "symbol": "NVDA",
                "prev_raw_close": 120.0,
                "mean_20d_vol": 20_000_000.0,
                "mean_20d_dvol": 2_000_000_000.0,
            }
        )
    pl.DataFrame(b20_rows).write_parquet(derived_dir / "df10_daily_20d_baselines.parquet")

    # Synthetic post-wall observational bars (2026-11-23) with a sentinel symbol "PWLEAK" that
    # MUST stay strictly isolated to `postwall_observational_current_week` and NEVER leak into
    # `per_symbol_min_trailing_*` or `prewall_early_mover_calibration_manifest.json`.
    pw_start = datetime.fromisoformat("2026-11-23T13:30:00+00:00")
    pw_rows: list[dict[str, Any]] = []
    px_pw = 85.0
    for m in range(90):
        t_ns = int((pw_start + timedelta(minutes=m)).timestamp()) * 1_000_000_000
        c_pw = px_pw * 1.003
        pw_rows.append(
            {
                "symbol": "PWLEAK",
                "t_ns": t_ns,
                "o": round(px_pw, 4),
                "h": round(c_pw * 1.002, 4),
                "l": round(px_pw * 0.998, 4),
                "c": round(c_pw, 4),
                "v": 900_000.0,
            }
        )
        px_pw = c_pw
    pw_df = pl.DataFrame(pw_rows)

    def _fake_postwall_fetch(
        _symbols: Any, *, start_et: datetime, end_et: datetime
    ) -> tuple[pl.DataFrame, dict[str, float], dict[str, float]]:
        assert start_et.date().isoformat() == "2026-11-23"
        assert end_et.date().isoformat() == "2026-11-26"
        return pw_df, {"PWLEAK": 75.0}, {"PWLEAK": 15_000_000.0}

    monkeypatch.setattr(res, "fetch_alpaca_paper_sip_recent_bars", _fake_postwall_fetch)

    m_dir = tmp_path / "manifests"
    manifest = res.run_historical_extreme_mover_calibration(
        lake_root=lake,
        manifest_dir=m_dir,
        max_sessions=10,
        universe_per_day=10,
        n_trials=4,
        top_k=5,
        mlflow_tracking_uri=None,
        include_live_postwall_audit=True,
    )
    assert manifest["prewall_wall_date"] == "2026-10-01"
    assert manifest["prewall_cutoff_iso"] == "2026-10-01"
    assert manifest["fit_cutoff_iso"] == "2026-10-01"
    assert manifest["sessions"]["train_end"] <= "2026-10-01"
    assert manifest["sessions"]["holdout_end"] <= "2026-10-01"
    assert manifest["postwall_observational_current_week"]["excluded_from_calibration"] is True
    assert manifest["postwall_observational_current_week"]["n_sessions"] == 1
    assert any(
        r["symbol"] == "PWLEAK"
        for r in manifest["postwall_observational_current_week"]["early_detection_latency_table"]
    )
    assert "PWLEAK" not in manifest["per_symbol_min_trailing_pct"]
    assert all(r["symbol"] != "PWLEAK" for r in manifest["per_symbol_min_trailing_floor"])
    assert "PWLEAK" not in manifest["per_symbol_indicator_interval_profiles"]

    primary_path = m_dir / "historical_extreme_mover_calibration_manifest.json"
    compat_path = m_dir / "prewall_early_mover_calibration_manifest.json"
    assert primary_path.is_file() and compat_path.is_file()
    compat_doc = json.loads(compat_path.read_text(encoding="utf-8"))
    assert compat_doc["prewall_wall_date"] == "2026-10-01"
    assert compat_doc["fit_cutoff_iso"] == "2026-10-01"
    assert compat_doc["sessions"]["holdout_end"] <= "2026-10-01"
    assert "PWLEAK" not in compat_doc["per_symbol_min_trailing_pct"]

    for written_path in (primary_path, compat_path):
        _, _, loaded_meta = scanner.load_extreme_mover_calibration(written_path)
        assert loaded_meta["manifest_loaded"] is True
        assert loaded_meta["wall_date"] == "2026-10-01"

    # Negative controls: Oct 2-15 holdout & post-wall cutoffs/rows MUST fail closed.
    for bad_cutoff in ("2026-10-02", "2026-10-15", "2026-11-23"):
        with pytest.raises(disc.PreWallViolationError):
            res.run_historical_extreme_mover_calibration(
                lake_root=lake,
                manifest_dir=tmp_path / f"bad_{bad_cutoff}",
                n_trials=4,
                mlflow_tracking_uri=None,
                include_live_postwall_audit=False,
                fit_cutoff_iso=bad_cutoff,
            )

    for leaked_date in ("2026-10-09", "2026-11-23"):
        with pytest.raises(disc.PreWallViolationError):
            res.compute_per_symbol_min_trailing_table(
                [
                    {
                        "symbol": "NVDA",
                        "trade_date": leaked_date,
                        "first_detect_price": 125.0,
                        "natr_pct_at_detect": 0.015,
                    }
                ],
                fit_cutoff_iso="2026-10-01",
            )

    # Optuna strict-FIT guard rejects Oct 2-15 holdout rows when fit_cutoff_iso="2026-10-01".
    tr_df, _, _, _, _ = res.load_prewall_mover_feature_panel(lake_root=lake, max_sessions=10)
    ho_oct09_start = datetime.fromisoformat("2026-10-09T13:30:00+00:00")
    ho_oct09_bars = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "t_ns": int((ho_oct09_start + timedelta(minutes=m)).timestamp()) * 1_000_000_000,
                "o": 120.0 + m * 0.1,
                "h": 120.2 + m * 0.1,
                "l": 119.9 + m * 0.1,
                "c": 120.1 + m * 0.1,
                "v": 250_000.0,
            }
            for m in range(60)
        ]
    )
    ho_oct09_feat = disc.extract_causal_intraday_mover_features(
        ho_oct09_bars,
        prior_close_by_sym={"NVDA": 118.0},
        baseline_vol_by_sym={"NVDA": 20_000_000.0},
        enforce_prewall=True,
    )
    with pytest.raises(disc.PreWallViolationError):
        res.calibrate_extreme_mover_weights_optuna(
            tr_df, ho_oct09_feat, n_trials=4, top_k=5, fit_cutoff_iso="2026-10-01"
        )

    # Rogue Oct 9 bar hidden inside the 2026-10-01 FIT directory MUST fail closed.
    (bars_root / "2026-10-01" / "part-0.parquet").unlink()
    ho_oct09_bars.write_parquet(bars_root / "2026-10-01" / "part-0.parquet")
    with pytest.raises(disc.PreWallViolationError):
        res.load_prewall_mover_feature_panel(lake_root=lake, max_sessions=10)


def test_p1_1_probe_k_rejected_cal_does_not_leak_parquet_trailing_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sentinel 680 P1-1 (Probe K): rejected post-FIT cal must not leak parquet trailing floor."""
    pq_path = tmp_path / "persymbol_unified_summary.parquet"
    pl.DataFrame(
        {
            "symbol": ["NVDA"],
            "category": ["EP_MOMENTUM_BURST"],
            "sim_prewall_only": [True],
            "sim_nautilus_60d_win_rate": [0.64],
            "sim_nautilus_60d_profit_factor": [2.15],
            "sim_trades_count": [42],
            "rth_min_trailing_pct": [0.015],
        }
    ).write_parquet(pq_path)

    post_fit_cal = tmp_path / "prewall_early_mover_calibration_manifest.json"
    post_fit_cal.write_text(
        json.dumps(
            {
                "schema_version": "tier0.prewall-early-mover-calibration.v1",
                "prewall_wall_date": "2026-10-15",
                "prewall_cutoff_iso": "2026-10-15",
                "fit_cutoff_iso": "2026-10-15",
                "calibrated_weights": {"move_weight": 3.8},
                "per_symbol_min_trailing_pct": {"NVDA": 0.015},
            }
        ),
        encoding="utf-8",
    )
    missing_primary = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    monkeypatch.setattr(scanner, "DEFAULT_HISTORICAL_CALIBRATION_MANIFEST", missing_primary)
    monkeypatch.setattr(scanner, "DEFAULT_PREWALL_CALIBRATION_MANIFEST", post_fit_cal)

    # 1. Direct bridge check (both default fallback path=None and explicit path):
    for cal_arg in (None, post_fit_cal):
        by_hist, prov = scanner.load_historical_edge_bridge(
            parquet_path=pq_path,
            calibration_manifest_path=cal_arg,
        )
        assert prov["calibration_loaded"] is False
        assert "post_fit_cutoff" in str(prov.get("calibration_rejected_reason"))
        assert "NVDA" in by_hist
        assert by_hist["NVDA"]["calibrated_min_trailing_pct"] is None

    # 2. Grand Market Ranking check: lossless_protection.non_noise_min_trail_pct MUST remain at the
    #    exact uncalibrated baseline (0.0016), NOT shift to 0.015 from parquet!
    candidate_row = {
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "side": "BUY",
        "last_price": 140.0,
        "daily_change_pct": 6.5,
        "dollar_vol": 250_000_000.0,
        "spread_bps": 4.0,
        "natr_pct": 0.015,
        "tod_rvol": 3.5,
        "vol_buildup_ratio": 2.4,
        "score": 88.0,
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "mtf_sync_state": "TREND_BULL_ALIGNED",
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
            "recommended_side": "BUY",
        },
    }
    baseline_ranking = scanner.build_grand_market_ranking(
        [dict(candidate_row)],
        historical_edge_by_symbol={},
        active_session="RTH",
        macro_regime=1,
        generated_at_utc="2026-10-16T15:00:00+00:00",
        top_n=5,
    )
    baseline_entries = baseline_ranking["top_candidates"] + baseline_ranking["disarmed_candidates"]
    baseline_nvda = next(e for e in baseline_entries if e["symbol"] == "NVDA")
    baseline_trail = baseline_nvda["lossless_protection"]["non_noise_min_trail_pct"]
    assert baseline_trail < 0.015

    by_hist_rejected, prov_rejected = scanner.load_historical_edge_bridge(
        parquet_path=pq_path,
        calibration_manifest_path=post_fit_cal,
    )
    assert prov_rejected["calibration_loaded"] is False
    probe_k_ranking = scanner.build_grand_market_ranking(
        [dict(candidate_row)],
        historical_edge_by_symbol=by_hist_rejected,
        active_session="RTH",
        macro_regime=1,
        generated_at_utc="2026-10-16T15:00:00+00:00",
        top_n=5,
    )
    probe_k_entries = probe_k_ranking["top_candidates"] + probe_k_ranking["disarmed_candidates"]
    probe_k_nvda = next(e for e in probe_k_entries if e["symbol"] == "NVDA")
    assert probe_k_nvda["lossless_protection"]["non_noise_min_trail_pct"] == pytest.approx(
        baseline_trail
    )
    assert probe_k_nvda["lossless_protection"]["non_noise_min_trail_pct"] != pytest.approx(0.015)

    # 3. End-to-end ExtremeMoverScanner.scan() with parquet + rejected calibration on disk:
    now_utc = datetime(2026, 11, 23, 14, 30, tzinfo=UTC)
    start_ts = now_utc - timedelta(minutes=20)
    bars_nvda = [
        _make_bar(
            start_ts + timedelta(minutes=i),
            120.0 + i * 0.25,
            120.4 + i * 0.25,
            119.8 + i * 0.25,
            120.2 + i * 0.25,
            300_000.0 + i * 25_000.0,
        )
        for i in range(20)
    ]
    snaps = {
        "NVDA": SimpleNamespace(
            latest_trade=SimpleNamespace(price=125.0, size=200, timestamp=now_utc),
            latest_quote=SimpleNamespace(timestamp=now_utc, bid_price=124.95, ask_price=125.05),
            minute_bar=bars_nvda[-1],
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=120.0, close=125.0, volume=18_000_000, vwap=122.75
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=3), close=118.0, volume=8_000_000
            ),
        )
    }

    class _Screener:
        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(
                        symbol="NVDA", price=125.0, volume=18_000_000, percent_change=5.93
                    )
                ]
            )

        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(gainers=[], losers=[])

    class _Data:
        def get_stock_snapshot(self, _req: Any) -> dict[str, Any]:
            return snaps

        def get_stock_bars(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={"NVDA": bars_nvda})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading:
        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym,
                tradable=True,
                status="active",
                asset_class="us_equity",
                shortable=True,
                easy_to_borrow=True,
                exchange=SimpleNamespace(value="NASDAQ"),
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self.get_asset("NVDA")]

    doc_clean = scanner.ExtremeMoverScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        calibration_manifest_path=tmp_path / "absent_cal.json",
        persymbol_summary_parquet_path=tmp_path / "absent_summary.parquet",
        tuning_manifest_path=tmp_path / "absent_tuning.json",
        pin_symbols=("NVDA",),
        universe_cache_path=tmp_path / "u_clean.json",
    ).scan(top_k=5, now_utc=now_utc)
    clean_gmr = doc_clean["grand_market_ranking"]
    clean_nvda = next(
        e
        for e in clean_gmr["top_candidates"] + clean_gmr["disarmed_candidates"]
        if e["symbol"] == "NVDA"
    )
    clean_scan_trail = clean_nvda["lossless_protection"]["non_noise_min_trail_pct"]

    doc_probe_k = scanner.ExtremeMoverScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        calibration_manifest_path=post_fit_cal,
        persymbol_summary_parquet_path=pq_path,
        tuning_manifest_path=tmp_path / "absent_tuning.json",
        pin_symbols=("NVDA",),
        universe_cache_path=tmp_path / "u_probek.json",
    ).scan(top_k=5, now_utc=now_utc)
    assert doc_probe_k["early_weights_calibration"]["manifest_loaded"] is False
    assert doc_probe_k["historical_manifest_provenance"]["calibration_loaded"] is False
    pk_gmr = doc_probe_k["grand_market_ranking"]
    pk_nvda = next(
        e for e in pk_gmr["top_candidates"] + pk_gmr["disarmed_candidates"] if e["symbol"] == "NVDA"
    )
    assert pk_nvda["lossless_protection"]["non_noise_min_trail_pct"] == pytest.approx(
        clean_scan_trail
    )
    assert pk_nvda["lossless_protection"]["non_noise_min_trail_pct"] != pytest.approx(0.015)


def test_p1_1_build_persymbol_e2e_manifest_fit_gates_calibration_and_sim_prewall_only(
    tmp_path: Path,
) -> None:
    """build_persymbol_e2e_manifest refuses post-FIT cal and never hard-codes sim_prewall_only."""
    # Case A: Post-FIT JSON (prewall_wall_date=2026-10-15) -> rejected & sim_prewall_only=False.
    root_bad_json = tmp_path / "bad_json_root"
    m_bad = root_bad_json / "manifests"
    m_bad.mkdir(parents=True)
    (m_bad / "historical_extreme_mover_calibration_manifest.json").write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-15",
                "fit_cutoff_iso": "2026-10-15",
                "per_symbol_min_trailing_floor": [
                    {
                        "symbol": "NVDA",
                        "category": "EP_MOMENTUM_BURST",
                        "natr_pct": 0.015,
                        "rth_min_trailing_pct": 0.015,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (m_bad / "nautilus_full_prewall_catalog_manifest.json").write_text(
        json.dumps({"symbols": ["NVDA"]}), encoding="utf-8"
    )
    doc_bad = e2e_manifest.build_persymbol_e2e_manifest(data_root=root_bad_json)
    assert doc_bad["calibration_fit_valid"] is False
    assert "post_fit_cutoff" in str(doc_bad.get("calibration_fit_rejected_reason"))
    sdf_bad = pl.read_parquet(m_bad / "persymbol_unified_summary.parquet")
    nvda_bad = next(r for r in sdf_bad.to_dicts() if r["symbol"] == "NVDA")
    assert nvda_bad["rth_min_trailing_pct"] is None
    assert nvda_bad["premarket_min_trailing_pct"] is None
    assert nvda_bad["afterhours_min_trailing_pct"] is None
    assert nvda_bad["overnight_min_trailing_pct"] is None
    assert nvda_bad["in_calibrated_27"] is False
    assert nvda_bad["sim_prewall_only"] is True
    assert nvda_bad["calibration_fit_valid"] is False

    # Case B: Post-FIT DuckDB (calibration_runs.prewall_wall_date='2026-10-15') -> rejected.
    root_bad_db = tmp_path / "bad_db_root"
    m_db = root_bad_db / "manifests"
    m_db.mkdir(parents=True)
    with duckdb.connect(str(m_db / "historical_extreme_mover_calibration.duckdb")) as con:
        con.execute(
            """
            CREATE TABLE calibration_runs (
                prewall_wall_date VARCHAR, snapshot_seq BIGINT
            )
            """
        )
        con.execute("INSERT INTO calibration_runs VALUES ('2026-10-15', 1)")
        con.execute(
            """
            CREATE TABLE per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                natr_pct DOUBLE, rth_min_trailing_pct DOUBLE, premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE, overnight_min_trailing_pct DOUBLE
            )
            """
        )
        con.execute(
            "INSERT INTO per_symbol_min_trailing "
            "VALUES ('NVDA', 'A', 'B', 'LONG', 0.015, 0.015, 0.015, 0.015, 0.015)"
        )
    (m_db / "nautilus_full_prewall_catalog_manifest.json").write_text(
        json.dumps({"symbols": ["NVDA"]}), encoding="utf-8"
    )
    doc_db_bad = e2e_manifest.build_persymbol_e2e_manifest(data_root=root_bad_db)
    assert doc_db_bad["calibration_fit_valid"] is False
    sdf_db_bad = pl.read_parquet(m_db / "persymbol_unified_summary.parquet")
    nvda_db_bad = next(r for r in sdf_db_bad.to_dicts() if r["symbol"] == "NVDA")
    assert nvda_db_bad["rth_min_trailing_pct"] is None
    assert nvda_db_bad["premarket_min_trailing_pct"] is None
    assert nvda_db_bad["afterhours_min_trailing_pct"] is None
    assert nvda_db_bad["overnight_min_trailing_pct"] is None
    assert nvda_db_bad["sim_prewall_only"] is True
    assert nvda_db_bad["calibration_fit_valid"] is False

    # Case C: Passing strict-FIT control (fit_cutoff_iso='2026-10-01') -> accepted.
    root_ok = tmp_path / "ok_fit_root"
    m_ok = root_ok / "manifests"
    m_ok.mkdir(parents=True)
    (m_ok / "historical_extreme_mover_calibration_manifest.json").write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "per_symbol_min_trailing_floor": [
                    {
                        "symbol": "NVDA",
                        "category": "EP_MOMENTUM_BURST",
                        "natr_pct": 0.012,
                        "rth_min_trailing_pct": 0.0042,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    doc_ok = e2e_manifest.build_persymbol_e2e_manifest(data_root=root_ok)
    assert doc_ok["calibration_fit_valid"] is True
    sdf_ok = pl.read_parquet(m_ok / "persymbol_unified_summary.parquet")
    nvda_ok = next(r for r in sdf_ok.to_dicts() if r["symbol"] == "NVDA")
    assert nvda_ok["rth_min_trailing_pct"] == pytest.approx(0.0042)
    assert nvda_ok["in_calibrated_27"] is True
    assert nvda_ok["sim_prewall_only"] is True
    assert nvda_ok["calibration_fit_valid"] is True


def test_p2_1_explicit_non_default_post_fit_path_refused_identically(tmp_path: Path) -> None:
    """Sentinel 680 P2-1: explicit non-default post-FIT path is refused for weights & floors."""
    explicit_cal = tmp_path / "custom_explicit_postfit_cal.json"
    explicit_cal.write_text(
        json.dumps(
            {
                "schema_version": "tier0.historical-extreme-mover-calibration.v1",
                "prewall_wall_date": "2026-10-15",
                "prewall_cutoff_iso": "2026-10-15",
                "fit_cutoff_iso": "2026-10-15",
                "calibrated_weights": {"move_weight": 4.2, "rvol_weight": 12.5},
                "per_symbol_min_trailing_pct": {"NVDA": 0.015},
            }
        ),
        encoding="utf-8",
    )
    pq_path = tmp_path / "persymbol_unified_summary.parquet"
    pl.DataFrame(
        {
            "symbol": ["NVDA"],
            "sim_prewall_only": [True],
            "sim_nautilus_60d_win_rate": [0.62],
            "sim_nautilus_60d_profit_factor": [1.9],
            "rth_min_trailing_pct": [0.015],
        }
    ).write_parquet(pq_path)

    w_cal, trails_cal, meta_cal = scanner.load_extreme_mover_calibration(explicit_cal)
    assert meta_cal["manifest_loaded"] is False
    assert meta_cal["applied_weight_count"] == 0
    assert w_cal == scanner.DEFAULT_EARLY_MOVER_WEIGHTS
    assert trails_cal == {}
    assert "post_fit_cutoff" in str(meta_cal.get("rejected_reason"))

    by_hist, prov = scanner.load_historical_edge_bridge(
        parquet_path=pq_path,
        calibration_manifest_path=explicit_cal,
    )
    assert prov["calibration_loaded"] is False
    assert "post_fit_cutoff" in str(prov.get("calibration_rejected_reason"))
    assert by_hist["NVDA"]["calibrated_min_trailing_pct"] is None


def test_p2_2_missing_fit_cutoff_iso_fails_closed_unless_explicit_floor_provenance(
    tmp_path: Path,
) -> None:
    """Sentinel 680 P2-2: legacy pre-292 artifacts without fit_cutoff_iso fail closed."""
    # Legacy pre-292 artifact generated under lowered TIER0_PREWALL_CUTOFF=2026-10-01:
    # has prewall_wall_date/prewall_cutoff_iso/sessions <= 2026-10-01, but NO fit_cutoff_iso
    # and NO explicit floor provenance date span -> MUST fail closed everywhere!
    legacy_cal = tmp_path / "legacy_pre292_cal.json"
    legacy_cal.write_text(
        json.dumps(
            {
                "schema_version": "tier0.historical-extreme-mover-calibration.v1",
                "prewall_wall_date": "2026-10-01",
                "prewall_cutoff_iso": "2026-10-01",
                "sessions": {
                    "train_start": "2026-09-08",
                    "train_end": "2026-09-25",
                    "holdout_start": "2026-09-28",
                    "holdout_end": "2026-10-01",
                },
                "calibrated_weights": {"move_weight": 3.8, "rvol_weight": 11.2},
                "per_symbol_min_trailing_pct": {"NVDA": 0.015},
                "per_symbol_min_trailing_floor": [
                    {"symbol": "NVDA", "rth_min_trailing_pct": 0.015}
                ],
            }
        ),
        encoding="utf-8",
    )

    w_leg, tr_leg, meta_leg = scanner.load_extreme_mover_calibration(legacy_cal)
    assert meta_leg["manifest_loaded"] is False
    assert w_leg == scanner.DEFAULT_EARLY_MOVER_WEIGHTS
    assert tr_leg == {}
    assert meta_leg.get("rejected_reason") == "missing_fit_cutoff_or_floor_provenance"

    _, prov_leg = scanner.load_historical_edge_bridge(
        parquet_path=tmp_path / "missing.parquet",
        calibration_manifest_path=legacy_cal,
    )
    assert prov_leg["calibration_loaded"] is False
    assert prov_leg.get("calibration_rejected_reason") == "missing_fit_cutoff_or_floor_provenance"

    # Also verify build_persymbol_e2e_manifest refuses the legacy artifact fail-closed.
    legacy_root = tmp_path / "legacy_root"
    (legacy_root / "manifests").mkdir(parents=True)
    (legacy_root / "manifests" / "historical_extreme_mover_calibration_manifest.json").write_text(
        legacy_cal.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    doc_leg = e2e_manifest.build_persymbol_e2e_manifest(data_root=legacy_root)
    assert doc_leg["calibration_fit_valid"] is False
    assert (
        doc_leg.get("calibration_fit_rejected_reason") == "missing_fit_cutoff_or_floor_provenance"
    )

    # Passing control 1: explicit floor_provenance date span <= 2026-10-01 without fit_cutoff_iso.
    span_ok_cal = tmp_path / "span_ok_cal.json"
    span_ok_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "floor_provenance": {"start_date": "2026-09-08", "end_date": "2026-10-01"},
                "calibrated_weights": {"move_weight": 3.2},
                "per_symbol_min_trailing_pct": {"NVDA": 0.0045},
            }
        ),
        encoding="utf-8",
    )
    _, tr_span, meta_span = scanner.load_extreme_mover_calibration(span_ok_cal)
    assert meta_span["manifest_loaded"] is True
    assert tr_span == {"NVDA": 0.0045}

    # Passing control 2: every floor row carries valid trade_date <= 2026-10-01 for all symbols.
    dated_rows_cal = tmp_path / "dated_rows_cal.json"
    dated_rows_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "calibrated_weights": {"move_weight": 3.2},
                "per_symbol_min_trailing_pct": {"NVDA": 0.0045},
                "per_symbol_min_trailing_floor": [
                    {"symbol": "NVDA", "trade_date": "2026-10-01", "rth_min_trailing_pct": 0.0045}
                ],
            }
        ),
        encoding="utf-8",
    )
    _, tr_dated, meta_dated = scanner.load_extreme_mover_calibration(dated_rows_cal)
    assert meta_dated["manifest_loaded"] is True
    assert tr_dated == {"NVDA": 0.0045}

    # Negative control: floor_provenance date span leaking into Oct 2-15 holdout fails closed.
    span_leak_cal = tmp_path / "span_leak_cal.json"
    span_leak_cal.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-01",
                "floor_provenance": {"start_date": "2026-09-08", "end_date": "2026-10-15"},
                "calibrated_weights": {"move_weight": 3.2},
                "per_symbol_min_trailing_pct": {"NVDA": 0.015},
            }
        ),
        encoding="utf-8",
    )
    _, tr_leak, meta_leak = scanner.load_extreme_mover_calibration(span_leak_cal)
    assert meta_leak["manifest_loaded"] is False
    assert tr_leak == {}
    assert "split_bound_exceeds_fit_cutoff" in str(meta_leak.get("rejected_reason"))


def test_r3_negative_prewall_edge_disarm_preserved_under_refused_calibration(
    tmp_path: Path,
) -> None:
    """PR #292 R3: refused cal keeps sim_prewall_only=True so NEGATIVE_PREWALL_EDGE survives."""
    root = tmp_path / "refused_cal_disarm_root"
    m_dir = root / "manifests"
    m_dir.mkdir(parents=True)
    cal_path = m_dir / "historical_extreme_mover_calibration_manifest.json"
    cal_path.write_text(
        json.dumps(
            {
                "prewall_wall_date": "2026-10-15",
                "fit_cutoff_iso": "2026-10-15",
                "per_symbol_min_trailing_floor": [
                    {
                        "symbol": "WEAK",
                        "category": "EP_MOMENTUM_BURST",
                        "natr_pct": 0.015,
                        "rth_min_trailing_pct": 0.015,
                        "premarket_min_trailing_pct": 0.018,
                        "afterhours_min_trailing_pct": 0.019,
                        "overnight_min_trailing_pct": 0.020,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (m_dir / "sim_backtest_coverage_manifest.json").write_text(
        json.dumps(
            {
                "empirical_backtest": {
                    "r_lock_preset": "default_tight",
                    "per_strategy": {
                        "WEAK": {
                            "closed_positions_count": 20,
                            "winning_positions": 5,
                            "losing_positions": 15,
                            "win_rate": 0.25,
                            "pnl_total_usd": -420.0,
                            "profit_factor": 0.45,
                            "bars_processed": 1000,
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    doc = e2e_manifest.build_persymbol_e2e_manifest(data_root=root)
    assert doc["calibration_fit_valid"] is False
    pq_path = m_dir / "persymbol_unified_summary.parquet"
    sdf = pl.read_parquet(pq_path)
    weak_row = next(r for r in sdf.to_dicts() if r["symbol"] == "WEAK")
    assert weak_row["sim_prewall_only"] is True
    assert weak_row["calibration_fit_valid"] is False
    assert weak_row["rth_min_trailing_pct"] is None
    assert weak_row["premarket_min_trailing_pct"] is None
    assert weak_row["afterhours_min_trailing_pct"] is None
    assert weak_row["overnight_min_trailing_pct"] is None

    by_hist, prov = scanner.load_historical_edge_bridge(
        parquet_path=pq_path,
        calibration_manifest_path=cal_path,
    )
    assert prov["calibration_loaded"] is False
    assert by_hist["WEAK"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    assert by_hist["WEAK"]["calibrated_min_trailing_pct"] is None


def test_r3_postwall_observational_current_week_latency_not_falsely_refused(
    tmp_path: Path,
) -> None:
    """PR #292 R3: DuckDB postwall_observational_current_week is excluded from FIT date cap."""
    root_ok = tmp_path / "duckdb_obs_week_ok"
    m_ok = root_ok / "manifests"
    m_ok.mkdir(parents=True)
    with duckdb.connect(str(m_ok / "historical_extreme_mover_calibration.duckdb")) as con:
        con.execute(
            """
            CREATE TABLE calibration_runs (
                prewall_wall_date VARCHAR, fit_cutoff_iso VARCHAR, snapshot_seq BIGINT
            )
            """
        )
        con.execute("INSERT INTO calibration_runs VALUES ('2026-10-01', '2026-10-01', 1)")
        con.execute(
            """
            CREATE TABLE early_detection_latency (
                scope VARCHAR, trade_date VARCHAR, symbol VARCHAR
            )
            """
        )
        con.execute(
            "INSERT INTO early_detection_latency VALUES "
            "('prewall_holdout', '2026-10-01', 'NVDA'), "
            "('postwall_observational_current_week', '2026-10-20', 'NVDA')"
        )
        con.execute(
            """
            CREATE TABLE per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                natr_pct DOUBLE, rth_min_trailing_pct DOUBLE, premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE, overnight_min_trailing_pct DOUBLE
            )
            """
        )
        con.execute(
            "INSERT INTO per_symbol_min_trailing "
            "VALUES ('NVDA', 'A', 'B', 'LONG', 0.012, 0.0042, 0.0052, 0.0062, 0.0072)"
        )

    doc_ok = e2e_manifest.build_persymbol_e2e_manifest(data_root=root_ok)
    assert doc_ok["calibration_fit_valid"] is True
    sdf_ok = pl.read_parquet(m_ok / "persymbol_unified_summary.parquet")
    nvda_ok = next(r for r in sdf_ok.to_dicts() if r["symbol"] == "NVDA")
    assert nvda_ok["sim_prewall_only"] is True
    assert nvda_ok["calibration_fit_valid"] is True
    assert nvda_ok["rth_min_trailing_pct"] == pytest.approx(0.0042)

    # Negative control: non-observational prewall_holdout row after FIT cutoff MUST fail closed.
    root_bad = tmp_path / "duckdb_obs_week_bad"
    m_bad = root_bad / "manifests"
    m_bad.mkdir(parents=True)
    with duckdb.connect(str(m_bad / "historical_extreme_mover_calibration.duckdb")) as con:
        con.execute(
            """
            CREATE TABLE calibration_runs (
                prewall_wall_date VARCHAR, fit_cutoff_iso VARCHAR, snapshot_seq BIGINT
            )
            """
        )
        con.execute("INSERT INTO calibration_runs VALUES ('2026-10-01', '2026-10-01', 1)")
        con.execute(
            """
            CREATE TABLE early_detection_latency (
                scope VARCHAR, trade_date VARCHAR, symbol VARCHAR
            )
            """
        )
        con.execute(
            "INSERT INTO early_detection_latency VALUES "
            "('prewall_holdout', '2026-10-15', 'NVDA'), "
            "('postwall_observational_current_week', '2026-10-20', 'NVDA')"
        )
        con.execute(
            """
            CREATE TABLE per_symbol_min_trailing (
                symbol VARCHAR, category VARCHAR, archetype VARCHAR, preferred_side VARCHAR,
                natr_pct DOUBLE, rth_min_trailing_pct DOUBLE, premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE, overnight_min_trailing_pct DOUBLE
            )
            """
        )
        con.execute(
            "INSERT INTO per_symbol_min_trailing "
            "VALUES ('NVDA', 'A', 'B', 'LONG', 0.012, 0.0042, 0.0052, 0.0062, 0.0072)"
        )
    (m_bad / "nautilus_full_prewall_catalog_manifest.json").write_text(
        json.dumps({"symbols": ["NVDA"]}), encoding="utf-8"
    )

    doc_bad = e2e_manifest.build_persymbol_e2e_manifest(data_root=root_bad)
    assert doc_bad["calibration_fit_valid"] is False
    sdf_bad = pl.read_parquet(m_bad / "persymbol_unified_summary.parquet")
    nvda_bad = next(r for r in sdf_bad.to_dicts() if r["symbol"] == "NVDA")
    assert nvda_bad["sim_prewall_only"] is True
    assert nvda_bad["calibration_fit_valid"] is False
    assert nvda_bad["rth_min_trailing_pct"] is None


def test_d2a01_nautilus_vwap_and_short_history_atr_exact_parity(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    """D2A-01: NautilusTrader v2 VWAP & short-history ATR match legacy formulas to 1e-12."""
    from datetime import UTC, datetime, timedelta
    from decimal import Decimal
    from types import SimpleNamespace

    from tier0_sota.live import scanner
    from tier0_sota.terminal import overlays, router

    # Construct 4 RTH bars (13:30..13:33 UTC -> 09:30..09:33 ET on 2026-09-16).
    t0 = datetime(2026, 9, 16, 13, 30, tzinfo=UTC)
    bars = [
        SimpleNamespace(
            timestamp=t0 + timedelta(minutes=0),
            open=100.0,
            high=101.2,
            low=99.4,
            close=100.8,
            volume=15_000.0,
        ),
        SimpleNamespace(
            timestamp=t0 + timedelta(minutes=1),
            open=100.8,
            high=102.5,
            low=100.5,
            close=102.1,
            volume=22_000.0,
        ),
        SimpleNamespace(
            timestamp=t0 + timedelta(minutes=2),
            open=102.1,
            high=103.0,
            low=101.8,
            close=102.9,
            volume=0.0,  # zero-volume bar must be ignored by VWAP
        ),
        SimpleNamespace(
            timestamp=t0 + timedelta(minutes=3),
            open=102.9,
            high=104.2,
            low=102.6,
            close=104.0,
            volume=30_000.0,
        ),
    ]

    # 1. _causal_prior_vwap strictly uses bars[:-1] and skips volume <= 0.
    prior_tps = [((b.high + b.low + b.close) / 3.0, b.volume) for b in bars[:-1] if b.volume > 0]
    expected_prior_vwap = sum(tp * v for tp, v in prior_tps) / sum(v for _, v in prior_tps)
    assert scanner._causal_prior_vwap(bars) == pytest.approx(
        expected_prior_vwap, rel=0.0, abs=1e-12
    )
    assert scanner._causal_prior_vwap(bars[:1]) is None

    # 2. _compute_symbol_technicals VWAP matches full-session typical-price VWAP (rounded to 4 dp).
    full_tps = [((b.high + b.low + b.close) / 3.0, b.volume) for b in bars if b.volume > 0]
    expected_full_vwap = round(
        sum(tp * v for tp, v in full_tps) / sum(v for _, v in full_tps),
        4,
    )
    tech = scanner._compute_symbol_technicals(
        bars, "RTH", px=104.0, atr_val=1.5, natr=Decimal("0.0144")
    )
    assert tech["vwap"] == pytest.approx(expected_full_vwap, rel=0.0, abs=1e-12)

    # 3. _detect_technical_breakout_leader detects valid bullish breakout above Nautilus VWAP.
    assert (
        scanner._detect_technical_breakout_leader(
            symbol="NVDA",
            sess="RTH",
            bars=bars,
            mv=4.0,
            rvol=2.1,
            vol_buildup_ratio=1.8,
            atr_val=1.2,
            dollar_vol=50_000_000.0,
            min_dollar_vol=5_000_000.0,
        )
        is True
    )

    # 4. _nautilus_short_history_atr matches exact simple mean of True Ranges.
    expected_trs: list[float] = []
    prev_c: float | None = None
    for b in bars:
        tr = (
            b.high - b.low
            if prev_c is None
            else max(b.high - b.low, abs(b.high - prev_c), abs(b.low - prev_c))
        )
        expected_trs.append(tr)
        prev_c = b.close
    expected_atr = sum(expected_trs) / len(expected_trs)
    assert scanner._nautilus_short_history_atr(bars) == pytest.approx(
        expected_atr, rel=0.0, abs=1e-12
    )
    assert scanner._nautilus_short_history_atr(bars[:1]) is None

    # The display uses the same tick inputs. Nautilus Wilder averages only
    # publish after the requested number of ranges or price changes.
    closed = [{**vars(bar), "bar_close_utc": bar.timestamp + timedelta(minutes=1)} for bar in bars]
    observed = overlays.compute_observed_vwap_series(closed)
    assert observed["source"] == "nautilus_trader.indicators.VolumeWeightedAveragePrice"
    assert observed["latest_value"] == pytest.approx(expected_full_vwap, abs=0.00005)
    assert observed["points"][2]["value"] == observed["points"][1]["value"]
    assert observed["cumulative_volume"] == sum(b.volume for b in bars)
    unready = overlays.compute_atr_bands_and_rsi(closed)
    assert unready["status"] == "UNAVAILABLE"
    assert unready["atr"] == unready["rsi"] == unready["upper_band"] == unready["lower_band"] == []
    ready = overlays.compute_atr_bands_and_rsi(closed, atr_period=4, rsi_period=3)
    last_time = int(bars[-1].timestamp.timestamp())
    assert ready["atr"] == [{"time": last_time, "value": round(expected_atr, 6)}]
    assert ready["rsi"] == [{"time": last_time, "value": 100.0}]
    assert ready["upper_band"][0]["value"] == pytest.approx(bars[-1].close + 2 * expected_atr)
    assert ready["lower_band"][0]["value"] == pytest.approx(bars[-1].close - 2 * expected_atr)
    flat = [{**bar, "open": 100, "high": 100, "low": 100, "close": 100} for bar in closed]
    assert overlays.compute_atr_bands_and_rsi(flat, rsi_period=3)["rsi"] == [
        {"time": last_time, "value": 50.0}
    ]

    # Projection uses the opening timestamp of the receiving bar. The last
    # source candle has not closed yet and no 14-range band is ready.
    projected = overlays.compute_meta_trend_higher_tf_projection(closed, closed, higher_tf="1m")
    for key, period in (("fast_ema", 8), ("slow_ema", 21)):
        ema = pl.Series([b.close for b in bars[:-1]]).ewm_mean(span=period, adjust=False)
        assert [point["value"] for point in projected[key]] == [round(x, 6) for x in ema]
        assert all(point["source_htf_close_s"] <= point["time"] for point in projected[key])
    assert projected["band_upper"] == projected["band_lower"] == []
    no_close = [{k: v for k, v in row.items() if k != "bar_close_utc"} for row in closed]
    missing = overlays.compute_meta_trend_higher_tf_projection(closed, no_close, higher_tf="1m")
    assert missing["status"] == "UNAVAILABLE"
    assert not missing["fast_ema"] and not missing["slow_ema"]
    # A newer revision must not suppress a valid bar if its own interval is invalid.
    for invalid in (
        {k: v for k, v in closed[0].items() if k != "timestamp"},
        {**closed[0], "timestamp": t0 + timedelta(seconds=30)},
        {**closed[0], "timestamp": t0 - timedelta(minutes=1)},
    ):
        with subtests.test(interval=invalid.get("timestamp")):
            repeated = [closed[0], {**invalid, "revision_count": 1, "close": 101.0}]
            valid_only = overlays.compute_meta_trend_higher_tf_projection(
                closed, repeated, higher_tf="1m"
            )
            assert valid_only["fast_ema"][0]["value"] == bars[0].close
            primary = overlays.build_symbol_overlays_bundle(
                symbol="AAPL",
                timeframe="1m",
                bars_by_tf={"1m": repeated},
                rth_asof_utc=(t0 + timedelta(minutes=1)).isoformat(),
            )
            assert primary["session_vwap"]["points"] == observed["points"][:1]
            assert primary["anchored_vwaps"]["rth_open"]["points"] == observed["points"][:1]

    prior = "2026-09-15T20:00:00+00:00"
    for daily, visible in (
        ({"prior_close_utc": prior}, True),
        ({"bar_close_utc": prior}, True),
        ({"bar_close_utc": prior, "symbol": "MSFT"}, False),
        ({"bar_close_utc": prior, "symbol": None}, False),
        ({"bar_close_utc": prior, "S": "  "}, False),
        ({"bar_close_utc": prior, "n": True}, False),
        ({"bar_close_utc": prior, "feed": "unlisted"}, False),
        ({"bar_close_utc": prior, "is_updated": True}, False),
        ({"bar_close_utc": prior, "is_trade_synthesized": True}, False),
        ({"bar_close_utc": prior, "finality_source": "trade_synthesized_unattested"}, False),
        ({"bar_close_utc": prior, "finality_source": "alpaca_daily_bar_closed"}, True),
        ({"prior_close_utc": prior, "time": int(datetime.fromisoformat(prior).timestamp())}, True),
        ({"bar_open_utc": prior}, False),
        ({"bar_open_utc": prior, "bar_close_utc": "invalid"}, False),
        ({"bar_open_utc": "invalid", "bar_close_utc": prior}, False),
        ({"time": "invalid", "prior_close_utc": prior}, False),
        ({"bar_close_utc": "2026-09-15T20:00:00"}, False),
        ({"bar_close_utc": prior, "open": 999, "high": 100, "low": 95}, False),
        ({"bar_close_utc": prior, "volume": -1}, False),
        ({"bar_close_utc": prior, "low": 0}, False),
        ({"bar_close_utc": prior, "high": float("inf")}, False),
        ({"bar_close_utc": prior, "vwap": float("nan")}, False),
        ({"bar_close_utc": prior, "close": 0}, False),
        ({"bar_close_utc": prior, "open": 10**400}, False),
        ({"bar_close_utc": "2026-09-16T20:00:00+00:00"}, False),
    ):
        with subtests.test(daily=daily):
            feed = {"closed_bars": {"1D": [{"close": 97.5, **daily}]}}
            routed = router._extract_bars_for_symbol(
                symbol="AAPL",
                asof_utc=t0.isoformat(),
                manifest_dir=tmp_path,
                feed_snapshot={"symbols": {"AAPL": feed}},
            )
            assert bool(routed["1D"]) is visible
            daily_trend = overlays.compute_meta_trend_higher_tf_projection(
                closed, routed["1D"], higher_tf="1D"
            )
            if visible:
                point = daily_trend["fast_ema"][0]
                assert point["source_htf_close_s"] == int(datetime.fromisoformat(prior).timestamp())
                assert point["value"] == 97.5
            else:
                assert daily_trend["status"] == "UNAVAILABLE"
    older = {"prior_close_utc": prior, "close": 97.5, "revision_count": 1}
    revised = {**older, "close": 98.5, "revision_count": 2}
    for rows in ([older, revised], [revised, older], [revised, revised]):
        with subtests.test(revisions=rows):
            projected = overlays.compute_meta_trend_higher_tf_projection(
                closed, rows, higher_tf="1D"
            )
            assert projected["fast_ema"][0]["value"] == 98.5
            snapshot = {"symbols": {"AAPL": {"closed_bars": {"1D": rows}}}}
            daily_rows = router._extract_bars_for_symbol(
                symbol="AAPL",
                asof_utc=t0.isoformat(),
                manifest_dir=tmp_path,
                feed_snapshot=snapshot,
            )
            assert [r["close"] for r in daily_rows["1D"]] == [98.5]
    assert (
        overlays.compute_meta_trend_higher_tf_projection(closed, no_close, higher_tf="1D")["status"]
        == "UNAVAILABLE"
    )

    # NautilusTrader 2.0.0rc10, test_wilder_smoothed_series
    # https://github.com/nautechsystems/nautilus_trader/blob/09d9233f940a52eeba235063367dc3338cd15313/crates/indicators/src/momentum/rsi.rs#L332-L342
    sample = [
        {
            "time": last_time + i * 60,
            "close_s": last_time + (i + 1) * 60,
            "open": p,
            "high": p + 1,
            "low": p - 0.5,
            "close": p,
            "volume": 1,
        }
        for i, p in enumerate((1.0, 2.0, 1.0, 3.0, 2.0))
    ]
    mixed = overlays.compute_atr_bands_and_rsi(sample, rsi_period=3)["rsi"]
    assert [p["value"] for p in mixed] == [75.0, 54.5455]

    stable = [
        {**sample[-1], "time": last_time + i * 60, "close_s": last_time + (i + 1) * 60}
        for i in range(16)
    ]
    future = {**stable[-1], "high": 999.0, "close": 999.0}
    bands = overlays.compute_meta_trend_higher_tf_projection(
        stable, [*stable[:-1], future], higher_tf="1m"
    )
    for key, price in (("band_upper", 4.25), ("band_lower", -0.25)):
        assert bands[key] == [
            {"time": last_time + i * 60, "source_htf_close_s": last_time + i * 60, "value": price}
            for i in (14, 15)
        ]
    invalid = overlays.compute_observed_vwap_series([{**sample[0], "open": 999}])
    assert invalid["status"] == "UNAVAILABLE"

    anchor = t0.isoformat()
    for knowable in (None, "bad", "2026-09-16T13:32:00"):
        av = overlays.compute_anchored_vwaps(
            closed, catalyst_anchor_utc=anchor, catalyst_knowable_at_utc=knowable
        )
        assert av["known_at_catalyst"]["status"] == "UNAVAILABLE"
        assert not av["known_at_catalyst"]["points"]
    for day, hour in ((17, 12), (19, 14)):
        dt = t0.replace(day=day, hour=hour)
        later = {**closed[0], "timestamp": dt, "bar_close_utc": dt + timedelta(minutes=1)}
        rth = overlays.compute_anchored_vwaps([*closed, later])["rth_open"]
        assert rth["status"] == "UNAVAILABLE"
        assert not rth["points"]
    rth = overlays.compute_anchored_vwaps(closed)["rth_open"]
    assert rth["anchor_time"] == "2026-09-16T13:30:00+00:00"
    later_open = t0 + timedelta(days=1)
    rejected = {
        **closed[0],
        "timestamp": later_open,
        "bar_close_utc": later_open + timedelta(minutes=1),
        "volume": -1,
    }
    # Session selection must see the rejected row, even when input is unsorted.
    mixed_days = [rejected, *closed]
    bundle = overlays.build_symbol_overlays_bundle(
        symbol="AAPL", timeframe="1m", bars_by_tf={"1m": mixed_days}
    )
    for name, anchors in (
        ("direct", overlays.compute_anchored_vwaps(mixed_days)),
        ("bundle", bundle["anchored_vwaps"]),
    ):
        with subtests.test(source=name):
            assert anchors["rth_open"]["status"] == "UNAVAILABLE"
            assert not anchors["rth_open"]["points"]
    # The feed can discard today's invalid bar before the bundle sees it.
    for snapshot, expected in (
        ((t0 + timedelta(minutes=4)).isoformat(), "AVAILABLE"),
        (later_open.isoformat(), "UNAVAILABLE"),
        ("bad", "UNAVAILABLE"),
        (t0.isoformat(), "UNAVAILABLE"),
    ):
        with subtests.test(snapshot=snapshot):
            from_manifest = overlays.build_symbol_overlays_bundle(
                symbol="AAPL",
                timeframe="1m",
                bars_by_tf={"1m": closed},
                rth_asof_utc=snapshot,
            )
            assert from_manifest["anchored_vwaps"]["rth_open"]["status"] == expected

    # All overlay surfaces share the same point-in-time boundary, even without
    # a router. No bar is available solely because its opening time is known.
    end = (t0 + timedelta(minutes=4)).isoformat()
    for snapshot, rows in (
        (anchor, closed),
        ("invalid", closed),
        (end, no_close),
        (end, [{**closed[0], "bar_close_utc": "invalid"}]),
        (end, [{**closed[0], "bar_open_utc": "invalid"}]),
        (end, [{**closed[0], "timestamp": t0.replace(tzinfo=None)}]),
        (end, [{**closed[0], "bar_close_utc": "2026-09-16T13:31:00"}]),
    ):
        with subtests.test(snapshot=snapshot, first=rows[0]):
            first = overlays.build_symbol_overlays_bundle(
                symbol="AAPL",
                timeframe="1m",
                bars_by_tf={"1m": rows},
                rth_asof_utc=snapshot,
                catalyst_anchor_utc=anchor,
                catalyst_knowable_at_utc=anchor,
            )
            assert first["session_vwap"]["status"] == first["vbp"]["status"] == "UNAVAILABLE"
            assert all(not series["points"] for series in first["anchored_vwaps"].values())
            direct = overlays.compute_anchored_vwaps(
                rows,
                rth_asof_utc=snapshot,
                catalyst_anchor_utc=anchor,
                catalyst_knowable_at_utc=anchor,
            )
            assert direct == first["anchored_vwaps"]

    cutoff = t0 + timedelta(minutes=1)
    cutoff_s = int(cutoff.timestamp())
    for late in (
        {"bar_close_utc": cutoff + timedelta(microseconds=1)},
        {"close_s": cutoff_s * 1_000_000_000 + 1},
        {"close_s": cutoff_s * 1_000 + 1},
        {"bar_close_utc": cutoff.strftime("%Y-%m-%dT%H:%M:%S.000000001Z")},
    ):
        with subtests.test(late=late):
            high = [{**no_close[0], **late}]
            trend = overlays.compute_meta_trend_higher_tf_projection(
                closed[:2], high, higher_tf="1m"
            )
            assert trend["status"] == "UNAVAILABLE"
            assert not overlays.compute_anchored_vwaps(high, rth_asof_utc=cutoff.isoformat())[
                "rth_open"
            ]["points"]

    # A fill one nanosecond after the snapshot cannot be snapped backwards.
    # The same instant must also gate the catalyst and the first chart point.
    tick_late = cutoff.strftime("%Y-%m-%dT%H:%M:%S.000000001Z")
    too_soon = overlays.compute_anchored_vwaps(
        closed,
        rth_asof_utc=cutoff.isoformat(),
        catalyst_anchor_utc=anchor,
        catalyst_knowable_at_utc=tick_late,
    )
    assert not too_soon["known_at_catalyst"]["points"]
    asof_bundle = overlays.build_symbol_overlays_bundle(
        symbol="AAPL",
        timeframe="1m",
        bars_by_tf={"1m": closed},
        rth_asof_utc=cutoff.isoformat(),
        fills=[{"ts_event": cutoff_s * 1_000_000_000 + i, "qty": i + 1} for i in (0, 1)],
    )
    with subtests.test(boundary="first close"):
        assert asof_bundle["session_vwap"]["points"] == observed["points"][:1]
        assert asof_bundle["vbp"]["total_volume"] == bars[0].volume
        assert [p["qty"] for p in asof_bundle["nautilus_fill_markers"]] == [1]

    # The public marker API also accepts raw bars, without a bundle prefilter.
    # A visible fill cannot make its still-open bar visible early.
    close_ns = cutoff_s * 1_000_000_000
    fill_ns = close_ns - 40_000_000_000
    for snapshot, times, visible in (
        (close_ns - 30_000_000_000, {"ts_event": fill_ns}, False),
        (close_ns - 1, {"ts_event": fill_ns}, False),
        (close_ns, {"ts_event": fill_ns}, True),
        (close_ns, {"ts_event": close_ns}, True),
        (close_ns, {"ts_event": close_ns + 1}, False),
        (close_ns, {"ts_event": None, "filled_at": cutoff}, True),
        (close_ns, {"ts_event": None, "filled_at": None, "time": cutoff_s}, True),
        (close_ns, {"ts_event": close_ns, "filled_at": cutoff, "time": cutoff_s}, True),
        (close_ns, {"ts_event": close_ns, "filled_at": tick_late}, False),
        (close_ns, {"ts_event": close_ns, "time": fill_ns}, False),
        (close_ns, {"ts_event": close_ns, "time": "broken"}, False),
        (close_ns, {"ts_event": False, "filled_at": cutoff}, False),
        (close_ns, {"ts_event": None}, False),
        (close_ns, {}, False),
    ):
        with subtests.test(marker=times, snapshot=snapshot):
            markers = overlays.build_nautilus_fill_markers(
                closed, fills=[{**times, "side": "BUY", "qty": 1, "price": 100.0}], asof_ns=snapshot
            )
            assert [m["time"] for m in markers] == ([int(t0.timestamp())] if visible else [])

    # A fill in an unclosed or missing minute cannot be attached to the preceding bar.
    for rows, snapshot, expected in (
        (closed, close_ns + 30_000_000_000, []),
        (closed[:1], close_ns + 60_000_000_000, []),
        (closed, close_ns + 60_000_000_000, [cutoff_s]),
    ):
        with subtests.test(bar_count=len(rows), snapshot=snapshot):
            fills = [{"ts_event": close_ns + 1, "side": "BUY", "qty": 1, "price": 101.0}]
            markers = overlays.build_nautilus_fill_markers(rows, fills=fills, asof_ns=snapshot)
            assert [m["time"] for m in markers] == expected
            bundle = overlays.build_symbol_overlays_bundle(
                symbol="AAPL",
                timeframe="1m",
                bars_by_tf={"1m": rows},
                fills=fills,
                rth_asof_utc=datetime.fromtimestamp(snapshot // 1_000_000_000, UTC).isoformat(),
            )
            assert bundle["nautilus_fill_markers"] == markers

    # Match the terminal feed's published closed-bar schema. The display
    # must check the raw fields before any price or volume defaults apply.
    minute = {
        "symbol": "AAPL",
        "feed": "sip",
        "bar_open_utc": anchor,
        "bar_close_utc": cutoff.isoformat(),
        "finality_source": "alpaca_stream_closed_bar",
        "open": 100.0,
        "high": 101.2,
        "low": 99.4,
        "close": 100.8,
        "volume": 15_000.0,
    }
    for update, visible in (
        ({}, True),
        ({"symbol": "MSFT"}, False),
        ({"symbol": None}, False),
        ({"symbol": ""}, False),
        ({"symbol": " ", "S": "AAPL"}, False),
        ({"S": None}, False),
        ({"S": " aapl ", "symbol": "aapl"}, True),
        ({"feed": "unlisted"}, False),
        ({"is_updated": True}, False),
        ({"finality_source": None}, False),
        ({"open": 999}, False),
        ({"low": 101}, False),
        ({"volume": -1}, False),
        ({"volume": 0}, True),
        ({"open": False}, False),
        ({"open": True, "o": 1.0, "low": 1.0}, False),
        ({"volume": False, "v": 0}, False),
        ({"volume": 0, "v": False}, False),
        ({"trade_count": True}, False),
        ({"n": True}, False),
        ({"trade_count": False, "n": 0}, False),
        ({"trade_count": 0, "n": 0, "revision_count": 0}, True),
        ({"revision_count": False}, False),
        ({"revision_count": 1.5}, False),
        ({"revision_count": -1}, False),
        ({"trade_count": 2.5}, False),
        ({"n": -1}, False),
        ({"bar_open_utc": "invalid"}, False),
        ({"bar_close_utc": "invalid"}, False),
        ({"bar_close_utc": tick_late}, False),
        ({"bar_open_utc": cutoff.isoformat()}, False),
        ({"close_s": cutoff_s - 60}, False),
        ({"t": end}, False),
        ({"t_ns": (cutoff_s + 60) * 1_000_000_000}, False),
        ({"timestamp_ns": (cutoff_s + 60) * 1_000_000_000}, False),
        ({"bucket_start_ns": (cutoff_s + 60) * 1_000_000_000}, False),
        ({"S": "MSFT"}, False),
        ({"v": 1}, False),
        ({"c": 95}, False),
        ({"revision_count": 10**400}, False),
    ):
        with subtests.test(intraday=update):
            feed = {"closed_bars": {"1m": [{**minute, **update}]}}
            by_tf = router._extract_bars_for_symbol(
                symbol="AAPL",
                asof_utc=cutoff.isoformat(),
                manifest_dir=tmp_path,
                feed_snapshot={"symbols": {"AAPL": feed}},
            )
            assert bool(by_tf["1m"]) is visible
            if visible:
                assert by_tf["1m"][0]["volume"] == update.get("volume", 15_000.0)

    # The enclosing symbol and feeds must agree before either series can be used.
    for parent, valid in (
        ({"symbol": "MSFT"}, False),
        ({"feed": "unlisted"}, False),
        ({"feeds_seen": ["sip", "unlisted"]}, False),
        ({"symbol": "aapl", "feed": "SIP", "feeds_seen": ["sip"]}, True),
    ):
        with subtests.test(parent=parent):
            raw = {"1m": [minute], "1D": [revised]}
            both = router._extract_bars_for_symbol(
                symbol="AAPL",
                asof_utc=cutoff.isoformat(),
                manifest_dir=tmp_path,
                feed_snapshot={"symbols": {"AAPL": {**parent, "closed_bars": raw}}},
            )
            assert bool(both["1m"]) is valid and bool(both["1D"]) is valid

    # alpaca-py v0.45.0, alpaca/data/mappings.py (BAR_MAPPING).
    for row in (
        {**{k: v for k, v in minute.items() if k != "volume"}, "v": 15_000, "vw": 100.5},
        {
            "t": anchor,
            "bar_close_utc": cutoff.isoformat(),
            "o": 100,
            "h": 101.2,
            "l": 99.4,
            "c": 100.8,
            "v": 15_000,
            "vw": 100.5,
            "finality_source": "alpaca_stream_closed_bar",
        },
    ):
        with subtests.test(aliases=tuple(row)):
            feed = {"closed_bars": {"1m": [row]}}
            by_tf = router._extract_bars_for_symbol(
                symbol="AAPL",
                asof_utc=cutoff.isoformat(),
                manifest_dir=tmp_path,
                feed_snapshot={"symbols": {"AAPL": feed}},
            )
            assert by_tf["1m"][0]["volume"] == 15_000
            assert by_tf["1m"][0]["vwap"] == 100.5

    # Match the MTF reader when the latest revision arrives out of order.
    minutes = [
        {
            **minute,
            "bar_open_utc": (t0 + timedelta(minutes=i)).isoformat(),
            "bar_close_utc": (cutoff + timedelta(minutes=i)).isoformat(),
        }
        for i in range(5)
    ]
    old = {**minutes[-1], "revision_count": 1, "close": 100}
    new = {**minutes[-1], "revision_count": 2, "close": 101}
    for revisions in ((old, new), (new, old)):
        with subtests.test(last_revision=revisions[-1]["revision_count"]):
            feed = {"closed_bars": {"1m": [*minutes[:-1], *revisions]}}
            by_tf = router._extract_bars_for_symbol(
                symbol="AAPL",
                asof_utc=(cutoff + timedelta(minutes=4)).isoformat(),
                manifest_dir=tmp_path,
                feed_snapshot={"symbols": {"AAPL": feed}},
            )
            assert by_tf["5m"][-1]["close"] == by_tf["1m"][-1]["close"] == 101
            assert by_tf["5m"][-1]["volume"] == 75_000

    for period in (0, -1):
        with subtests.test(period=period):
            assert (
                overlays.compute_atr_bands_and_rsi(closed, rsi_period=period)["status"]
                == "UNAVAILABLE"
            )
            assert (
                overlays.compute_meta_trend_higher_tf_projection(
                    closed, closed, higher_tf="1m", fast_period=period
                )["status"]
                == "UNAVAILABLE"
            )
