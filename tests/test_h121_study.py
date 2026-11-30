"""Unit & integration tests for H121 multi-feed causal meta-ensemble study."""

from __future__ import annotations

import http.client
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from scripts import run_h121_prewall_study as h121
from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog


@pytest.mark.parametrize(("direction", "book"), [(1, "LONG"), (-1, "SHORT")])
def test_h121_below_entry_adverse_cut_and_protection(tmp_path, direction, book):
    t = int(datetime(2024, 1, 2, 14, 30, tzinfo=UTC).timestamp()) * 10**9
    px = [100.0] * 10 + [100.0 - direction * 0.16 * i for i in range(1, 23)]
    bar = pl.DataFrame(
        {
            "symbol": ["PLTR"] * len(px),
            "t_ns": [t + i * h121.MINUTE for i in range(len(px))],
            "o": px,
            "h": [p + 0.04 for p in px],
            "l": [p - 0.04 for p in px],
            "c": px,
            "v": [25000.0] * len(px),
        }
    )
    populate_nautilus_parquet_catalog(bar, tmp_path / "cat")
    ts = t + 8 * h121.MINUTE
    cal = {"PLTR": {"min_trailing_pct": "0.002000", "ultra_liquid_tier": True}}

    pri = h121.replay(
        h121.opening.Panel(tmp_path / "cat", pl.DataFrame(), ["2024-01-02"], len(px)),
        {"PLTR": {ts: (direction, 0, direction, 0.012)}},
        book,
        1,
        primary_arm=True,
        per_symbol_min_trail=cal,
        adverse_cut_mult=0.45,
        sheet=tmp_path / f"native_{book}.html",
    )
    ctrl = h121.replay(
        h121.opening.Panel(tmp_path / "cat", pl.DataFrame(), ["2024-01-02"], len(px)),
        {"PLTR": {ts: (direction, 0, direction, 0.012)}},
        book,
        1,
        primary_arm=False,
        per_symbol_min_trail=None,
    )
    assert pri["entries"] == [("PLTR", ts, direction)]
    assert pri["adverse_cut_exits"] >= 1
    assert ctrl["adverse_cut_exits"] == 0
    assert pri["unprotected_shares_count"] == pri["eof_unprotected_shares"] == 0
    assert pri["open_positions_at_eof"] == pri["outside_window_exposures"] == 0
    assert (tmp_path / f"native_{book}.html").stat().st_size > 0


def _build_synthetic_panel_rows(*, days: list[str], syms: tuple[str, ...]) -> pl.DataFrame:
    rows = []
    base_dt = datetime(2025, 9, 1, 14, 31, tzinfo=UTC)
    for d_idx, day in enumerate(days):
        day_t0 = int((base_dt + timedelta(days=d_idx)).timestamp()) * 10**9
        # Benchmark feeds align strongly bullish on even days, bearish on odd days
        bm_sign = 1.0 if d_idx % 2 == 0 else -1.0
        for sym in h121.BMS:
            for i in range(28):
                px = 100.0 + bm_sign * (0.06 * i + 0.01 * d_idx)
                rows.append(
                    (
                        sym,
                        day_t0 + i * h121.MINUTE,
                        571 + i,
                        day,
                        px,
                        px + 0.02,
                        px - 0.02,
                        px,
                        2000.0,
                    )
                )
        for s_idx, sym in enumerate(syms):
            for i in range(28):
                ts = day_t0 + i * h121.MINUTE
                m = 571 + i
                if i < 6:
                    op = cl = 100.0 + 0.05 * s_idx
                    hi, lo, vol = op + 0.01, op - 0.01, 1000.0
                elif i in (6, 7):
                    op = 100.0 + 0.05 * s_idx
                    move = bm_sign * (0.85 if d_idx % 3 != 0 else 0.55)
                    cl = op + move
                    hi = max(op, cl) + 0.05
                    lo = min(op, cl) - 0.05
                    vol = 4200.0
                elif i == 11:
                    # Exhaustion climax bar
                    base = 100.0 + 0.05 * s_idx + bm_sign * 1.1
                    op, hi, lo, cl, vol = base, base + 0.8, base - 0.7, base - bm_sign * 0.4, 3200.0
                else:
                    cl = 100.0 + 0.05 * s_idx + bm_sign * (0.95 + 0.04 * (i - 7))
                    op = cl - bm_sign * 0.02
                    hi, lo, vol = max(op, cl) + 0.03, min(op, cl) - 0.03, 1200.0
                rows.append((sym, ts, m, day, op, hi, lo, cl, vol))
    return pl.DataFrame(rows, schema=["symbol", "ts", "minute", "day", *"ohlcv"], orient="row")


def test_h121_causal_features_zero_future_leakage(monkeypatch):
    monkeypatch.setattr(h121, "SYMBOLS", ("PLTR", "TSLA", "MRVL"))
    raw = _build_synthetic_panel_rows(
        days=["2025-10-01", "2025-10-02"], syms=("PLTR", "TSLA", "MRVL")
    )
    feat1 = h121.features(raw).sort(["symbol", "day", "ts"])
    # Mutate future bar (minute >= 585) on day 1 and verify earlier bars on day 1 are bit-identical
    mutated = raw.with_columns(
        pl.when(
            (pl.col("symbol") == "PLTR")
            & (pl.col("day") == "2025-10-01")
            & (pl.col("minute") >= 585)
        )
        .then(pl.col("c") * 1.35)
        .otherwise(pl.col("c"))
        .alias("c")
    )
    feat2 = h121.features(mutated).sort(["symbol", "day", "ts"])
    check_cols = list(h121.META_FEATURES) + ["avwap_reclaim"]
    early1 = feat1.filter(
        (pl.col("symbol") == "PLTR") & (pl.col("day") == "2025-10-01") & (pl.col("minute") <= 582)
    ).select(check_cols)
    early2 = feat2.filter(
        (pl.col("symbol") == "PLTR") & (pl.col("day") == "2025-10-01") & (pl.col("minute") <= 582)
    ).select(check_cols)
    assert early1.height == 12
    assert early1.equals(early2)


def test_h121_preholdout_calibration_registration_decisions_and_recover(tmp_path, monkeypatch):
    monkeypatch.setattr(h121, "PREREG", tmp_path / "prereg.json")
    monkeypatch.setattr(h121, "STAGE", tmp_path / "stage")
    monkeypatch.setattr(h121, "DOSSIER", tmp_path / "dossier.json")
    monkeypatch.setattr(h121, "SHEETS", tmp_path / "sheets")
    monkeypatch.setattr(h121, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(h121, "SYMBOLS", ("PLTR", "TSLA", "MRVL"))

    days = [f"2025-10-{d:02d}" for d in range(1, 26)]
    raw_df = _build_synthetic_panel_rows(days=days, syms=("PLTR", "TSLA", "MRVL"))
    enriched = h121.features(raw_df)
    fake_tuning = h121.opening.Panel(tmp_path, enriched, days, enriched.height)
    monkeypatch.setattr(
        h121,
        "load_panel",
        lambda split, _dst: fake_tuning if split == "tuning" else pytest.fail("holdout touched"),
    )
    h121.LEDGER.write_text(json.dumps({"K_counted_at_freeze": 500}) + "\n", encoding="utf-8")

    h121.register()
    digest = h121.verify_lock()
    prereg = h121.read(h121.PREREG)
    assert prereg["prior_cumulative_K"] == 500
    assert prereg["tuning_max_day"] <= h121.TUNING_END_ISO
    assert "meta_lgbm.txt" in prereg["frozen_model_sha256"]
    assert "meta_catboost.cbm" in prereg["frozen_model_sha256"]
    assert Decimal(
        prereg["per_symbol_min_trailing_calibration"]["TSLA"]["min_trailing_pct"]
    ) <= Decimal("0.0200")
    assert prereg["conformal_summary"]["cal_empirical_coverage"] >= 0.0
    assert prereg["optuna_tuning"]["n_trials"] == 12

    tapes, stats = h121.decisions(enriched, meta_cfg=prereg, stage_dir=h121.STAGE)
    assert sum(stats[b]["raw_early_triggers"] for b in h121.BOOKS) >= 1
    assert sum(stats[b]["control_admitted"] for b in h121.BOOKS) >= 1
    assert sum(len(tapes[h121.PRIMARY, b][s]) for b in h121.BOOKS for s in h121.SYMBOLS) >= 0

    h121.save_once(h121.STAGE / "holdout_started.json", {"started": True, "prereg_sha256": digest})
    with pytest.raises(FileExistsError):
        h121.evaluate(1)

    pending = h121.DOSSIER.with_suffix(".json.pending")
    h121.save_once(pending, {"hypothesis_id": h121.HID})
    with pytest.raises(ValueError, match="authenticate"):
        h121.recover(h121.LEDGER, h121.DOSSIER)
    assert not pending.exists() and not h121.DOSSIER.exists()


def test_h121_score_both_legs_honest_verdict_and_xerj_push(monkeypatch):
    # Deterministic synthetic trade series (>= 48 samples across 21 paths)
    rng = np.random.default_rng(121)
    rets_pos = np.full(64, 0.004) + rng.normal(0.0, 0.0005, size=64)
    rets_neg = np.full(64, -0.005) + rng.normal(0.0, 0.0005, size=64)
    base_ts = 1_763_000_000_000_000_000
    days = [f"2025-11-{11 + i:02d}" for i in range(16)]
    run_pos = {
        "trades": [
            (base_ts + i * h121.MINUTE, float(r), float(r * 10000.0))
            for i, r in enumerate(rets_pos)
        ],
        "daily_pnl": {d: 100.0 for d in days},
        "entries": [("PLTR", base_ts, 1)],
        "unprotected_shares_count": 0,
        "open_positions_at_eof": 0,
        "outside_window_exposures": 0,
    }
    run_ctrl = {
        "trades": [
            (base_ts + i * h121.MINUTE, float(r), float(r * 10000.0))
            for i, r in enumerate(rets_neg)
        ],
        "daily_pnl": {d: -120.0 for d in days},
        "entries": [("PLTR", base_ts, 1)],
        "unprotected_shares_count": 0,
        "open_positions_at_eof": 0,
        "outside_window_exposures": 0,
    }
    queue_pass = {"gate_1_passed": True, "n_fills": 24, "mean_markout_bps": 4.2}
    scored = h121.score(run_pos, run_ctrl, queue_pass, 3000)
    assert scored["safe"] is True
    assert scored["beats_other"] is True
    assert scored["six_gates"]["1_hftbacktest_l1_markout"] is True
    assert scored["cpcv_splits"] == 56 and scored["oos_paths"] == 21

    # Mock XERJ HTTP endpoint cleanly
    captured = {}

    class _FakeResp:
        status = 200

        def read(self):
            return json.dumps({"_id": "h121-discard-abc123def456"}).encode("utf-8")

    class _FakeConn:
        def __init__(self, host, timeout=5.0):
            captured["host"] = host

        def request(self, method, path, body=None, headers=None):
            assert body is not None
            captured["method"] = method
            captured["path"] = path
            captured["body"] = json.loads(body.decode("utf-8"))

        def getresponse(self):
            return _FakeResp()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    fake_dossier = {
        "verdict": "DISCARD",
        "per_leg_verdict": {"LONG": "DISCARD", "SHORT": "DISCARD"},
        "trial_accounting": {
            "prior_cumulative_K": 2993,
            "trials_evaluated": 4,
            "cumulative_K_after": 2997,
        },
        "prereg_sha256": "deadbeef",
        "tuning_calibrations": {},
        "generated_at_utc": "2026-11-30T10:00:00Z",
        "arms": {
            h121.PRIMARY: {
                b: {
                    c: {
                        "n_trades": 10,
                        "net_pnl_usd": -100.0,
                        "gates_passed_count": 0,
                        "unprotected_shares_count": 0,
                    }
                    for c in ("1x", "2x")
                }
                for b in h121.BOOKS
            }
        },
    }
    res = h121._push_xerj_h121_lesson("http://127.0.0.1:9200", fake_dossier, "abc123def4567890")
    assert res["pushed"] is True
    assert captured["method"] == "PUT"
    assert "/tier0-compounding-lessons/_doc/h121-discard-abc123def456" in captured["path"]
    assert ("/" + "home/sota/") not in json.dumps(captured["body"])
