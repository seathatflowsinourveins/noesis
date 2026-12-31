"""Tests for NautilusTrader v2 BacktestNode, COLLARED_LIMIT_OTO parity, breathing trail & H110."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_compounding_reflection import _resolve_optuna_storage_url  # noqa: E402
from scripts.run_h110_prewall_study import (  # noqa: E402
    DEFAULT_PREREG_PATH,
    EXPECTED_RISK_SHA256,
    load_preregistration,
    run_h110_study,
)
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    build_causal_multi_session_signals,
    populate_nautilus_parquet_catalog,
    run_empirical_backtest_from_catalog,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402

_NY_TZ = ZoneInfo("America/New_York")


def _build_prewall_bars_df() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    days = (
        datetime(2026, 10, 13, 9, 30, tzinfo=_NY_TZ),
        datetime(2026, 10, 14, 9, 30, tzinfo=_NY_TZ),
        datetime(2026, 10, 15, 9, 30, tzinfo=_NY_TZ),
    )
    for d_idx, day_open in enumerate(days):
        for minute in range(60):
            ts_utc = (day_open + timedelta(minutes=minute)).astimezone(UTC)
            t_ns = int(ts_utc.timestamp() * 1_000_000_000)
            for bm, base_px in (("SPY", 580.0), ("QQQ", 495.0), ("SOXX", 230.0)):
                px = base_px + d_idx * 1.2 + minute * 0.03
                rows.append(
                    {
                        "symbol": bm,
                        "t_ns": t_ns,
                        "o": px - 0.02,
                        "h": px + 0.05,
                        "l": px - 0.05,
                        "c": px,
                        "v": 50_000.0 + minute * 100.0,
                    }
                )
            base_nv = 130.0 + d_idx * 1.0
            if minute < 20:
                nv_px = base_nv + (minute % 3) * 0.03
                nv_vol = 20_000.0
            elif minute == 20:
                nv_px = base_nv + 0.70
                nv_vol = 190_000.0
            elif d_idx == 1:
                nv_px = base_nv + 0.70 - (minute - 20) * 0.14
                nv_vol = 35_000.0
            else:
                nv_px = base_nv + 0.70 + (minute - 20) * 0.10
                nv_vol = 30_000.0
            rows.append(
                {
                    "symbol": "NVDA",
                    "t_ns": t_ns,
                    "o": nv_px - 0.03,
                    "h": nv_px + 0.08,
                    "l": nv_px - 0.08,
                    "c": nv_px,
                    "v": nv_vol,
                }
            )
    return pl.DataFrame(rows).sort(["symbol", "t_ns"])


def test_backtest_node_catalog_streaming_and_fail_closed_prewall(tmp_path: Path) -> None:
    bars_df = _build_prewall_bars_df()
    cat_dir = tmp_path / "catalog"
    cat_meta = populate_nautilus_parquet_catalog(bars_df, cat_dir, clear_existing=True)
    signals, spy_bench, _ = build_causal_multi_session_signals(
        bars_df,
        traded_symbols=("NVDA",),
        benchmark_symbols=("SPY", "QQQ", "SOXX"),
        rvol_threshold=2.0,
    )

    ts_path = tmp_path / "tearsheets" / "node_tearsheet.html"
    node_rep = eng.run_nautilus_catalog_backtest_node(
        cat_dir,
        symbols=("NVDA",),
        benchmark_symbols=("SPY", "QQQ", "SOXX"),
        signals_by_symbol=signals,
        venue_profile="ALPACA_PAPER_1000",
        rth_entry_mode="COLLARED_LIMIT_OTO",
        emulate_oto_stop=True,
        r_lock_preset="breathing_compound",
        strategy_kwargs={"auto_reverse": False, "auto_reentry": False},
        tearsheet_output_path=ts_path,
        benchmark_returns=spy_bench,
    )
    assert "BacktestNode" in node_rep["engine"]
    assert node_rep["risk_engine_bypass"] is False
    assert node_rep["paper_only"] is True
    assert node_rep["live_execution_enabled"] is False
    assert node_rep["rth_entry_mode"] == "COLLARED_LIMIT_OTO"
    assert node_rep["r_lock_preset"] == "breathing_compound"
    assert node_rep["rth_limit_oto_entries"] >= 1
    assert node_rep["oto_emulated_stops"] >= 1
    assert node_rep["stops_attached_total"] >= 1
    assert node_rep["fills_total"] >= 2
    assert ts_path.is_file() and ts_path.stat().st_size > 50_000
    assert "nautilus" in ts_path.read_text(encoding="utf-8").lower()

    # Suite entrypoint with use_backtest_node=True also succeeds cleanly.
    suite_ts = tmp_path / "tearsheets" / "suite_node_tearsheet.html"
    suite_rep = run_empirical_backtest_from_catalog(
        cat_dir,
        catalog_meta=cat_meta,
        signals_by_symbol=signals,
        spy_benchmark_returns=spy_bench,
        tearsheet_paths=(suite_ts,),
        venue_profile="ALPACA_PAPER_1000",
        benchmark_symbols=("SPY", "QQQ", "SOXX"),
        use_backtest_node=True,
        rth_entry_mode="COLLARED_LIMIT_OTO",
        emulate_oto_stop=True,
        r_lock_preset="breathing_compound",
    )
    assert "BacktestNode" in suite_rep["engine"]
    assert suite_rep["rth_limit_oto_entries_total"] >= 1
    assert suite_ts.is_file() and suite_ts.stat().st_size > 50_000

    # Fail closed on post-wall end_time.
    post_wall_ns = int(datetime(2026, 10, 16, 14, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    with pytest.raises(disc.PreWallViolationError):
        eng.run_nautilus_catalog_backtest_node(
            cat_dir,
            symbols=("NVDA",),
            end_time=post_wall_ns,
        )


_BOTH_TIMES = ("ts_event", "ts_init")
_NS, _US, _MS = (pa.timestamp(unit, tz="UTC") for unit in ("ns", "us", "ms"))


@pytest.mark.parametrize(
    ("late_columns", "year", "stored_as", "int96", "folder"),
    [
        pytest.param(_BOTH_TIMES, 2026, (_NS, pa.int64()), False, "", id="integer"),
        pytest.param(("ts_event",), 2026, (_NS,), False, "", id="only-ts_event"),
        pytest.param(("ts_init",), 2026, (_NS,), False, "", id="only-ts_init"),
        pytest.param(_BOTH_TIMES, 2026, (_NS,), False, "", id="nanoseconds"),
        pytest.param(_BOTH_TIMES, 2026, (_US,), False, "", id="microseconds"),
        pytest.param(_BOTH_TIMES, 2026, (_MS,), False, "", id="milliseconds"),
        pytest.param(_BOTH_TIMES, 2600, (_US,), False, "", id="year-2600"),
        pytest.param(_BOTH_TIMES, 2600, (_US,), True, "", id="year-2600-int96"),
        # The library replays deeper folders too. "[1]" must not be taken for a pattern.
        pytest.param(_BOTH_TIMES, 2026, (_NS,), False, "copy[1]", id="one-folder-deeper"),
    ],
)
def test_catalog_backtest_refuses_one_bar_after_the_wall(
    tmp_path: Path,
    late_columns: tuple[str, ...],
    year: int,
    stored_as: tuple[pa.DataType, ...],
    int96: bool,
    folder: str,
) -> None:
    """One bar from 16 October 2026 on stops the run, whatever its folder and format."""
    bars_df = _build_prewall_bars_df().filter(pl.col("symbol") == "NVDA").tail(5)
    populate_nautilus_parquet_catalog(bars_df, tmp_path, clear_existing=True)
    rep = eng.run_nautilus_catalog_backtest_node(tmp_path, symbols=("NVDA",))
    assert rep["per_strategy"]["NVDA"]["bars_processed"] == 5  # 15 October is allowed

    path = next((tmp_path / "data" / "bars").rglob("*.parquet"))
    table = pq.read_table(path)
    for name in _BOTH_TIMES:
        times = table[name].cast(_US).to_pylist()
        if name in late_columns:
            times[-1] = datetime(year, 10, 16, tzinfo=UTC)
        column = pa.array(times, type=_US)
        for dtype in stored_as:
            column = column.cast(dtype)
        table = table.set_column(table.column_names.index(name), name, column)
    target = path.parents[1] / folder / path.parent.name / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, use_deprecated_int96_timestamps=int96)

    with pytest.raises(disc.PreWallViolationError):
        eng.run_nautilus_catalog_backtest_node(tmp_path, symbols=("NVDA",))


def test_collared_limit_oto_and_order_emulator_rth_parity() -> None:
    t0 = int(datetime(2026, 10, 14, 9, 35, tzinfo=_NY_TZ).timestamp() * 1_000_000_000)
    rows: list[dict[str, object]] = []
    px = 100.0
    for i in range(40):
        t_ns = t0 + i * disc.BAR_DURATION_NS
        step = 0.25 if i < 20 else -0.35
        o_px = px
        c_px = max(50.0, px + step)
        rows.append(
            {
                "symbol": "NVDA",
                "t_ns": t_ns,
                "o": o_px,
                "h": max(o_px, c_px) + 0.10,
                "l": min(o_px, c_px) - 0.10,
                "c": c_px,
                "v": 40_000.0,
            }
        )
        px = c_px
    df = pl.DataFrame(rows)
    sigs = {t0 + 2 * disc.BAR_DURATION_NS: 1}

    bt_mkt = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        venue_profile="ALPACA_PAPER_1000",
        rth_entry_mode="MARKET",
        auto_reverse=False,
        auto_reentry=False,
    )
    bt_oto = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        venue_profile="ALPACA_PAPER_1000",
        rth_entry_mode="COLLARED_LIMIT_OTO",
        emulate_oto_stop=False,
        auto_reverse=False,
        auto_reentry=False,
    )
    bt_emu = eng.run_nautilus_signal_backtest(
        df,
        sigs,
        venue_profile="ALPACA_PAPER_1000",
        rth_entry_mode="COLLARED_LIMIT_OTO",
        emulate_oto_stop=True,
        auto_reverse=False,
        auto_reentry=False,
    )
    assert bt_mkt.rth_market_entries >= 1 and bt_mkt.rth_limit_oto_entries == 0
    assert bt_oto.rth_limit_oto_entries >= 1 and bt_oto.rth_market_entries == 0
    assert bt_oto.stops_attached >= 1 and bt_oto.oto_emulated_stops == 0
    assert bt_emu.rth_limit_oto_entries >= 1 and bt_emu.oto_emulated_stops >= 1
    assert bt_emu.stops_attached >= 1


def test_breathing_r_lock_tiers_and_risk_cap_invariant() -> None:
    prof = eng.SESSION_PROTECTION_24X5["RTH"]
    entry = Decimal("100.00")
    init_stop = rk.compute_capped_stop_price(entry, "LONG")

    # At +0.35R (+0.70% above $100), default_tight already locks BE+fee (tier=1, stop > entry),
    # while breathing_compound stays in tier=0 (giving noise breathing room strictly inside <= 2%).
    tight_early, tier_t0, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        favorable_extreme=Decimal("100.70"),
        side="LONG",
        profile=prof,
        current_stop=init_stop,
        initial_stop=init_stop,
        r_lock_tiers=eng.DEFAULT_R_LOCK_TIERS,
        enable_half_r_micro_lock=True,
        min_trail_floor_mult=Decimal("1.0"),
    )
    breath_early, tier_b0, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        favorable_extreme=Decimal("100.70"),
        side="LONG",
        profile=prof,
        current_stop=init_stop,
        initial_stop=init_stop,
        r_lock_tiers=eng.BREATHING_R_LOCK_TIERS,
        enable_half_r_micro_lock=False,
        min_trail_floor_mult=Decimal("1.5"),
    )
    assert tier_t0 == 1 and tight_early > entry
    assert tier_b0 == 0 and breath_early == init_stop
    assert (entry - breath_early) / entry <= rk.MAX_STOP_LOSS_PCT

    # Monotonic tier progression on breathing_compound: BE (1) -> +1.5R (2) -> +3R (3) -> +5R (4).
    b_t1, t1, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        favorable_extreme=Decimal("102.00"),
        side="LONG",
        profile=prof,
        current_stop=breath_early,
        initial_stop=init_stop,
        r_lock_tiers=eng.BREATHING_R_LOCK_TIERS,
        enable_half_r_micro_lock=False,
        min_trail_floor_mult=Decimal("1.5"),
    )
    b_t2, t2, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        favorable_extreme=Decimal("104.00"),
        side="LONG",
        profile=prof,
        current_stop=b_t1,
        initial_stop=init_stop,
        r_lock_tiers=eng.BREATHING_R_LOCK_TIERS,
        enable_half_r_micro_lock=False,
        min_trail_floor_mult=Decimal("1.5"),
    )
    b_t3, t3, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        favorable_extreme=Decimal("107.00"),
        side="LONG",
        profile=prof,
        current_stop=b_t2,
        initial_stop=init_stop,
        r_lock_tiers=eng.BREATHING_R_LOCK_TIERS,
        enable_half_r_micro_lock=False,
        min_trail_floor_mult=Decimal("1.5"),
    )
    b_t4, t4, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        favorable_extreme=Decimal("111.00"),
        side="LONG",
        profile=prof,
        current_stop=b_t3,
        initial_stop=init_stop,
        r_lock_tiers=eng.BREATHING_R_LOCK_TIERS,
        enable_half_r_micro_lock=False,
        min_trail_floor_mult=Decimal("1.5"),
    )
    assert (t1, t2, t3, t4) == (1, 2, 3, 4)
    assert entry < b_t1 < b_t2 < b_t3 < b_t4


@pytest.mark.parametrize(
    ("side", "fills", "stop"),
    [
        ("SHORT", ((1, "90.34"), (2, "90.33")), "92.13"),  # was refused
        ("LONG", ((11, "0.93"), (38, "0.94")), "0.9191"),
        ("LONG", ((107, "1.37"), (330, "1.38")), "1.36"),
        ("LONG", ((815, "24.01"), (17, "24.02")), "23.54"),
    ],
)
def test_every_average_price_gets_a_stop_inside_the_cap(
    side: rk.Side, fills: tuple[tuple[int, str], ...], stop: str
) -> None:
    average = sum((n * Decimal(px) for n, px in fills), Decimal()) / sum(n for n, _ in fills)
    _, price = eng._hard_stop(average, side, eng.SESSION_PROTECTION_24X5["RTH"])
    assert price == Decimal(stop)
    # Fractions do not round.
    assert abs(Fraction(price) / Fraction(average) - 1) <= Fraction(rk.MAX_STOP_LOSS_PCT)


def test_a_position_opened_in_two_parts_gets_a_stop(tmp_path: Path) -> None:
    """A short sale fills 1 share at 90.34 and 2 at 90.33, because its bar has only 4 shares."""
    t0 = int(datetime(2026, 9, 30, 9, 45, tzinfo=_NY_TZ).timestamp()) * 1_000_000_000
    frame = pl.DataFrame(
        {"symbol": "NVDA", "t_ns": [t0 + i * disc.BAR_DURATION_NS for i in range(6)]}
        | {column: [90.34] * 6 for column in "ohlc"}
        | {"v": [5e5, 5e5, 4.0, 5e5, 5e5, 5e5]}
    )
    populate_nautilus_parquet_catalog(frame, tmp_path)
    rep = eng.run_nautilus_catalog_backtest_node(
        tmp_path,
        signals_by_symbol={"NVDA": {t0 + 2 * disc.BAR_DURATION_NS: -1}},
        strategy_kwargs={"fixed_qty": 3},
        rth_entry_mode="MARKET",
    )
    assert (rep["open_positions_at_eof"], rep["unprotected_shares_count"]) == (1, 0)


def test_hftbacktest_multi_order_risk_adverse_and_prob_queue_sensitivity() -> None:
    t0 = int(datetime(2026, 10, 14, 9, 30, tzinfo=_NY_TZ).timestamp() * 1_000_000_000)
    qdf = pl.DataFrame(
        {
            "t_ns": [t0 + i * 1_000_000_000 for i in range(60)],
            "bp": [100.00 + (0.03 if i > 30 else 0.0) for i in range(60)],
            "bs": [300.0] * 60,
            "ap": [100.02 + (0.03 if i > 30 else 0.0) for i in range(60)],
            "as": [300.0] * 60,
        }
    )
    tdf = pl.DataFrame(
        {
            "t_ns": [t0 + i * 2_000_000_000 + 500_000_000 for i in range(25)],
            "p": [100.00 if i % 2 == 0 else 100.02 for i in range(25)],
            "s": [500.0] * 25,
        }
    )
    rep_buy = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=qdf,
        trades_df=tdf,
        symbol="NVDA",
        side="BUY",
        include_prob_queue_sensitivity=True,
    )
    assert rep_buy["queue_model"] == "RiskAdverseQueueModel"
    assert rep_buy["orders_evaluated"] >= 5
    assert rep_buy["passive_orders_submitted"] >= 5
    assert rep_buy["passive_fills"] >= 1
    assert "prob_queue_sensitivity" in rep_buy
    assert "PowerProbQueueModel" in rep_buy["prob_queue_sensitivity"]["queue_model"]
    assert rep_buy["prob_queue_sensitivity"]["orders_evaluated"] == rep_buy["orders_evaluated"]

    slices = [("NVDA", qdf, tdf), ("AMD", qdf, tdf)]
    rep_slices = res.evaluate_hftbacktest_multi_order_markout(
        slices=slices,
        side="SELL",
        include_prob_queue_sensitivity=True,
    )
    assert rep_slices["orders_evaluated"] == 2
    assert rep_slices["side"] == "SELL"


def test_offline_reflection_atomic_summary_ignores_precreated_tmp_symlink(tmp_path: Path) -> None:
    from scripts import run_compounding_reflection as rcr

    destination = tmp_path / "offline" / "compounding_self_reflection_manifest.json"
    destination.parent.mkdir()
    shared = tmp_path / "manifests" / "paper_farm_live_performance_manifest.json"
    shared.parent.mkdir()
    shared.write_bytes(b"unchanged")
    destination.with_suffix(".tmp").symlink_to(shared)
    rcr._write_json_atomic(destination, {"fresh": True})
    assert shared.read_bytes() == b"unchanged"
    assert not destination.is_symlink()


@pytest.mark.parametrize("target", ["optuna_db", "inspect_log_dir", "manifest_dir"])
def test_offline_reflection_refuses_shared_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    from scripts import run_compounding_reflection as rcr

    state = tmp_path / "state"
    monkeypatch.setenv("TIER0_STATE_ROOT", str(state))
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(
        rcr, "_build_offline_prewall_dataset", lambda: pytest.fail("shared state admitted")
    )
    kwargs: dict[str, Any] = {target: state / "artifact"}
    with pytest.raises(ValueError, match="shared state"):
        rcr.run_compounding_reflection(offline=True, **kwargs)
    assert not state.exists()


def test_lake_reflection_lock_refuses_second_run_and_releases_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr

    def concurrent(_lake: Path, **_kwargs: object) -> None:
        with monkeypatch.context() as inner:
            inner.setattr(
                rcr,
                "_load_lake_prewall_dataset",
                lambda *_a, **_kw: pytest.fail("second run admitted"),
            )
            with pytest.raises(RuntimeError, match="lake reflection already running"):
                rcr.run_compounding_reflection(manifest_dir=tmp_path)

    monkeypatch.setattr(rcr, "_load_lake_prewall_dataset", concurrent)
    with pytest.raises(ValueError, match="ledger accounting"):
        rcr.run_compounding_reflection(manifest_dir=tmp_path, write_ledger=False)
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="lake dataset"):
            rcr.run_compounding_reflection(manifest_dir=tmp_path)


def test_reflection_blank_ledger_lines_and_size_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from scripts import run_compounding_reflection as rcr

    ledger = tmp_path / "history"
    ledger.write_bytes(b'\n{"K_counted_at_freeze":1764}\n  \n')
    assert rcr._read_reflection_trial_count(ledger) == 1764
    original = ledger.stat()

    def changed(path: Path, *, floor_k: int) -> int:
        with path.open("ab") as stream:
            stream.write(b"\n")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        return 1764

    monkeypatch.setattr(rcr, "read_trial_ledger_cumulative_k", changed)
    with pytest.raises(ValueError, match="ledger changed"):
        rcr._read_reflection_trial_count(ledger)


def test_compounding_reflection_unified_optuna_storage_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    ledger = tmp_path / "manifests" / rcr.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.parent.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            rcr,
            "_load_lake_prewall_dataset",
            lambda *_a, **_kw: pytest.fail("invalid ledger admitted"),
        )
        for broken in (
            "{",
            "[]",
            "{}",
            '\ufeff{"cumulative_K_after":2000}',
            '{"counted_in_K":true,"trials_evaluated":-1}',
        ):
            ledger.write_text('{"K_counted_at_freeze":1764}\n' + broken + "\n", encoding="utf-8")
            with pytest.raises(ValueError, match="ledger.*line 2"):
                rcr.run_compounding_reflection()
        ledger.write_bytes(b"")
        with pytest.raises(ValueError, match="Empty trial ledger"):
            rcr.run_compounding_reflection()
        ledger.unlink()
        ledger.mkdir()
        with pytest.raises(OSError):
            rcr.run_compounding_reflection()

    env_url = f"sqlite:///{(tmp_path / 'env_optuna.db').as_posix()}"
    monkeypatch.setenv("TIER0_OPTUNA_STORAGE_URL", env_url)
    url, path_s = _resolve_optuna_storage_url(tmp_path, custom_manifest_dir=False)
    assert url == env_url and path_s == env_url

    # Custom manifest dir (CI tests) must stay isolated inside manifest_dir/state/optuna.db
    iso_url, iso_path = _resolve_optuna_storage_url(tmp_path, custom_manifest_dir=True)
    assert iso_url.endswith("/state/optuna.db")
    assert Path(iso_path).parent == tmp_path / "state"

    # Without env URL, default non-custom resolves to TIER0_STATE_ROOT/mlflow/optuna.db
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE_URL", raising=False)
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE", raising=False)
    state_root = tmp_path / "state_root"
    monkeypatch.setenv("TIER0_STATE_ROOT", str(state_root))
    def_url, def_path = _resolve_optuna_storage_url(tmp_path, custom_manifest_dir=False)
    assert def_url.endswith("/mlflow/optuna.db")
    assert Path(def_path) == state_root / "mlflow" / "optuna.db"


def test_h110_preregistration_fail_closed_and_dry_run_dossier(tmp_path: Path) -> None:
    doc, sha = load_preregistration(DEFAULT_PREREG_PATH)
    assert len(sha) == 64
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert len(doc["candidate_arms"]) == 12

    # Post-wall preregistration MUST fail closed.
    bad_prereg = tmp_path / "bad_prereg.json"
    bad_doc = dict(doc)
    bad_doc["prewall_cutoff_iso"] = "2026-10-16"
    bad_prereg.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(disc.PreWallViolationError):
        load_preregistration(bad_prereg)

    # Dry-run study writes dossier atomically and NEVER appends to trial ledger.
    out_dossier = tmp_path / "h110_dossier.json"
    ledger = tmp_path / "ledger.jsonl"
    dossier = run_h110_study(
        prereg_path=DEFAULT_PREREG_PATH,
        output_path=out_dossier,
        ledger_path=ledger,
        enable_mlflow=False,
        write_ledger=True,  # must still be ignored under dry_run=True!
        dry_run=True,
    )
    assert out_dossier.is_file()
    assert not ledger.exists()
    assert dossier["paper_only"] is True
    assert dossier["live_execution_enabled"] is False
    assert dossier["risk_kernel_sha256"] == EXPECTED_RISK_SHA256
    assert dossier["trial_accounting"]["ledger_appended"] is False
    assert set(dossier["holdout_six_gate"].keys()) == {"LONG", "SHORT", "COMBINED"}
    assert set(dossier["l1_prob_queue_sensitivity"].keys()) == {"LONG", "SHORT", "COMBINED"}
    assert dossier["verdict"]["overall_verdict"] in ("PROMOTE", "DISCARD")
