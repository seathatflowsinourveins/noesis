"""Tests for Track 3A §2A.2 FIT-only Table-2 playback-event Parquet exporter."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_persymbol_mtf_playback_manifest as pb_builder  # noqa: E402

from tier0_sota import discovery as disc  # noqa: E402

NY_TZ = ZoneInfo("America/New_York")
LAKE_REL = Path("prewall-lake") / "alpaca-sip" / "raw" / "bars-1min"


def _et_ns(day_iso: str, hour: int, minute: int, *, extra_ns: int = 0) -> int:
    dt = datetime.fromisoformat(f"{day_iso}T{hour:02d}:{minute:02d}:00").replace(tzinfo=NY_TZ)
    return int(dt.timestamp()) * 1_000_000_000 + extra_ns


def _make_ignition_and_climax_day(
    symbol: str,
    day_iso: str,
    *,
    base_price: float = 100.0,
    vol_scale: float = 10.0,
    include_1959_et_bar: bool = False,
    last_bar_extra_ns: int = 0,
    hit_2r_only_on_1959: bool = False,
) -> pl.DataFrame:
    """Synthetic 1m bars producing deterministic PRE_MARKET ignition and RTH climax reversal."""
    rows: list[dict[str, Any]] = []

    # Pre-market 08:00..09:29 ET (90 bars)
    pm_start = _et_ns(day_iso, 8, 0)
    for idx in range(90):
        t_ns = pm_start + idx * disc.BAR_DURATION_NS
        if idx == 45:
            o = base_price * 1.016
            h = base_price * 1.023
            low = base_price * 1.0155
            c = base_price * 1.0225
            v = 25000.0 * vol_scale
        elif 46 <= idx < 65:
            if hit_2r_only_on_1959:
                # Hold safely above stop (1.0225 * 0.985 = 1.00716) and below +2R (1.05318)
                px = base_price * (1.0225 + (idx - 45) * 0.0005)
                o, h, low, c, v = px, px + 0.10, px - 0.05, px + 0.04, 4000.0 * vol_scale
            else:
                px = base_price * (1.0225 + (idx - 45) * 0.0025)
                o, h, low, c, v = px, px + 0.30, px - 0.05, px + 0.24, 6000.0 * vol_scale
        elif hit_2r_only_on_1959 and idx >= 65:
            px = base_price * 1.032
            o, h, low, c, v = px, px + 0.05, px - 0.05, px + 0.01, 1500.0 * vol_scale
        else:
            px = base_price + idx * 0.01
            o, h, low, c, v = px, px + 0.10, px - 0.08, px + 0.02, 1200.0 * vol_scale
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "o": float(o),
                "h": float(h),
                "l": float(low),
                "c": float(c),
                "v": float(v),
            }
        )

    # RTH 09:30..11:29 ET (120 bars)
    rth_start = _et_ns(day_iso, 9, 30)
    for idx in range(120):
        t_ns = rth_start + idx * disc.BAR_DURATION_NS
        if not hit_2r_only_on_1959 and idx == 45:
            o = base_price * 1.120
            h = base_price * 1.144
            low = base_price * 1.118
            c = base_price * 1.131
            v = 80000.0 * vol_scale
        elif not hit_2r_only_on_1959 and idx == 46:
            o = base_price * 1.1305
            h = base_price * 1.1310
            low = base_price * 1.1110
            c = base_price * 1.1120
            v = 15000.0 * vol_scale
        elif hit_2r_only_on_1959:
            px = base_price * 1.032 + idx * 0.002
            o, h, low, c, v = px, px + 0.05, px - 0.05, px + 0.01, 2000.0 * vol_scale
        else:
            px = base_price * 1.078 + idx * 0.04
            o, h, low, c, v = px, px + 0.15, px - 0.06, px + 0.06, 2500.0 * vol_scale
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "o": float(o),
                "h": float(h),
                "l": float(low),
                "c": float(c),
                "v": float(v),
            }
        )

    if include_1959_et_bar:
        t_1959 = _et_ns(day_iso, 19, 59, extra_ns=last_bar_extra_ns)
        px = base_price * (1.060 if hit_2r_only_on_1959 else 1.080)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_1959,
                "o": float(px),
                "h": float(px + base_price * 0.01),
                "l": float(px - 0.05),
                "c": float(px + 0.10),
                "v": float(3000.0 * vol_scale),
            }
        )
    return pl.DataFrame(rows)


def _make_closed_session_reversal_day(symbol: str, day_iso: str) -> pl.DataFrame:
    """Climax at 19:59 ET (AFTER_HOURS), brk_idx at 20:00 ET (CLOSED), follow-through at 20:01."""
    rows: list[dict[str, Any]] = []
    # Quiet AH warmup 19:30..19:58 ET (29 bars) around $100
    ah_start = _et_ns(day_iso, 19, 30)
    for idx in range(29):
        t_ns = ah_start + idx * disc.BAR_DURATION_NS
        px = 100.0 + idx * 0.02
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "o": px,
                "h": px + 0.08,
                "l": px - 0.08,
                "c": px + 0.01,
                "v": 1000.0,
            }
        )
    # 19:59 ET (AFTER_HOURS, close_m=1200): bullish climax (> 40% upper wick, > 2R above VWAP)
    rows.append(
        {
            "symbol": symbol,
            "t_ns": _et_ns(day_iso, 19, 59),
            "o": 104.0,
            "h": 110.0,
            "l": 103.8,
            "c": 105.0,
            "v": 25000.0,
        }
    )
    # 20:00 ET (CLOSED, close_m=1201): confirmation breakdown bar brk_idx (ck < ok, ci, li)
    rows.append(
        {
            "symbol": symbol,
            "t_ns": _et_ns(day_iso, 20, 0),
            "o": 104.5,
            "h": 104.6,
            "l": 102.0,
            "c": 102.5,
            "v": 6000.0,
        }
    )
    # 20:01 ET (CLOSED, close_m=1202): forward bar drops > 1R (stop_frac=0.02 -> <= 100.45)
    rows.append(
        {
            "symbol": symbol,
            "t_ns": _et_ns(day_iso, 20, 1),
            "o": 102.4,
            "h": 102.5,
            "l": 99.5,
            "c": 100.0,
            "v": 5000.0,
        }
    )
    return pl.DataFrame(rows)


def _write_lake_partition(
    bars_root: Path, day_iso: str, frame: pl.DataFrame, chunk_name: str = "chunk-000.parquet"
) -> Path:
    day_dir = bars_root / day_iso
    day_dir.mkdir(parents=True, exist_ok=True)
    out = day_dir / chunk_name
    frame.sort(["symbol", "t_ns"]).write_parquet(out, statistics=True)
    return out


def test_default_return_dict_parity_and_policy_refusals() -> None:
    df = pl.concat(
        [
            _make_ignition_and_climax_day("NVDA", "2026-09-30", base_price=130.0),
            _make_ignition_and_climax_day("NVDA", "2026-10-01", base_price=135.0),
        ]
    )
    default_res = disc.evaluate_symbol_mtf_volume_playback(
        df, symbol="NVDA", prewall_cutoff_date="2026-10-01"
    )
    assert "events" not in default_res

    with_events = disc.evaluate_symbol_mtf_volume_playback(
        df, symbol="NVDA", prewall_cutoff_date="2026-10-01", return_events=True
    )
    assert "events" in with_events
    stripped = {k: v for k, v in with_events.items() if k != "events"}
    assert stripped == default_res

    events = with_events["events"]
    ign_events = [e for e in events if e["event_kind"] == "IGNITION"]
    rev_events = [e for e in events if e["event_kind"] == "REVERSAL"]
    assert len(ign_events) == default_res["n_ignition_events"] and len(ign_events) > 0
    assert len(rev_events) == default_res["n_reconcile_events"] and len(rev_events) > 0

    close = dict(df.select(pl.col("t_ns") + disc.BAR_DURATION_NS, "c").iter_rows())
    for ev in events:
        assert ev["entry_price"] == close[ev["signal_bar_close_ns"]]
        expected_id = hashlib.sha256(
            f"{ev['symbol']}:{ev['event_kind']}:{ev['direction']}:{ev['signal_bar_close_ns']}".encode()
        ).hexdigest()
        assert ev["event_id"] == expected_id
        assert ev["label_truncated_at_wall"] is False
        assert ev["signal_bar_close_ns"] < ev["label_end_ns"] <= disc.FIT_END_CLOSE_UTC_NS

    for ev in ign_events:
        expected_stop = 0.015 if ev["session"] == "PRE_MARKET" else 0.020
        assert ev["stop_frac"] == pytest.approx(expected_stop)
        assert ev["hit_1r"] is (ev["mfe_r"] >= 1.0)
        assert ev["hit_2r"] is (ev["mfe_r"] >= 2.0)
        assert isinstance(ev["survived"], bool)
        assert isinstance(ev["mfe_r"], float)
        assert ev["reversal_hit"] is None

    for ev in rev_events:
        assert ev["hit_1r"] is None
        assert ev["hit_2r"] is None
        assert ev["survived"] is None
        assert ev["mfe_r"] is None
        assert isinstance(ev["reversal_hit"], bool)

    # Observational and post-wall / holdout policy overrides must fail closed when exporting events.
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(
            df, symbol="NVDA", return_events=True, observational_only=True
        )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(
            df,
            symbol="NVDA",
            return_events=True,
            fail_closed_postwall=False,
            observational_only=True,
        )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(
            df, symbol="NVDA", return_events=True, fit_end_date="2026-10-02"
        )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(
            df, symbol="NVDA", prewall_cutoff_date="2026-10-16", return_events=True
        )


def test_oct1_1959_et_open_included_and_plus_1ns_rejected() -> None:
    expected_fit_close_ns = _et_ns("2026-10-01", 20, 0)
    assert expected_fit_close_ns == disc.FIT_END_CLOSE_UTC_NS

    prior_day = _make_ignition_and_climax_day("NVDA", "2026-09-30", base_price=99.0)
    # Exact boundary: 19:59 ET open -> 20:00 NY close == FIT_END_CLOSE_UTC_NS (right-inclusive).
    df_exact = pl.concat(
        [
            prior_day,
            _make_ignition_and_climax_day(
                "NVDA",
                "2026-10-01",
                base_price=100.0,
                include_1959_et_bar=True,
                last_bar_extra_ns=0,
                hit_2r_only_on_1959=True,
            ),
        ]
    )
    res = disc.evaluate_symbol_mtf_volume_playback(
        df_exact, symbol="NVDA", prewall_cutoff_date="2026-10-01", return_events=True
    )
    ign_oct1 = [
        e
        for e in res["events"]
        if e["event_kind"] == "IGNITION" and e["trade_date"] == date(2026, 10, 1)
    ]
    assert len(ign_oct1) >= 1
    assert ign_oct1[0]["label_end_ns"] == expected_fit_close_ns
    assert ign_oct1[0]["hit_2r"] is True
    assert ign_oct1[0]["label_truncated_at_wall"] is False

    # +1ns beyond 2026-10-01 20:00 NY close must fail closed.
    df_plus_1ns = pl.concat(
        [
            prior_day,
            _make_ignition_and_climax_day(
                "NVDA",
                "2026-10-01",
                base_price=100.0,
                include_1959_et_bar=True,
                last_bar_extra_ns=1,
                hit_2r_only_on_1959=True,
            ),
        ]
    )
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_symbol_mtf_volume_playback(
            df_plus_1ns, symbol="NVDA", prewall_cutoff_date="2026-10-01", return_events=True
        )


def test_fit_partition_trap_never_enumerates_or_opens_oct2_or_postwall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "sota-data"
    bars_root = data_root / LAKE_REL
    _write_lake_partition(
        bars_root, "2026-09-30", _make_ignition_and_climax_day("NVDA", "2026-09-30")
    )
    _write_lake_partition(
        bars_root,
        "2026-10-01",
        _make_ignition_and_climax_day("NVDA", "2026-10-01", include_1959_et_bar=True),
    )
    # Fake HOLDOUT (2026-10-02) and POST-WALL (2026-10-16) partitions that must NEVER be touched.
    for forbidden_day in ("2026-10-02", "2026-10-16"):
        bad_dir = bars_root / forbidden_day
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "chunk-000.parquet").write_bytes(b"NOT_EVEN_VALID_PARQUET")

    forbidden_tokens = ("2026-10-02", "2026-10-16")

    def _assert_not_forbidden(obj: Any) -> None:
        text = str(obj)
        for tok in forbidden_tokens:
            if tok in text:
                raise AssertionError(f"Forbidden partition {tok} touched via {text}")

    real_scandir = os.scandir
    real_glob = Path.glob
    real_read_metadata = pq.read_metadata
    real_scan_parquet = pl.scan_parquet

    def _trapped_scandir(path: Any = ".") -> Any:
        _assert_not_forbidden(path)
        return real_scandir(path)

    def _trapped_glob(self: Path, pattern: str, *args: Any, **kwargs: Any) -> Any:
        _assert_not_forbidden(self)
        return real_glob(self, pattern, *args, **kwargs)

    def _trapped_read_metadata(where: Any, *args: Any, **kwargs: Any) -> Any:
        _assert_not_forbidden(where)
        return real_read_metadata(where, *args, **kwargs)

    def _trapped_scan_parquet(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (list, tuple)):
            for item in source:
                _assert_not_forbidden(item)
        else:
            _assert_not_forbidden(source)
        return real_scan_parquet(source, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", _trapped_scandir)
    monkeypatch.setattr(Path, "glob", _trapped_glob)
    monkeypatch.setattr(pq, "read_metadata", _trapped_read_metadata)
    monkeypatch.setattr(pl, "scan_parquet", _trapped_scan_parquet)

    out_pq = data_root / "studies" / "track3a" / "table2_fit_events.parquet"
    res = pb_builder.export_table2_playback_events(
        events_parquet=out_pq,
        mode="lake",
        data_root=data_root,
    )
    assert res.row_count > 0
    df_out = pl.read_parquet(out_pq)
    assert max(df_out["trade_date"].to_list()) <= date(2026, 10, 1)

    # HOLDOUT and post-wall cutoffs must be refused by default.
    for refused_cutoff in ("2026-10-02", "2026-10-15", "2026-10-16"):
        with pytest.raises(disc.PreWallViolationError):
            pb_builder.export_table2_playback_events(
                events_parquet=out_pq,
                mode="lake",
                data_root=data_root,
                cutoff_date=refused_cutoff,
            )


def test_reversal_keyed_to_brk_idx_preserves_closed_session_and_null_ignition_flags() -> None:
    df = _make_closed_session_reversal_day("NVDA", "2026-09-30")
    res = disc.evaluate_symbol_mtf_volume_playback(
        df, symbol="NVDA", prewall_cutoff_date="2026-10-01", return_events=True
    )
    rev_events = [e for e in res["events"] if e["event_kind"] == "REVERSAL"]
    assert len(rev_events) == 1
    ev = rev_events[0]

    brk_close_ns = _et_ns("2026-09-30", 20, 0) + disc.BAR_DURATION_NS
    climax_close_ns = _et_ns("2026-09-30", 19, 59) + disc.BAR_DURATION_NS
    assert ev["signal_bar_close_ns"] == brk_close_ns
    assert ev["signal_bar_close_ns"] != climax_close_ns
    assert ev["session"] == "CLOSED"
    assert ev["direction"] == "SHORT"
    assert ev["entry_price"] == pytest.approx(102.5)
    assert ev["stop_frac"] == pytest.approx(0.020)
    assert ev["hit_1r"] is None
    assert ev["hit_2r"] is None
    assert ev["survived"] is None
    assert ev["mfe_r"] is None
    assert ev["reversal_hit"] is True
    assert ev["event_id"] == disc.compute_playback_event_id(
        "NVDA", "REVERSAL", "SHORT", brk_close_ns
    )


def test_retained_nulls_pit_liquidity_cohorts_sidecar_and_wall_truncation(tmp_path: Path) -> None:
    data_root = tmp_path / "sota-data"
    bars_root = data_root / LAKE_REL

    # NVDA has 2 FIT sessions (day 0 -> null natr_pit, day 1 -> causal natr_pit >= 0.001).
    # AMD/AAPL/MSFT/BMMX test the $10M/$50M/$200M liquidity cohort thresholds + missing symbol null.
    day0_frames = [
        _make_ignition_and_climax_day("NVDA", "2026-09-30", base_price=130.0),
        _make_ignition_and_climax_day("AMD", "2026-09-30", base_price=150.0),
        _make_ignition_and_climax_day("AAPL", "2026-09-30", base_price=220.0),
        _make_ignition_and_climax_day("MSFT", "2026-09-30", base_price=415.0),
        _make_ignition_and_climax_day("BMMX", "2026-09-30", base_price=18.0),
    ]
    day1_frames = [
        _make_ignition_and_climax_day("NVDA", "2026-10-01", base_price=132.0),
        _make_ignition_and_climax_day("AMD", "2026-10-01", base_price=152.0),
        _make_ignition_and_climax_day("AAPL", "2026-10-01", base_price=222.0),
        _make_ignition_and_climax_day("MSFT", "2026-10-01", base_price=418.0),
        _make_ignition_and_climax_day("BMMX", "2026-10-01", base_price=18.5),
    ]
    _write_lake_partition(bars_root, "2026-09-30", pl.concat(day0_frames))
    _write_lake_partition(bars_root, "2026-10-01", pl.concat(day1_frames))

    # PIT liquidity table:
    # - NVDA available ONLY on 2026-10-01 00:00 ET (so 2026-09-30 NVDA events MUST stay null!)
    # - AMD = $250M (>= $200M -> GE_200M)
    # - AAPL = $75M ($50M..<$200M -> 50M_200M)
    # - MSFT = $20M ($10M..<$50M -> 10M_50M)
    # - BMMX = $4M (< $10M -> LT_10M) on day 1 only (day 0 null!)
    pit_liq_path = data_root / "studies" / "pit_liquidity_input.parquet"
    pit_liq_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "symbol": ["NVDA", "AMD", "AAPL", "MSFT", "BMMX"],
            "feature_available_ns": [
                _et_ns("2026-10-01", 0, 0),
                _et_ns("2026-09-30", 0, 0),
                _et_ns("2026-09-30", 0, 0),
                _et_ns("2026-09-30", 0, 0),
                _et_ns("2026-10-01", 0, 0),
            ],
            "dvol_20d_pit": [
                300_000_000.0,
                250_000_000.0,
                75_000_000.0,
                20_000_000.0,
                4_000_000.0,
            ],
            "dvol_definition": [
                "pit_20d_dvol_usd",
                "pit_20d_dvol_usd",
                "pit_20d_dvol_usd",
                "pit_20d_dvol_usd",
                "pit_20d_dvol_usd",
            ],
        }
    ).write_parquet(pit_liq_path)

    out_pq = data_root / "studies" / "track3a" / "events.parquet"
    res = pb_builder.export_table2_playback_events(
        events_parquet=out_pq,
        mode="lake",
        data_root=data_root,
        pit_liquidity_path=pit_liq_path,
    )

    # Parquet-only: zero CSV files written, single Parquet file + sidecar JSON only.
    written_files = sorted(p.name for p in out_pq.parent.iterdir())
    assert written_files == [".events.parquet.lock", "events.meta.json", "events.parquet"]
    assert not list(out_pq.parent.glob("*.csv"))
    assert not (data_root / "manifests").exists()

    df = pl.read_parquet(out_pq)
    assert tuple(df.columns) == pb_builder.TABLE2_EVENTS_COLUMNS
    assert df.schema["label_truncated_at_wall"] == pl.Boolean
    assert df["label_truncated_at_wall"].null_count() == 0
    assert df["label_truncated_at_wall"].to_list() == [False] * df.height
    assert df.schema["natr_pit"] == pl.Float64
    assert df.schema["dvol_20d_pit"] == pl.Float64

    # Day 0 rows have null natr_pit and are RETAINED; day 1 rows have causal natr_pit >= 0.001.
    day0_rows = df.filter(pl.col("trade_date") == date(2026, 9, 30))
    day1_rows = df.filter(pl.col("trade_date") == date(2026, 10, 1))
    assert day0_rows.height > 0 and day0_rows["natr_pit"].null_count() == day0_rows.height
    assert day1_rows.height > 0 and day1_rows["natr_pit"].null_count() == 0
    assert all(v >= 0.001 for v in day1_rows["natr_pit"].to_list())

    # Strict causality: NVDA & BMMX on 2026-09-30 stay null (feature_available_ns is Oct 1).
    nvda_d0 = day0_rows.filter(pl.col("symbol") == "NVDA")
    nvda_d1 = day1_rows.filter(pl.col("symbol") == "NVDA")
    assert nvda_d0.height > 0 and nvda_d0["dvol_20d_pit"].null_count() == nvda_d0.height
    assert set(nvda_d0["liq_cohort"].to_list()) == {"UNKNOWN"}
    assert nvda_d1.height > 0 and set(nvda_d1["liq_cohort"].to_list()) == {"GE_200M"}

    # Cohort threshold verification ($10M/$50M/$200M).
    cohorts_by_sym = {
        sym: set(day1_rows.filter(pl.col("symbol") == sym)["liq_cohort"].to_list())
        for sym in ("AMD", "AAPL", "MSFT", "BMMX")
    }
    assert cohorts_by_sym == {
        "AMD": {"GE_200M"},
        "AAPL": {"50M_200M"},
        "MSFT": {"10M_50M"},
        "BMMX": {"LT_10M"},
    }

    # Sidecar SHA-256 and null counts match Parquet exactly.
    sidecar = json.loads(res.sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["events_parquet_sha256"] == hashlib.sha256(out_pq.read_bytes()).hexdigest()
    assert sidecar["row_count"] == df.height
    assert sidecar["null_natr_pit_count"] == df["natr_pit"].null_count() > 0
    assert sidecar["null_dvol_20d_pit_count"] == df["dvol_20d_pit"].null_count() > 0
    assert sidecar["null_counts"]["natr_pit"] == df["natr_pit"].null_count()
    assert sidecar["null_counts"]["dvol_20d_pit"] == df["dvol_20d_pit"].null_count()
    assert sidecar["retained_null_rows_policy"] == "RETAIN_IN_SINGLE_PARQUET"
    assert sidecar["window"] == "FIT"
    assert sidecar["fit_end_date"] == "2026-10-01"
    assert sidecar["wall_date"] == "2026-10-15"

    # Explicit wall-truncation check: label_truncated_at_wall is True ONLY for 2026-10-15 rows.
    wall_bars = pl.concat(
        [
            _make_ignition_and_climax_day("NVDA", "2026-10-14", base_price=130.0),
            _make_ignition_and_climax_day(
                "NVDA", "2026-10-15", base_price=131.0, include_1959_et_bar=True
            ),
        ]
    ).filter((pl.col("t_ns") + disc.BAR_DURATION_NS) <= disc.DISCOVERY_WALL_UTC_NS)
    wall_pb = disc.evaluate_symbol_mtf_volume_playback(
        wall_bars,
        symbol="NVDA",
        prewall_cutoff_date="2026-10-15",
        return_events=True,
        allow_holdout_events=True,
    )
    d14_evs = [e for e in wall_pb["events"] if e["trade_date"] == date(2026, 10, 14)]
    d15_evs = [e for e in wall_pb["events"] if e["trade_date"] == date(2026, 10, 15)]
    assert d14_evs and all(e["label_truncated_at_wall"] is False for e in d14_evs)
    assert d15_evs and all(e["label_truncated_at_wall"] is True for e in d15_evs)


def test_byte_identical_sha256_determinism_and_allowlist_enforcement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root = tmp_path / "sota-data"
    bars_root = data_root / LAKE_REL
    _write_lake_partition(
        bars_root,
        "2026-09-30",
        pl.concat(
            [
                _make_ignition_and_climax_day("TSLA", "2026-09-30", base_price=240.0),
                _make_ignition_and_climax_day("AAPL", "2026-09-30", base_price=220.0),
            ]
        ),
    )
    _write_lake_partition(
        bars_root,
        "2026-10-01",
        pl.concat(
            [
                _make_ignition_and_climax_day("TSLA", "2026-10-01", base_price=242.0),
                _make_ignition_and_climax_day("AAPL", "2026-10-01", base_price=221.0),
            ]
        ),
    )

    out1 = data_root / "studies" / "track3a" / "run1.parquet"
    out2 = data_root / "studies" / "track3a" / "run2.parquet"
    r1 = pb_builder.export_table2_playback_events(
        events_parquet=out1, mode="lake", data_root=data_root
    )
    r2 = pb_builder.export_table2_playback_events(
        events_parquet=out2, mode="lake", data_root=data_root
    )
    assert r1.events_parquet_sha256 == r2.events_parquet_sha256
    assert out1.read_bytes() == out2.read_bytes()

    # Verify canonical sort order.
    df = pl.read_parquet(out1)
    assert df.equals(df.sort(list(pb_builder.TABLE2_CANONICAL_SORT_COLS)))

    # CLI study-only smoke invocation works and writes cleanly to allowlisted study directory.
    smoke_pq = data_root / "studies" / "track3a" / "smoke.parquet"
    rc = pb_builder.main(
        [
            "--mode",
            "smoke",
            "--data-root",
            str(data_root),
            "--max-symbols",
            "3",
            "--events-parquet",
            str(smoke_pq),
        ]
    )
    assert rc == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["window"] == "FIT"
    assert cli_summary["duckdb_threads"] == 1
    assert smoke_pq.is_file()
    assert not (data_root / "manifests").exists()

    # Allowlist & Parquet-only refusals: CSV, manifests, prewall-lake, traversal, outside dir.
    for bad_path in (
        data_root / "studies" / "events.csv",
        data_root / "manifests" / "events.parquet",
        data_root / "prewall-lake" / "events.parquet",
        data_root / "studies" / ".." / "manifests" / "events.parquet",
        tmp_path / "unlisted_dir" / "events.parquet",
    ):
        with pytest.raises(ValueError):
            pb_builder.export_table2_playback_events(
                events_parquet=bad_path, mode="smoke", data_root=data_root, max_symbols=1
            )


def test_tier0_duckdb_threads_1_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Even if environment attempts 8 threads, exporter enforces TIER0_DUCKDB_THREADS=1.
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "8")
    data_root = tmp_path / "sota-data"
    out_pq = data_root / "studies" / "track3a" / "threads_check.parquet"

    res = pb_builder.export_table2_playback_events(
        events_parquet=out_pq, mode="smoke", data_root=data_root, max_symbols=2
    )
    assert os.environ["TIER0_DUCKDB_THREADS"] == "1"
    assert res.sidecar_payload["duckdb_threads"] == 1

    con, verified = pb_builder._open_table2_duckdb()
    try:
        assert verified == 1
        row = con.execute("SELECT current_setting('threads')").fetchone()
        assert row is not None and int(row[0]) == 1
    finally:
        con.close()

    # Confirm zero hardcoded 8-thread settings in the exporter script.
    script_src = (REPO_ROOT / "scripts" / "build_persymbol_mtf_playback_manifest.py").read_text(
        encoding="utf-8"
    )
    assert "SET threads TO 8" not in script_src
    assert "_INDEX_FOOTER_WORKERS = 8" not in script_src


def test_lake_df10_auto_join_and_in_partition_plus_1ns_fail_closed(tmp_path: Path) -> None:
    data_root = tmp_path / "sota-data"
    bars_root = data_root / LAKE_REL
    _write_lake_partition(
        bars_root, "2026-09-30", _make_ignition_and_climax_day("NVDA", "2026-09-30")
    )
    _write_lake_partition(
        bars_root,
        "2026-10-01",
        _make_ignition_and_climax_day("NVDA", "2026-10-01", include_1959_et_bar=True),
    )
    df10_path = data_root / "prewall-lake" / "derived" / "df10_daily_20d_baselines.parquet"
    df10_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "trade_date": ["2026-10-01", "2026-10-02"],
            "mean_20d_dvol": [250_000_000.0, 999_000_000.0],
        }
    ).write_parquet(df10_path)

    out_pq = data_root / "studies" / "track3a" / "df10_joined.parquet"
    res = pb_builder.export_table2_playback_events(
        events_parquet=out_pq, mode="lake", data_root=data_root
    )
    df = pl.read_parquet(out_pq)
    d0 = df.filter(pl.col("trade_date") == date(2026, 9, 30))
    d1 = df.filter(pl.col("trade_date") == date(2026, 10, 1))
    assert d0["dvol_20d_pit"].null_count() == d0.height
    assert set(d1["dvol_20d_pit"].to_list()) == {250_000_000.0}
    assert set(d1["dvol_definition"].to_list()) == {"df10_prior_20d_mean_dvol_usd"}
    assert set(d1["liq_cohort"].to_list()) == {"GE_200M"}
    assert res.sidecar_payload["pit_liquidity_source"] == str(df10_path)

    # Inject a +1ns bar inside 2026-10-01 partition -> must fail closed in FIT lake export.
    _write_lake_partition(
        bars_root,
        "2026-10-01",
        _make_ignition_and_climax_day(
            "NVDA", "2026-10-01", include_1959_et_bar=True, last_bar_extra_ns=1
        ),
    )
    with pytest.raises(disc.PreWallViolationError):
        pb_builder.export_table2_playback_events(
            events_parquet=out_pq, mode="lake", data_root=data_root
        )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_pit_timestamp_units_exclude_postwall(tmp_path: Path, unit: str) -> None:
    import pyarrow as pa

    path = tmp_path / "pit.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": ["NVDA"],
                "feature_available_ns": pa.array(
                    [datetime(2026, 10, 16, 12, tzinfo=ZoneInfo("UTC"))],
                    type=pa.timestamp(unit, tz="UTC"),
                ),
                "dvol_20d_pit": [271_828_182.0],
            }
        ),
        path,
    )
    out = tmp_path / "studies" / "events.parquet"
    result = pb_builder.export_table2_playback_events(
        events_parquet=out,
        mode="smoke",
        data_root=tmp_path,
        max_symbols=1,
        pit_liquidity_path=path,
    )
    assert result.row_count > 0
    assert set(pl.read_parquet(out)["liq_cohort"]) == {"UNKNOWN"}


@pytest.mark.parametrize("case", ["naive", "contradiction", "millisecond_integer", "overflow"])
def test_pit_rejects_bad_availability(tmp_path: Path, case: str) -> None:
    ns = _et_ns("2026-10-01", 0, 0)
    avail = pl.Series("feature_available_ns", [ns])
    if case == "naive":
        avail = avail.cast(pl.Datetime("ns"))
    elif case == "millisecond_integer":
        avail = avail // 1_000_000
    elif case == "overflow":
        avail = pl.Series("feature_available_ns", [2**63], dtype=pl.UInt64)
    path = tmp_path / "bad.parquet"
    pl.DataFrame(
        {
            "symbol": ["NVDA"],
            "dvol_20d_pit": [1.0],
            "trade_date": [date(2026, 10, 16) if case == "contradiction" else date(2026, 10, 1)],
        }
    ).with_columns(avail).write_parquet(path)
    with pytest.raises(ValueError, match="PIT"):
        pb_builder._load_pit_liquidity_frame(
            path,
            cutoff_date=disc.FIT_END_DATE,
            cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
            eligible_symbols=["NVDA"],
        )


def test_pit_projection_and_streaming_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "wide.parquet"
    n = 16_384
    pl.DataFrame(
        {
            "symbol": ["NVDA", "OTHER"] + ["NVDA"] * (n - 2),
            "trade_date": [date(2026, 10, 1)] * 2 + [date(2026, 10, 16)] * (n - 2),
            "mean_20d_dvol": [100.0] * n,
            "padding": ["x" * 1024] * n,
            "padding2": ["y" * 1024] * n,
        }
    ).write_parquet(path)
    real_open = pb_builder._open_table2_duckdb
    real_frame = pl.DataFrame
    transferred = []

    def open_tight() -> Any:
        con, threads = real_open()
        con.execute("SET memory_limit='8 MiB'")
        return con, threads

    def capture(batch: Any) -> pl.DataFrame:
        transferred.append((batch.num_rows, batch.schema.names, batch.nbytes))
        return real_frame(batch)

    with monkeypatch.context() as mp:
        mp.setattr(pb_builder, "_open_table2_duckdb", open_tight)
        mp.setattr(pl, "DataFrame", capture)
        frame, _ = pb_builder._load_pit_liquidity_frame(
            path,
            cutoff_date=disc.FIT_END_DATE,
            cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
            eligible_symbols=["NVDA"],
        )
    assert frame is not None and frame.height == 1
    assert len(transferred) == 1
    rows, columns, size = transferred[0]
    assert rows == 1 and columns == [
        "symbol",
        "feature_available_ns",
        "dvol_20d_pit",
        "dvol_definition",
    ]
    assert size < 256

    class BoundedReader:
        def __enter__(self) -> BoundedReader:
            return self

        def __exit__(self, *_exc: Any) -> None:
            pass

        def readable(self) -> bool:
            return True

        def readinto(self, buf: bytearray) -> int:
            assert 0 < len(buf) <= 1024 * 1024
            return file.readinto(buf)

    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("rb") as file:
        monkeypatch.setattr(Path, "open", lambda *_a, **_kw: BoundedReader())
        assert pb_builder._sha256_file(path) == expected


def test_interleaved_exports_and_tampered_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "studies" / "events.parquet"
    real_hash = pb_builder._sha256_file
    observed = []

    def export(prewall: bool) -> Any:
        return pb_builder.export_table2_playback_events(
            events_parquet=out,
            mode="smoke",
            data_root=tmp_path,
            max_symbols=1,
            cutoff_date="2026-10-15" if prewall else "2026-10-01",
            allow_holdout=prewall,
        )

    def interleave(path: Path) -> str:
        if path.name == out.name and not observed:
            assert path != out and not out.exists()
            with monkeypatch.context() as mp:
                mp.setattr(pb_builder, "_sha256_file", real_hash)
                other = export(True)
                assert pb_builder.verify_table2_export(out) == other.sidecar_payload
                observed.append(other.sidecar_payload)
        return real_hash(path)

    with monkeypatch.context() as mp:
        mp.setattr(pb_builder, "_sha256_file", interleave)
        fit = export(False)
    assert observed[0]["window"] == "PREWALL"
    assert pb_builder.verify_table2_export(out) == fit.sidecar_payload
    assert fit.sidecar_payload["window"] == "FIT"
    assert observed[0]["generation_id"] != fit.sidecar_payload["generation_id"]
    mismatch = dict(
        observed[0], events_parquet_sha256=real_hash(out), events_parquet_bytes=out.stat().st_size
    )
    fit.sidecar_path.write_text(json.dumps(mismatch), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        pb_builder.verify_table2_export(out)


def test_all_fit_partitions_and_duplicate_natr(tmp_path: Path) -> None:
    from datetime import timedelta

    bars_root = tmp_path / LAKE_REL
    frames = {}
    for idx in range(21):
        day = (date(2026, 8, 17) + timedelta(days=idx)).isoformat()
        frame = (
            _make_ignition_and_climax_day("TRANSIENT", day)
            if idx == 9
            else (_make_ignition_and_climax_day("QQQ", day).head(1))
        )
        frames[day] = frame
        if idx < 20:
            _write_lake_partition(bars_root, day, frame)
    second_day = "2026-10-01"

    def exported() -> pl.DataFrame:
        out = tmp_path / "studies" / "events.parquet"
        pb_builder.export_table2_playback_events(events_parquet=out, data_root=tmp_path)
        return pl.read_parquet(out).filter(pl.col("symbol") == "TRANSIENT")

    before = exported()
    assert before.height > 0
    last_day = next(reversed(frames))
    _write_lake_partition(bars_root, last_day, frames[last_day])
    assert exported().equals(before)
    _write_lake_partition(
        bars_root, second_day, _make_ignition_and_climax_day("TRANSIENT", second_day)
    )
    baseline = exported()
    assert baseline["natr_pit"].drop_nulls().len() > 0
    day = list(frames)[9]
    frame = frames[day]
    _write_lake_partition(bars_root, day, pl.concat([frame, frame.slice(45, 1)]))
    assert exported().select("event_id", "natr_pit").equals(baseline.select("event_id", "natr_pit"))


@pytest.mark.parametrize(
    ("field", "value", "short"), [("h", None, True), ("l", None, False), ("l", float("nan"), False)]
)
def test_invalid_forward_bar_rejected(
    tmp_path: Path, field: str, value: float | None, short: bool
) -> None:
    day = "2026-09-30"
    if short:
        frame = _make_closed_session_reversal_day("NVDA", day)
        idx, stop_field, stop = 31, "h", 105.0
    else:
        frame = _make_ignition_and_climax_day("NVDA", day)
        idx, stop_field, stop = 46, "l", 99.0

    def replace(frame: pl.DataFrame, name: str, val: float | None) -> pl.DataFrame:
        return frame.with_columns(
            pl.when(pl.int_range(pl.len()) == idx)
            .then(pl.lit(val))
            .otherwise(pl.col(name))
            .alias(name)
        )

    losing = replace(frame, stop_field, stop)
    events = disc.evaluate_symbol_mtf_volume_playback(losing, symbol="NVDA", return_events=True)[
        "events"
    ]
    if short:
        assert any(e["direction"] == "SHORT" and e["reversal_hit"] is False for e in events)
    else:
        assert any(e["direction"] == "LONG" and e["survived"] is False for e in events)
    _write_lake_partition(tmp_path / LAKE_REL, day, replace(losing, field, value))
    out = tmp_path / "studies" / "events.parquet"
    with pytest.raises(ValueError, match="invalid OHLCV"):
        pb_builder.export_table2_playback_events(events_parquet=out, data_root=tmp_path)
    assert not out.exists()
    with pytest.raises(ValueError, match="Non-finite high/low"):
        disc._simulate_causal_forward_mfe(
            start_idx=idx - 1,
            end_idx_excl=idx + 1,
            entry_px=100.0,
            side_sign=-1 if short else 1,
            stop_pct=0.02,
            highs=replace(losing, field, value)["h"].to_numpy(),
            lows=replace(losing, field, value)["l"].to_numpy(),
        )


def test_bad_explicit_liquidity_paths(tmp_path: Path) -> None:
    out = tmp_path / "studies" / "events.parquet"
    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not parquet")

    def export(path: Path | None) -> Any:
        return pb_builder.export_table2_playback_events(
            events_parquet=out,
            data_root=tmp_path,
            mode="smoke",
            max_symbols=1,
            pit_liquidity_path=path,
        )

    for bad in (tmp_path / "missing.parquet", tmp_path, tmp_path / "no-match-*.parquet"):
        with pytest.raises(FileNotFoundError, match="PIT liquidity"):
            export(bad)
    with pytest.raises(ValueError, match="PIT liquidity"):
        export(corrupt)
    assert not out.exists() and not pb_builder.table2_events_sidecar_path(out).exists()
    assert export(None).sidecar_payload["pit_liquidity_source"] is None


@pytest.mark.parametrize("contradictory_first", [False, True])
def test_pit_mixed_glob_trade_date_presence_fails_closed(
    tmp_path: Path, contradictory_first: bool
) -> None:
    import pyarrow as pa

    data_root = tmp_path / "sota-data"
    bars_root = data_root / LAKE_REL
    _write_lake_partition(
        bars_root, "2026-10-01", _make_ignition_and_climax_day("NVDA", "2026-10-01")
    )
    baseline_out = data_root / "studies" / "baseline.parquet"
    pb_builder.export_table2_playback_events(
        events_parquet=baseline_out, mode="lake", data_root=data_root
    )
    sig = int(sorted(pl.read_parquet(baseline_out)["signal_bar_close_ns"].to_list())[0])

    glob_dir = data_root / "liquidity_td"
    glob_dir.mkdir(parents=True, exist_ok=True)
    no_td_table = pa.table(
        {
            "symbol": ["OTHER"],
            "feature_available_ns": pa.array([sig // 1000], type=pa.timestamp("us", "UTC")),
            "dvol_20d_pit": [100_000_000.0],
        }
    )
    bad_td_table = pa.table(
        {
            "symbol": ["NVDA"],
            "feature_available_ns": pa.array([sig // 1000], type=pa.timestamp("us", "UTC")),
            "dvol_20d_pit": [314_159_265.0],
            "trade_date": [date(2026, 10, 16)],
        }
    )
    if contradictory_first:
        pq.write_table(bad_td_table, glob_dir / "a.parquet")
        pq.write_table(no_td_table, glob_dir / "b.parquet")
    else:
        pq.write_table(no_td_table, glob_dir / "a.parquet")
        pq.write_table(bad_td_table, glob_dir / "b.parquet")

    out_pq = data_root / "studies" / "mixed_td.parquet"
    with pytest.raises(ValueError, match="inconsistent trade_date"):
        pb_builder.export_table2_playback_events(
            events_parquet=out_pq,
            mode="lake",
            data_root=data_root,
            pit_liquidity_path=glob_dir / "*.parquet",
        )
    assert not out_pq.exists()

    # Valid mixed glob (one file omits optional trade_date, second has consistent Oct 1 trade_date).
    good_td_table = pa.table(
        {
            "symbol": ["NVDA"],
            "feature_available_ns": pa.array([sig // 1000], type=pa.timestamp("us", "UTC")),
            "dvol_20d_pit": [314_159_265.0],
            "trade_date": [date(2026, 10, 1)],
        }
    )
    pq.write_table(no_td_table, glob_dir / "a.parquet")
    pq.write_table(good_td_table, glob_dir / "b.parquet")
    pb_builder.export_table2_playback_events(
        events_parquet=out_pq,
        mode="lake",
        data_root=data_root,
        pit_liquidity_path=glob_dir / "*.parquet",
    )
    df_good = pl.read_parquet(out_pq)
    assert set(df_good["liq_cohort"].to_list()) == {"GE_200M"}


@pytest.mark.parametrize("us_first", [True, False])
def test_pit_mixed_precision_glob_preserves_ns_in_both_orders(
    tmp_path: Path, us_first: bool
) -> None:
    import pyarrow as pa

    data_root = tmp_path / "sota-data"
    bars_root = data_root / LAKE_REL
    _write_lake_partition(
        bars_root, "2026-10-01", _make_ignition_and_climax_day("NVDA", "2026-10-01")
    )
    baseline_out = data_root / "studies" / "baseline.parquet"
    pb_builder.export_table2_playback_events(
        events_parquet=baseline_out, mode="lake", data_root=data_root
    )
    sig = int(sorted(pl.read_parquet(baseline_out)["signal_bar_close_ns"].to_list())[0])

    glob_dir = data_root / "liquidity_prec"
    glob_dir.mkdir(parents=True, exist_ok=True)
    us_file = glob_dir / ("a.parquet" if us_first else "b.parquet")
    ns_file = glob_dir / ("b.parquet" if us_first else "a.parquet")

    pq.write_table(
        pa.table(
            {
                "symbol": ["OTHER"],
                "feature_available_ns": pa.array([sig // 1000], type=pa.timestamp("us", "UTC")),
                "dvol_20d_pit": [100_000_000.0],
            }
        ),
        us_file,
    )
    # Signal + 1ns trap: must NEVER truncate down to sig and leak into the sig event.
    pq.write_table(
        pa.table(
            {
                "symbol": ["NVDA"],
                "feature_available_ns": pa.array([sig + 1], type=pa.timestamp("ns", "UTC")),
                "dvol_20d_pit": [314_159_265.0],
            }
        ),
        ns_file,
    )
    out_pq = data_root / "studies" / "mixed_prec.parquet"
    pb_builder.export_table2_playback_events(
        events_parquet=out_pq,
        mode="lake",
        data_root=data_root,
        pit_liquidity_path=glob_dir / "*.parquet",
    )
    first_event = pl.read_parquet(out_pq).filter(pl.col("signal_bar_close_ns") == sig)
    assert first_event.height == 1
    assert first_event["dvol_20d_pit"].to_list() == [None]
    assert first_event["liq_cohort"].to_list() == ["UNKNOWN"]

    # FIT_END_CLOSE_UTC_NS + 1ns trap: must NEVER truncate down into FIT.
    pq.write_table(
        pa.table(
            {
                "symbol": ["NVDA"],
                "feature_available_ns": pa.array(
                    [disc.FIT_END_CLOSE_UTC_NS + 1], type=pa.timestamp("ns", "UTC")
                ),
                "dvol_20d_pit": [314_159_265.0],
            }
        ),
        ns_file,
    )
    loaded_over, _ = pb_builder._load_pit_liquidity_frame(
        glob_dir / "*.parquet",
        cutoff_date=disc.FIT_END_DATE,
        cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
        eligible_symbols=["NVDA"],
    )
    assert loaded_over is None

    # Exact inclusive FIT_END_CLOSE_UTC_NS control must be retained.
    pq.write_table(
        pa.table(
            {
                "symbol": ["NVDA"],
                "feature_available_ns": pa.array(
                    [disc.FIT_END_CLOSE_UTC_NS], type=pa.timestamp("ns", "UTC")
                ),
                "dvol_20d_pit": [314_159_265.0],
            }
        ),
        ns_file,
    )
    loaded_exact, _ = pb_builder._load_pit_liquidity_frame(
        glob_dir / "*.parquet",
        cutoff_date=disc.FIT_END_DATE,
        cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
        eligible_symbols=["NVDA"],
    )
    assert loaded_exact is not None
    assert loaded_exact["feature_available_ns"].to_list() == [disc.FIT_END_CLOSE_UTC_NS]


def test_pit_bounded_transfer_asof_pushdown_and_wide_string_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa

    base = _et_ns("2026-10-01", 10, 0)
    n = 131_072
    wide_path = tmp_path / "wide_131k.parquet"
    schema = pa.schema(
        [
            ("symbol", pa.string()),
            ("trade_date", pa.date32()),
            ("feature_available_ns", pa.int64()),
            ("dvol_20d_pit", pa.float64()),
            ("dvol_definition", pa.string()),
            ("unused", pa.binary()),
        ]
    )
    with pq.ParquetWriter(
        wide_path, schema, compression="NONE", use_dictionary=False, write_statistics=True
    ) as wr:
        for i in range(0, n, 1024):
            ns = [base + j for j in range(i, i + 1024)]
            wr.write_table(
                pa.table(
                    {
                        "symbol": ["NVDA"] * 1024,
                        "trade_date": [date(2026, 10, 1)] * 1024,
                        "feature_available_ns": ns,
                        "dvol_20d_pit": [100.0 + float(i)] * 1024,
                        "dvol_definition": ["PIT_USD_" + "v" * 72] * 1024,
                        "unused": [b"x" * 64] * 1024,
                    },
                    schema=schema,
                )
            )
        # Duplicate timestamp last-row-wins + post-wall control row.
        wr.write_table(
            pa.table(
                {
                    "symbol": ["NVDA", "NVDA"],
                    "trade_date": [date(2026, 10, 1), date(2026, 10, 16)],
                    "feature_available_ns": [base + n - 1, _et_ns("2026-10-16", 12, 0)],
                    "dvol_20d_pit": [250_000_000.0, 999_000_000.0],
                    "dvol_definition": ["last_wins_pit", "postwall_control"],
                    "unused": [b"", b""],
                },
                schema=schema,
            )
        )

    real_open = pb_builder._open_table2_duckdb
    real_frame = pl.DataFrame

    def open_8mib() -> Any:
        con, threads = real_open()
        con.execute("SET memory_limit='8 MiB'")
        return con, threads

    # 1) With event_keys (DuckDB ASOF pushdown): transfers only 1 row (< 256 bytes) under 8 MiB!
    asof_batches: list[tuple[int, int]] = []

    def capture_asof(batch: Any) -> pl.DataFrame:
        asof_batches.append((batch.num_rows, batch.nbytes))
        return real_frame(batch)

    event_keys = pl.DataFrame({"symbol": ["NVDA"], "signal_bar_close_ns": [base + n]})
    with monkeypatch.context() as mp:
        mp.setattr(pb_builder, "_open_table2_duckdb", open_8mib)
        mp.setattr(pl, "DataFrame", capture_asof)
        matched, _ = pb_builder._load_pit_liquidity_frame(
            wide_path,
            cutoff_date=disc.FIT_END_DATE,
            cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
            eligible_symbols=["NVDA"],
            event_keys=event_keys,
        )
    assert matched is not None and matched.height == 1
    assert matched["feature_available_ns"].to_list() == [base + n - 1]
    assert matched["dvol_20d_pit"].to_list() == [250_000_000.0]
    assert matched["dvol_definition"].to_list() == ["last_wins_pit"]
    assert len(asof_batches) == 1
    assert asof_batches[0][0] == 1 and asof_batches[0][1] < 256

    # 2) Without event_keys under 8 MiB: fails closed strictly BEFORE exceeding 8 MiB budget.
    unbounded_batches: list[tuple[int, int]] = []

    def capture_unbounded(batch: Any) -> pl.DataFrame:
        unbounded_batches.append((batch.num_rows, batch.nbytes))
        return real_frame(batch)

    with monkeypatch.context() as mp:
        mp.setattr(pb_builder, "_open_table2_duckdb", open_8mib)
        mp.setattr(pl, "DataFrame", capture_unbounded)
        with pytest.raises(ValueError, match="memory budget"):
            pb_builder._load_pit_liquidity_frame(
                wide_path,
                cutoff_date=disc.FIT_END_DATE,
                cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
                eligible_symbols=["NVDA"],
            )
    assert unbounded_batches
    assert max(rows for rows, _ in unbounded_batches) <= pb_builder._PIT_ARROW_BATCH_ROWS
    assert max(nbytes for _, nbytes in unbounded_batches) < 512 * 1024
    assert sum(nbytes for _, nbytes in unbounded_batches) <= 8 * 1024 * 1024

    # 3) Wide 2,500-byte dvol_definition: rejected in DuckDB BEFORE transferring any Arrow batch.
    wide_def_path = tmp_path / "wide_def.parquet"
    pq.write_table(
        pa.table(
            {
                "symbol": ["NVDA"] * 2048,
                "feature_available_ns": list(range(base, base + 2048)),
                "dvol_20d_pit": [250_000_000.0] * 2048,
                "dvol_definition": ["x" * 2500] * 2048,
            }
        ),
        wide_def_path,
        compression="NONE",
        use_dictionary=False,
    )
    wide_def_batches: list[tuple[int, int]] = []

    def capture_wide_def(batch: Any) -> pl.DataFrame:
        wide_def_batches.append((batch.num_rows, batch.nbytes))
        return real_frame(batch)

    with monkeypatch.context() as mp:
        mp.setattr(pb_builder, "_open_table2_duckdb", open_8mib)
        mp.setattr(pl, "DataFrame", capture_wide_def)
        with pytest.raises(ValueError, match="maximum allowed byte length"):
            pb_builder._load_pit_liquidity_frame(
                wide_def_path,
                cutoff_date=disc.FIT_END_DATE,
                cutoff_close_ns=disc.FIT_END_CLOSE_UTC_NS,
                eligible_symbols=["NVDA"],
            )
    assert wide_def_batches == []


def test_portable_import_and_cli_help_without_fcntl(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import io
    import runpy

    script_path = REPO_ROOT / "scripts" / "build_persymbol_mtf_playback_manifest.py"
    with (
        monkeypatch.context() as mp,
        contextlib.redirect_stdout(io.StringIO()) as out_buf,
    ):
        mp.setitem(sys.modules, "fcntl", None)
        mp.setattr(sys, "argv", [str(script_path), "--help"])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(script_path), run_name="__main__")
    assert exc_info.value.code == 0
    assert "--events-parquet" in out_buf.getvalue()


def test_verify_table2_export_rejects_refreshed_digest_on_out_of_window_or_modified_rows(
    tmp_path: Path,
) -> None:
    import pyarrow as pa

    out = tmp_path / "studies" / "seal_check.parquet"
    fit = pb_builder.export_table2_playback_events(
        events_parquet=out,
        mode="smoke",
        data_root=tmp_path,
        max_symbols=1,
        cutoff_date="2026-10-01",
        allow_holdout=False,
    )
    fit_meta = pq.read_schema(out).metadata
    fit_table = pq.read_table(out)

    pb_builder.export_table2_playback_events(
        events_parquet=out,
        mode="smoke",
        data_root=tmp_path,
        max_symbols=1,
        cutoff_date="2026-10-15",
        allow_holdout=True,
    )
    hold_table = pq.read_table(out)
    assert hold_table.num_rows == fit.row_count

    # Attack 1: Swap PREWALL rows under the FIT footer AND refresh sidecar bytes + SHA-256.
    pq.write_table(
        hold_table.replace_schema_metadata(fit_meta),
        out,
        **pb_builder.TABLE2_PARQUET_WRITER_SETTINGS,
    )
    refreshed = dict(
        fit.sidecar_payload,
        events_parquet_sha256=pb_builder._sha256_file(out),
        events_parquet_bytes=out.stat().st_size,
    )
    fit.sidecar_path.write_text(json.dumps(refreshed), encoding="utf-8")
    with pytest.raises(ValueError, match="violate sealed window or cutoff bounds"):
        pb_builder.verify_table2_export(out)
    with pytest.raises(ValueError, match="violate sealed window or cutoff bounds"):
        pb_builder.read_verified_table2_export(out)

    # Attack 2: Modify an in-window FIT row value AND refresh sidecar bytes + SHA-256.
    entry_idx = fit_table.column_names.index("entry_price")
    orig_prices = fit_table.column("entry_price").to_pylist()
    orig_prices[0] = float(orig_prices[0]) + 1.25
    tampered_fit = fit_table.set_column(
        entry_idx, "entry_price", pa.array(orig_prices, type=pa.float64())
    )
    pq.write_table(
        tampered_fit.replace_schema_metadata(fit_meta),
        out,
        **pb_builder.TABLE2_PARQUET_WRITER_SETTINGS,
    )
    refreshed_tamper = dict(
        fit.sidecar_payload,
        events_parquet_sha256=pb_builder._sha256_file(out),
        events_parquet_bytes=out.stat().st_size,
    )
    fit.sidecar_path.write_text(json.dumps(refreshed_tamper), encoding="utf-8")
    with pytest.raises(ValueError, match="generation_id does not match seal"):
        pb_builder.verify_table2_export(out)


def test_table2_suffix_case_parity_and_atomic_verified_reader(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    lower = tmp_path / "studies" / "events.parquet"
    upper = tmp_path / "studies" / "events.PARQUET"

    fit = pb_builder.export_table2_playback_events(
        events_parquet=lower,
        mode="smoke",
        data_root=tmp_path,
        max_symbols=1,
        cutoff_date="2026-10-01",
        allow_holdout=False,
    )

    # Uppercase .PARQUET must be rejected consistently across export, sidecar, lock, and verify.
    with pytest.raises(ValueError, match=r"lowercase '\.parquet'"):
        pb_builder.export_table2_playback_events(
            events_parquet=upper,
            mode="smoke",
            data_root=tmp_path,
            max_symbols=1,
            cutoff_date="2026-10-15",
            allow_holdout=True,
        )
    with pytest.raises(ValueError, match=r"lowercase '\.parquet'"):
        pb_builder.table2_events_sidecar_path(upper)
    with pytest.raises(ValueError, match=r"lowercase '\.parquet'"):
        pb_builder._table2_export_lock_path(upper)
    with pytest.raises(ValueError, match=r"lowercase '\.parquet'"):
        pb_builder.verify_table2_export(upper)
    with pytest.raises(ValueError, match=r"lowercase '\.parquet'"):
        pb_builder.read_verified_table2_export(upper)
    with (
        pytest.raises(ValueError, match=r"lowercase '\.parquet'"),
        pb_builder.open_verified_table2_export(upper),
    ):
        pass

    # Original lowercase export remains completely intact and verifiable.
    # A case-insensitive volume can resolve both spellings to the same directory entry.
    assert [p.name for p in lower.parent.iterdir() if p.name.casefold() == lower.name] == [
        lower.name
    ]
    if upper.exists():
        assert upper.samefile(lower)
    df_fit, payload_fit = pb_builder.read_verified_table2_export(lower)
    assert payload_fit == fit.sidecar_payload
    assert df_fit.height == fit.row_count
    assert set(df_fit["window"].to_list()) == {"FIT"}

    # Atomic snapshot consistency under concurrent FIT/PREWALL publishers (NB-1).
    def publish(prewall: bool) -> str:
        res = pb_builder.export_table2_playback_events(
            events_parquet=lower,
            mode="smoke",
            data_root=tmp_path,
            max_symbols=1,
            cutoff_date="2026-10-15" if prewall else "2026-10-01",
            allow_holdout=prewall,
        )
        return str(res.sidecar_payload["window"])

    def atomic_read() -> str:
        frame, receipt = pb_builder.read_verified_table2_export(lower)
        assert frame.height == receipt["row_count"]
        assert set(frame["window"].to_list()) == {receipt["window"]}
        assert max(frame["signal_bar_close_ns"].to_list()) <= receipt["cutoff_close_utc_ns"]
        with pb_builder.open_verified_table2_export(lower) as (resolved, ctx_receipt):
            ctx_frame = pl.read_parquet(resolved)
            assert set(ctx_frame["window"].to_list()) == {ctx_receipt["window"]}
        return str(receipt["window"])

    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in range(3):
            f_fit = pool.submit(publish, False)
            f_pre = pool.submit(publish, True)
            f_reads = pool.submit(lambda: [atomic_read() for _ in range(8)])
            assert f_fit.result() == "FIT"
            assert f_pre.result() == "PREWALL"
            seen = f_reads.result()
            assert len(seen) == 8 and set(seen) <= {"FIT", "PREWALL"}
