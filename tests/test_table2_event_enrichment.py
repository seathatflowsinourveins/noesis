"""Enrichment of Table-2 playback events. Every bar and table in this file is synthetic.

The events under test are produced by the Table-2 exporter's own code, so these tests also
check that the enrichment lines up with what the exporter emits.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scripts import build_persymbol_mtf_playback_manifest as exporter
from scripts import enrich_table2_playback_events as script
from tests.test_decision_quality_and_24x5_presets import damage_pages

from tier0_sota import decision_quality_calibration as dq
from tier0_sota import discovery as disc
from tier0_sota import table2_event_enrichment as en
from tier0_sota.risk import MAX_STOP_LOSS_PCT

DAY = date(2026, 9, 29)
PRIOR_DAYS = (date(2026, 9, 24), date(2026, 9, 25), date(2026, 9, 28))
DECISION = (
    "feature_asof_ns", "quality_tier", "natr_daily_pit", "trf_available_ns", "trf_session",
    "trf_ratio", "volume_buildup_ratio", "bar_vol_ratio", "mtf_1m", "mtf_5m", "mtf_15m",
    "mtf_1h", "mtf_1d", "decisive_score", "disarmed", "wick_fraction", "extension_natr",
    "climax_idx", "brk_idx", "entry_idx",
)  # fmt: skip
OUTCOME = ("exit_price", "exit_ns", "realized_r", "mae_r", "replay_mfe_r", "delayed_entry_price")


def _open_ns(day: date, minute: int) -> int:
    start = datetime(day.year, day.month, day.day, 4, tzinfo=dq.NY)
    return int((start + timedelta(minutes=minute)).timestamp()) * 10**9


def synthetic_day(
    symbol: str = "SYNTH",
    *,
    day: date = DAY,
    seed: int = 7,
    up: bool = True,
    base: float = 100.0,
    climax: bool = False,
    quiet: bool = False,
) -> pl.DataFrame:
    """SYNTHETIC 04:00-19:59 ET bars: a slow pre-market drift, then a volume burst at 09:40.

    `climax` adds one exhaustion bar with a long rejection wick inside the burst, confirmed
    by the next bar; `quiet` is a flat thin day.
    """
    rng = np.random.default_rng(seed)
    sign, px, rows = (1.0 if up else -1.0), base, []
    for i in range(960):
        drift, volume = 0.0, 1_000.0 + float(rng.integers(0, 200))
        if quiet:
            volume *= 0.25
        elif 200 <= i < 340:
            drift = sign * 0.00016
        elif 340 <= i < 420:
            drift, volume = sign * 0.0008, volume * 8.0
        elif 420 <= i < 480:
            drift, volume = -sign * 0.0006, volume * 3.0
        opened = px
        close = px * (1.0 + drift + float(rng.normal(0.0, 0.0003)))
        high = max(opened, close) * (1.0 + abs(float(rng.normal(0.0, 0.0002))))
        low = min(opened, close) * (1.0 - abs(float(rng.normal(0.0, 0.0002))))
        if climax and i == 370:
            volume *= 40.0
            close = opened * (1.0 - sign * 0.0002)
            high, low = (
                (opened * 1.0025, close * 0.9999) if up else (close * 1.0001, opened * 0.9975)
            )
        elif climax and i == 371:
            close = opened * (1.0 - sign * 0.0025)
            high, low = max(opened, close) * 1.0001, min(opened, close) * 0.9999
        rows.append(
            dict(symbol=symbol, t_ns=_open_ns(day, i), o=opened, h=high, l=low, c=close, v=volume)
        )
        px = close
    return pl.DataFrame(rows)


Case = tuple[pl.DataFrame, en.PitContext, list[dict[str, Any]], list[dict[str, Any]]]


def _case(symbol: str, *, up: bool, climax: bool) -> Case:
    """Quiet history then one busy day; events from the exporter's own playback."""
    history = [
        synthetic_day(symbol, day=d, seed=i, quiet=True, base=99.0)
        for i, d in enumerate(PRIOR_DAYS)
    ]
    busy = synthetic_day(symbol, up=up, climax=climax)
    played = disc.evaluate_symbol_mtf_volume_playback(
        pl.concat([*history, busy]),
        symbol=symbol,
        prewall_cutoff_date="2026-10-01",
        return_events=True,
    )
    events = [dict(e) | {"dvol_20d_pit": 60e6} for e in played["events"]]
    events = [e for e in events if e["trade_date"] == DAY]
    ctx = en.PitContext(
        symbol=symbol,
        trade_date=DAY,
        prior_close=float(history[-1]["c"][-1]),
        mean_20d_vol=float(np.mean([float(h["v"].sum()) for h in history])),
        natr_daily_pit=0.02,
        prior_sessions=40,
        trf_ratio=0.41,
        trf_session="2026-09-28",
        trf_available_ns=_open_ns(DAY, 0),
    )
    frame = pl.concat([history[-1], busy])
    return frame, ctx, events, en.enrich_symbol_day(events, frame, ctx=ctx, code_commit="synthetic")


@pytest.fixture(scope="module")
def cases() -> dict[str, Case]:
    return {
        "UP": _case("UP", up=True, climax=False),
        "DOWN": _case("DOWN", up=False, climax=False),
        "UPCLIMAX": _case("UPCLIMAX", up=True, climax=True),
        "DOWNCLIMAX": _case("DOWNCLIMAX", up=False, climax=True),
    }


def _joined(case: Case) -> list[dict[str, Any]]:
    _, _, events, added = case
    return [e | x for e, x in zip(events, added, strict=True)]


def _event(row: dict[str, Any]) -> dq.Event:
    return dq.Event.model_validate(
        {k: v for k, v in row.items() if k in dq.Event.model_fields}
        | {"liq_cohort": exporter._classify_liq_cohort(row["dvol_20d_pit"])}
    )


def test_enrichment_adds_columns_only_and_keeps_every_event(cases: dict[str, Case]) -> None:
    assert set(en.ENRICHMENT_SCHEMA) & set(exporter.TABLE2_EVENTS_COLUMNS) == {"event_id"}
    assert set(script.INPUT_COLUMNS) <= set(exporter.TABLE2_EVENTS_COLUMNS)
    assert not set(script.INPUT_COLUMNS) & {"hit_1r", "hit_2r", "survived", "mfe_r", "reversal_hit"}
    kinds: set[tuple[str, str]] = set()
    for _, _, events, added in cases.values():
        assert events and [x["event_id"] for x in added] == [e["event_id"] for e in events]
        for e, x in zip(events, added, strict=True):
            assert set(x) == set(en.ENRICHMENT_SCHEMA)
            assert (
                x["enrichment_status"] == "OK" and x["feature_asof_ns"] == e["signal_bar_close_ns"]
            )
            assert e["signal_bar_close_ns"] < x["delayed_entry_ns"] < e["label_end_ns"]
            assert x["exit_ns"] <= e["label_end_ns"] <= dq.FIT_NS
            assert 0 < x["managed_stop_frac"] <= min(e["stop_frac"], float(MAX_STOP_LOSS_PCT))
            # The replay's label path is the exporter's own: same excursion, same R.
            if e["event_kind"] == "IGNITION":
                assert x["replay_mfe_r"] == pytest.approx(e["mfe_r"], abs=1e-9)
                assert (x["replay_mfe_r"] >= 1.0) == e["hit_1r"]
                assert x["climax_idx"] is None and x["wick_fraction"] is None
            else:
                assert (x["replay_mfe_r"] >= 1.0) == e["reversal_hit"]
                assert x["brk_idx"] == x["entry_idx"]
            kinds.add((e["event_kind"], e["direction"]))
    assert kinds == {(k, d) for k in ("IGNITION", "REVERSAL") for d in ("LONG", "SHORT")}
    parsed = [_event(row) for case in cases.values() for row in _joined(case)]
    dq.seal([p.model_dump() for p in parsed])
    assert any(dq.qualifies(p) for p in parsed if p.event_kind == "IGNITION")
    # The planted exhaustion bar is recovered as the climax, one bar before its confirmation.
    for name, side in (("UPCLIMAX", "SHORT"), ("DOWNCLIMAX", "LONG")):
        planted = [
            x
            for e, x in zip(cases[name][2], cases[name][3], strict=True)
            if e["event_kind"] == "REVERSAL"
            and e["direction"] == side
            and e["signal_bar_close_ns"] == _open_ns(DAY, 372)
        ]
        assert len(planted) == 1
        assert planted[0]["climax_idx"] == 370 and planted[0]["brk_idx"] == 371
        assert planted[0]["wick_fraction"] >= dq.CLIMAX_WICK_MIN
        assert planted[0]["bar_vol_ratio"] >= dq.CLIMAX_BVR_MIN


def assert_causal(
    feature: Callable[[pl.DataFrame], pl.DataFrame],
    bars: pl.DataFrame,
    cut_ns: int,
    cols: list[str],
) -> None:
    """Fail when a feature row at or before `cut_ns` changes after later bars are rewritten."""
    kept = feature(bars).filter(pl.col("t_ns") <= cut_ns)
    changed = feature(_rewrite_after(bars, cut_ns)).filter(pl.col("t_ns") <= cut_ns)
    for col in cols:
        assert kept[col].to_list() == changed[col].to_list(), f"{col} read a bar after the cut"


def _rewrite_after(bars: pl.DataFrame, cut_ns: int) -> pl.DataFrame:
    """Scale every bar that opens after `cut_ns`; bars at or before it are untouched."""
    return bars.with_columns(
        pl.when(pl.col("t_ns") > cut_ns).then(pl.col(k) * 1.37).otherwise(pl.col(k))
        for k in ("o", "h", "l", "c", "v")
    )


@pytest.mark.parametrize("name", ["UP", "DOWN", "UPCLIMAX", "DOWNCLIMAX"])
def test_no_decision_column_sees_a_bar_stamped_after_its_decision(
    cases: dict[str, Case], name: str
) -> None:
    frame, ctx, events, added = cases[name]
    frame_cols = [
        "mtf_1m", "mtf_5m", "mtf_15m", "mtf_1h", "mtf_1d", "vol_buildup_ratio", "bar_vol_ratio",
        "eff_tod_rvol", "vwap", "natr_frac", "move_from_open_pct",
    ]  # fmt: skip
    moved = 0
    for event, before in zip(events, added, strict=True):
        # Rewrite every bar after the signal bar: no decision-time column may move.
        cut = event["signal_bar_close_ns"] - dq.MINUTE
        assert_causal(lambda b: en.decision_frame(b, ctx=ctx), frame, cut, frame_cols)
        (after,) = en.enrich_symbol_day([event], _rewrite_after(frame, cut), ctx=ctx)
        assert {k: after[k] for k in DECISION} == {k: before[k] for k in DECISION}
        moved += any(after[k] != before[k] for k in OUTCOME)
    assert moved  # the rewrite does reach the outcome columns, so the check is not vacuous


def test_the_causality_check_catches_a_leaky_feature() -> None:
    bars = synthetic_day()

    def leaky(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(pl.col("c").rolling_mean(5, center=True).alias("peek"))

    with pytest.raises(AssertionError, match="read a bar after the cut"):
        assert_causal(leaky, bars, _open_ns(DAY, 400), ["peek"])


def test_higher_timeframes_vote_only_after_their_own_bar_closes(cases: dict[str, Case]) -> None:
    frame, ctx, _, _ = cases["UP"]
    feat = en.decision_frame(frame, ctx=ctx).filter(pl.col("ny_day") == DAY)
    assert set(feat["mtf_1h"].drop_nulls()) == {"LONG", "SHORT"}
    rows = {int(r["close_m"]): r for r in feat.iter_rows(named=True)}
    # Bars open at 04:00 ET: the first 5m, 15m and 1h bars close at 04:05, 04:15 and 05:00.
    # The prior session in the frame warms the averages but never votes for the trade date.
    assert rows[244]["mtf_5m"] is None and rows[245]["mtf_5m"] is not None
    assert rows[254]["mtf_15m"] is None and rows[299]["mtf_1h"] is None
    for row in rows.values():
        for lbl in ("5m", "15m", "1h"):
            close_ns = row[f"iv_close_ns_{lbl}"]
            assert close_ns is None or close_ns <= row["t_close_ns"]
        prior = ctx.prior_close
        assert row["mtf_1d"] == (
            "LONG" if row["c"] > prior else "SHORT" if row["c"] < prior else None
        )
    late = date(2026, 10, 2)
    with pytest.raises((ValueError, disc.PreWallViolationError)):
        en.decision_frame(
            synthetic_day(day=late), ctx=en.PitContext("SYNTH", late, 99.0, 1e5, 0.02, 40)
        )
    with pytest.raises(ValueError, match="ending on the context trade date"):
        en.decision_frame(frame, ctx=en.PitContext("UP", PRIOR_DAYS[-1], 99.0, 1e5, 0.02, 40))


def test_dark_pool_share_is_prior_session_and_t_plus_one(cases: dict[str, Case]) -> None:
    taken = next(
        p
        for p in map(_event, _joined(cases["UP"]))
        if p.event_kind == "IGNITION" and dq.qualifies(p)
    )
    row = taken.model_dump()
    assert dq.qualifies(dq.Event.model_validate(row | {"trf_session": DAY.isoformat()})) is False
    assert dq.qualifies(dq.Event.model_validate(row | {"trf_ratio": 0.29})) is False
    assert dq.qualifies(dq.Event.model_validate(row | {"trf_ratio": None})) is False
    assert dq.qualifies(dq.Event.model_validate(row | {"mtf_1d": None})) is False
    with pytest.raises(ValueError, match="trf_available_ns after signal"):
        dq.Event.model_validate(row | {"trf_available_ns": taken.signal_bar_close_ns + 1})
    with pytest.raises(ValueError, match="feature_asof_ns after signal"):
        dq.Event.model_validate(row | {"feature_asof_ns": taken.signal_bar_close_ns + 1})


@pytest.mark.parametrize(
    "price,dvol,tier",
    [
        (250.0, 3e9, dq.T1),
        (25.0, 99e6, dq.T2),
        (12.0, 16e6, dq.T2),
        (9.99, 500e6, dq.T3),
        (40.0, 14.9e6, dq.T3),
        (250.0, None, dq.T3),
        (250.0, float("nan"), dq.T3),
    ],
)
def test_quality_tier_follows_adr_0039_and_missing_liquidity_is_tier_3(
    price: float, dvol: float | None, tier: str
) -> None:
    assert en.quality_tier(symbol="SYNTH", price=price, dvol_20d_pit=dvol) == tier


def test_leverage_ceilings_and_calibration_never_exceed_them() -> None:
    assert dq.leverage_ceiling(tier=dq.T1, session="RTH") == Decimal("4.00")
    assert dq.leverage_ceiling(tier=dq.T1, session="RTH", macro_aligned=False) == Decimal("1.00")
    assert dq.leverage_ceiling(tier=dq.T1, session="RTH", symbol="SOXL") == Decimal("1.00")
    assert dq.leverage_ceiling(tier=dq.T1, session="RTH", stressed=True) == Decimal("0.50")
    for session in dq.SESSIONS:
        assert dq.leverage_ceiling(tier=dq.T3, session=session) == Decimal("0.50")
        assert dq.leverage_ceiling(tier=dq.T2, session=session) == Decimal("2.00")
        if session != "RTH":
            assert dq.leverage_ceiling(tier=dq.T1, session=session) == Decimal("2.00")
        for tier in dq.TIERS.values():
            ceiling = dq.leverage_ceiling(tier=tier, session=session)
            for triggered in (0, 7, 8, 48, 5_000):
                for mean in (None, -1.0, 0.0, 3.0):
                    for promoted in (False, True):
                        fit = dq.calibrate_leverage(
                            tier=tier,
                            session=session,
                            triggered=triggered,
                            mean_bps_2x=mean,
                            promoted=promoted,
                        )
                        multiple = Decimal(fit.calibrated_multiple)
                        assert 0 <= multiple <= ceiling == Decimal(fit.ceiling)
                        # Earned only when promoted, with enough triggers and a positive mean.
                        eligible = promoted and triggered >= dq.MIN_EVENTS and (mean or 0) > 0
                        assert (multiple > 0) == eligible == (fit.basis == "SIX_GATE_PROMOTED")
    with pytest.raises(ValueError, match="above its ceiling"):
        dq.Leverage(
            ceiling="0.50",
            credibility_weight=0.5,
            calibrated_multiple="0.51",
            basis="SIX_GATE_PROMOTED",
        )
    assert (str(dq.K_PRIOR), dq.MIN_EVENTS, dq.DISARM_BELOW) == ("15", 8, 65.0)
    assert (dq.CLIMAX_BVR_MIN, dq.CLIMAX_WICK_MIN, dq.CLIMAX_EXTENSION_NATR_MIN) == (3.5, 0.35, 2.0)


Prices = list[tuple[float, float, float, float]]


def _exit(
    prices: Prices,
    side: dq.Direction = "LONG",
    session: str = "RTH",
    *,
    favorable_first: bool = False,
) -> dict[str, Any]:
    """Replay a hand-written path. Bar 0 is the signal bar; the entry is its close."""
    o, h, low, c = (np.asarray(col, dtype=float) for col in zip(*prices, strict=True))
    t_ns = np.asarray([_open_ns(DAY, 330 + i) for i in range(len(prices))], dtype=np.int64)
    arrays = dict(o=o, h=h, l=low, c=c, t_ns=t_ns, t_close_ns=t_ns + dq.MINUTE, ema5_1m=c, vwap=c)
    out = en.replay_exit(
        symbol="SYNTH",
        side=side,
        signal_idx=0,
        entry=float(c[0]),
        stop_frac=0.02,
        session=session,
        natr_daily=0.02,
        spread_bps=Decimal("8"),
        arrays=arrays,
        end_excl=len(prices),
        favorable_first=favorable_first,
    )
    assert out is not None
    return out


def _mirror(prices: Prices, around: float = 100.0) -> Prices:
    return [
        (2 * around - o, 2 * around - low, 2 * around - h, 2 * around - c)
        for o, h, low, c in prices
    ]


FLAT = (100.0, 100.05, 99.95, 100.0)
RALLY = [FLAT] + [(100.0 + i, 101.0 + i, 99.9 + i, 101.0 + i) for i in range(4)]
PATHS: dict[str, Prices] = {
    "winner": [*RALLY, (104.0, 104.1, 102.0, 102.2), FLAT],
    "loser": [FLAT, (100.0, 100.1, 97.0, 97.5), FLAT],
    "cut": [FLAT, (100.0, 100.0, 99.2, 99.3)]
    + [(99.3, 99.35, 99.2, 99.3)] * 3
    + [(99.3, 99.3, 90.0, 90.0), FLAT],
}


def test_managed_exit_paths_on_both_legs() -> None:
    winner = _exit(PATHS["winner"])
    assert winner["exit_cause"] in ("TRAIL_STOP", "FAST_SELL_GAIN_PROTECT")
    assert winner["replay_mfe_r"] >= 1 and winner["gain_protect_triggered"]
    assert winner["realized_r"] > 0 and not winner["stop_first"]
    assert winner["gain_protect_saved_bps"] > 0 and winner["gain_arm_r"] == "1"

    loser = _exit(PATHS["loser"])
    assert loser["exit_cause"] == "HARD_STOP" and loser["stop_first"]
    assert loser["realized_r"] == pytest.approx(-1.0, abs=0.02)
    assert "trail_required_pct" not in loser and loser["replay_mfe_r"] < 1

    cut = _exit(PATHS["cut"])
    assert cut["exit_cause"] == "ADVERSE_CUT" and cut["adverse_cut_saved_bps"] > 0
    assert -1.0 < cut["realized_r"] < 0

    # A short on the mirrored path has the same outcome in R, with signs and extremes swapped.
    # Trails are a percent of the favorable extreme, which sits at 104 on one leg and 96 on
    # the other, so the two exits differ by a few cents: 0.05R is that geometry, not a sign.
    for name, path in PATHS.items():
        long, short = _exit(path), _exit(_mirror(path), side="SHORT")
        assert short["exit_cause"] == long["exit_cause"], name
        for key in ("realized_r", "mae_r", "replay_mfe_r"):
            assert short[key] == pytest.approx(long[key], abs=0.05), (name, key)
        for key in (
            "stop_first",
            "gain_protect_triggered",
            "fast_sell",
            "adverse_flip",
            "lead_bars",
        ):
            assert short[key] == long[key], (name, key)
        assert (short["gain_protect_saved_bps"] > 0) == (long["gain_protect_saved_bps"] > 0)

    # The managed stop is the engine's session cap: tighter than the exporter's 2% after hours.
    after = _exit(PATHS["loser"], session="AFTER_HOURS")
    assert after["managed_stop_frac"] == pytest.approx(0.015)
    assert after["realized_r"] == pytest.approx(-0.75, abs=0.02)  # in the exporter's R

    from tier0_sota.live import execution

    assert en.ADVERSE_CUT_MIN_CLOSES == execution.ADVERSE_BELOW_ENTRY_MIN_TICKS


def test_situation_presets_stay_inside_risk_caps_and_name_missing_sessions(
    cases: dict[str, Case],
) -> None:
    row = next(
        _event(r).model_dump() for r in _joined(cases["UP"]) if r["event_kind"] == "IGNITION"
    )
    wide: dict[str, Any] = dict(
        trail_required_pct="0.09",
        gain_arm_r="1",
        gain_lock_r="0.2",
        adverse_cut_r="0.4",
        fast_sell_trigger_r="0.6",
        ema_vwap_break_bars=3,
    )
    many = [
        row | wide | {"event_id": f"{row['event_id']}-{i}", "signal_bar_close_ns": ts}
        for i, ts in enumerate(
            range(int(row["signal_bar_close_ns"]), int(row["signal_bar_close_ns"]) + 9)
        )
    ]
    _, presets = dq.build(many, source="TABLE2")
    by_status: dict[str, list[dq.SituationPreset]] = {}
    for s in presets.situations:
        by_status.setdefault(s.status, []).append(s)
    assert len(presets.situations) == 3 * 2 * 4 * 3
    assert {s.session for s in by_status["NOT_VALIDATED_NO_PREWALL_BARS"]} >= {"OVERNIGHT"}
    (fitted,) = by_status["CALIBRATED_SHADOW"]
    meta = fitted.calibration_metadata
    assert meta is not None and meta.min_trailing_evidence_q95 == "0.09"
    assert Decimal(meta.min_trailing_pct) <= MAX_STOP_LOSS_PCT
    assert meta.spread_evidence == "NONE_TIER_OR_COLLAR_CEILING" and meta.winners == 9
    assert all(s.calibration_metadata is None for s in by_status[dq.MISSING])


def _write_lake(root: Path, symbols: dict[str, tuple[bool, float]], sessions: list[date]) -> None:
    for i, day in enumerate(sessions):
        folder = root / script.BARS / day.isoformat()
        folder.mkdir(parents=True)
        frames = [
            synthetic_day(
                sym,
                day=day,
                seed=i * 31 + n,
                up=up,
                base=base,
                climax=day == sessions[-1],
                quiet=day != sessions[-1],
            )
            for n, (sym, (up, base)) in enumerate(symbols.items())
        ]
        pl.concat(frames).sort("symbol", "t_ns").write_parquet(folder / "chunk-000.parquet")
    table = root / script.SHORT_VOLUME
    table.parent.mkdir(parents=True)
    days = [*sessions, date(2026, 10, 2)]  # a FINRA day after the FIT end, never returned
    # The busy day's own volume is absurd on purpose: a decision that read it, instead of the
    # prior session's, would get a share above 1 and so no share at all.
    pl.DataFrame(
        [
            dict(
                day=day.isoformat(),
                symbol=sym,
                total_volume=9e9 if day >= sessions[-1] else 100_000.0,
            )
            for day in days
            for sym in [*symbols, "OTHER"]
        ]
    ).write_parquet(table)


def test_enrichment_of_a_real_exporter_run_reads_nothing_after_fit(tmp_path: Path) -> None:
    calendar = disc.get_xnys_calendar()
    last = date(2026, 9, 30)
    sessions = [s.date() for s in calendar.sessions_window(str(last), -24)]
    symbols = {"UPPER": (True, 420.0), "DOWNR": (False, 80.0)}
    _write_lake(tmp_path, symbols, sessions)
    # A partition after the FIT end that would fail loudly if anything opened it.
    poison = tmp_path / script.BARS / "2026-10-02"
    poison.mkdir()
    (poison / "chunk-000.parquet").write_text("not parquet")

    # The events come from the Table-2 exporter itself, run on the synthetic lake.
    out = tmp_path / "studies" / "events.parquet"
    exported = exporter.export_table2_playback_events(
        events_parquet=out, mode="lake", data_root=tmp_path
    )
    events, sidecar = exporter.read_verified_table2_export(out)
    assert sidecar["window"] == "FIT" and exported.row_count == events.height > 0
    busy = events.filter(pl.col("trade_date") == last)["event_id"].to_list()
    early = events.filter(pl.col("trade_date") < sessions[20])["event_id"].to_list()
    assert busy and len(busy) + len(early) == events.height

    lake = script.Lake(tmp_path)
    with pytest.raises(ValueError, match="never opened"):
        lake.bars(date(2026, 10, 2), ["UPPER"])
    with pytest.raises(ValueError, match="never listed"):
        lake.days(date(2026, 10, 2))
    late = events.with_columns(pl.lit(date(2026, 10, 2)).alias("trade_date"))
    with pytest.raises(ValueError, match="at or before the FIT end"):
        script.build_enrichment(lake, late, code_commit="x")
    # The FINRA file holds rows on both sides of the cutoff; the scan returns none after it,
    # none for a symbol outside the set, and the receipt records the predicate it used.
    with pytest.raises(ValueError, match="never read"):
        lake.off_exchange_volume(sessions[0], date(2026, 10, 2), ["UPPER"])
    finra = script.Lake(tmp_path)
    seen = finra.off_exchange_volume(sessions[0], last, ["UPPER", "DOWNR"])
    assert seen["day"].max() == last.isoformat() and set(seen["symbol"]) == {"UPPER", "DOWNR"}
    assert seen.height == 2 * len(sessions)
    noted = finra.receipt[str(tmp_path / script.SHORT_VOLUME)]
    assert noted["filter_inside_scan"] is True and noted["largest_day_returned"] == "2026-09-30"
    assert f"day BETWEEN '{sessions[0]}' AND '2026-09-30'" in noted["scan_filter"]
    cut = finra.off_exchange_volume(sessions[0], sessions[3], ["UPPER"])
    assert cut["day"].max() == sessions[3].isoformat() and cut.height == 4

    frame, opposite, stats = script.build_enrichment(lake, events, code_commit="x")
    assert frame["event_id"].to_list() == sorted(events["event_id"].to_list())
    assert frame.columns == list(en.ENRICHMENT_SCHEMA)
    assert stats["event_days"] == events["trade_date"].n_unique()
    status = dict(frame.select("event_id", "enrichment_status").iter_rows())
    # An event with fewer than 20 sessions behind it is kept and marked, never dropped.
    assert {status[e] for e in busy} == {"OK"}
    assert {status[e] for e in early} <= {"THIN_HISTORY"}
    done = frame.filter(pl.col("enrichment_status") == "OK")
    assert set(done["quality_tier"]) == {dq.T3}  # no liquidity table: thin history, Tier 3
    # Dark-pool share: the prior session's FINRA volume, usable from the next session on.
    assert done["trf_ratio"].null_count() == 0 and done["trf_ratio"].is_between(0, 1).all()
    assert set(done["trf_session"]) == {sessions[-2].isoformat()}
    assert set(done["trf_available_ns"]) == {_open_ns(last, 0)}
    bars_seen = lake.receipt[str(tmp_path / script.BARS)]
    assert bars_seen["max_timestamp_read"] == "2026-09-30T20:00:00-04:00"
    assert bars_seen["files_read"] == len(sessions)
    assert lake.receipt[str(tmp_path / script.SHORT_VOLUME)]["max_timestamp_read"] == "2026-09-30"
    # The sensitivity file: same events and decision columns, the opposite same-bar booking.
    assert opposite["event_id"].to_list() == frame["event_id"].to_list()
    assert set(done["same_bar_booking"]) == {"ADVERSE_FIRST"}
    assert set(opposite["same_bar_booking"].drop_nulls()) == {"FAVORABLE_FIRST"}
    assert opposite.select(DECISION).equals(frame.select(DECISION))
    shares = script.same_bar_dependence(events, frame)
    assert {(r["session"], r["direction"]) for r in shares} == set(
        events.filter(pl.col("trade_date") == last).select("session", "direction").iter_rows()
    )
    assert sum(r["events"] for r in shares) == done.height
    assert sum(r["rule_dependent"] for r in shares) == int(done["same_bar_rule_dependent"].sum())
    for r in shares:
        assert 0 <= r["label_hit_dependent"] <= r["rule_dependent"] <= r["events"]
        assert 0 <= r["exit_dependent"] <= r["rule_dependent"]
    check = script.crosscheck(events, events.select(script.OUTCOME_COLUMNS), frame)
    assert check["ignition_replay_mfe_r_max_abs_diff"] < 1e-9
    assert check["reversal_hit_agreement"] == 1.0
    assert check["reversal_climax_bar_located"] > 0

    # A symbol with too little history is kept, marked and left out by the consumer.
    short_lake = tmp_path / "short"
    _write_lake(short_lake, symbols, sessions[-5:])
    few, _, _ = script.build_enrichment(script.Lake(short_lake), events, code_commit="x")
    assert {"THIN_HISTORY"} <= set(few["enrichment_status"]) <= {"THIN_HISTORY", "NO_BARS"}
    assert few.drop("event_id", "enrichment_status", "enrichment_code_commit").null_count().row(
        0
    ) == (few.height,) * (len(en.ENRICHMENT_SCHEMA) - 3)

    added = tmp_path / "enrichment.parquet"
    frame.write_parquet(added)
    from scripts.build_decision_quality_and_24x5_preset_manifest import (
        read_joined,
        sensitivity_evidence,
    )

    assert read_joined(out, added).same_bar_booking == "ADVERSE_FIRST"
    assert read_joined(out).same_bar_booking == "ADVERSE_FIRST"
    other = tmp_path / "sensitivity.parquet"
    opposite.write_parquet(other)
    flipped = read_joined(out, other)
    assert flipped.same_bar_booking == "FAVORABLE_FIRST"
    # A file whose rows name both bookings is refused.
    every_other = pl.int_range(pl.len()) % 2 == 0
    frame.with_columns(
        pl.when(every_other & pl.col("same_bar_booking").is_not_null())
        .then(pl.lit("FAVORABLE_FIRST"))
        .otherwise(pl.col("same_bar_booking"))
        .alias("same_bar_booking")
    ).write_parquet(tmp_path / "mixed.parquet")
    with pytest.raises(ValueError, match="mixes or misnames"):
        read_joined(out, tmp_path / "mixed.parquet")
    rebooked, _ = dq.build(flipped.rows, source="TABLE2", n_trials_total=4)
    summary = sensitivity_evidence(rebooked, None, flipped)
    assert summary["sensitivity_only"] is True and summary["same_bar_booking"] == "FAVORABLE_FIRST"
    assert "presets" not in summary and "situations" not in summary
    assert not any({"leverage", "prior_hit_rate"} & set(cell) for cell in summary["cohorts"])
    assert summary["guard_counts"]["rows_checked"] == events.height
    assert not any(n for name, n in summary["guard_counts"].items() if name != "rows_checked")
    assert sum(summary["control_pair_counts"].values()) == summary["triggered"]
    rows, skipped, guards, *_ = read_joined(out, added)
    assert len(rows) == len(busy) and sum(skipped.values()) == len(early)
    assert set(skipped) <= {"THIN_HISTORY"} and guards["rows_checked"] == events.height
    few.write_parquet(added)
    none, left_out, *_ = read_joined(out, added)
    assert none == [] and sum(left_out.values()) == events.height
    # An enrichment that renames an exporter column or misses an event is refused.
    frame.with_columns(pl.lit(1.0).alias("natr_pit")).write_parquet(added)
    with pytest.raises(ValueError, match="share only event_id"):
        read_joined(out, added)
    frame.head(frame.height - 1).write_parquet(added)
    with pytest.raises(ValueError, match="exactly the export's event ids"):
        read_joined(out, added)

    score, presets = dq.build(rows, source="TABLE2", n_trials_total=4)
    assert score.n_trials_total == 4 and {c.direction for c in score.cohorts} == {"LONG", "SHORT"}
    assert {c.kind for c in score.cohorts} == {"IGNITION", "REVERSAL"}
    for cell in score.cohorts:
        assert Decimal(cell.leverage.calibrated_multiple) <= Decimal(cell.leverage.ceiling)
        assert Decimal(cell.leverage.ceiling) == Decimal("0.50")
        assert not any(f.gates.hftbacktest_l1_markout or f.promoted for f in cell.falsification)
    assert presets.promotion_eligible is False
    json.dumps(score.model_dump(mode="json"), allow_nan=False)


def test_same_bar_booking_is_adverse_first_and_the_opposite_is_only_a_sensitivity(
    cases: dict[str, Case],
) -> None:
    # One bar touches both the 2% stop (98) and +1R (102): the order inside it is unknowable.
    both = [FLAT, (100.0, 102.5, 97.5, 100.0), FLAT]
    booked = _exit(both)
    assert booked["exit_cause"] == "HARD_STOP" and booked["stop_first"] is True
    assert booked["replay_hit_1r"] is False and booked["realized_r"] == pytest.approx(
        -1.0, abs=0.02
    )
    rebooked = _exit(both, favorable_first=True)
    assert rebooked["replay_hit_1r"] is True and rebooked["stop_first"] is False
    assert rebooked["exit_cause"] == "TRAIL_STOP" and rebooked["realized_r"] > 0
    short, short_rebooked = (
        _exit(_mirror(both), side="SHORT", favorable_first=flag) for flag in (False, True)
    )
    assert (short["replay_hit_1r"], short_rebooked["replay_hit_1r"]) == (False, True)
    assert short["exit_cause"] == "HARD_STOP" and short_rebooked["realized_r"] > 0
    # A stop bar whose high is above entry moves only the excursion under the other booking;
    # a path with no bar that touches both an adverse and a favorable level does not move.
    moved = {"loser": {"replay_mfe_r", "lead_bars"}, "cut": set()}
    for name, expected in moved.items():
        first, second = _exit(PATHS[name]), _exit(PATHS[name], favorable_first=True)
        assert {k for k in en.BOOKING_SENSITIVE if first[k] != second[k]} == expected, name

    # On whole symbol-days the three flags say exactly what differs between the two files.
    for frame, ctx, events, added in cases.values():
        primary, opposite = en.enrich_symbol_day_both_bookings(events, frame, ctx=ctx)
        assert [
            {k: v for k, v in row.items() if k != "enrichment_code_commit"} for row in primary
        ] == [{k: v for k, v in row.items() if k != "enrichment_code_commit"} for row in added]
        for a, b in zip(primary, opposite, strict=True):
            assert (a["same_bar_booking"], b["same_bar_booking"]) == (
                "ADVERSE_FIRST",
                "FAVORABLE_FIRST",
            )
            assert {k: a[k] for k in DECISION} == {k: b[k] for k in DECISION}
            differs = any(a[k] != b[k] for k in en.BOOKING_SENSITIVE)
            assert a["same_bar_rule_dependent"] is b["same_bar_rule_dependent"] is differs
            exit_differs = any(a[k] != b[k] for k in ("exit_price", "exit_ns", "exit_cause"))
            assert a["exit_depends_on_booking"] is b["exit_depends_on_booking"] is exit_differs
            hit_differs = a["replay_hit_1r"] != b["replay_hit_1r"]
            assert (
                a["label_hit_depends_on_booking"]
                is b["label_hit_depends_on_booking"]
                is hit_differs
            )
            assert not hit_differs or differs


def test_a_prewall_export_is_refused_on_metadata_before_any_row_is_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow.parquet as pq

    late = tmp_path / "studies" / "prewall.parquet"
    exporter.export_table2_playback_events(
        events_parquet=late,
        mode="smoke",
        data_root=tmp_path,
        max_symbols=1,
        cutoff_date="2026-10-15",
        allow_holdout=True,
    )
    fit = tmp_path / "studies" / "fit.parquet"
    exporter.export_table2_playback_events(
        events_parquet=fit, mode="smoke", data_root=tmp_path, max_symbols=1
    )
    stated = json.loads(exporter.table2_events_sidecar_path(late).read_text())
    assert stated["window"] == "PREWALL" and stated["cutoff_close_utc_ns"] > dq.FIT_NS

    # Every way a row of the export can be decoded, and what each call projected.
    decoded: list[tuple[str, tuple[str, ...]]] = []

    def spy(owner: Any, name: str) -> None:
        real = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            decoded.append((name, tuple(kwargs.get("columns") or ())))
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)

    spy(pq.ParquetFile, "iter_batches")
    spy(pq.ParquetFile, "read")
    spy(pq.ParquetFile, "read_row_group")
    spy(pq, "read_table")
    spy(pl, "read_parquet")
    spy(pl, "scan_parquet")

    # The command line refuses the PREWALL export with exit 2 and decodes nothing on the way.
    monkeypatch.setattr(pl, "thread_pool_size", lambda: 1)
    argv = ["enrich", "--data-root", str(tmp_path), "--output-dir", "/tmp/noesis-never-made"]  # noqa: S108
    monkeypatch.setattr("sys.argv", [*argv, "--events-parquet", str(late)])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 2 and decoded == []
    with pytest.raises(ValueError, match="not a FIT export"):
        script.read_fit_export(late)
    assert decoded == []

    # A FIT export: the row clocks first and alone, then the exporter's own verification
    # (which decodes every column), then the inputs, and the exporter's outcomes last.
    events, outcomes, sidecar, checked, named = script.read_fit_export(fit)
    assert sidecar["window"] == "FIT" and events.height == outcomes.height > 0
    assert checked == dict(rows_checked=events.height, rows_outside_fit=0)
    assert events.columns == list(script.INPUT_COLUMNS) and named == str(fit.resolve())
    assert outcomes.columns == list(script.OUTCOME_COLUMNS)
    assert decoded == [
        ("read_parquet", script.CLOCK_COLUMNS),
        ("iter_batches", ()),
        ("read_parquet", script.INPUT_COLUMNS),
        ("read_parquet", script.OUTCOME_COLUMNS),
    ]
    outcome_names = {"mfe_r", "reversal_hit", "hit_1r", "mae_r"}
    assert not outcome_names & {*script.CLOCK_COLUMNS, *script.INPUT_COLUMNS}

    # A file that says FIT but holds a later clock. Its footer statistics refuse it before a
    # row is decoded; with the statistics stripped it is refused for not stating them.
    table = pq.read_table(fit)
    position = table.schema.get_field_index("label_end_ns")
    moved = pl.from_arrow(table["label_end_ns"]).to_numpy().copy()
    moved[-1] = dq.FIT_NS + dq.MINUTE
    tampered = table.set_column(position, table.schema.field(position), [moved])
    for statistics, reason in ((True, "after the FIT cutoff"), (False, "clock statistics")):
        forged = tmp_path / "studies" / f"forged-{statistics}.parquet"
        pq.write_table(tampered, forged, write_statistics=statistics)
        exporter.table2_events_sidecar_path(forged).write_text(json.dumps(sidecar))
        decoded.clear()
        with pytest.raises(ValueError, match=reason):
            script.read_fit_export(forged)
        assert decoded == []
    # The row count itself, on a clock-only frame: one late label end, then null clocks.
    clocks = pl.read_parquet(fit, columns=list(script.CLOCK_COLUMNS))
    assert script.rows_outside_fit(clocks) == 0
    late_row = clocks.with_columns(pl.lit(dq.FIT_NS + 1).alias("label_end_ns")).head(1)
    assert script.rows_outside_fit(pl.concat([clocks, late_row])) == 1
    no_date = clocks.with_columns(pl.lit(None, dtype=pl.Date).alias("trade_date"))
    assert script.rows_outside_fit(no_date) == clocks.height


def _bars(opens: list[int], price: float = 100.0) -> pl.DataFrame:
    n = len(opens)
    return pl.DataFrame(
        dict(symbol=["SYNTH"] * n, t_ns=opens, o=[price] * n, h=[price + 1.0] * n)
        | dict(l=[price - 1.0] * n, c=[price + 0.5] * n, v=[1000.0] * n)
    )


def partition(root: Path, day: date, opens: list[int]) -> Path:
    folder = root / script.BARS / day.isoformat()
    folder.mkdir(parents=True)
    _bars(opens).write_parquet(folder / "chunk-000.parquet")
    return folder / "chunk-000.parquet"


def test_a_partition_holding_another_day_or_a_bar_after_fit_is_rejected_on_its_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean, mixed, last = date(2026, 9, 29), date(2026, 9, 30), dq.FIT_DAY
    partition(tmp_path, clean, [_open_ns(clean, 330), _open_ns(clean, 959)])
    partition(tmp_path, mixed, [_open_ns(mixed, 330), _open_ns(clean, 331)])  # yesterday's bar
    # The reviewer's case: an October 1 partition with one of its own bars and one of October 2.
    partition(tmp_path, last, [_open_ns(last, 330), _open_ns(date(2026, 10, 2), 330)])

    projected: list[list[str]] = []
    read = pl.read_parquet

    def spy(source: Any, **kwargs: Any) -> pl.DataFrame:
        projected.append(list(kwargs["columns"]))
        return read(source, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", spy)
    prices = ["symbol", "t_ns", "o", "h", "l", "c", "v"]
    lake = script.Lake(tmp_path)
    assert lake.bars(last, ["SYNTH"]) is None and lake.bars(mixed, ["SYNTH"]) is None
    assert projected == [["t_ns"], ["t_ns"]]  # no price or volume column was read
    kept = lake.bars(clean, ["SYNTH"])
    assert kept is not None and kept.height == 2 and projected[2:] == [["t_ns"], prices]
    noted = lake.receipt[str(tmp_path / script.BARS)]
    assert noted["rows_read"] == 2 and noted["files_read"] == 1
    check = noted["partition_clock_check"]
    assert check["partitions_checked"] == 3 and check["partitions_rejected"] == 2
    assert check["rows_checked"] == 6
    assert check["rows_outside_their_day"] == 2 and check["rows_after_fit"] == 1
    assert check["latest_bar_close_accepted"] == "2026-09-29T20:00:00-04:00"
    assert check["rejected"] == [
        dict(partition="2026-10-01", rows=2, rows_outside_its_day=1, rows_after_fit=1),
        dict(partition="2026-09-30", rows=2, rows_outside_its_day=1, rows_after_fit=0),
    ]

    # The last FIT bar closes exactly at the cutoff and is kept. A bar that opens at the
    # cutoff is still October 1 in New York, and it is refused for closing after FIT.
    edge, over = tmp_path / "edge", tmp_path / "over"
    partition(edge, last, [_open_ns(last, 959)])
    partition(over, last, [_open_ns(last, 959), _open_ns(last, 960)])
    assert _open_ns(last, 959) + dq.MINUTE == dq.FIT_NS
    final = script.Lake(edge)
    closing = final.bars(last, ["SYNTH"])
    assert closing is not None and closing.height == 1
    assert final.receipt[str(edge / script.BARS)]["partition_clock_check"]["rows_after_fit"] == 0
    blank = tmp_path / "blank"
    partition(blank, last, [_open_ns(last, 959)])
    chunk = blank / script.BARS / last.isoformat() / "chunk-001.parquet"
    read(chunk.with_name("chunk-000.parquet")).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("t_ns")
    ).write_parquet(chunk)
    assert script.Lake(blank).bars(last, ["SYNTH"]) is None  # a bar without a clock
    beyond = script.Lake(over)
    assert beyond.bars(last, ["SYNTH"]) is None
    assert beyond.receipt[str(over / script.BARS)]["partition_clock_check"]["rejected"] == [
        dict(partition="2026-10-01", rows=2, rows_outside_its_day=0, rows_after_fit=1)
    ]

    # An event on a rejected day is kept, and it says why it has no enrichment.
    table = tmp_path / script.SHORT_VOLUME
    table.parent.mkdir(parents=True)
    pl.DataFrame(dict(day=[clean.isoformat()], symbol=["SYNTH"], total_volume=[1.0])).write_parquet(
        table
    )
    events = pl.DataFrame(
        [
            dict(event_id=f"e{i}", symbol="SYNTH", event_kind="IGNITION", direction="LONG")
            | dict(session="RTH", trade_date=day, signal_bar_close_ns=_open_ns(day, 331))
            | dict(label_end_ns=_open_ns(day, 391), entry_price=100.5, stop_frac=0.02)
            | dict(dvol_20d_pit=1e6)
            for i, day in enumerate((clean, mixed, last))
        ]
    )
    frame, opposite, _ = script.build_enrichment(script.Lake(tmp_path), events, code_commit="x")
    for booked in (frame, opposite):
        assert dict(booked.select("event_id", "enrichment_status").iter_rows()) == dict(
            e0="THIN_HISTORY", e1="PARTITION_REJECTED", e2="PARTITION_REJECTED"
        )


def test_the_two_minute_control_enters_on_the_bar_at_that_minute_or_has_no_price(
    cases: dict[str, Case],
) -> None:
    frame, ctx, events, added = cases["UP"]
    e, x = events[0], added[0]
    at = e["signal_bar_close_ns"] + en.CONTROL_DELAY_BARS * dq.MINUTE
    exact = frame.filter(pl.col("t_ns") == at)
    assert exact.height == 1 and x["enrichment_status"] == "OK"
    assert (x["delayed_entry_ns"], x["delayed_entry_price"]) == (at, exact["o"][0])

    # The reviewer's probe: no bar opens at the control minute. The decision is kept, and it
    # has no control: the next bar's open is not a price at that clock.
    gapped = frame.filter(pl.col("t_ns") != at)
    later = gapped.filter(pl.col("t_ns") > at)["o"][0]
    for booked in en.enrich_symbol_day_both_bookings(events, gapped, ctx=ctx):
        again = {y["event_id"]: y for y in booked}
        y = again[e["event_id"]]
        assert y["enrichment_status"] == "OK" and y["exit_price"] is not None
        assert (y["delayed_entry_ns"], y["delayed_entry_price"]) == (None, None), later
        # Every other decision whose own control minute still has its bar keeps its control.
        kept = 0
        for other in events:
            minute = other["signal_bar_close_ns"] + en.CONTROL_DELAY_BARS * dq.MINUTE
            row = again[other["event_id"]]
            if row["enrichment_status"] == "OK" and minute != at:
                assert row["delayed_entry_ns"] == minute and row["delayed_entry_price"] > 0
                kept += 1
        assert kept
    parsed = _event(e | again[e["event_id"]])
    assert dq.returns(parsed, 2) is not None and dq.returns(parsed, 2, delayed=True) is None


def test_a_missing_control_never_unscores_a_decision_that_has_a_forward_bar(
    cases: dict[str, Case],
) -> None:
    frame, ctx, events, added = cases["UP"]
    e = events[0]
    signal = e["signal_bar_close_ns"]
    at = signal + en.CONTROL_DELAY_BARS * dq.MINUTE
    assert added[0]["enrichment_status"] == "OK" and added[0]["delayed_entry_ns"] == at

    def enriched(minutes: float, bars: pl.DataFrame = frame) -> list[dict[str, Any]]:
        short = e | {"label_end_ns": signal + int(minutes * dq.MINUTE)}
        first, second = en.enrich_symbol_day_both_bookings([short], bars, ctx=ctx)
        return [short | first[0], short | second[0]]

    # The reviewer's first case: a four-minute label horizon with only the exact +2 minute
    # bar deleted. Three forward bars are left; the decision is scored and has no control.
    gapped = frame.filter(pl.col("t_ns") != at)
    inside = gapped.filter(pl.col("t_ns").is_between(signal, signal + 3 * dq.MINUTE))
    assert inside.height == 3
    for row in enriched(4, gapped):
        assert row["enrichment_status"] == "OK" and row["exit_price"] > 0
        assert signal <= row["exit_ns"] <= row["label_end_ns"]
        assert (row["delayed_entry_ns"], row["delayed_entry_price"]) == (None, None)
        assert dq.control_state(_event(row)) == "NO_CONTROL_BAR"
        assert dq.returns(_event(row), 2) is not None

    # The reviewer's second case: a three-minute horizon whose last bar is the exact control
    # bar. The decision is scored, the control is recorded at that bar's open, and the shared
    # predicate decides the pair from the two clocks.
    control_bar = frame.filter(pl.col("t_ns") == at)
    for row in enriched(3):
        assert row["enrichment_status"] == "OK" and row["exit_price"] > 0
        assert (row["delayed_entry_ns"], row["delayed_entry_price"]) == (at, control_bar["o"][0])
        state = dq.control_state(_event(row))
        if row["exit_ns"] > at:
            assert state == "EXECUTABLE" and dq.returns(_event(row), 2, delayed=True) is not None
        else:
            assert state == ("AT_EXIT" if row["exit_ns"] == at else "AFTER_EXIT")
    held = enriched(3)[0]
    assert (held["exit_cause"], held["exit_ns"]) == ("LABEL_END", held["label_end_ns"])
    assert dq.control_state(_event(held)) == "EXECUTABLE"

    # A two-minute horizon ends before the control bar closes: scored, and no control, because
    # that bar is outside the decision's own label window.
    for row in enriched(2):
        assert row["enrichment_status"] == "OK" and row["exit_ns"] <= row["label_end_ns"]
        assert (row["delayed_entry_ns"], row["delayed_entry_price"]) == (None, None)
    # One forward bar is enough for the replay, by its own requirement.
    assert enriched(1)[0]["enrichment_status"] == "OK"
    # No bar after the signal bar closes inside the window: nothing to replay. The status says
    # that, not that a control is missing, and no outcome column is filled.
    for row in enriched(0.5):
        assert row["enrichment_status"] == "NO_REPLAY_PATH"
        assert all(row[name] is None for name in (*OUTCOME, "delayed_entry_ns"))
    # Whether a decision is scored is the replay's call alone: with every bar present and with
    # its control bar deleted, this decision is held to the same label-end exit.
    exit_columns = ("exit_price", "exit_ns", "exit_cause", "realized_r")
    for whole, holed in zip(enriched(4), enriched(4, gapped), strict=True):
        assert {k: whole[k] for k in exit_columns} == {k: holed[k] for k in exit_columns}
        assert whole["delayed_entry_ns"] == at and whole["delayed_entry_price"] > 0


def _fit_export(root: Path, name: str = "fit") -> tuple[Path, Path, dict[str, Any]]:
    """A FIT export written by the exporter itself, its sidecar path and its sidecar."""
    path = root / "studies" / f"{name}.parquet"
    exporter.export_table2_playback_events(
        events_parquet=path, mode="smoke", data_root=root, max_symbols=1
    )
    sidecar = exporter.table2_events_sidecar_path(path)
    return path, sidecar, json.loads(sidecar.read_text())


def _republish(table: Any, path: Path, stated: dict[str, Any], *, damage: bool) -> list[str]:
    """Write `table` as an export whose sidecar matches its bytes; optionally damage it.

    With `damage`, only the clock columns stay decodable. The footer keeps statistics for
    the three clocks the reader demands them of, and for nothing else.
    """
    import pyarrow.parquet as pq

    footer_clocks = ("trade_date", "signal_bar_close_ns", "label_end_ns")
    pq.write_table(table, path)
    damaged = (
        damage_pages(path, frozenset(script.CLOCK_COLUMNS), statistics=footer_clocks)
        if damage
        else []
    )
    refreshed = stated | dict(
        events_parquet_bytes=path.stat().st_size,
        events_parquet_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    exporter.table2_events_sidecar_path(path).write_text(json.dumps(refreshed))
    return damaged


def test_the_export_row_clocks_are_checked_before_the_verifier_decodes_any_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow.parquet as pq

    fit, _, stated = _fit_export(tmp_path)
    table = pq.read_table(fit)
    assert table.num_rows > 1 and stated["window"] == "FIT"
    signal = table.schema.get_field_index("signal_bar_close_ns")
    ends = pl.from_arrow(table["label_end_ns"]).to_numpy()
    moved = pl.from_arrow(table["signal_bar_close_ns"]).to_numpy().copy()
    # The reviewer's row: a signal clock equal to its own label end. Every footer extreme is
    # still admissible, and the sidecar's byte count and SHA-256 match the forged file.
    moved[0] = ends[0]
    assert moved.max() <= dq.FIT_NS
    forged_table = table.set_column(signal, table.schema.field(signal), [moved])

    decoded: list[tuple[str, tuple[str, ...]]] = []

    def spy(owner: Any, name: str) -> None:
        real = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            decoded.append((name, tuple(kwargs.get("columns") or ())))
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)

    forged = tmp_path / "studies" / "forged.parquet"
    _republish(forged_table, forged, stated, damage=False)
    for owner, name in ((pq.ParquetFile, "iter_batches"), (pq.ParquetFile, "read")):
        spy(owner, name)
    for owner, name in ((pq, "read_table"), (pl, "read_parquet"), (pl, "scan_parquet")):
        spy(owner, name)
    with pytest.raises(ValueError, match="1 Table-2 rows carry a clock outside FIT"):
        script.read_fit_export(forged)
    # One read happened, it projected the clock columns, and no outcome column is among them.
    assert decoded == [("read_parquet", script.CLOCK_COLUMNS)]
    assert not {"mfe_r", "reversal_hit", "hit_1r", "hit_2r", "survived"} & set(script.CLOCK_COLUMNS)
    monkeypatch.undo()

    # The same refusal when nothing but the clock columns can be decoded at all: the data
    # pages of the other eighteen columns are unreadable.
    blind = tmp_path / "studies" / "blind.parquet"
    damaged = _republish(forged_table, blind, stated, damage=True)
    assert len(damaged) == len(exporter.TABLE2_EVENTS_COLUMNS) - len(script.CLOCK_COLUMNS)
    assert {"mfe_r", "reversal_hit", "entry_price", "event_id"} <= set(damaged)
    with pytest.raises(ValueError, match="1 Table-2 rows carry a clock outside FIT"):
        script.read_fit_export(blind)
    # A null clock, and a label end past the cutoff the export itself declares, are refused
    # the same way: by the reader, before any damaged page is met.
    nulled = pl.Series([None, *moved[1:].tolist()], dtype=pl.Int64)
    no_clock = table.set_column(signal, table.schema.field(signal), nulled.to_arrow())
    _republish(no_clock, blind, stated, damage=True)
    with pytest.raises(ValueError, match="1 Table-2 rows carry a clock outside FIT"):
        script.read_fit_export(blind)
    earlier = stated | {"cutoff_close_utc_ns": int(ends.max()) - 1}
    _republish(table, blind, earlier, damage=True)
    with pytest.raises(ValueError, match="Table-2 rows carry a clock outside FIT"):
        script.read_fit_export(blind)

    # The control: the same damage with every clock valid. The clock pass succeeds, and the
    # exporter's verifier then fails on the damaged pages, so the damage is real.
    _republish(table, blind, stated, damage=True)
    with pytest.raises(Exception, match="(?i)zstd|decompress|corrupt|page") as broken:
        script.read_fit_export(blind)
    assert not isinstance(broken.value, ValueError)
    # Undamaged, the same table is read whole.
    _republish(table, blind, stated, damage=False)
    assert script.read_fit_export(blind).events.height == table.num_rows

    # A writer that ignores the lock puts another valid generation at the path after the
    # clock check. The verifier accepts that file; the reader refuses, because it is not the
    # file whose clocks were checked.
    other, other_sidecar, _ = _fit_export(tmp_path, "other")
    verified = exporter.open_verified_table2_export

    @contextmanager
    def swapped_in(path: Path) -> Generator[tuple[Path, dict[str, Any]]]:
        os.replace(other, path)
        os.replace(other_sidecar, exporter.table2_events_sidecar_path(path))
        with verified(path) as found:
            yield found

    monkeypatch.setattr(exporter, "open_verified_table2_export", swapped_in)
    with pytest.raises(ValueError, match="changed between its clock check and its seal"):
        script.read_fit_export(fit)


@pytest.mark.parametrize("after_release", ["replaced", "removed"])
def test_the_receipt_names_the_generation_that_was_read_under_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_release: str
) -> None:
    fit, sidecar_path, original = _fit_export(tmp_path)
    taken = script.read_fit_export(fit)
    assert original["window"] == "FIT" and taken.sidecar == original
    hashed: list[Path] = []
    real_digest = script._sha256

    def digest(path: Path) -> str:
        hashed.append(path)
        return real_digest(path)

    def enrich(
        lake: script.Lake, events: pl.DataFrame, *, code_commit: str
    ) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
        # Enrichment runs after the reader has released the export's lock. Right now another
        # process changes what the path names.
        if after_release == "replaced":
            # A valid PREWALL generation, published by the exporter itself. Its publisher
            # takes the exclusive lock, so it could not finish if the reader still held its own.
            exporter.export_table2_playback_events(
                events_parquet=fit,
                mode="smoke",
                data_root=tmp_path,
                max_symbols=1,
                cutoff_date="2026-10-15",
                allow_holdout=True,
            )
            now = json.loads(sidecar_path.read_text())
            assert now["window"] == "PREWALL"
            assert now["events_parquet_sha256"] != original["events_parquet_sha256"]
        else:
            # Nothing is left to open: a later read of the path could only fail.
            fit.unlink()
            sidecar_path.unlink()
        rows = [en.unenriched(e, "NO_BARS", code_commit) for e in events["event_id"]]
        frame = pl.DataFrame(rows, schema=en.ENRICHMENT_SCHEMA).sort("event_id")
        return frame, frame, dict(days_read=0, event_days=0, symbol_days=0)

    monkeypatch.setattr(script, "_sha256", digest)
    monkeypatch.setattr(script, "build_enrichment", enrich)
    monkeypatch.setattr(pl, "thread_pool_size", lambda: 1)
    dest = tmp_path / "out"
    argv = ["enrich", "--data-root", str(tmp_path), "--output-dir", str(dest)]
    monkeypatch.setattr("sys.argv", [*argv, "--events-parquet", str(fit)])
    assert script.main() == 0
    receipt = json.loads((dest / "table2_event_enrichment.receipt.json").read_text())
    # The receipt describes the generation that was read: its digest, sidecar and clocks.
    assert receipt["events_parquet_sha256"] == original["events_parquet_sha256"]
    assert receipt["events_parquet"] == str(fit.resolve())
    for key, value in receipt["exporter_sidecar"].items():
        assert value == original[key], key
    assert receipt["exporter_sidecar"]["window"] == "FIT"
    assert receipt["exporter_sidecar"]["generation_id"] == original["generation_id"]
    assert receipt["events_rows"] == taken.events.height
    assert receipt["events_clock_check"] == taken.clock_check
    assert receipt["events_first_trade_date"] == str(taken.events["trade_date"].min())
    assert receipt["events_last_trade_date"] == str(taken.events["trade_date"].max())
    latest = int(taken.events.select(pl.col("label_end_ns").max()).item())
    assert receipt["events_latest_label_end_ns"] == latest <= dq.FIT_NS
    # After the release only this run's own outputs and code files were hashed: nothing in
    # the export's folder, so neither the export nor its sidecar.
    outputs = [path for path in hashed if path.parent == dest.resolve()]
    assert len(outputs) == 2 and not any(path.is_relative_to(fit.parent) for path in hashed)
    assert all(path.suffix == ".py" for path in hashed if path not in outputs)
    # The code that ran is named by content, file by file.
    named = receipt["code_files_sha256"]
    for file in ("scripts/enrich_table2_playback_events.py", "src/tier0_sota/discovery.py"):
        assert named[file] == hashlib.sha256((script.REPO / file).read_bytes()).hexdigest()
    assert "src/tier0_sota/table2_event_enrichment.py" in named


def test_bars_are_priced_from_the_very_files_whose_clocks_were_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = date(2026, 9, 29)
    chunk = partition(tmp_path, day, [_open_ns(day, 330), _open_ns(day, 331)])
    checked = script.Lake.clocks_hold

    def swap_after_the_check(self: script.Lake, on: date, files: Any) -> bool:
        held = checked(self, on, files)
        # Right after the clock check the path is given other bars, one of them after FIT.
        other = chunk.with_name("incoming")
        _bars([_open_ns(day, 330), _open_ns(date(2026, 10, 2), 330)], price=999.0).write_parquet(
            other
        )
        os.replace(other, chunk)
        return held

    monkeypatch.setattr(script.Lake, "clocks_hold", swap_after_the_check)
    lake = script.Lake(tmp_path)
    kept = lake.bars(day, ["SYNTH"])
    # The bars returned are the two whose clocks were checked, at their own prices.
    assert kept is not None and kept["o"].to_list() == [100.0, 100.0]
    assert kept["t_ns"].to_list() == [_open_ns(day, 330), _open_ns(day, 331)]
    assert pl.read_parquet(chunk)["o"].to_list() == [999.0, 999.0]  # what the path names now
    check = lake.receipt[str(tmp_path / script.BARS)]["partition_clock_check"]
    assert (check["rows_checked"], check["partitions_rejected"]) == (2, 0)
