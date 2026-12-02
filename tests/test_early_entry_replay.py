"""Pre-wall early-entry replay. Every bar and table in this file is synthetic."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scripts import build_prewall_early_entry_events as lake_script

from tier0_sota import decision_quality_calibration as dq
from tier0_sota import early_entry_replay as er
from tier0_sota.risk import MAX_STOP_LOSS_PCT

DAY = date(2026, 9, 29)
FEATURES = (
    "mtf_1m", "mtf_5m", "mtf_15m", "mtf_1h", "mtf_1d", "volume_buildup_ratio", "bar_vol_ratio",
    "trf_ratio", "trf_session", "trf_available_ns", "decisive_score", "disarmed", "natr_pit",
    "quality_tier", "liq_cohort", "feature_asof_ns", "signal_bar_close_ns", "direction",
    "event_kind", "session",
)  # fmt: skip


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
    second_burst: bool = False,
    quiet: bool = False,
) -> pl.DataFrame:
    """SYNTHETIC 04:00-19:59 ET bars: a slow pre-market drift, then a volume burst at 09:40.

    `climax` adds one exhaustion bar with a long rejection wick inside the burst;
    `second_burst` adds a later burst in the same direction; `quiet` is a flat thin day.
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
        elif second_burst and 600 <= i < 640:
            drift, volume = sign * 0.0006, volume * 8.0
        opened = px
        close = px * (1.0 + drift + float(rng.normal(0.0, 0.0003)))
        high = max(opened, close) * (1.0 + abs(float(rng.normal(0.0, 0.0002))))
        low = min(opened, close) * (1.0 - abs(float(rng.normal(0.0, 0.0002))))
        if climax and i == 370:
            # A small-range exhaustion bar: its giveback stays under the fast-sell distance.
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


def context(symbol: str = "SYNTH", **over: Any) -> er.PitContext:
    values: dict[str, Any] = dict(
        symbol=symbol,
        trade_date=DAY,
        prior_close=99.0,
        dvol_20d_pit=60e6,
        mean_20d_vol=300_000.0,
        natr_pit=0.02,
        prior_sessions=40,
        trf_ratio=0.41,
        trf_session="2026-09-28",
        trf_available_ns=_open_ns(DAY, 0),
    )
    return er.PitContext(**(values | over))


def assert_causal(
    feature: Callable[[pl.DataFrame], pl.DataFrame], bars: pl.DataFrame, cut: int, cols: list[str]
) -> None:
    """Fail when a feature row at or before `cut` changes after later bars are rewritten."""
    tampered = bars.with_columns(
        pl.when(pl.int_range(0, pl.len()) > cut).then(pl.col(k) * 1.37).otherwise(pl.col(k))
        for k in ("o", "h", "l", "c", "v")
    )
    kept, changed = feature(bars).head(cut + 1), feature(tampered).head(cut + 1)
    for col in cols:
        assert kept[col].to_list() == changed[col].to_list(), f"{col} read a bar after the cut"


CASES: dict[str, Callable[[str], pl.DataFrame]] = {
    "PLAIN": lambda name: synthetic_day(name),
    "DOWN": lambda name: synthetic_day(name, up=False),
    "CLIMAX": lambda name: synthetic_day(name, climax=True),
    "BURST": lambda name: synthetic_day(name, second_burst=True),
}
Replay = tuple[pl.DataFrame, er.PitContext, list[dict[str, Any]]]


@pytest.fixture(scope="module")
def replays() -> dict[str, Replay]:
    out = {}
    for name, make in CASES.items():
        bars, ctx = make(name), context(name)
        out[name] = (bars, ctx, er.replay_symbol_day(bars, ctx=ctx, code_commit="synthetic"))
    return out


@pytest.fixture(scope="module")
def events(replays: dict[str, Replay]) -> list[dict[str, Any]]:
    return [e for _, _, found in replays.values() for e in found]


def test_replay_emits_sealed_strict_events(
    replays: dict[str, Replay], events: list[dict[str, Any]]
) -> None:
    assert {e["event_kind"] for e in events} == {"IGNITION", "REENTRY", "REVERSAL"}
    assert {e["direction"] for e in events} == {"LONG", "SHORT"}
    flattened, reverse = replays["CLIMAX"][2]
    assert (flattened["exit_cause"], reverse["event_kind"]) == ("CLIMAX_FLATTEN", "REVERSAL")
    assert reverse["direction"] != flattened["direction"] and reverse["disarmed"] is True
    assert reverse["prior_exit_ns"] < reverse["signal_bar_close_ns"]
    parsed = [
        dq.Event.model_validate({k: e[k] for k in e if k in dq.Event.model_fields}) for e in events
    ]
    dq.seal([p.model_dump() for p in parsed])
    assert any(dq.qualifies(p) for p in parsed)
    for e, p in zip(events, parsed, strict=True):
        assert e["window"] == "FIT" and e["label_truncated_at_wall"] is False
        assert p.feature_asof_ns == p.signal_bar_close_ns < p.label_end_ns <= dq.FIT_NS
        assert p.delayed_entry_ns == p.signal_bar_close_ns + er.CONTROL_DELAY_BARS * dq.MINUTE
        assert p.mfe_r >= 0 and p.mae_r is not None and p.mae_r >= 0
        assert 0 < float(e["stop_frac"]) <= float(MAX_STOP_LOSS_PCT)
        assert e["event_id"] == er.event_id(
            p.symbol, p.event_kind, p.direction, p.signal_bar_close_ns
        )
        assert (p.event_kind == "IGNITION") == (p.prior_exit_ns is None)
    for _, _, found in replays.values():
        signals = [e["signal_bar_close_ns"] for e in found]
        assert signals == sorted(signals) and len(set(signals)) == len(signals)


@pytest.mark.parametrize("case", list(CASES))
def test_no_feature_sees_a_bar_stamped_after_its_decision(
    replays: dict[str, Replay], case: str
) -> None:
    bars, ctx, found = replays[case]
    closes = (bars["t_ns"] + dq.MINUTE).to_list()
    frame_cols = [
        "mtf_1m", "mtf_5m", "mtf_15m", "mtf_1h", "mtf_1d", "vol_buildup_ratio", "bar_vol_ratio",
        "eff_tod_rvol", "vol_zscore", "vwap", "natr_frac", "move_from_open_pct",
    ]  # fmt: skip
    assert found
    for event in found:
        # Rewrite every bar after the entry bar: the decision and its features must not move.
        cut = closes.index(event["signal_bar_close_ns"]) + 1
        assert_causal(lambda b: er.decision_frame(b, ctx=ctx), bars, cut, frame_cols)
        rewritten = bars.with_columns(
            pl.when(pl.int_range(0, pl.len()) > cut).then(pl.col(k) * 1.37).otherwise(pl.col(k))
            for k in ("o", "h", "l", "c", "v")
        )
        replayed = {
            e["event_id"]: e for e in er.replay_symbol_day(rewritten, ctx=ctx, code_commit="x")
        }
        twin = replayed[event["event_id"]]
        assert {k: twin[k] for k in FEATURES} == {k: event[k] for k in FEATURES}
        assert twin["entry_price"] == event["entry_price"]


def test_the_causality_check_catches_a_leaky_feature() -> None:
    bars = synthetic_day()

    def leaky(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(pl.col("c").rolling_mean(5, center=True).alias("peek"))

    with pytest.raises(AssertionError, match="read a bar after the cut"):
        assert_causal(leaky, bars, 400, ["peek"])


def test_higher_timeframes_vote_only_after_their_own_bar_closes() -> None:
    frame = er.decision_frame(synthetic_day(), ctx=context())
    assert set(frame["mtf_1h"].drop_nulls()) == {"LONG", "SHORT"}
    rows = {int(r["close_m"]): r for r in frame.iter_rows(named=True)}
    # Bars open at 04:00 ET: the first 5m, 15m and 1h bars close at 04:05, 04:15 and 05:00.
    assert rows[244]["mtf_5m"] is None and rows[245]["iv_close_ns_5m"] is not None
    assert rows[254]["mtf_15m"] is None and rows[255]["iv_close_ns_15m"] is not None
    assert rows[299]["mtf_1h"] is None and rows[300]["iv_close_ns_1h"] is not None
    for row in rows.values():
        for lbl in ("5m", "15m", "1h"):
            close_ns = row[f"iv_close_ns_{lbl}"]
            assert close_ns is None or close_ns <= row["t_close_ns"]
        expected = "LONG" if row["c"] > 99.0 else "SHORT" if row["c"] < 99.0 else None
        assert row["mtf_1d"] == expected
    with pytest.raises(ValueError, match="inside FIT"):
        er.decision_frame(
            synthetic_day(day=date(2026, 10, 2)), ctx=context(trade_date=date(2026, 10, 2))
        )


def test_dark_pool_share_is_prior_session_and_t_plus_one(events: list[dict[str, Any]]) -> None:
    taken = next(
        p
        for p in (
            dq.Event.model_validate({k: e[k] for k in e if k in dq.Event.model_fields})
            for e in events
        )
        if dq.qualifies(p)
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
    ],
)
def test_quality_tier_follows_adr_0039_price_and_dollar_volume(
    price: float, dvol: float, tier: str
) -> None:
    assert er.quality_tier(symbol="SYNTH", price=price, dvol_20d_pit=dvol) == tier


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
                        if mean is None or mean <= 0:
                            assert multiple == 0
                        elif triggered < dq.MIN_EVENTS or not promoted:
                            assert multiple <= Decimal("0.50")
    with pytest.raises(ValueError, match="above its ceiling"):
        dq.Leverage(
            ceiling="0.50",
            credibility_weight=0.5,
            calibrated_multiple="0.51",
            basis="UNPROVEN_SCARCE_DERATE",
        )
    assert (str(dq.K_PRIOR), dq.MIN_EVENTS, dq.DISARM_BELOW) == ("15", 8, 65.0)
    assert (dq.CLIMAX_BVR_MIN, dq.CLIMAX_WICK_MIN, dq.CLIMAX_EXTENSION_NATR_MIN) == (3.5, 0.35, 2.0)


def _path(prices: list[tuple[float, float, float, float]]) -> dict[str, np.ndarray]:
    o, h, low, c = (np.asarray(col, dtype=float) for col in zip(*prices, strict=True))
    t_ns = np.asarray([_open_ns(DAY, 330 + i) for i in range(len(prices))], dtype=np.int64)
    return dict(o=o, h=h, l=low, c=c, t_ns=t_ns, t_close_ns=t_ns + dq.MINUTE, ema5_1m=c, vwap=c)


def _exit(
    prices: list[tuple[float, float, float, float]], flatten_at: np.ndarray | None = None
) -> er.Exit:
    out = er.replay_exit(
        symbol="SYNTH",
        side="LONG",
        entry_idx=1,
        signal_idx=0,
        session="RTH",
        natr_pit=0.02,
        spread_bps=Decimal("8"),
        arrays=_path(prices),
        flatten_at=flatten_at,
    )
    assert out is not None
    return out


def test_managed_exit_paths() -> None:
    flat = (100.0, 100.05, 99.95, 100.0)
    rally = [flat] + [(100.0 + i, 101.0 + i, 99.9 + i, 101.0 + i) for i in range(4)]
    winner = _exit([*rally, (104.0, 104.1, 102.0, 102.2), flat])
    assert winner.cause in ("TRAIL_STOP", "FAST_SELL_GAIN_PROTECT")
    assert winner.fields["hit_1r"] and winner.fields["gain_protect_triggered"]
    assert winner.fields["realized_r"] > 0 and not winner.fields["stop_first"]
    assert winner.fields["gain_protect_saved_bps"] > 0 and winner.fields["gain_arm_r"] == "1"

    loser = _exit([flat, (100.0, 100.1, 97.0, 97.5), flat])
    assert loser.cause == "HARD_STOP" and loser.fields["stop_first"]
    assert loser.fields["realized_r"] == pytest.approx(-1.0, abs=0.02)
    assert "trail_required_pct" not in loser.fields

    drift = [flat, (100.0, 100.0, 99.2, 99.3)] + [(99.3, 99.35, 99.2, 99.3)] * 3
    cut = _exit([*drift, (99.3, 99.3, 90.0, 90.0), flat])
    assert cut.cause == "ADVERSE_CUT" and cut.fields["adverse_cut_saved_bps"] > 0
    assert -1.0 < cut.fields["realized_r"] < 0

    flatten = np.zeros(len(rally) + 2, dtype=bool)
    flatten[3] = True
    forced = _exit([*rally, flat, flat], flatten_at=flatten)
    assert forced.cause == "CLIMAX_FLATTEN" and forced.idx == 3
    assert forced.price == 102.0 and forced.ns == _open_ns(DAY, 333)

    from tier0_sota.live import execution, scanner

    assert er.ADVERSE_CUT_MIN_CLOSES == execution.ADVERSE_BELOW_ENTRY_MIN_TICKS
    assert er.MIN_DVOL_20D == scanner.FIRST_HINT_MIN_DOLLAR_VOL


def test_situation_presets_stay_inside_risk_caps_and_name_missing_sessions(
    events: list[dict[str, Any]],
) -> None:
    rows = [{k: e[k] for k in e if k in dq.Event.model_fields} for e in events]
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
        for row in rows[:1]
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


def _write_lake(
    root: Path, symbols: dict[str, tuple[bool, float]], sessions: list[date], busy: list[date]
) -> None:
    for i, day in enumerate(sessions):
        folder = root / lake_script.BARS / day.isoformat()
        folder.mkdir(parents=True)
        frames = [
            synthetic_day(sym, day=day, seed=i * 31 + n, up=up, base=base, quiet=day not in busy)
            for n, (sym, (up, base)) in enumerate(symbols.items())
        ]
        pl.concat(frames).write_parquet(folder / "chunk-000.parquet")
    table = root / lake_script.SHORT_VOLUME
    table.parent.mkdir(parents=True)
    pl.DataFrame(
        [
            dict(day=day.isoformat(), symbol=sym, total_volume=400_000.0)
            for day in sessions
            for sym in symbols
        ]
    ).write_parquet(table)


def test_lake_replay_reads_nothing_after_fit_and_writes_a_receipt(tmp_path: Path) -> None:
    from tier0_sota.discovery import get_xnys_calendar

    calendar = get_xnys_calendar()
    last = date(2026, 9, 30)
    sessions = [s.date() for s in calendar.sessions_window(str(last), -30)]
    # Thin flat history, then two unusually active days. Prices set the ADR-0039 tier.
    symbols = {"UPPER": (True, 420.0), "DOWNR": (False, 80.0), "lowercase": (True, 42.0)}
    _write_lake(tmp_path, symbols, sessions, sessions[-2:])
    # A partition after the FIT end that would fail loudly if anything opened it.
    poison = tmp_path / lake_script.BARS / "2026-10-02"
    poison.mkdir()
    (poison / "chunk-000.parquet").write_text("not parquet")

    lake = lake_script.Lake(tmp_path)
    with pytest.raises(ValueError, match="never opened"):
        lake.bars(date(2026, 10, 2))
    with pytest.raises(ValueError, match="at or before the FIT end"):
        lake_script.build_events(lake, start=last, end=date(2026, 10, 2), code_commit="x")
    frame, stats = lake_script.build_events(lake, start=sessions[-2], end=last, code_commit="x")
    assert stats["days"] == 2 and stats["skipped_symbols"] >= 1 and frame.height > 0
    assert set(frame["symbol"]) == {"UPPER", "DOWNR"}
    assert set(frame["quality_tier"]) == {dq.T1, dq.T2}
    assert frame.select(pl.col("label_end_ns").max()).item() <= dq.FIT_NS
    assert set(frame["window"]) == {"FIT"}
    assert frame["trf_ratio"].drop_nulls().is_between(0, 1).all()
    bars_seen = lake.receipt[str(tmp_path / lake_script.BARS)]
    assert bars_seen["max_timestamp_read"] == "2026-09-30T20:00:00-04:00"
    assert bars_seen["files_read"] == len(sessions) - 3  # 25 warm-up sessions plus two trade days
    assert (
        lake.receipt[str(tmp_path / lake_script.SHORT_VOLUME)]["max_timestamp_read"] <= "2026-09-30"
    )

    # The prefilter may only skip symbols that produce no decision.
    day_bars = lake.bars(last)
    assert day_bars is not None
    kept = lake_script._candidates(
        day_bars.with_columns(pl.lit(260_000.0).alias("mean_20d_vol")), last
    )
    assert set(frame.filter(pl.col("trade_date") == last)["symbol"]) <= set(kept)

    out = tmp_path / "events.parquet"
    frame.write_parquet(out)
    from scripts.build_decision_quality_and_24x5_preset_manifest import read_events

    score, _ = dq.build(read_events(out), source="TABLE2", n_trials_total=3)
    assert score.n_trials_total == 3 and {c.direction for c in score.cohorts} == {"LONG", "SHORT"}
    for cell in score.cohorts:
        assert Decimal(cell.leverage.calibrated_multiple) <= Decimal(cell.leverage.ceiling)
        assert not any(f.gates.hftbacktest_l1_markout or f.promoted for f in cell.falsification)
    json.dumps(score.model_dump(mode="json"), allow_nan=False)
