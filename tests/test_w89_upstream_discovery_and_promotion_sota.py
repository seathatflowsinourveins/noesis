"""Wave 89 upstream SOTA tests for discovery (Pandera/River/skchange/ruptures) & promotion merit.

Zero mocks, zero ``monkeypatch``, and zero holdout timestamps: all positive synthetic timestamps
are strictly ``<= 2026-09-25T23:59:59Z`` (post-cooloff promotion checks clamp ``<= 2026-09-30``),
explicitly exempting the in-memory post-wall negative control
``DISCOVERY_WALL_UTC_NS + BAR_DURATION_NS`` in
``test_discovery_validate_causal_bars_rejects_invalid_frames``.
"""

from __future__ import annotations

import itertools
import tempfile
from datetime import UTC, datetime, timedelta
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import numpy as np
import pandera.errors
import pandera.polars as pa
import polars as pl
import pytest
import ruptures as rpt
from hypothesis import settings
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule
from river.drift import ADWIN
from tests import test_live_merit as tlm

from tier0_sota import discovery, research
from tier0_sota.live import merit

_PREWALL_START_DT = datetime(2026, 9, 15, 13, 30, 0, tzinfo=UTC)
_PREWALL_START_NS = int(_PREWALL_START_DT.timestamp() * 1_000_000_000)
_MERIT_INIT_TS = datetime(2026, 9, 1, 15, 0, 0, tzinfo=UTC)
_MERIT_NOW_TS = datetime(2026, 9, 22, 15, 0, 0, tzinfo=UTC)
_MERIT_THRESHOLDS = merit.LivePromotionThresholds(
    min_round_trips=6,
    min_sessions=3,
    min_supervised_exits=2,
    short_min_live_confirmed_round_trips=2,
    forward_audit_freeze_utc=None,
)
_PROMOTION_STATE_SETTINGS = settings(max_examples=25, stateful_step_count=12, deadline=None)


def _valid_bars_df(n_bars: int = 10, *, symbol: str = "SPY") -> pl.DataFrame:
    t_ns = [_PREWALL_START_NS + i * discovery.BAR_DURATION_NS for i in range(n_bars)]
    closes = [500.0 + 0.1 * i for i in range(n_bars)]
    opens = [c - 0.05 for c in closes]
    highs = [c + 0.10 for c in closes]
    lows = [o - 0.10 for o in opens]
    vols = [1000.0 + i * 10.0 for i in range(n_bars)]
    return pl.DataFrame(
        {
            "symbol": [symbol] * n_bars,
            "t_ns": pl.Series(t_ns, dtype=pl.Int64),
            "o": pl.Series(opens, dtype=pl.Float64),
            "h": pl.Series(highs, dtype=pl.Float64),
            "l": pl.Series(lows, dtype=pl.Float64),
            "c": pl.Series(closes, dtype=pl.Float64),
            "v": pl.Series(vols, dtype=pl.Float64),
        }
    )


def _build_regime_bars_with_late_crash(*, k: int = 80, extra: int = 40) -> pl.DataFrame:
    total = k + extra
    spy_rows: list[dict[str, Any]] = []
    vix_rows: list[dict[str, Any]] = []
    price = 500.0
    for i in range(total):
        t_ns = _PREWALL_START_NS + i * discovery.BAR_DURATION_NS
        if i < k:
            ret = 0.0008 + (0.0003 if i % 2 == 0 else -0.0002)
            vix = 16.0
        else:
            ret = -0.020
            vix = 40.0
        open_px = price
        close_px = price * (1.0 + ret)
        high_px = max(open_px, close_px) * 1.0005
        low_px = min(open_px, close_px) * 0.9995
        spy_rows.append(
            {
                "symbol": "SPY",
                "t_ns": t_ns,
                "o": open_px,
                "h": high_px,
                "l": low_px,
                "c": close_px,
                "v": 10_000.0,
            }
        )
        vix_rows.append(
            {
                "symbol": "VIX",
                "t_ns": t_ns,
                "o": vix,
                "h": vix + 0.1,
                "l": max(1.0, vix - 0.1),
                "c": vix,
                "v": 1_000.0,
            }
        )
        price = close_px
    return pl.DataFrame(spy_rows + vix_rows).with_columns(pl.col("t_ns").cast(pl.Int64))


# --- 1. Pandera (pandera.polars) ------------------------------------------------------------------


def test_discovery_bar_schema_and_causal_validation_pass() -> None:
    schema = discovery._bar_schema()
    assert isinstance(schema, pa.DataFrameSchema)
    df = _valid_bars_df(12)
    validated = discovery.validate_causal_bars(df)
    assert validated.height == df.height
    expected_close = (df["t_ns"] + discovery.BAR_DURATION_NS).to_list()
    assert validated["t_close_ns"].to_list() == expected_close
    assert all(ts <= discovery.DISCOVERY_WALL_UTC_NS for ts in expected_close)
    # Direct Pandera schema check accepts valid pre-wall frame as well.
    checked = schema.validate(df)
    assert checked.height == df.height


@pytest.mark.parametrize(
    ("column", "bad_value", "expected_exc"),
    [
        ("o", 0.0, pandera.errors.SchemaError),
        ("v", -1.0, pandera.errors.SchemaError),
        ("h", 490.0, ValueError),
        ("c", float("nan"), (pandera.errors.SchemaError, ValueError)),
        (
            "t_ns",
            discovery.DISCOVERY_WALL_UTC_NS + discovery.BAR_DURATION_NS,
            discovery.PreWallViolationError,
        ),
    ],
    ids=[
        "non_positive_open",
        "negative_volume",
        "inverted_high_low",
        "nan_close",
        "post_wall_timestamp",
    ],
)
def test_discovery_validate_causal_bars_rejects_invalid_frames(
    column: str,
    bad_value: float | int,
    expected_exc: type[Exception] | tuple[type[Exception], ...],
) -> None:
    df = _valid_bars_df(6)
    bad_series = [bad_value if i == 0 else v for i, v in enumerate(df[column].to_list())]
    bad_df = df.with_columns(pl.Series(column, bad_series, dtype=df[column].dtype))
    with pytest.raises(expected_exc):
        discovery.validate_causal_bars(bad_df)


# --- 2. River ADWIN + Causal Regime Non-Lookahead -------------------------------------------------


def test_river_adwin_detects_step_shift_and_ignores_stationary() -> None:
    stat_adwin = ADWIN(delta=0.01)
    stat_drifts = 0
    for _ in range(120):
        stat_adwin.update(0.001)
        if stat_adwin.drift_detected:
            stat_drifts += 1
    assert stat_drifts == 0

    shift_adwin = ADWIN(delta=0.01)
    shift_drifts = 0
    for i in range(160):
        shift_adwin.update(0.001 if i < 80 else 0.5)
        if shift_adwin.drift_detected:
            shift_drifts += 1
    assert shift_drifts >= 1

    # Also exercise ADWIN through the real repository consumer (compute_causal_market_regime)
    # with VIX held flat at 15.0 and oscillating shocks so bar 159 triggers -1 strictly via ADWIN.
    def _spy_vix_frame(returns: list[float]) -> pl.DataFrame:
        rows: list[dict[str, Any]] = []
        px = 500.0
        for i, ret in enumerate(returns):
            t_ns = _PREWALL_START_NS + i * discovery.BAR_DURATION_NS
            o = px
            c = px * (1.0 + ret)
            rows.append(
                {
                    "symbol": "SPY",
                    "t_ns": t_ns,
                    "o": o,
                    "h": max(o, c) * 1.0001,
                    "l": min(o, c) * 0.9999,
                    "c": c,
                    "v": 10_000.0,
                }
            )
            rows.append(
                {
                    "symbol": "VIX",
                    "t_ns": t_ns,
                    "o": 15.0,
                    "h": 15.1,
                    "l": 14.9,
                    "c": 15.0,
                    "v": 1_000.0,
                }
            )
            px = c
        return pl.DataFrame(rows).with_columns(pl.col("t_ns").cast(pl.Int64))

    from ml4t.engineer.features.regime import market_regime_classifier

    calm_rets = [0.0] + [0.0002] * 164
    shock_rets = [0.0] + [0.0002] * 64 + ([-0.20, 0.25] * 50)
    shock_df = _spy_vix_frame(shock_rets)
    tw = 30
    col = pl.col
    mdf = shock_df.with_columns(
        col("symbol").cast(pl.Utf8).str.to_uppercase(),
        (col("t_ns") + discovery.BAR_DURATION_NS).alias("t_close_ns"),
    )
    exprs = [
        discovery._ny_date_expr("t_close_ns", "ny_day"),
        (col("c") / col("c").shift(tw).clip(lower_bound=1e-6) - 1.0)
        .fill_null(0.0)
        .alias("win_ret"),
        (col("c") / col("c").shift(1).clip(lower_bound=1e-6) - 1.0).fill_null(0.0).alias("bar_ret"),
        col("c").rolling_mean(tw, min_samples=1).alias("ma"),
        market_regime_classifier("h", "l", "c", "v").fill_null(0).alias("mrc"),
    ]
    sdf = discovery._with_daily_vwap(
        mdf.filter(col("symbol") == "SPY").sort("t_ns").with_columns(exprs)
    )
    cl, vws, mas, wrs, brs = (
        sdf[k].to_numpy().astype(float) for k in ("c", "vw", "ma", "win_ret", "bar_ret")
    )
    mrcs = sdf["mrc"].to_numpy().astype(int)
    wcal = np.abs(wrs[tw : discovery.WARMUP_BARS])
    cal_thr = max(1e-4, discovery._pelt_threshold(wcal))
    consumer_adwin = ADWIN(delta=0.01)
    drift_indices = [
        i
        for i, b in enumerate(brs)
        if (consumer_adwin.update(abs(float(b))), consumer_adwin.drift_detected and b < 0)[1]
    ]
    adwin_only_indices = [
        idx
        for idx in drift_indices
        if idx >= discovery.WARMUP_BARS
        and cl[idx] < vws[idx]
        and wrs[idx] > -cal_thr
        and not (cl[idx] < mas[idx] and mrcs[idx] == 1)
    ]
    assert 159 in adwin_only_indices

    calm_reg = discovery.compute_causal_market_regime(_spy_vix_frame(calm_rets))
    shock_reg = discovery.compute_causal_market_regime(shock_df)
    assert -1 not in calm_reg.values()
    shock_ts = sorted(shock_reg)
    assert all(shock_reg[shock_ts[idx]] == -1 for idx in adwin_only_indices)


def _causal_trades(
    arm: str,
    returns: np.ndarray,
    *,
    step_ns: int = 86_400_000_000_000,
    label_ns: int = 900_000_000_000,
) -> pl.DataFrame:
    """One arm's decisions, the last of which closes well before the FIT window ends."""
    last_ns = int(datetime(2026, 9, 24, 15, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    ts = last_ns - step_ns * np.arange(returns.size, dtype=np.int64)[::-1]
    return pl.DataFrame(
        {
            "strategy_id": [arm] * returns.size,
            "decision_ts_ns": ts,
            "label_end_ts_ns": ts + label_ns,
            "return_1x": returns,
            "return_2x": returns - 0.0008,
        }
    )


def _assert_walk_forward_is_strictly_forward() -> None:
    """Stage A: upstream WalkForward, purged by the label horizon, scores later returns only."""
    end_ns = int(datetime(2026, 9, 25, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000
    minute = 60_000_000_000
    rng = np.random.default_rng(659)
    steady = 0.010 + 0.002 * rng.standard_normal(200)

    # Decisions every minute with 15-minute labels: 14 labels are still open at any decision.
    dense = _causal_trades("a", steady, step_ns=minute, label_ns=15 * minute)
    result = research.walk_forward_oos_validation(dense, window_end_ns=end_ns)
    assert result["passed"] is True and result["forward_oos_evidence"] is True
    assert [fold["purged_size"] for fold in result["folds"]] == [14, 14, 14]
    assert [fold["n_train"] for fold in result["folds"]] == [125 - 14, 150 - 14, 175 - 14]
    assert result["n_oos_obs"] == sum(fold["n_test"] for fold in result["folds"]) == 75
    for earlier, later in zip(result["folds"], result["folds"][1:], strict=False):
        assert earlier["test_min_decision_ns"] < later["test_min_decision_ns"]
        assert earlier["n_train"] < later["n_train"]
    for fold in result["folds"]:
        assert fold["train_max_label_end_ns"] <= fold["test_min_decision_ns"]
        assert fold["test_max_label_end_ns"] <= end_ns
    # Row order carries no information: only the clocks do.
    shuffled = dense.sample(fraction=1.0, shuffle=True, seed=1)
    assert research.walk_forward_oos_validation(shuffled, window_end_ns=end_ns) == result

    # On irregular clocks with mixed horizons, membership is still fixed and nothing overlaps.
    base = dense["decision_ts_ns"][0]
    for trial in range(40):
        size = int(rng.integers(48, 140))
        clock = np.sort(base + rng.integers(0, 10**12, size=size)).astype(np.int64)
        frame = pl.DataFrame(
            {
                "decision_ts_ns": clock,
                "label_end_ts_ns": clock + rng.integers(1, 10**11 * (1 + trial % 3), size=size),
                "return_1x": rng.standard_normal(size),
                "return_2x": rng.standard_normal(size),
            }
        )
        walk = research.walk_forward_oos_validation(frame, window_end_ns=end_ns)
        start = 5 * (size // 8)
        if not walk["folds"]:
            continue
        assert walk["n_oos_obs"] == size - start
        assert walk["oos_mean_bps"]["1x"] == pytest.approx(
            float(np.mean(frame["return_1x"].to_numpy()[start:])) * 1e4
        )
        for fold in walk["folds"]:
            ends = frame["label_end_ts_ns"][: fold["n_train"]]
            assert ends.max() <= fold["test_min_decision_ns"] == clock[start]
            still_open = frame["label_end_ts_ns"][fold["n_train"] : start] > clock[start]
            assert fold["n_train"] + fold["purged_size"] == start
            assert fold["purged_size"] == 0 or still_open[0]
            start += fold["n_test"]

    # P1-1: a label that stays open longer, known only later, cannot drop an earlier loss.
    returns = np.r_[np.full(40, 0.012), -0.004, np.full(23, 0.00095)]
    trades = _causal_trades("a", returns)
    longer = trades.with_columns(
        label_end_ts_ns=pl.when(pl.col("decision_ts_ns") == pl.col("decision_ts_ns").max())
        .then(pl.col("decision_ts_ns") + 32 * 3_600 * 10**9)
        .otherwise("label_end_ts_ns")
    )
    verdicts = [
        research.walk_forward_oos_validation(frame, window_end_ns=end_ns)
        for frame in (trades, longer)
    ]
    assert verdicts[0]["oos_mean_bps"] == verdicts[1]["oos_mean_bps"]
    assert verdicts[0]["passed"] is verdicts[1]["passed"] is False
    # Test row 41 may not use parameters fitted on the outcome of test row 40 of the same fold.
    ends = trades["label_end_ts_ns"]
    for cutoffs, allowed in (
        (ends.shift(1), False),
        (pl.Series([None] * 41 + [ends[40]] + [None] * 22, dtype=pl.Int64), False),
        (pl.Series([None] * 41 + [ends[39]] + [None] * 22, dtype=pl.Int64), True),
        (pl.Series([None] * 40 + [ends[39]] * 8 + [ends[47]] * 16, dtype=pl.Int64), True),
        (pl.Series([None] * 64), True),
    ):
        fitted = trades.with_columns(params_fit_end_ns=cutoffs)
        if allowed:
            assert research.walk_forward_oos_validation(fitted, window_end_ns=end_ns) == verdicts[0]
        else:
            with pytest.raises(ValueError, match="fitted after its training data"):
                research.walk_forward_oos_validation(fitted, window_end_ns=end_ns)
    # Every parameter clock counts, wherever its row is: positive, and never after the decision.
    first = pl.col("decision_ts_ns") == pl.col("decision_ts_ns").min()
    decided = trades["decision_ts_ns"][0]
    both = pl.concat([trades, trades.with_columns(strategy_id=pl.lit("b"))])
    for clock in (decided + 1, end_ns, end_ns + 1, 0, -1):
        late = both.with_columns(params_fit_end_ns=pl.when(first).then(pl.lit(clock, pl.Int64)))
        for stage in (
            lambda f=late: research.walk_forward_oos_validation(
                f.filter(strategy_id="a"), window_end_ns=end_ns
            ),
            lambda f=late: research.symmetric_cpcv_selection_diagnostic(
                f, arms=["a", "b"], window_end_ns=end_ns
            ),
        ):
            with pytest.raises(ValueError, match="params_fit_end_ns that is not positive"):
                stage()
    # Simultaneous decisions have no order. A boundary keeps them together, on the test side, and
    # neither the row order nor the position of the loss among them changes the result.
    clock, label = trades["decision_ts_ns"].to_numpy().copy(), 900_000_000_000
    clock[37:43] = clock[40]
    for boundary, n_oos in ((clock, 27), (np.full(64, clock[0]), 0)):
        tied = trades.with_columns(
            decision_ts_ns=pl.Series(boundary), label_end_ts_ns=pl.Series(boundary + label)
        )
        outcomes = [
            research.walk_forward_oos_validation(
                tied.sample(fraction=1.0, shuffle=True, seed=seed), window_end_ns=end_ns
            )
            for seed in range(6)
        ]
        assert all(outcome == outcomes[0] for outcome in outcomes)
        assert outcomes[0]["n_oos_obs"] == n_oos
    # One open label purges every decision made at the same instant as its own.
    clock = trades["decision_ts_ns"].to_numpy().copy()
    clock[30:34] = clock[30]
    ends = clock + label
    ends[31] += 20 * 86_400_000_000_000
    held = trades.with_columns(decision_ts_ns=pl.Series(clock), label_end_ts_ns=pl.Series(ends))
    purged = research.walk_forward_oos_validation(held, window_end_ns=end_ns)["folds"][0]
    assert (purged["n_train"], purged["purged_size"], purged["n_test"]) == (30, 10, 8)
    # P2-2: finite returns whose mean overflows are not an infinite edge.
    huge = trades.with_columns(return_1x=pl.lit(1e308), return_2x=pl.lit(1e308))
    overflow = research.walk_forward_oos_validation(huge, window_end_ns=end_ns)
    assert overflow["passed"] is False and overflow["oos_mean_bps"] == {"1x": None, "2x": None}

    # An edge that has died is rejected although its pooled mean and symmetric CPCV mean pass.
    decayed = np.where(np.arange(64) < 40, 0.02, -0.002)
    dead = research.walk_forward_oos_validation(_causal_trades("a", decayed), window_end_ns=end_ns)
    assert dead["passed"] is False and dead["oos_mean_bps"]["1x"] < 0.0
    assert decayed.mean() > 0.0
    symmetric = research.falsify_trade_returns(decayed, n_trials_total=1, pbo=0.0)
    assert symmetric["gate_checks"]["3_cpcv_oos_positive"] is True
    # Costs decide too, and thin or fully purged samples never pass.
    thin_edge = _causal_trades("a", np.tile([0.0011, -0.0007], 32))
    assert research.walk_forward_oos_validation(thin_edge, window_end_ns=end_ns)["passed"] is False
    for frame in (
        _causal_trades("a", steady[:47]),
        _causal_trades("a", steady[:64], step_ns=minute, label_ns=600 * minute),
    ):
        short = research.walk_forward_oos_validation(frame, window_end_ns=end_ns)
        assert short["passed"] is False and short["folds"] == []
        assert short["forward_oos_evidence"] is False

    # A label that resolves after the window would read sealed data.
    last_label = dense["label_end_ts_ns"].max()
    assert isinstance(last_label, int)
    research.walk_forward_oos_validation(dense, window_end_ns=last_label)
    with pytest.raises(ValueError, match="after the window"):
        research.walk_forward_oos_validation(dense, window_end_ns=last_label - 1)
    for broken in (
        dense.with_columns(label_end_ts_ns=pl.col("decision_ts_ns")),
        dense.with_columns(return_2x=pl.lit(float("nan"))),
        dense.with_columns(decision_ts_ns=pl.lit(None, pl.Int64)),
        dense.with_columns(pl.col("decision_ts_ns").cast(pl.Float64)),
        dense.drop("label_end_ts_ns"),
        dense.with_columns(params_fit_end_ns=pl.lit(1.0)),
    ):
        with pytest.raises(ValueError, match="[Cc]ausal trade"):
            research.walk_forward_oos_validation(broken, window_end_ns=end_ns)


def _assert_symmetric_cpcv_is_only_a_diagnostic() -> None:
    """Stage B: 56 splits and 21 paths rank arms; exactly one split is chronological."""
    end_ns = int(datetime(2026, 9, 25, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000
    combos = list(itertools.combinations(range(8), 3))
    forward = [c for c in combos if max(set(range(8)) - set(c)) < min(c)]
    assert forward == [(5, 6, 7)]
    accounting = research._cpcv_chronology(research._verified_cpcv_splits(90))
    assert accounting == {
        "n_splits": len(combos),
        "n_paths": 21,
        "splits_without_prior_training": sum(0 in c for c in combos),
        "paths_without_prior_training": 21,
        "chronological_splits": 1,
    }
    assert (accounting["n_splits"], accounting["splits_without_prior_training"]) == (56, 21)

    rng = np.random.default_rng(6590)
    a, b = (mean + 0.004 * rng.standard_normal(90) for mean in (0.0010, 0.0008))
    trades = pl.concat([_causal_trades("a", a), _causal_trades("b", b)])
    result = research.symmetric_cpcv_selection_diagnostic(
        trades, arms=["a", "b"], window_end_ns=end_ns
    )
    assert accounting.items() <= result.items()
    assert result["forward_oos_evidence"] is False
    assert result["independent_return_sequences"] == 1 and result["n_common_et_dates"] == 90
    # Purge and embargo are measured on the real splits and are separate from each other.
    day, label = 86_400_000_000_000, 900_000_000_000
    assert (result["min_purge_ns"], result["min_label_gap_ns"], result["min_embargo_ns"]) == (
        3 * day,
        3 * day - label,
        5 * day - label,
    )
    assert result["pbo"]["1x"] == research._compute_cpcv_pbo([a, b])

    # Arms are compared on shared dates. Dropping early days of one arm shifts a positional stack.
    gappy = pl.concat([_causal_trades("a", a), _causal_trades("b", b)[20:]])
    aligned = research.symmetric_cpcv_selection_diagnostic(
        gappy, arms=["a", "b"], window_end_ns=end_ns
    )
    assert (aligned["n_et_dates"], aligned["n_common_et_dates"]) == (90, 70)
    assert aligned["pbo"]["1x"] == research._compute_cpcv_pbo([a[20:], b[20:]])
    assert aligned["pbo"]["1x"] != research._compute_cpcv_pbo([a[:70], b[20:]])
    assert research._compute_cpcv_pbo([a, b[20:]]) is None

    # Many trades a day with two exit prices make the arms tie. Summed in another order, a day's
    # returns can differ in the last bit, which would rank the arms differently from run to run.
    exits = np.random.default_rng(15).random((2, 64, 20)) < 0.45
    bracket = pl.concat(
        _causal_trades(arm, np.where(hit[:, i], 0.012, -0.004)).with_columns(
            pl.col("decision_ts_ns", "label_end_ts_ns") + i * 10**9
        )
        for arm, hit in zip(("a", "b"), exits, strict=True)
        for i in range(20)
    )
    runs = [
        research.symmetric_cpcv_selection_diagnostic(
            bracket.sample(fraction=1.0, shuffle=True, seed=seed),
            arms=["a", "b"],
            window_end_ns=end_ns,
        )
        for seed in range(12)
    ]
    assert all(run == runs[0] for run in runs) and runs[0]["pbo"]["1x"] is not None
    ordered = research._causal_trade_arrays(bracket, window_end_ns=end_ns)
    values = ordered.filter(strategy_id="a")["return_2x"].to_list()
    assert len({research._exact_sum(values[i:] + values[:i]) for i in range(50)}) == 1

    # P1-10: PBO and trial variance describe every submitted arm or nothing.
    g = np.random.default_rng(659)
    good, weak = 0.01 + 0.001 * g.standard_normal(64), 0.003 + 0.001 * g.standard_normal(64)
    whole = research.falsify_trade_returns(good, n_trials_total=2, trial_returns=[good, weak])
    assert whole["pbo"] == 0.0 and whole["gate_checks"]["4_dsr_pbo_credible"] and whole["promoted"]
    gap = np.where(np.arange(64) == 5, np.inf, good)
    # A matrix is not a trial: flattening it would invent an order for its returns.
    for arm in (
        good[:10],
        np.zeros(62),
        np.zeros(64),
        np.full(63, np.nan),
        gap,
        np.empty(0),
        good.reshape(8, 8),
        good.reshape(64, 1),
        np.array(0.01),
    ):
        panel = [good, weak, arm]
        assert research._compute_cpcv_pbo(panel) is None
        assert research._compute_empirical_trial_sr_variance(panel) is None
        # Neither a supplied PBO nor a supplied variance repairs the submitted panel.
        for given in ({}, {"pbo": 0.0}, {"pbo": 0.0, "variance_trials": 0.25}):
            partial = research.falsify_trade_returns(
                good, n_trials_total=3, trial_returns=panel, **given
            )
            assert partial["gate_checks"]["4_dsr_pbo_credible"] is partial["promoted"] is False
    # PBO is undefined for unaligned dates and below the CPCV floor. A supplied value cannot
    # define it, and it cannot contradict the value that a usable panel gives.
    mirrored = [good, 2 * good.mean() - good]
    for panel, pbo in (
        ([good, weak, good[:63]], None),
        ([good[:47], weak[:47]], None),
        (mirrored, 0.5536),
    ):
        for given in ({}, {"pbo": 0.0}, {"pbo": 0.0, "variance_trials": 0.25}):
            report = research.falsify_trade_returns(
                good, n_trials_total=3, trial_returns=panel, **given
            )
            assert report["pbo"] == pbo and report["promoted"] is False
            assert report["gate_checks"]["4_dsr_pbo_credible"] is False
    variance = research._compute_empirical_trial_sr_variance([good, weak])
    assert variance is not None
    claims: list[tuple[dict[str, Any], bool]] = [
        ({"pbo": 0.0}, True),
        ({"variance_trials": round(variance, 6)}, True),
        ({"pbo": 0.0179}, False),
        ({"pbo": 0.4821}, False),
        ({"pbo": float("nan")}, False),
        ({"variance_trials": variance / 2}, False),
        ({"variance_trials": 1e-6}, False),
    ]
    for given, promoted in claims:
        report = research.falsify_trade_returns(
            good, n_trials_total=2, trial_returns=[good, weak], **given
        )
        assert report["pbo"] == 0.0 and report["promoted"] is promoted
    # The trial count cannot be smaller than the number of submitted trials.
    fewer = research.falsify_trade_returns(good, n_trials_total=1, trial_returns=[good, weak])
    assert fewer["pbo"] == 0.0 and fewer["promoted"] is False
    # Without a panel the supplied PBO is the only one there is, but it must be a probability.
    for pbo, promoted in ((0.0, True), (0.4999, True), (0.5, False), (-0.1, False), (None, False)):
        alone = research.falsify_trade_returns(good, n_trials_total=2, pbo=pbo)
        assert alone["pbo"] == pbo and alone["promoted"] is promoted

    # A missing arm, a lone arm, and too few shared dates leave PBO undefined, which fails.
    for frame, arms in (
        (trades, ["a", "b", "never_traded"]),
        (_causal_trades("a", a), ["a"]),
        (pl.concat([_causal_trades("a", a), _causal_trades("b", b)[43:]]), ["a", "b"]),
    ):
        undefined = research.symmetric_cpcv_selection_diagnostic(
            frame, arms=arms, window_end_ns=end_ns
        )
        assert undefined["passed"] is False and undefined["pbo"] == {"1x": None, "2x": None}
    with pytest.raises(ValueError, match="preregistered arms"):
        research.symmetric_cpcv_selection_diagnostic(trades, arms=["a"], window_end_ns=end_ns)
    # P1-11: only an exact integer nanosecond bound can close either stage.
    bounds: list[Any] = [float(end_ns), float("nan"), float("inf"), True, 0, -1, None, "1"]
    for bound in bounds:
        with pytest.raises(ValueError, match="positive integer"):
            research.walk_forward_oos_validation(_causal_trades("a", a), window_end_ns=bound)
        with pytest.raises(ValueError, match="positive integer"):
            research.symmetric_cpcv_selection_diagnostic(
                trades, arms=["a", "b"], window_end_ns=bound
            )
    # P2-2: overflowing daily returns leave PBO undefined.
    huge = trades.with_columns(return_1x=pl.lit(1e308), return_2x=pl.lit(1e308))
    overflow = research.symmetric_cpcv_selection_diagnostic(
        huge, arms=["a", "b"], window_end_ns=end_ns
    )
    assert overflow["passed"] is False and overflow["pbo"] == {"1x": None, "2x": None}
    # Two purged dates cannot separate labels that stay open for four days.
    with pytest.raises(ValueError, match="overlaps a test label"):
        research.symmetric_cpcv_selection_diagnostic(
            trades.filter(pl.col("decision_ts_ns") < end_ns - 5 * 86_400_000_000_000).with_columns(
                label_end_ts_ns=pl.col("decision_ts_ns") + 4 * 86_400_000_000_000
            ),
            arms=["a", "b"],
            window_end_ns=end_ns,
        )


def test_compute_causal_market_regime_prefix_non_lookahead() -> None:
    k = 80
    full_df = _build_regime_bars_with_late_crash(k=k, extra=40)
    cutoff_t_close_ns = _PREWALL_START_NS + k * discovery.BAR_DURATION_NS
    prefix_df = full_df.filter(pl.col("t_ns") < cutoff_t_close_ns)

    reg_prefix = discovery.compute_causal_market_regime(prefix_df)
    reg_full = discovery.compute_causal_market_regime(full_df)

    assert len(reg_prefix) == k
    for ts, val in reg_prefix.items():
        assert ts <= cutoff_t_close_ns
        assert reg_full[ts] == val
    # Liveness: the late crash actually drives bear/crash (-1) regimes after index k.
    post_crash_regs = [val for ts, val in reg_full.items() if ts > cutoff_t_close_ns]
    assert -1 in post_crash_regs

    _assert_walk_forward_is_strictly_forward()
    _assert_symmetric_cpcv_is_only_a_diagnostic()


# --- 3. skchange (PELT, MovingWindow, CAPA) -------------------------------------------------------


def test_detect_skchange_regime_anomalies_stationary_and_shift() -> None:
    rng = np.random.default_rng(89)
    stationary = rng.normal(0.0, 0.001, size=100)
    stat_res = discovery.detect_skchange_regime_anomalies(stationary, min_segment_length=5)
    assert stat_res["latest_regime_break"] is False
    assert stat_res["skchange_version"] == pkg_version("skchange")

    shifted = np.concatenate(
        [
            rng.normal(0.0, 0.001, size=100),
            rng.normal(0.01, 0.008, size=20),
        ]
    )
    shift_res = discovery.detect_skchange_regime_anomalies(shifted, min_segment_length=5)
    assert shift_res["n_changepoints"] >= 1
    assert shift_res["latest_regime_break"] is True
    assert min(abs(cp - 100) for cp in shift_res["changepoints"]) <= 5


@pytest.mark.parametrize(
    "bad_returns",
    [
        [],
        [0.01, float("nan"), 0.02],
        [0.01, float("inf"), 0.02],
        [0.01, float("-inf"), 0.02],
    ],
    ids=["empty", "nan_value", "pos_inf", "neg_inf"],
)
def test_detect_skchange_regime_anomalies_rejects_bad_inputs(bad_returns: list[float]) -> None:
    with pytest.raises(ValueError):
        discovery.detect_skchange_regime_anomalies(bad_returns)


# --- 4. ruptures Pelt parity ----------------------------------------------------------------------


def test_ruptures_pelt_threshold_parity_short_and_shifted() -> None:
    rng = np.random.default_rng(890)
    short_vals = rng.uniform(0.001, 0.010, size=10)
    assert discovery._pelt_threshold(short_vals) == pytest.approx(
        float(np.quantile(short_vals, 0.90))
    )

    shifted_vals = np.concatenate(
        [
            np.full(30, 0.002) + rng.normal(0.0, 0.0002, size=30),
            np.full(30, 0.040) + rng.normal(0.0, 0.0005, size=30),
        ]
    )
    pts = rpt.Pelt(model="rbf", min_size=5).fit(shifted_vals.reshape(-1, 1)).predict(pen=1.5)
    bkps = [b for b in pts if b < shifted_vals.size]
    assert bkps
    expected = float(np.median(shifted_vals[bkps]))
    assert discovery._pelt_threshold(shifted_vals) == pytest.approx(expected)


# --- 5. Hypothesis RuleBasedStateMachine (live promotion parity) ----------------------------------


_MERIT_MAX_PREWALL_TS = datetime(2026, 9, 30, 15, 0, 0, tzinfo=UTC)


class _MeritEvidenceFixture:
    """Module-level temporary pre-wall merit evidence cache (zero mocks)."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="noesis-w89-merit-")
        self._cache: dict[datetime, Any] = {}
        self._get_evidence(_MERIT_NOW_TS)

    def _get_evidence(self, now: datetime) -> Any:
        if now not in self._cache:
            subdir = Path(self._tmpdir.name) / now.strftime("%Y%m%dT%H%M%SZ")
            subdir.mkdir(parents=True, exist_ok=True)
            plan = tlm._base_plan(before=now)
            manifests_dir = tlm._write_plan(subdir, plan, now=now)
            self._cache[now] = merit._read_evidence(manifests_dir)
        return self._cache[now]

    def evaluate(self, prior_state: dict[str, Any] | None, now: datetime) -> dict[str, Any]:
        return merit._evaluate(self._get_evidence(now), _MERIT_THRESHOLDS, now, prior_state)


_SHARED_EVIDENCE: _MeritEvidenceFixture | None = None


def _get_shared_evidence() -> _MeritEvidenceFixture:
    global _SHARED_EVIDENCE
    if _SHARED_EVIDENCE is None:
        _SHARED_EVIDENCE = _MeritEvidenceFixture()
    return _SHARED_EVIDENCE


class LivePromotionStateMachine(RuleBasedStateMachine):
    """Stateful parity fuzzer for ``tier0_sota.live.merit.next_promotion_state``."""

    def __init__(self) -> None:
        super().__init__()
        self._fixture = _get_shared_evidence()
        self.state: dict[str, Any] = merit.initial_promotion_state(now_utc=_MERIT_INIT_TS)
        self.now = _MERIT_NOW_TS
        self.last_live_clean_by_leg: dict[str, bool] = {leg: False for leg in merit.LEGS}
        self.seen_transitions: set[str] = set()

    @initialize()
    def seed_initial_paper_state(self) -> None:
        self.state = merit.initial_promotion_state(now_utc=_MERIT_INIT_TS)
        self.now = _MERIT_NOW_TS
        self.last_live_clean_by_leg = {leg: False for leg in merit.LEGS}
        self.seen_transitions = set()
        for leg in merit.LEGS:
            assert self.state["legs"][leg]["status"] == "PAPER"
            assert self.state["legs"][leg]["live_entry_eligible"] is False

    @rule()
    def step_missing_live_evidence(self) -> None:
        record = self._fixture.evaluate(self.state, self.now)
        self.state = merit.next_promotion_state(
            self.state,
            record,
            live_evidence=None,
            now_utc=self.now,
            thresholds=_MERIT_THRESHOLDS,
        )
        self.last_live_clean_by_leg = {leg: False for leg in merit.LEGS}
        self.seen_transitions.add("missing_live_evidence")
        for leg in merit.LEGS:
            assert self.state["legs"][leg]["live_entry_eligible"] is False

    @rule()
    def step_malformed_live_evidence(self) -> None:
        record = self._fixture.evaluate(self.state, self.now)
        self.state = merit.next_promotion_state(
            self.state,
            record,
            live_evidence={"fuse_sessions": "not-a-list"},
            now_utc=self.now,
            thresholds=_MERIT_THRESHOLDS,
        )
        self.last_live_clean_by_leg = {leg: False for leg in merit.LEGS}
        self.seen_transitions.add("malformed_live_evidence")
        for leg in merit.LEGS:
            assert self.state["legs"][leg]["live_entry_eligible"] is False

    @rule()
    def step_unbound_record(self) -> None:
        unrelated_prior = merit.initial_promotion_state(now_utc=_MERIT_INIT_TS - timedelta(days=1))
        unbound_record = self._fixture.evaluate(unrelated_prior, self.now)
        self.state = merit.next_promotion_state(
            self.state,
            unbound_record,
            live_evidence=tlm._live([]),
            now_utc=self.now,
            thresholds=_MERIT_THRESHOLDS,
        )
        self.last_live_clean_by_leg = {leg: False for leg in merit.LEGS}
        self.seen_transitions.add("unbound_record")
        for leg in merit.LEGS:
            assert self.state["legs"][leg]["live_entry_eligible"] is False

    @rule()
    def step_open_protection_fault(self) -> None:
        record = self._fixture.evaluate(self.state, self.now)
        self.state = merit.next_promotion_state(
            self.state,
            record,
            live_evidence=tlm._live([], faults=1),
            now_utc=self.now,
            thresholds=_MERIT_THRESHOLDS,
        )
        self.last_live_clean_by_leg = {"LONG": False, "SHORT": True}
        self.seen_transitions.add("open_protection_fault")
        assert self.state["legs"]["LONG"]["live_entry_eligible"] is False

    @rule()
    def step_none_prior_state(self) -> None:
        record = self._fixture.evaluate(self.state, self.now)
        self.state = merit.next_promotion_state(
            None,
            record,
            live_evidence=tlm._live([]),
            now_utc=self.now,
            thresholds=_MERIT_THRESHOLDS,
        )
        self.last_live_clean_by_leg = {leg: False for leg in merit.LEGS}
        self.seen_transitions.add("none_prior_state")
        for leg in merit.LEGS:
            assert self.state["legs"][leg]["status"] == "DEMOTED"
            assert "PRIOR_STATE_MISSING" in self.state["legs"][leg]["demotion_reasons"]
            assert self.state["legs"][leg]["live_entry_eligible"] is False

    @rule()
    def step_advance_clock_prewall(self) -> None:
        next_now = self.now + timedelta(days=1)
        if next_now <= _MERIT_MAX_PREWALL_TS:
            self.now = next_now
            self.seen_transitions.add("advance_clock_prewall")

    @rule()
    def step_clean_merit_pass(self) -> None:
        prior_statuses = {leg: self.state["legs"][leg]["status"] for leg in merit.LEGS}
        record = self._fixture.evaluate(self.state, self.now)
        self.state = merit.next_promotion_state(
            self.state,
            record,
            live_evidence=tlm._live([]),
            now_utc=self.now,
            thresholds=_MERIT_THRESHOLDS,
        )
        self.last_live_clean_by_leg = {leg: True for leg in merit.LEGS}
        self.seen_transitions.add("clean_merit_pass")
        for leg in merit.LEGS:
            entry = self.state["legs"][leg]
            if prior_statuses[leg] == "PAPER":
                assert entry["status"] == "PROMOTED"
                assert entry["capital_step"]["index"] == 0
                assert entry["live_entry_eligible"] is True
            elif prior_statuses[leg] == "DEMOTED":
                cooloff = entry["cooloff"]
                assert cooloff is not None
                completed = cooloff["cooloff_sessions_completed"]
                if cooloff["released"] is True:
                    assert (
                        completed is not None
                        and completed >= _MERIT_THRESHOLDS.demotion_cooloff_sessions
                    )
                    assert cooloff["evidence_newer_than_demotion"] is True
                    if cooloff["live_causes"]:
                        assert (
                            cooloff["live_confirmed_round_trips_after_demotion"] or 0
                        ) >= merit.LIVE_CAUSE_RELEASE_CONFIRMED_ROUND_TRIPS
                    assert entry["status"] == "PROMOTED"
                    assert entry["live_entry_eligible"] is True
                else:
                    assert (
                        completed is None
                        or completed < _MERIT_THRESHOLDS.demotion_cooloff_sessions
                        or cooloff["evidence_newer_than_demotion"] is not True
                        or (
                            cooloff["live_causes"]
                            and (cooloff["live_confirmed_round_trips_after_demotion"] or 0)
                            < merit.LIVE_CAUSE_RELEASE_CONFIRMED_ROUND_TRIPS
                        )
                    )
                    assert entry["status"] == "DEMOTED"
                    assert "DEMOTION_LATCHED" in entry["hold_reasons"]
                    assert entry["live_entry_eligible"] is False

    @invariant()
    def promotion_state_invariants_hold(self) -> None:
        for leg in merit.LEGS:
            entry = self.state["legs"][leg]
            assert entry["status"] in {"PAPER", "PROMOTED", "DEMOTED"}
            cap_step = entry["capital_step"]
            assert isinstance(cap_step, dict)
            assert cap_step["index"] in range(len(merit.CAPITAL_LADDER))
            if entry["live_entry_eligible"] is True:
                assert entry["status"] == "PROMOTED"
                assert self.last_live_clean_by_leg[leg] is True


LivePromotionStateMachine.TestCase.settings = _PROMOTION_STATE_SETTINGS
TestLivePromotionStateMachine = LivePromotionStateMachine.TestCase


def test_live_promotion_paper_to_promoted_to_demoted_liveness() -> None:
    fixture = _get_shared_evidence()
    s0 = merit.initial_promotion_state(now_utc=_MERIT_INIT_TS)
    assert all(s0["legs"][leg]["status"] == "PAPER" for leg in merit.LEGS)

    rec0 = fixture.evaluate(s0, _MERIT_NOW_TS)
    s1 = merit.next_promotion_state(
        s0,
        rec0,
        live_evidence=tlm._live([]),
        now_utc=_MERIT_NOW_TS,
        thresholds=_MERIT_THRESHOLDS,
    )
    for leg in merit.LEGS:
        assert s1["legs"][leg]["status"] == "PROMOTED"
        assert s1["legs"][leg]["transition"] == "PROMOTED"
        assert s1["legs"][leg]["capital_step"]["index"] == 0
        assert s1["legs"][leg]["live_entry_eligible"] is True

    # Open protection fault demotes LONG immediately while SHORT stays PROMOTED.
    rec1 = fixture.evaluate(s1, _MERIT_NOW_TS)
    s2 = merit.next_promotion_state(
        s1,
        rec1,
        live_evidence=tlm._live([], faults=1),
        now_utc=_MERIT_NOW_TS,
        thresholds=_MERIT_THRESHOLDS,
    )
    assert s2["legs"]["LONG"]["status"] == "DEMOTED"
    assert s2["legs"]["LONG"]["transition"] == "DEMOTED"
    assert s2["legs"]["LONG"]["live_entry_eligible"] is False
    assert "LIVE_PROTECTION_FAULT" in s2["legs"]["LONG"]["demotion_reasons"]
    assert s2["legs"]["SHORT"]["status"] == "PROMOTED"
    assert s2["legs"]["SHORT"]["live_entry_eligible"] is True

    # Re-evaluating cleanly during cooloff (< 5 sessions) keeps LONG latched DEMOTED.
    rec2 = fixture.evaluate(s2, _MERIT_NOW_TS)
    s3 = merit.next_promotion_state(
        s2,
        rec2,
        live_evidence=tlm._live([]),
        now_utc=_MERIT_NOW_TS,
        thresholds=_MERIT_THRESHOLDS,
    )
    assert s3["legs"]["LONG"]["status"] == "DEMOTED"
    assert "DEMOTION_LATCHED" in s3["legs"]["LONG"]["hold_reasons"]
    assert s3["legs"]["LONG"]["live_entry_eligible"] is False

    # Near-boundary 1: enough sessions, 1 confirmed live round trip short -> stays DEMOTED.
    post_cooloff_ts = _MERIT_MAX_PREWALL_TS
    rec_post = fixture.evaluate(s2, post_cooloff_ts)
    one_trip_short = tlm._trips(
        merit.LIVE_CAUSE_RELEASE_CONFIRMED_ROUND_TRIPS - 1,
        start=_MERIT_NOW_TS + timedelta(minutes=5),
        authority="OPERATOR_CONFIRMED",
    )
    s_short_trips = merit.next_promotion_state(
        s2,
        rec_post,
        live_evidence=tlm._live(one_trip_short),
        now_utc=post_cooloff_ts,
        thresholds=_MERIT_THRESHOLDS,
    )
    assert s_short_trips["legs"]["LONG"]["status"] == "DEMOTED"
    assert s_short_trips["legs"]["LONG"]["cooloff"]["released"] is False
    assert (
        s_short_trips["legs"]["LONG"]["cooloff"]["cooloff_sessions_completed"]
        >= _MERIT_THRESHOLDS.demotion_cooloff_sessions
    )
    assert s_short_trips["legs"]["LONG"]["cooloff"]["evidence_newer_than_demotion"] is True
    assert "DEMOTION_LATCHED" in s_short_trips["legs"]["LONG"]["hold_reasons"]
    assert s_short_trips["legs"]["LONG"]["live_entry_eligible"] is False

    # Near-boundary 2: enough confirmed trips, 1 XNYS session short (4 < 5) -> stays DEMOTED.
    short_cooloff_ts = datetime(2026, 9, 29, 15, 0, 0, tzinfo=UTC)
    rec_short_cooloff = fixture.evaluate(s2, short_cooloff_ts)
    confirmed_trips = tlm._trips(
        merit.LIVE_CAUSE_RELEASE_CONFIRMED_ROUND_TRIPS,
        start=_MERIT_NOW_TS + timedelta(minutes=5),
        authority="OPERATOR_CONFIRMED",
    )
    s_short_sessions = merit.next_promotion_state(
        s2,
        rec_short_cooloff,
        live_evidence=tlm._live(confirmed_trips),
        now_utc=short_cooloff_ts,
        thresholds=_MERIT_THRESHOLDS,
    )
    assert s_short_sessions["legs"]["LONG"]["status"] == "DEMOTED"
    assert s_short_sessions["legs"]["LONG"]["cooloff"]["released"] is False
    assert (
        s_short_sessions["legs"]["LONG"]["cooloff"]["cooloff_sessions_completed"]
        == _MERIT_THRESHOLDS.demotion_cooloff_sessions - 1
    )
    assert s_short_sessions["legs"]["LONG"]["cooloff"]["evidence_newer_than_demotion"] is True
    assert "DEMOTION_LATCHED" in s_short_sessions["legs"]["LONG"]["hold_reasons"]
    assert s_short_sessions["legs"]["LONG"]["live_entry_eligible"] is False

    # Post-cooloff (>= 5 XNYS sessions, still strictly <= 2026-09-30) with fresh manifests
    # newer than demotion and required clean operator-confirmed live round trips -> re-promoted.
    s4 = merit.next_promotion_state(
        s2,
        rec_post,
        live_evidence=tlm._live(confirmed_trips),
        now_utc=post_cooloff_ts,
        thresholds=_MERIT_THRESHOLDS,
    )
    assert s4["legs"]["LONG"]["status"] == "PROMOTED"
    assert s4["legs"]["LONG"]["transition"] == "PROMOTED"
    assert s4["legs"]["LONG"]["live_entry_eligible"] is True
    assert s4["legs"]["LONG"]["cooloff"]["released"] is True
    assert (
        s4["legs"]["LONG"]["cooloff"]["cooloff_sessions_completed"]
        >= _MERIT_THRESHOLDS.demotion_cooloff_sessions
    )
