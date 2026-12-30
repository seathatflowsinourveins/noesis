"""W12: date-aligned CPCV PBO, multi-variant Hansen SPA and the gated River ADWIN clock."""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from river.drift import ADWIN

from tier0_sota import discovery as disc
from tier0_sota import research as res

_DAYS = [date(2026, 3, 2) + timedelta(days=i) for i in range(80)]
# A beats B by 50 bps on every common date. B starts 8 sessions (one CPCV fold) earlier with a
# windfall, so positional stacking makes every split pick the out-of-sample loser: PBO 0 -> 1.
_A = 0.01 + 0.001 * (np.arange(64) % 8)
_B = np.concatenate([np.ones(8), _A - 0.005])
_A_DAYS, _B_DAYS = _DAYS[8:72], _DAYS[:72]
_ALIGNED, _POSITIONAL = np.column_stack([_A, _A - 0.005]), np.column_stack([_A, _B[:64]])
_GATE5 = "5_hansen_spa_significant"


def _noise(seed: int, size: int = 64) -> np.ndarray:
    return 0.008 + 0.004 * np.random.default_rng(seed).standard_normal(size)


def _dated_forms() -> dict[str, tuple[Any, dict[str, Any]]]:
    map_a = dict(zip(_A_DAYS, _A.tolist(), strict=True))
    map_b = dict(zip(_B_DAYS[::-1], _B[::-1].tolist(), strict=True))  # unsorted on purpose
    return {
        "trial_dates": ([_A, _B], {"trial_dates": [_A_DAYS, _B_DAYS]}),
        "tuples": ([(_A_DAYS, _A), (_B_DAYS, _B)], {}),
        "dicts": ([map_a, map_b], {}),
        "series": ([pd.Series(_A, index=_A_DAYS), pd.Series(_B, index=_B_DAYS)], {}),
        "named_dicts": ({"a": map_a, "b": map_b}, {}),
    }


def test_pbo_aligns_on_dates_in_every_form_and_keeps_the_positional_path() -> None:
    assert res._compute_cpcv_pbo(list(_ALIGNED.T)) == 0.0
    assert res._compute_cpcv_pbo([_A, _B]) == 1.0
    for form, (variants, kw) in _dated_forms().items():
        mat, is_dated, n_raw = res._align_trial_returns_panel(variants, **kw)
        assert mat is not None and (is_dated, n_raw) == (True, 2), form
        np.testing.assert_array_equal(mat, _ALIGNED, err_msg=form)
        assert res._compute_cpcv_pbo(variants, **kw) == 0.0, form
    # The same calendar dates spelled as ISO strings and as datetime64[ns] still align.
    iso_a = ([d.isoformat() for d in _A_DAYS], _A)
    assert res._compute_cpcv_pbo([iso_a, (np.array(_B_DAYS, dtype="datetime64[ns]"), _B)]) == 0.0
    # Naive intraday timestamps spanning midnight stay in one domain alongside date keys.
    intraday = [datetime(2026, 3, 2, 0, 0) + timedelta(minutes=i) for i in range(64)]
    assert res._compute_cpcv_pbo([(intraday, _A), (intraday, _A - 0.005)]) == 0.0
    # A constant variant on disjoint dates leaves before the dates are intersected.
    old_days = [d - timedelta(days=400) for d in _DAYS[:16]]
    flat = (old_days, np.full(16, 0.001))
    panel = res._align_trial_returns_panel_full([flat, (_A_DAYS, _A), (_B_DAYS, _B)])
    assert panel.mat is not None and (panel.col_indices, panel.n_raw) == ((1, 2), 3)
    np.testing.assert_array_equal(panel.mat, _ALIGNED)


def test_pbo_fails_closed_below_48_common_dates() -> None:
    assert res.cpcv_min_samples() == 48
    left, right = (_DAYS[:60], _noise(1, 60)), _noise(2, 60)
    assert res._compute_cpcv_pbo([left, (_DAYS[13:73], right)]) is None  # 47 common dates
    assert res._compute_cpcv_pbo([left, (_DAYS[12:72], right)]) is not None  # 48 common dates
    full = [(_DAYS[:64], _noise(3)), (_DAYS[:64], _noise(4))]
    assert res._compute_cpcv_pbo([*full, (_DAYS[:40], _noise(5, 40))]) is None
    # One unusable variant voids the panel; dropping it would hide a trial from the correction.
    x, y = _noise(3), _noise(4)
    with_nan = np.r_[_noise(5, 63), np.nan]
    voided: dict[str, list[Any]] = {
        "short": [x, y, _noise(5, 15)],
        "nan": [x, y, with_nan],
        "constant once truncated": [x, np.r_[np.zeros(64), 0.03]],
        "dated short": [*full, (_DAYS[:15], _noise(5, 15))],
        "dated nan": [*full, (_DAYS[:64], with_nan)],
    }
    for name, variants in voided.items():
        assert res._compute_cpcv_pbo(variants) is None, name
        rep = res.falsify_trade_returns(
            x, n_trials_total=3, trial_returns=variants, trials_are_aligned=True
        )
        assert (rep["spa_p"], rep["spa_p_upper"], rep["pbo"]) == (1.0, 1.0, None), name
        assert rep["spa_scope"] == "panel_unavailable_fail_closed", name
        assert rep["gate_checks"][_GATE5] is False and rep["promoted"] is False, name


def test_date_contract_violations_raise() -> None:
    good, by_date = (_A_DAYS, _A), dict(zip(_A_DAYS, _A.tolist(), strict=True))
    pair = {"trial_dates": [_A_DAYS, _A_DAYS]}
    twice = [*_A_DAYS[:24], *(np.datetime64(d) for d in _A_DAYS[:24])]
    cases: list[tuple[str, Any, dict[str, Any]]] = [
        ("duplicate", [good, ([*_A_DAYS[:-1], _A_DAYS[0]], _A)], {}),
        ("duplicate", [good, (twice, _A[:48])], {}),
        ("length mismatch", [good, (_A_DAYS[:-1], _A)], {}),
        ("Cannot mix", [good, _A], {}),
        ("one-to-one", [good, good], pair),
        ("non-bool", [good, (_A_DAYS, [*_A[:-1].tolist(), True])], {}),
        ("non-null", [good, (_A_DAYS, [*_A[:-1].tolist(), None])], {}),
        ("Mixed date key", [by_date, {**by_date, 5: 0.01}], {}),
        ("Mixed date key", [good, (list(range(64)), _A)], {}),
        ("must be 1D", [_A[:, None], _B], {}),
        ("non-null/non-bool", [_A, [*_A[:-1].tolist(), True]], {}),
        ("not a tuple", good, {}),
    ]
    for key in (None, float("nan"), pd.NaT, np.datetime64("NaT")):
        cases.append(("missing date", [by_date, {**by_date, key: 0.01}], {}))
    for flag in (True, False):
        cases.append(("Boolean date keys", [by_date, {**by_date, flag: 0.01}], {}))
    for message, variants, kw in cases:
        with pytest.raises(ValueError, match=message):
            res._compute_cpcv_pbo(variants, **kw)
        with pytest.raises(ValueError, match=message):
            res.falsify_trade_returns(_A, n_trials_total=2, trial_returns=variants, **kw)
    for index in (True, -1, 2, 0.0):
        with pytest.raises(ValueError, match="candidate_trial_index"):
            res.falsify_trade_returns(
                _A, n_trials_total=2, trial_returns=[_A, _B], candidate_trial_index=index
            )


def test_spa_receives_every_variant_on_the_aligned_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    # First call, second call. The panel is worse on one p-value and the candidate on the other.
    p_values = [(0.04, 0.01), (0.02, 0.05)]
    better: list[int] = []

    def _spy(benchmark: np.ndarray, models: np.ndarray, **_kw: Any) -> SimpleNamespace:
        p, p_upper = p_values[len(calls)]
        calls.append((benchmark, models))
        return SimpleNamespace(
            compute=lambda: None,
            pvalues={"consistent": p, "upper": p_upper},
            better_models=lambda **_k: np.asarray(better, dtype=int),
        )

    monkeypatch.setattr("arch.bootstrap.SPA", _spy)
    rets = _noise(7)
    cand = rets[:, None]
    joint, aligned = "panel_and_separate_candidate", {"trials_are_aligned": True}
    cases: list[tuple[Any, dict[str, Any], list[np.ndarray], str]] = [
        (variants, kw, [_ALIGNED, cand], joint) for variants, kw in _dated_forms().values()
    ]
    cases += [
        ([_A, _B], aligned, [_POSITIONAL, cand], joint),
        ([_A, _B], {}, [cand], "candidate_only_unaligned_trials"),
        (None, {}, [cand], "candidate_only"),
        ([_A], {}, [cand], "candidate_only"),
    ]
    for variants, kw, panels, scope in cases:
        calls.clear()
        rep = res.falsify_trade_returns(rets, n_trials_total=2, trial_returns=variants, **kw)
        assert len(calls) == len(panels)
        for (benchmark, models), panel in zip(calls, panels, strict=True):
            np.testing.assert_array_equal(benchmark, np.zeros(64))
            np.testing.assert_array_equal(models, -panel)
        worst = (0.04, 0.05) if len(panels) == 2 else (0.04, 0.01)
        assert (rep["spa_p"], rep["spa_p_upper"]) == worst
        assert (rep["spa_scope"], rep["spa_candidate_in_better_models"]) == (scope, None)

    arms = [rets, _noise(8)]
    nan = float("nan")
    for p_pair in ([(nan, 0.01), (0.01, 0.01)], [(0.01, 0.01), (0.01, nan)]):
        p_values[:] = p_pair
        for variants in ([_A, _B], arms):  # separate candidate, then selected member
            calls.clear()
            rep = res.falsify_trade_returns(
                rets, n_trials_total=2, trial_returns=variants, **aligned
            )
            assert rep["gate_checks"][_GATE5] is False and rep["promoted"] is False
    # Every p-value passes, so only membership in the superior set decides Gate 5.
    p_values[:] = [(0.01, 0.02), (0.01, 0.02)]
    for winners, passes in (([0], True), ([1], False)):
        better[:] = winners
        for extra in ({}, {"candidate_trial_index": 0}):
            calls.clear()
            rep = res.falsify_trade_returns(
                rets, n_trials_total=2, trial_returns=arms, **aligned, **extra
            )
            assert rep["spa_scope"] == "panel_selected_member"
            assert rep["spa_candidate_in_better_models"] is passes
            assert rep["gate_checks"][_GATE5] is passes
    # A longer native member under trials_are_aligned=True is still checked against better_models.
    calls.clear()
    better[:] = [1]
    long_arm = np.r_[rets, np.full(8, 0.001)]
    rep = res.falsify_trade_returns(
        long_arm, n_trials_total=2, trial_returns=[long_arm, _noise(8)], **aligned
    )
    assert rep["spa_scope"] == "panel_selected_member"
    assert rep["spa_candidate_in_better_models"] is False
    assert rep["gate_checks"][_GATE5] is False


def test_real_spa_on_dated_variants_and_fail_closed_overlap() -> None:
    def _falsify(starts: tuple[int, ...], size: int, sign: float = 1.0) -> dict[str, Any]:
        days = [d.isoformat() for d in _DAYS]
        arms = [dict(zip(days[s:], _noise(s, size).tolist(), strict=False)) for s in starts]
        return res.falsify_trade_returns(sign * _noise(0), n_trials_total=3, trial_returns=arms)

    rep = _falsify((0, 4, 8), 64)
    assert isinstance(rep["pbo"], float) and 0.0 <= rep["spa_p"] <= rep["spa_p_upper"] < 0.05
    rep = _falsify((0, 4, 8), 64, sign=-1.0)  # losing candidate, same strong arms
    assert rep["spa_p"] >= 0.05 and rep["spa_p_upper"] >= 0.05
    assert rep["gate_checks"][_GATE5] is False and rep["promoted"] is False
    for starts in ((0, 30), (0, 40)):  # 10 common dates, then none
        rep = _falsify(starts, 40)
        assert (rep["spa_p"], rep["spa_p_upper"], rep["pbo"]) == (1.0, 1.0, None)
        assert rep["promoted"] is False

    def _both_forms(rets: np.ndarray, arms: list[np.ndarray], n_trials: int) -> dict[str, Any]:
        """Require one identical report from positional and dated arms, then return it."""
        days = [_DAYS[0] + timedelta(days=i) for i in range(max(a.size for a in arms))]
        dated = [(days[: a.size], a) for a in arms]
        by_position = res.falsify_trade_returns(
            rets, n_trials_total=n_trials, trial_returns=arms, trials_are_aligned=True
        )
        by_date = res.falsify_trade_returns(rets, n_trials_total=n_trials, trial_returns=dated)
        assert by_position == by_date
        return by_date

    # y loses on its last 64 days only. On the 64 common days both arms have the same Sharpe, so a
    # truncated trial variance would be about 0 and would not deflate the candidate at all.
    x = _noise(1)
    rep = _both_forms(x, [x, np.r_[0.95 * x, np.full(64, -0.02)]], 100)
    assert rep["dsr"] < 0.95 and rep["promoted"] is False

    # Arm 0 (t about 2.5) is significant alone and arm 1 (t about 8) makes the panel significant,
    # but arm 0 is below the critical value for the best of 40 arms.
    z = np.random.default_rng(0).standard_normal((64, 40))
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    z[:, 0] += 2.5 / 8.0
    z[:, 1] += 1.0
    arms = list(0.001 * z.T)
    for col, superior in ((0, False), (1, True)):
        rep = _both_forms(arms[col], arms, 40)
        assert rep["spa_p"] < 0.05 and rep["spa_p_upper"] < 0.05
        assert rep["spa_scope"] == "panel_selected_member"
        assert rep["spa_candidate_in_better_models"] is superior
        assert rep["gate_checks"][_GATE5] is superior
        assert superior or rep["promoted"] is False


def _bars(closes: np.ndarray) -> pl.DataFrame:
    idx = np.arange(closes.size)
    t_ns = 1_789_479_000_000_000_000 + idx * disc.BAR_DURATION_NS  # from 2026-09-15 09:30 ET
    cols: dict[str, Any] = {"symbol": ["SPY"] * closes.size, "t_ns": t_ns, "o": closes, "c": closes}
    cols |= {"h": closes * 1.001, "l": closes * 0.999, "v": 10_000.0 + 100.0 * (idx % 7)}
    return pl.DataFrame(cols | {"t_close_ns": t_ns + disc.BAR_DURATION_NS})


def test_discovery_adwin_checks_every_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    # stumpy and skchange compile under Numba on first use and do not feed the ADWIN flag.
    profile = SimpleNamespace(left_P_=np.ones(8), update=lambda _x: None)
    monkeypatch.setitem(sys.modules, "stumpy", SimpleNamespace(stumpi=lambda *_a, **_kw: profile))
    monkeypatch.setattr(disc, "detect_skchange_regime_anomalies", lambda *_a, **_kw: {})
    monkeypatch.delenv("TIER0_ADWIN_CLOCK", raising=False)
    # 45 flat bars, then |log return| == 2 on every bar; default ADWIN only looks at 31 and 63.
    idx = np.arange(64)
    closes = np.where((idx >= 45) & (idx % 2 == 1), 100.0 * np.exp(2.0), 100.0)
    rets = np.abs(np.diff(np.log(closes), prepend=np.log(closes[0]))).tolist()
    fast, slow = (
        [i for i, r in enumerate(rets) if (det.update(r), det.drift_detected)[1]]
        for det in (ADWIN(delta=0.01, clock=1), ADWIN(delta=0.01))
    )
    assert 45 < fast[0] < 63 and min(slow, default=64) > fast[0]
    step, bars = _bars(closes[: fast[0] + 1]), _bars(100.0 + np.sin(np.arange(60)))
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr("river.drift.ADWIN", lambda **kw: seen.append(kw) or ADWIN(**kw))

    def _check(clock: int, **kw: Any) -> None:
        """All three callers pass `clock`, and only clock=1 sees the step between checks."""
        seen.clear()
        disc.compute_causal_market_regime(bars, **kw)
        disc.generate_upstream_reversal_signals(bars, **kw)
        flags = disc._compute_upstream_reversal_indicators(step, natr_fallback=0.01, **kw)
        assert seen == [{"delta": 0.01, "clock": clock}] * 3
        assert flags["adwin_drift"] is (clock == 1)

    _check(32)  # Unset: live scoring is unchanged until the ADR-0048 D3-S7 pilot promotes.
    _check(1, adwin_clock=1)
    monkeypatch.setenv("TIER0_ADWIN_CLOCK", "1")
    _check(1)
    _check(32, adwin_clock=32)  # An explicit argument wins over the environment.
    monkeypatch.setenv("TIER0_ADWIN_CLOCK", "7")
    for call in (
        lambda: disc.compute_causal_market_regime(bars),
        lambda: disc.generate_upstream_reversal_signals(bars),
        lambda: disc._compute_upstream_reversal_indicators(bars, natr_fallback=0.01),
    ):
        with pytest.raises(ValueError, match="must be 1 or 32"):
            call()
