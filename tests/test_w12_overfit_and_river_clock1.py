"""W12: date-aligned CPCV PBO, multi-variant Hansen SPA and per-bar (``clock=1``) River ADWIN."""

from __future__ import annotations

import sys
from datetime import date, timedelta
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


def test_pbo_fails_closed_below_48_common_dates() -> None:
    assert res.cpcv_min_samples() == 48
    left, right = (_DAYS[:60], _noise(1, 60)), _noise(2, 60)
    assert res._compute_cpcv_pbo([left, (_DAYS[13:73], right)]) is None  # 47 common dates
    assert res._compute_cpcv_pbo([left, (_DAYS[12:72], right)]) is not None  # 48 common dates
    full = [(_DAYS[:64], _noise(3)), (_DAYS[:64], _noise(4))]
    assert res._compute_cpcv_pbo([*full, (_DAYS[:40], _noise(5, 40))]) is None


def test_date_contract_violations_raise() -> None:
    good, by_date = (_A_DAYS, _A), dict(zip(_A_DAYS, _A.tolist(), strict=True))
    pair = {"trial_dates": [_A_DAYS, _A_DAYS]}
    cases: list[tuple[str, list[Any], dict[str, Any]]] = [
        ("duplicate", [good, ([*_A_DAYS[:-1], _A_DAYS[0]], _A)], {}),
        ("length mismatch", [good, (_A_DAYS[:-1], _A)], {}),
        ("Cannot mix", [good, _A], {}),
        ("one-to-one", [good, good], pair),
        ("non-bool", [good, (_A_DAYS, [*_A[:-1].tolist(), True])], {}),
        ("non-null", [good, (_A_DAYS, [*_A[:-1].tolist(), None])], {}),
    ]
    for key in (None, float("nan"), pd.NaT, np.datetime64("NaT")):
        cases.append(("missing date", [by_date, {**by_date, key: 0.01}], {}))
    for message, variants, kw in cases:
        with pytest.raises(ValueError, match=message):
            res._compute_cpcv_pbo(variants, **kw)


def test_spa_receives_every_variant_on_the_aligned_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    p_values = [(0.01, 0.02), (0.03, 0.04)]  # first call, second call

    def _spy(benchmark: np.ndarray, models: np.ndarray, **_kw: Any) -> SimpleNamespace:
        p, p_upper = p_values[len(calls)]
        calls.append((benchmark, models))
        return SimpleNamespace(compute=lambda: None, pvalues={"consistent": p, "upper": p_upper})

    monkeypatch.setattr("arch.bootstrap.SPA", _spy)
    rets = _noise(7)
    cand = rets[:, None]
    cases: list[tuple[Any, dict[str, Any], list[np.ndarray]]] = [
        (variants, kw, [_ALIGNED, cand]) for variants, kw in _dated_forms().values()
    ]
    cases += [([_A, _B], {}, [_POSITIONAL, cand]), (None, {}, [cand]), ([_A], {}, [cand])]
    for variants, kw, panels in cases:
        calls.clear()
        rep = res.falsify_trade_returns(rets, n_trials_total=2, trial_returns=variants, **kw)
        assert len(calls) == len(panels)
        for (benchmark, models), panel in zip(calls, panels, strict=True):
            np.testing.assert_array_equal(benchmark, np.zeros(64))
            np.testing.assert_array_equal(models, -panel)
        worst = (0.03, 0.04) if len(panels) == 2 else (0.01, 0.02)
        assert (rep["spa_p"], rep["spa_p_upper"]) == worst


def test_real_spa_on_dated_variants_and_fail_closed_overlap() -> None:
    def _falsify(starts: tuple[int, ...], size: int, sign: float = 1.0) -> dict[str, Any]:
        days = [d.isoformat() for d in _DAYS]
        arms = [dict(zip(days[s:], _noise(s, size).tolist(), strict=False)) for s in starts]
        return res.falsify_trade_returns(sign * _noise(0), n_trials_total=3, trial_returns=arms)

    rep = _falsify((0, 4, 8), 64)
    assert isinstance(rep["pbo"], float) and 0.0 <= rep["spa_p"] <= rep["spa_p_upper"] < 0.05
    rep = _falsify((0, 4, 8), 64, sign=-1.0)  # losing candidate, same strong arms
    assert rep["spa_p"] >= 0.05 and rep["spa_p_upper"] >= 0.05
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False and rep["promoted"] is False
    for starts in ((0, 30), (0, 40)):  # 10 common dates, then none
        rep = _falsify(starts, 40)
        assert (rep["spa_p"], rep["spa_p_upper"], rep["pbo"]) == (1.0, 1.0, None)
        assert rep["promoted"] is False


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
    # 45 flat bars, then |log return| == 2 on every bar; default ADWIN only looks at 31 and 63.
    idx = np.arange(64)
    closes = np.where((idx >= 45) & (idx % 2 == 1), 100.0 * np.exp(2.0), 100.0)
    rets = np.abs(np.diff(np.log(closes), prepend=np.log(closes[0]))).tolist()
    fast, slow = (
        [i for i, r in enumerate(rets) if (det.update(r), det.drift_detected)[1]]
        for det in (ADWIN(delta=0.01, clock=1), ADWIN(delta=0.01))
    )
    assert 45 < fast[0] < 63 and min(slow, default=64) > fast[0]
    step = _bars(closes[: fast[0] + 1])
    assert disc._compute_upstream_reversal_indicators(step, natr_fallback=0.01)["adwin_drift"]
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr("river.drift.ADWIN", lambda **kw: seen.append(kw) or ADWIN(**kw))
    bars = _bars(100.0 + np.sin(np.arange(60)))
    disc.compute_causal_market_regime(bars)
    disc.generate_upstream_reversal_signals(bars)
    disc._compute_upstream_reversal_indicators(bars, natr_fallback=0.01)
    assert seen == [{"delta": 0.01, "clock": 1}] * 3
