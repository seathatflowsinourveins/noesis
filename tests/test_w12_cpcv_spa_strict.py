"""W12: strict native trial panels, whole-panel CPCV/PBO, and multi-variant Hansen SPA."""

from __future__ import annotations

import math
import warnings
from collections import deque
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from tier0_sota import discovery as disc
from tier0_sota import research as res

T, K = 64, 4
DAYS = pd.date_range("2026-05-01", periods=T, freq="D")
SPA_KW = {"block_size": 2, "reps": 300, "seed": 42}
PANEL_SCOPE = "panel_selected_member"
SEPARATE_SCOPE = "panel_and_separate_candidate"
UNALIGNED_SCOPE = "candidate_only_unaligned_trials"
INVALID_SCOPE = "panel_invalid_fail_closed"


def _panel(t: int = T, k: int = K, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.004 + 0.01 * rng.standard_normal((t, k)) + 0.002 * np.arange(k)


def _cols(mat: np.ndarray) -> list[np.ndarray]:
    return [mat[:, j].copy() for j in range(mat.shape[1])]


def _dated(mat: np.ndarray, index: Any = None) -> list[Any]:
    idx = DAYS[: mat.shape[0]] if index is None else index
    return [pd.Series(c, index=idx) for c in _cols(mat)]


def _falsify(candidate: Any, **kw: Any) -> dict[str, Any]:
    return res.falsify_trade_returns(candidate, **{"n_trials_total": 10, **kw})


def _standardized(k: int, seed: int) -> np.ndarray:
    z = np.random.default_rng(seed).standard_normal((T, k))
    return (z - z.mean(axis=0)) / z.std(axis=0)


def _weak_arm_panel() -> np.ndarray:
    """Arm 0 passes standalone SPA; only arm 1 is superior once all 20 arms are tested."""
    z = _standardized(20, 0)
    z[:, 0] += 0.27
    z[:, 1] += 0.9
    return 0.01 * z


def _divergent_membership_panel() -> np.ndarray:
    """40 arms with `better_models` consistent=[0, 1] but upper=[1]."""
    z = _standardized(40, 0)
    z[:, 2:] -= 1.0
    z[:, 0] += 0.35
    z[:, 1] += 0.9
    return 0.01 * z


def _assert_fail_closed(rep: dict[str, Any]) -> None:
    assert rep["pbo"] is None
    assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
    assert rep["spa_scope"] == INVALID_SCOPE
    assert rep["spa_candidate_in_better_models"] is False
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    assert rep["promoted"] is False


# --- 1. Date-aligned panels -------------------------------------------------------------------


def test_dated_panels_match_positional_pbo_variance_and_dsr_in_any_order() -> None:
    mat = _panel()
    arms = _cols(mat)
    pbo = res._compute_cpcv_pbo(arms)
    variance = res._compute_empirical_trial_sr_variance(arms)
    assert pbo is not None and 0.0 <= pbo <= 1.0
    base = _falsify(arms[0], trial_returns=arms)

    frame = pd.DataFrame(mat, index=DAYS)
    perm = np.random.default_rng(3).permutation(T)
    series = _dated(mat)
    shuffled = [series[0].iloc[::-1], series[1].iloc[perm], series[2], series[3].iloc[perm[::-1]]]
    for panel in (frame, frame.iloc[::-1], frame.iloc[perm], series, shuffled):
        assert res._compute_cpcv_pbo(panel) == pbo
        assert res._compute_empirical_trial_sr_variance(panel) == variance
        for key in ("trial_panel", "trial_returns"):
            rep = _falsify(series[0].iloc[perm], **{key: panel})
            assert (rep["pbo"], rep["dsr"]) == (base["pbo"], base["dsr"])
            assert rep["spa_scope"] == PANEL_SCOPE


def test_dated_arms_join_on_dates_not_positions() -> None:
    mat = _panel(T + 8)
    idx = pd.date_range("2026-05-01", periods=T + 8, freq="D")
    full = _dated(mat, idx)
    staggered = [full[0].iloc[8:], full[1].iloc[:-4], full[2], full[3].iloc[2:]]
    series, native, _, aligned, _, joined_index = res._parse_trial_panel(staggered)
    assert series is not None and aligned is not None
    np.testing.assert_array_equal(aligned, mat[8:-4])
    assert joined_index.equals(idx[8:-4])
    assert [a.size for a in native] == [T, T + 4, T + 8, T + 6]
    assert res._compute_cpcv_pbo(staggered) == res._compute_cpcv_pbo(_cols(mat[8:-4]))


def test_mixed_timezones_align_on_instants() -> None:
    mat = _panel()
    utc = DAYS.tz_localize("UTC")
    arms = _dated(mat, utc)
    arms[1] = arms[1].tz_convert("America/New_York").iloc[::-1]
    np.testing.assert_array_equal(res._parse_trial_panel(arms)[3], mat)
    assert res._compute_cpcv_pbo(arms) == res._compute_cpcv_pbo(_cols(mat))


def test_microsecond_dates_beyond_nanosecond_range_do_not_wrap() -> None:
    mat = _panel()
    days = np.datetime64("2300-01-01", "D") + np.arange(T)
    idx = pd.DatetimeIndex(days.astype("datetime64[us]"))
    assert idx.dtype == np.dtype("datetime64[us]") and idx[0].year == 2300
    arms = _dated(mat, idx)
    arms[2] = arms[2].iloc[::-1]
    np.testing.assert_array_equal(res._parse_trial_panel(arms)[3], mat)
    assert res._compute_cpcv_pbo(arms) == res._compute_cpcv_pbo(_cols(mat))


# --- 2. Malformed input raises ----------------------------------------------------------------

BAD_INDEXES = {
    "duplicate": DAYS[:-1].append(DAYS[:1]),
    "nat": pd.DatetimeIndex([pd.NaT, *DAYS[1:]]),
    "range": pd.RangeIndex(T),
    "string": pd.Index(DAYS.strftime("%Y-%m-%d")),
    "date_object": pd.Index([d.date() for d in DAYS], dtype=object),
    "period": DAYS.to_period("D"),
    "timedelta": pd.to_timedelta(np.arange(T), unit="D"),
    "multi": pd.MultiIndex.from_arrays([DAYS, np.arange(T)]),
}


@pytest.mark.parametrize("name", BAD_INDEXES)
def test_bad_date_index_raises(name: str) -> None:
    mat, idx = _panel(), BAD_INDEXES[name]
    good = _dated(mat)
    bad = pd.Series(mat[:, 1], index=idx)
    for panel in (pd.DataFrame(mat, index=idx), [good[0], bad, good[2]], [bad, good[0]]):
        with pytest.raises(ValueError, match="DatetimeIndex"):
            res._compute_cpcv_pbo(panel)
        with pytest.raises(ValueError, match="DatetimeIndex"):
            _falsify(mat[:, 0], trial_panel=panel)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        _falsify(bad)


def test_mixed_aware_and_naive_dates_raise() -> None:
    arms = _dated(_panel())
    arms[1] = arms[1].tz_localize("UTC")
    with pytest.raises(ValueError, match="tz-naive"):
        res._compute_cpcv_pbo(arms)


def test_unsupported_panel_containers_raise() -> None:
    mat = _panel()
    arms, series = _cols(mat), _dated(mat)
    iso = [d.date().isoformat() for d in DAYS]
    iso_dicts = [dict(zip(iso, a.tolist(), strict=True)) for a in arms]
    bad_panels: list[Any] = [
        iso_dicts,
        [list(d.items()) for d in iso_dicts],
        (iso, arms),
        tuple(arms),
        tuple(series),
        dict(enumerate(arms)),
        dict(enumerate(series)),
        mat,
        "arms",
        b"arms",
        {1, 2},
        (a for a in arms),
        [series[0], arms[1]],
        [arms[0], series[1]],
        pd.DataFrame(mat[:, :1], index=DAYS),
        pd.DataFrame(index=DAYS),
        [series[0]],
    ]
    for panel in bad_panels:
        with pytest.raises(ValueError):
            res._parse_trial_panel(panel)
    for panel in bad_panels[:5]:
        with pytest.raises(ValueError):
            _falsify(arms[0], trial_returns=panel)
    with pytest.raises(ValueError, match="not both"):
        _falsify(series[0], trial_panel=series, trial_returns=arms)


_VALID = _panel()[:, 1]
BAD_ARRAYS: dict[str, Any] = {
    "fully_masked": np.ma.MaskedArray(_VALID, mask=np.ones(T, dtype=bool)),
    "partially_masked": np.ma.MaskedArray(_VALID, mask=np.arange(T) == 3),
    "bool": _VALID > 0.0,
    "bool_deque": deque([True, False] * (T // 2)),
    "bool_list": [True, False] * (T // 2),
    "float_list": _VALID.tolist(),
    "complex": _VALID.astype(complex),
    "timedelta": np.arange(T).astype("timedelta64[ns]"),
    "datetime": np.arange(T).astype("datetime64[ns]"),
    "object": _VALID.astype(object),
    "string": _VALID.astype(str),
    "column_vector": _VALID.reshape(-1, 1),
    "scalar_array": np.array(1.0),
    "matrix": np.asmatrix(_VALID),
}


@pytest.mark.parametrize("name", BAD_ARRAYS)
def test_bad_arrays_raise_as_trial_arm_and_as_candidate(name: str) -> None:
    good, bad = _panel()[:, 0], BAD_ARRAYS[name]
    for panel in ([good, bad], [bad, good]):
        with pytest.raises(ValueError):
            res._compute_cpcv_pbo(panel)
        with pytest.raises(ValueError):
            res._compute_empirical_trial_sr_variance(panel)
        with pytest.raises(ValueError):
            _falsify(good, trial_returns=panel)
    with pytest.raises(ValueError, match="trade_returns"):
        _falsify(bad)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(pd.array([pd.NA, *_VALID[1:]], dtype="Float64"), id="Float64-NA"),
        pd.array(_VALID, dtype="Float64"),
        pd.array(np.arange(T), dtype="Int64"),
        pd.array(_VALID > 0.0, dtype="boolean"),
        _VALID > 0.0,
        _VALID.astype(complex),
        _VALID.astype(object),
        np.arange(T).astype("timedelta64[ns]"),
        np.arange(T).astype("datetime64[ns]"),
    ],
    ids=lambda v: str(v.dtype),
)
def test_bad_series_dtypes_raise_as_trial_arm_frame_column_and_candidate(values: Any) -> None:
    good = pd.Series(_panel()[:, 0], index=DAYS)
    bad = pd.Series(values, index=DAYS)
    for panel in ([good, bad], [bad, good], pd.DataFrame({"good": good, "bad": bad})):
        with pytest.raises(ValueError):
            res._compute_cpcv_pbo(panel)
    with pytest.raises(ValueError, match="trade_returns"):
        _falsify(bad)


def test_trials_are_aligned_must_be_a_real_bool() -> None:
    arms = _cols(_panel())
    for flag in ("False", 1, 0, np.bool_(True)):
        with pytest.raises(ValueError, match="trials_are_aligned"):
            _falsify(arms[0], trial_returns=arms, trials_are_aligned=flag)


@pytest.mark.parametrize(
    "orphan",
    [{"candidate_trial_index": 0}, {"trials_are_aligned": True}, {"trials_are_aligned": False}],
)
def test_panel_options_without_a_panel_raise(orphan: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="require a trial panel"):
        _falsify(_panel()[:, 0], **orphan)


@pytest.mark.parametrize("dated", [False, True])
def test_candidate_trial_index_is_strict_and_must_identify_the_candidate(dated: bool) -> None:
    mat = _panel()
    arms: list[Any] = _dated(mat) if dated else _cols(mat)
    kw: dict[str, Any] = {"trial_returns": arms, "trials_are_aligned": True}
    for index in (True, False, np.timedelta64(1, "ns"), np.int64(0), 0.0, "0"):
        with pytest.raises(ValueError, match="candidate_trial_index an int"):
            _falsify(arms[0], candidate_trial_index=index, **kw)
    for index in (-1, K, 1):
        with pytest.raises(ValueError, match="does not match"):
            _falsify(arms[0], candidate_trial_index=index, **kw)
        # Identity is checked before the short-trade early return.
        with pytest.raises(ValueError, match="does not match"):
            _falsify(arms[0][:8], candidate_trial_index=index, **kw)
    assert _falsify(arms[1], candidate_trial_index=1, **kw)["spa_scope"] == PANEL_SCOPE


def test_candidate_identity_requires_equal_dates_and_never_matches_nan() -> None:
    series = _dated(_panel())
    moved = pd.Series(series[0].to_numpy(), index=DAYS + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="does not match"):
        _falsify(moved, trial_panel=series, candidate_trial_index=0)
    for poison in (np.nan, np.inf):
        arms = _cols(_panel())
        arms[0][5] = poison
        with pytest.raises(ValueError, match="does not match"):
            _falsify(arms[0], trial_returns=arms, candidate_trial_index=0)


def test_candidate_identity_uses_the_full_native_arm_not_the_joined_window() -> None:
    series = _dated(_panel())
    panel = [series[0].iloc[::-1], series[1].iloc[4:], series[2]]
    rep = _falsify(series[0], trial_panel=panel, candidate_trial_index=0)
    assert rep["spa_scope"] == PANEL_SCOPE and rep["n_trades"] == T


# --- 3. Ineligible panels fail closed ---------------------------------------------------------


def _with_arm(values: np.ndarray) -> np.ndarray:
    mat = _panel()
    mat[:, 2] = values
    return mat


def _poisoned(value: float) -> np.ndarray:
    col = _panel()[:, 2].copy()
    col[10] = value
    return _with_arm(col)


INELIGIBLE = {
    "nan": _poisoned(np.nan),
    "inf": _poisoned(np.inf),
    "constant": _with_arm(np.full(T, 0.01)),
}


@pytest.mark.parametrize("name", INELIGIBLE)
def test_one_ineligible_arm_invalidates_the_whole_panel(name: str) -> None:
    mat = INELIGIBLE[name]
    for panel in (_cols(mat), _dated(mat), pd.DataFrame(mat, index=DAYS)):
        assert res._compute_cpcv_pbo(panel) is None
        assert res._compute_empirical_trial_sr_variance(panel) is None
        _assert_fail_closed(_falsify(mat[:, 0].copy(), trial_returns=panel))


@pytest.mark.parametrize("dated", [False, True])
def test_short_or_window_constant_arms_invalidate_the_whole_panel(dated: bool) -> None:
    mat = _panel()
    arms: list[Any] = _dated(mat) if dated else _cols(mat)
    # Varies over its native history, but is constant on the 48 rows shared with every arm.
    tail_only = np.where(np.arange(T) < 48, 0.01, mat[:, 2])
    late: Any = pd.Series(tail_only, index=DAYS) if dated else tail_only
    for panel in ([*arms, arms[3][:15]], [arms[0], arms[1][:48], late]):
        assert res._compute_cpcv_pbo(panel) is None
        _assert_fail_closed(_falsify(arms[0], trial_returns=panel, trials_are_aligned=True))


@pytest.mark.parametrize("dated", [False, True])
def test_nonfinite_value_outside_the_shared_window_invalidates_the_panel(dated: bool) -> None:
    mat = _panel()
    arms: list[Any] = _dated(mat) if dated else _cols(mat)
    arms[1] = arms[1][:48]
    late = mat[:, 2].copy()
    late[60] = np.nan
    arms[2] = pd.Series(late, index=DAYS) if dated else late
    assert res._compute_cpcv_pbo(arms) is None
    assert res._compute_empirical_trial_sr_variance(arms) is None
    _assert_fail_closed(_falsify(arms[0], trial_returns=arms, trials_are_aligned=True))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_arm_whose_variance_overflows_invalidates_the_panel() -> None:
    arms = _cols(_panel())
    arms[1] *= 1e200
    assert res._compute_cpcv_pbo(arms) is None
    _assert_fail_closed(_falsify(arms[0], trial_returns=arms, trials_are_aligned=True))


def test_dsr_uses_native_arm_variance_and_explicit_pbo_takes_precedence() -> None:
    mat = _panel()
    series = _dated(mat)
    panel = [series[0], series[1].iloc[:50], series[2], series[3]]
    sharpes = [s.mean() / s.std(ddof=1) for s in panel]
    native = float(np.var(sharpes, ddof=1))
    aligned = res._compute_empirical_trial_sr_variance(_cols(mat[:50]))
    assert res._compute_empirical_trial_sr_variance(panel) == pytest.approx(native, rel=1e-12)
    rep = _falsify(series[0], trial_panel=panel)
    by_variance = [_falsify(series[0], variance_trials=v)["dsr"] for v in (native, aligned, 0.25)]
    assert rep["dsr"] == by_variance[0]
    assert len(set(by_variance)) == 3
    assert rep["pbo"] is not None and rep["pbo"] != 0.1234
    assert _falsify(series[0], trial_panel=panel, pbo=0.1234)["pbo"] == 0.1234


@pytest.mark.parametrize("panel", [[], [_VALID]], ids=["empty", "single"])
def test_fewer_than_two_positional_arms_fail_closed(panel: list[np.ndarray]) -> None:
    assert res._compute_cpcv_pbo(panel) is None
    assert res._compute_empirical_trial_sr_variance(panel) is None
    _assert_fail_closed(_falsify(_VALID, trial_returns=panel))


def test_date_overlap_floors_for_pbo_and_spa() -> None:
    series = _dated(_panel())

    def overlap(n: int) -> list[Any]:
        return (
            [series[0].iloc[:40], series[1].iloc[40 - n :]]
            if n < 40
            else [
                series[0],
                series[1].iloc[T - n :],
            ]
        )

    assert res._compute_cpcv_pbo(overlap(48)) is not None
    assert res._compute_cpcv_pbo(overlap(47)) is None
    rep_47 = _falsify(series[0], trial_panel=overlap(47))
    assert rep_47["pbo"] is None and rep_47["promoted"] is False
    assert rep_47["spa_scope"] == PANEL_SCOPE

    assert _falsify(series[2], trial_panel=overlap(16))["spa_scope"] == SEPARATE_SCOPE
    _assert_fail_closed(_falsify(series[2], trial_panel=overlap(15)))
    _assert_fail_closed(_falsify(series[2], trial_panel=overlap(0)))


def test_invalid_panel_overrides_an_explicit_pbo_and_short_candidates() -> None:
    mat = INELIGIBLE["constant"]
    rep = _falsify(mat[:, 0].copy(), trial_returns=_cols(mat), pbo=0.0)
    assert rep["spa_scope"] == INVALID_SCOPE and rep["promoted"] is False
    short = _falsify(mat[:8, 0].copy(), trial_returns=_cols(mat))
    _assert_fail_closed(short)
    assert short["verdict"] == "DISCARD_INSUFFICIENT_TRADES"


@pytest.mark.parametrize("poison", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("n", [T, 20])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_nonfinite_candidate_with_valid_panel_fails_closed(poison: float, n: int) -> None:
    mat = _panel()
    candidate = mat[:n, 0].copy()
    candidate[3] = poison
    for panel, cand in (
        (_cols(mat), candidate),
        (pd.DataFrame(mat, index=DAYS), pd.Series(candidate, index=DAYS[:n])),
    ):
        rep = _falsify(cand, trial_returns=panel)
        assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
        assert rep["pbo"] is not None
        assert rep["promoted"] is False and rep["verdict"] == "DISCARD"


# --- 4. Multi-variant Hansen SPA --------------------------------------------------------------


class _SpySPA:
    """Records `arch.bootstrap.SPA` use and returns scripted (consistent, upper) p-values."""

    calls: list[dict[str, Any]] = []
    better_calls: list[dict[str, Any]] = []
    panel_p: tuple[float, float] = (0.01, 0.01)
    candidate_p: tuple[float, float] = (0.01, 0.01)
    joint_p: tuple[float, float] = (0.0, 0.0)  # a K-arm panel plus the candidate column
    better: dict[str, list[int]] = {}

    def __init__(self, benchmark: np.ndarray, models: np.ndarray, **kw: Any) -> None:
        type(self).calls.append({"benchmark": benchmark, "models": models, "kw": kw})
        self._k = models.shape[1]
        cls = type(self)
        self._p = {1: cls.candidate_p, K + 1: cls.joint_p}.get(self._k, cls.panel_p)

    def compute(self) -> None:
        self.pvalues = {"consistent": self._p[0], "upper": self._p[1]}

    def better_models(self, **kw: Any) -> np.ndarray:
        type(self).better_calls.append({**kw, "k": self._k})
        return np.array(type(self).better[kw["pvalue_type"]], dtype=np.int64)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> type[_SpySPA]:
    class Spy(_SpySPA):
        calls: list[dict[str, Any]] = []
        better_calls: list[dict[str, Any]] = []
        better: dict[str, list[int]] = {"consistent": [0], "upper": [0]}

    monkeypatch.setattr("arch.bootstrap.SPA", Spy)
    return Spy


@pytest.mark.parametrize("dated", [False, True])
def test_member_spa_receives_the_full_negated_panel(spy: type[_SpySPA], dated: bool) -> None:
    mat = _panel()
    panel: Any = pd.DataFrame(mat, index=DAYS).iloc[::-1] if dated else _cols(mat)
    candidate: Any = panel[0] if dated else mat[:, 0].copy()
    spy.panel_p = (0.021, 0.034)
    rep = _falsify(candidate, trial_returns=panel, trials_are_aligned=True)
    assert len(spy.calls) == 1
    np.testing.assert_array_equal(spy.calls[0]["models"], -mat)
    np.testing.assert_array_equal(spy.calls[0]["benchmark"], np.zeros(T))
    assert spy.calls[0]["kw"] == SPA_KW
    assert spy.better_calls == [
        {"pvalue": 0.05, "pvalue_type": "consistent", "k": K},
        {"pvalue": 0.05, "pvalue_type": "upper", "k": K},
    ]
    assert (rep["spa_p"], rep["spa_p_upper"]) == (0.021, 0.034)
    assert rep["spa_candidate_in_better_models"] is True
    assert rep["gate_checks"]["5_hansen_spa_significant"] is True


@pytest.mark.parametrize("missing", ["consistent", "upper"])
def test_member_must_be_better_under_both_pvalue_types(spy: type[_SpySPA], missing: str) -> None:
    arms = _cols(_panel())
    spy.better = {"consistent": [0, 1], "upper": [0, 1], missing: [1]}
    kw: dict[str, Any] = {"trial_returns": arms, "trials_are_aligned": True}
    for index in (None, 0):
        rep = _falsify(arms[0], candidate_trial_index=index, **kw)
        assert rep["spa_candidate_in_better_models"] is False
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    assert _falsify(arms[1], **kw)["gate_checks"]["5_hansen_spa_significant"] is True


@pytest.mark.parametrize(
    ("panel_p", "candidate_p", "expected", "passes"),
    [
        ((0.01, 0.02), (0.03, 0.04), (0.03, 0.04), True),
        ((0.20, 0.30), (0.01, 0.01), (0.20, 0.30), False),
        ((0.04, 0.01), (0.01, 0.03), (0.04, 0.03), True),
        ((0.06, 0.01), (0.01, 0.03), (0.06, 0.03), False),
        ((0.01, 0.01), (0.01, 0.05), (0.01, 0.05), False),
        ((math.nan, 0.01), (0.01, 0.01), (math.nan, 0.01), False),
        ((0.01, 0.01), (0.01, math.nan), (0.01, math.nan), False),
        ((-math.inf, 0.01), (0.01, 0.01), (math.nan, 0.01), False),
    ],
)
def test_separate_candidate_takes_componentwise_worst_pvalues(
    spy: type[_SpySPA],
    panel_p: tuple[float, float],
    candidate_p: tuple[float, float],
    expected: tuple[float, float],
    passes: bool,
) -> None:
    mat = _panel()
    candidate = mat[:, 0] - 0.0008
    spy.panel_p, spy.candidate_p = panel_p, candidate_p
    spy.better = {"consistent": [K], "upper": [K]}
    rep = _falsify(candidate, trial_returns=_cols(mat), trials_are_aligned=True)
    assert [c["models"].shape for c in spy.calls] == [(T, K), (T, 1), (T, K + 1)]
    np.testing.assert_array_equal(spy.calls[0]["models"], -mat)
    np.testing.assert_array_equal(spy.calls[1]["models"][:, 0], -candidate)
    np.testing.assert_array_equal(spy.calls[2]["models"], -np.column_stack([mat, candidate]))
    assert all(c["kw"] == SPA_KW for c in spy.calls)
    assert spy.better_calls == [
        {"pvalue": 0.05, "pvalue_type": "consistent", "k": K + 1},
        {"pvalue": 0.05, "pvalue_type": "upper", "k": K + 1},
    ]
    np.testing.assert_equal((rep["spa_p"], rep["spa_p_upper"]), expected)
    assert rep["spa_scope"] == SEPARATE_SCOPE
    assert rep["spa_candidate_in_better_models"] is True
    assert rep["gate_checks"]["5_hansen_spa_significant"] is passes


@pytest.mark.parametrize("excluded", [("consistent",), ("upper",), ("consistent", "upper")])
def test_separate_candidate_must_be_better_in_the_joint_panel(
    spy: type[_SpySPA], excluded: tuple[str, ...]
) -> None:
    mat = _panel()
    others = [*range(K)]
    spy.better = {t: others if t in excluded else [*others, K] for t in ("consistent", "upper")}
    dated = pd.Series(mat[:, 0] - 0.0008, index=DAYS)
    for candidate, kw in (
        (dated.to_numpy(), {"trial_returns": _cols(mat), "trials_are_aligned": True}),
        (dated, {"trial_panel": pd.DataFrame(mat, index=DAYS)}),
    ):
        rep = _falsify(candidate, **kw)
        assert rep["spa_scope"] == SEPARATE_SCOPE and rep["spa_p"] == 0.01
        assert rep["spa_candidate_in_better_models"] is False
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
        assert rep["promoted"] is False


def test_joint_pvalues_count_and_a_disjoint_holdout_has_no_joint_test(spy: type[_SpySPA]) -> None:
    mat = _panel()
    frame = pd.DataFrame(mat, index=DAYS)
    spy.better = {"consistent": [K], "upper": [K]}
    spy.joint_p = (0.2, 0.3)
    candidate = pd.Series(mat[:, 0] - 0.0008, index=DAYS)
    rep = _falsify(candidate, trial_panel=frame)
    assert (rep["spa_p"], rep["spa_p_upper"]) == (0.2, 0.3)
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    # Sixteen shared dates are tested jointly on just those rows; fifteen are a separate window.
    for shared, joint in ((16, [(16, K + 1)]), (15, [])):
        spy.calls.clear()
        late = pd.Series(candidate.to_numpy(), index=DAYS + pd.Timedelta(days=T - shared))
        rep = _falsify(late, trial_panel=frame)
        assert [c["models"].shape for c in spy.calls] == [(T, K), (T, 1), *joint]
        assert rep["spa_scope"] == SEPARATE_SCOPE
        assert rep["spa_candidate_in_better_models"] is (True if joint else None)


@pytest.mark.parametrize("flag", [None, False])
def test_unaligned_positional_trials_keep_candidate_only_spa(
    spy: type[_SpySPA], flag: bool | None
) -> None:
    arms = _cols(_panel())
    rep = _falsify(arms[0], trial_returns=arms, trials_are_aligned=flag)
    assert [c["models"].shape for c in spy.calls] == [(T, 1)]
    assert rep["spa_scope"] == UNALIGNED_SCOPE
    assert rep["spa_candidate_in_better_models"] is None and rep["pbo"] is not None


def test_no_panel_keeps_candidate_only_spa() -> None:
    from arch.bootstrap import SPA

    candidate = _panel()[:, 0].copy()
    spa = SPA(np.zeros(T), -candidate.reshape(-1, 1), block_size=2, reps=300, seed=42)
    spa.compute()
    rep = _falsify(candidate, pbo=0.1)
    assert rep["spa_scope"] == "candidate_only"
    assert rep["spa_candidate_in_better_models"] is None
    assert rep["spa_p"] == round(float(spa.pvalues["consistent"]), 4)
    assert rep["spa_p_upper"] == round(float(spa.pvalues["upper"]), 4)
    short = _falsify(candidate[:8])
    assert short["spa_scope"] == "candidate_only"
    assert short["spa_candidate_in_better_models"] is None


def _aligned_forms(mat: np.ndarray, arm: int) -> list[tuple[Any, dict[str, Any]]]:
    frame, series = pd.DataFrame(mat, index=DAYS), _dated(mat)
    reverse = [s.iloc[::-1] for s in series]
    return [
        (mat[:, arm].copy(), {"trial_returns": _cols(mat), "trials_are_aligned": True}),
        (series[arm], {"trial_panel": frame}),
        (mat[:, arm].copy(), {"trial_panel": frame}),
        (reverse[arm], {"trial_panel": reverse}),
        (series[arm], {"trial_panel": reverse, "candidate_trial_index": arm}),
    ]


def test_real_spa_rejects_arm_that_only_passes_standalone() -> None:
    mat = _weak_arm_panel()
    alone = _falsify(mat[:, 0].copy(), trial_returns=_cols(mat))
    assert alone["spa_scope"] == UNALIGNED_SCOPE
    assert alone["gate_checks"]["5_hansen_spa_significant"] is True
    for candidate, kw in _aligned_forms(mat, 0):
        rep = _falsify(candidate, **kw)
        assert rep["spa_scope"] == PANEL_SCOPE
        assert rep["spa_p"] < 0.05 and rep["spa_p_upper"] < 0.05
        assert rep["spa_candidate_in_better_models"] is False
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
        assert rep["promoted"] is False
    for candidate, kw in _aligned_forms(mat, 1):
        rep = _falsify(candidate, **kw)
        assert rep["spa_candidate_in_better_models"] is True
        assert rep["gate_checks"]["5_hansen_spa_significant"] is True


def test_real_spa_rejects_member_that_is_only_consistent_better() -> None:
    from arch.bootstrap import SPA

    mat = _divergent_membership_panel()
    spa = SPA(np.zeros(T), -mat, block_size=2, reps=300, seed=42)
    spa.compute()
    assert spa.better_models(pvalue=0.05, pvalue_type="consistent").tolist() == [0, 1]
    assert spa.better_models(pvalue=0.05, pvalue_type="upper").tolist() == [1]
    for arm, better in ((0, False), (1, True)):
        for candidate, kw in _aligned_forms(mat, arm):
            rep = _falsify(candidate, **kw)
            assert rep["spa_candidate_in_better_models"] is better
            assert rep["gate_checks"]["5_hansen_spa_significant"] is better


# --- 5. Optuna calibration wiring -------------------------------------------------------------


def _calibrate(monkeypatch: pytest.MonkeyPatch, trial_dates: list[list[date]]) -> Any:
    """Run four real Optuna trials whose daily F1 sequences are scripted per trial."""
    rng = np.random.default_rng(11)
    calls = 0

    def fake_detection(_df: pl.DataFrame, **_kw: Any) -> dict[str, Any]:
        nonlocal calls
        trial = calls - 2  # calls 0 and 1 are the train/holdout baselines
        calls += 1
        days = trial_dates[trial] if 0 <= trial < len(trial_dates) else []
        return {
            "recall_at_k": 0.5,
            "precision_at_k": 0.5,
            "median_lead_minutes_to_peak": 30.0,
            "daily_metrics": [
                {"trade_date": d.isoformat(), "f1_at_k": float(rng.uniform())} for d in days
            ],
        }

    monkeypatch.delenv(res.OPTUNA_STORAGE_ENV, raising=False)
    monkeypatch.setattr(disc, "evaluate_early_mover_detection", fake_detection)
    train, holdout = (
        pl.DataFrame({"t_close_ns": [int(datetime(2026, 9, d, tzinfo=UTC).timestamp()) * 10**9]})
        for d in (10, 11)
    )
    cal = res.calibrate_extreme_mover_weights_optuna(train, holdout, n_trials=4)
    assert cal["optuna"]["complete_trials"] == 4
    return cal["optuna"]["ranking_cpcv_pbo"]


def _sessions(n: int) -> list[date]:
    return [date(2026, 7, 1) + timedelta(days=i) for i in range(n)]


def test_calibration_pbo_uses_every_completed_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    pbo = _calibrate(monkeypatch, [_sessions(T)] * 4)
    assert isinstance(pbo, float) and 0.0 <= pbo <= 1.0


@pytest.mark.parametrize("short", [0, 1])
def test_calibration_short_trial_is_not_silently_dropped(
    monkeypatch: pytest.MonkeyPatch, short: int
) -> None:
    assert _calibrate(monkeypatch, [_sessions(T)] * 3 + [_sessions(short)]) is None


def test_calibration_duplicate_trade_date_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    duplicated = [*_sessions(T - 1), _sessions(1)[0]]
    with pytest.raises(ValueError, match="unique"):
        _calibrate(monkeypatch, [_sessions(T)] * 3 + [duplicated])


def test_real_spa_matches_equivalent_instants_and_rejects_reversed_plain_array() -> None:
    mat = _weak_arm_panel()
    utc_idx = DAYS.tz_localize("UTC")
    utc_frame = pd.DataFrame(mat, index=utc_idx)
    ny_arm0 = pd.Series(mat[:, 0], index=utc_idx.tz_convert("America/New_York"))
    for kw in ({"trial_panel": utc_frame}, {"trial_panel": utc_frame, "candidate_trial_index": 0}):
        rep = _falsify(ny_arm0, **kw)
        assert rep["spa_scope"] == PANEL_SCOPE
        assert rep["spa_candidate_in_better_models"] is False
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    us_frame = pd.DataFrame(mat, index=DAYS.as_unit("us"))
    s_arm0 = pd.Series(mat[:, 0], index=DAYS.as_unit("s"))
    rep_unit = _falsify(s_arm0, trial_panel=us_frame)
    assert rep_unit["spa_scope"] == PANEL_SCOPE
    assert rep_unit["spa_candidate_in_better_models"] is False
    naive_arm0 = pd.Series(mat[:, 0], index=DAYS)
    for index in (None, 0):
        with pytest.raises(ValueError, match="tz-aware and tz-naive"):
            _falsify(naive_arm0, trial_panel=utc_frame, candidate_trial_index=index)
    rev_frame = pd.DataFrame(mat, index=DAYS).iloc[::-1]
    rev_series = [s.iloc[::-1] for s in _dated(mat)]
    for panel in (rev_frame, rev_series):
        for index in (None, 0):
            with pytest.raises(ValueError, match="Unsorted dated"):
                _falsify(mat[::-1, 0].copy(), trial_panel=panel, candidate_trial_index=index)


# --- 6. Codex round-1 regressions (PR review of edfbe545) -------------------------------------


def _codex_panel() -> tuple[pd.DatetimeIndex, list[np.ndarray], list[Any]]:
    """Arm `a` passes standalone, but only `b` is superior once all three arms are tested."""
    d = pd.date_range("2026-05-01", periods=64)
    z = np.random.default_rng(0).normal(size=(64, 3))
    z[-1, 2] -= 27
    a, b, c = (0.01 * ((z - z.mean(0)) / z.std(0) + [0.55, 1.05, 0.60])).T
    return d, [a, b, c], [pd.Series(x, d) for x in (a, b, c)]


def _assert_discarded_member(rep: dict[str, Any]) -> None:
    assert rep["spa_scope"] == PANEL_SCOPE
    assert rep["spa_candidate_in_better_models"] is False
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    assert rep["promoted"] is False and rep["verdict"] == "DISCARD"


def test_p1_1_rows_outside_the_common_window_do_not_escape_membership() -> None:
    d, (a, b, c), p = _codex_panel()
    long_a, d65 = np.r_[a, 0.0055], pd.date_range(d[0], periods=65)
    long_p = pd.Series(long_a, d65)
    early_p = pd.Series(np.r_[0.0055, a], pd.date_range(end=d[-1], periods=65))
    kw: dict[str, Any] = {"trials_are_aligned": True}
    cases: list[tuple[Any, dict[str, Any]]] = [
        (p[0], {"trial_panel": [long_p, *p[1:]]}),
        (p[0], {"trial_panel": [early_p, *p[1:]]}),
        (a, {"trial_panel": [long_p, *p[1:]]}),
        (long_p, {"trial_panel": p}),
        (early_p, {"trial_panel": p}),
        (long_p.tz_localize("UTC"), {"trial_panel": [s.tz_localize("UTC") for s in p]}),
        (a, {"trial_returns": [long_a, b, c], **kw}),
        (long_a, {"trial_returns": [a, b, c], **kw}),
        (p[0].iloc[:-1], {"trial_panel": p}),
        (a[:-1], {"trial_returns": [a, b, c], **kw}),
    ]
    for candidate, panel in cases:
        _assert_discarded_member(_falsify(candidate, **panel))
        # An explicit index still demands the full native arm, never just the shared window.
        with pytest.raises(ValueError, match="does not match"):
            _falsify(candidate, candidate_trial_index=0, **panel)
    with pytest.raises(ValueError, match="Ambiguous dateless"):
        _falsify(np.r_[0.0055, a], trial_panel=p)
    with pytest.raises(ValueError, match="tz-aware and tz-naive"):
        _falsify(long_p.tz_localize("UTC"), trial_panel=p)
    # A plain array equal to a whole native arm matches even if the other arms start later.
    full = np.r_[a[:4], a]
    staggered = [pd.Series(full, pd.date_range(end=d[-1], periods=68)), *p[1:]]
    for index in (None, 0):
        _assert_discarded_member(_falsify(full, trial_panel=staggered, candidate_trial_index=index))


def test_p1_2_unsorted_arm_cannot_lend_its_significance_to_a_plain_array() -> None:
    d, (a, _, _), p = _codex_panel()
    for seed in range(3):
        u = pd.Series(a, d[np.random.default_rng(seed).permutation(64)])
        for index in (None, 0, 3):
            with pytest.raises(ValueError, match="Unsorted dated"):
                _falsify(a, trial_panel=[*p, u], candidate_trial_index=index)
        for index in (None, 0):
            _assert_discarded_member(
                _falsify(p[0], trial_panel=[*p, u], candidate_trial_index=index)
            )


def test_p1_3_shuffled_frame_needs_a_dated_candidate_for_chronological_stats() -> None:
    d, (a, b, _), _ = _codex_panel()
    frame = pd.DataFrame({"a": np.sort(a), "b": b}, index=d)
    t = frame.sample(frac=1, random_state=0)
    with pytest.raises(ValueError, match="Unsorted dated"):
        _falsify(t.a.to_numpy(), trial_panel=t)
    rep = _falsify(t.a, trial_panel=t)
    assert rep == _falsify(frame.a, trial_panel=frame)
    assert rep["spa_scope"] == PANEL_SCOPE
    assert rep["promoted"] is False and rep["verdict"] == "DISCARD"


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_p1_4_candidate_identity_is_exact_beyond_float64_precision(dtype: Any) -> None:
    x = np.tile(np.array([2**54, 2**55], dtype=dtype), 32)
    y = x + 1
    assert y.dtype == dtype and np.array_equal(x.astype(float), y.astype(float))
    arms = [x, x + 2**53]
    frame = pd.DataFrame(dict(enumerate(arms)), index=DAYS)
    for candidate, kw in (
        (y, {"trial_returns": arms, "trials_are_aligned": True}),
        (y, {"trial_panel": frame}),
        (pd.Series(y, index=DAYS), {"trial_panel": frame}),
    ):
        with pytest.raises(ValueError, match="does not match"):
            _falsify(candidate, candidate_trial_index=0, **kw)
        assert _falsify(candidate, **kw)["spa_scope"] == SEPARATE_SCOPE
        same: Any = x if type(candidate) is np.ndarray else pd.Series(x, index=DAYS)
        for index in (None, 0):
            assert _falsify(same, candidate_trial_index=index, **kw)["spa_scope"] == PANEL_SCOPE
    # Across dtypes, equality is still exact: float64(x) equals x but not x + 1.
    as_float = [x.astype(float), arms[1].astype(float)]
    kw = {"trial_returns": as_float, "trials_are_aligned": True}
    assert _falsify(x, **kw)["spa_scope"] == PANEL_SCOPE
    assert _falsify(y, **kw)["spa_scope"] == SEPARATE_SCOPE


def test_p1_5_constant_arms_with_rounding_noise_fail_closed() -> None:
    v = np.full(64, 1e12 + 0.1)
    w = v + 2 * np.spacing(v[0])
    assert np.ptp(v) == np.ptp(w) == 0.0 and np.std(v) > 1e-12
    for panel in ([v, w], _dated(np.column_stack([v, w]))):
        assert res._compute_empirical_trial_sr_variance(panel) is None
        rep = _falsify(v, trial_returns=panel, trials_are_aligned=True)
        _assert_fail_closed(rep)
        assert rep["hac_t"] == rep["dsr"] == 0.0


def test_p1_5_candidate_and_panel_arm_share_one_ddof1_variance_floor() -> None:
    good = _panel()[:, 1]
    for scale, eligible in ((9.95e-13, True), (9.8e-13, False)):
        edge = 0.01 + np.tile([scale, -scale], 32)
        assert np.std(edge) < 1e-12 and bool(np.std(edge, ddof=1) > 1e-12) is eligible
        assert (res._compute_cpcv_pbo([edge, good]) is not None) is eligible
        rep = _falsify(edge, trial_returns=[edge, good], trials_are_aligned=True)
        assert rep["spa_scope"] == (PANEL_SCOPE if eligible else INVALID_SCOPE)
        assert (_falsify(edge)["hac_t"] > 0.0) is eligible


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_p1_5_overflowing_candidate_variance_fails_every_statistical_gate() -> None:
    huge = np.tile([1e200, -1e200], 32)
    for kw in ({}, {"trial_returns": _cols(_panel()), "trials_are_aligned": True}):
        rep = _falsify(huge, **kw)
        assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
        assert rep["hac_t"] == rep["dsr"] == 0.0
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
        assert rep["promoted"] is False


# --- 7. Codex round-2 regressions (PR review of fad9c892) -------------------------------------


def test_r2_p1_1_interior_drops_and_shifts_do_not_escape_membership() -> None:
    d, (a, b, c), p = _codex_panel()
    kw: dict[str, Any] = {"trial_returns": [a, b, c], "trials_are_aligned": True}
    dropped, shifted = np.delete(a, 23), np.r_[0.0055, a[:-1]]
    for candidate in (dropped, shifted):
        with pytest.raises(ValueError, match="Ambiguous dateless"):
            _falsify(candidate, trial_panel=p)
        _assert_discarded_member(_falsify(candidate, **kw))
        with pytest.raises(ValueError, match="does not match"):
            _falsify(candidate, candidate_trial_index=0, **kw)
    _assert_discarded_member(_falsify(p[0].drop(d[23]), trial_panel=p))
    utc = [s.tz_localize("UTC") for s in p]
    _assert_discarded_member(_falsify(utc[0], trial_panel=utc))
    for index in (None, 0):
        with pytest.raises(ValueError, match="tz-aware and tz-naive"):
            _falsify(utc[0].tz_localize(None), trial_panel=utc, candidate_trial_index=index)


def test_r2_p1_1_undated_overlap_thresholds() -> None:
    a = _codex_panel()[1][0]
    fresh = np.random.default_rng(99).normal(0.005, 0.01, T)
    # Sixteen values shared out of 64, scattered rather than contiguous, are not an overlap.
    coincident = fresh.copy()
    coincident[::4] = a[::4]
    arms = [a, _codex_panel()[1][1]]
    rep = _falsify(coincident, trial_returns=arms, trials_are_aligned=True)
    assert rep["spa_scope"] == SEPARATE_SCOPE
    assert _falsify(coincident, trial_panel=_dated(np.column_stack(arms)))["spa_scope"] == (
        SEPARATE_SCOPE
    )
    for stop, scope in ((26, PANEL_SCOPE), (25, SEPARATE_SCOPE)):
        assert res._overlaps_arm(a[10:stop], a) is (scope == PANEL_SCOPE)
        assert res._overlaps_arm(a, a[10:stop]) is (scope == PANEL_SCOPE)
        rep = _falsify(a[10:stop], trial_returns=arms, trials_are_aligned=True)
        # Fifteen dateless rows match no arm and cannot be aligned to 64, so they fail closed.
        assert rep["spa_scope"] == (scope if scope == PANEL_SCOPE else INVALID_SCOPE)
    # Half of the shorter sample is the multiset floor.
    for shared, expected in ((32, True), (31, False)):
        assert res._overlaps_arm(np.r_[a[:shared][::-1], fresh[shared:]], a) is expected
    poisoned = a.copy()
    poisoned[3] = np.nan
    assert res._overlaps_arm(poisoned, poisoned) is False
    assert res._overlaps_arm(np.arange(T) + 2**54 + 1, np.full(T, 2.0**54)) is False


def test_r2_p1_1_inexact_member_must_also_pass_its_own_spa(spy: type[_SpySPA]) -> None:
    _, (a, b, c), p = _codex_panel()
    spy.panel_p, spy.candidate_p = (0.01, 0.01), (0.2, 0.3)
    kw: dict[str, Any] = {"trial_returns": [a, b, c], "trials_are_aligned": True}
    for candidate, panel in ((np.delete(a, 23), kw), (p[0].iloc[:-1], {"trial_panel": p})):
        rep = _falsify(candidate, **panel)
        assert rep["spa_scope"] == PANEL_SCOPE and rep["spa_candidate_in_better_models"] is True
        assert (rep["spa_p"], rep["spa_p_upper"]) == (0.2, 0.3)
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    assert _falsify(a, **kw)["gate_checks"]["5_hansen_spa_significant"] is True


def test_r2_p1_1_shared_zeros_do_not_lend_significance() -> None:
    rng = np.random.default_rng(6)
    strong, weak = np.zeros(T), np.zeros(T)
    strong[rng.permutation(T)[:28]] = 0.01 * (rng.standard_normal(28) + 2.5)
    weak[rng.permutation(T)[:28]] = 0.01 * rng.standard_normal(28)
    arms = [strong, 0.01 * rng.standard_normal(T)]
    assert res._overlaps_arm(weak, strong) is True
    rep = _falsify(weak, trial_returns=arms, trials_are_aligned=True)
    assert rep["spa_scope"] == PANEL_SCOPE and rep["spa_p_upper"] >= 0.05
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False


def test_r2_p1_2_exact_member_cannot_borrow_a_partial_match() -> None:
    _, (x, _, r), p = _codex_panel()
    z = _standardized(3, 5)
    x = 0.01 * (z[:, 0] + np.where(np.arange(T) < 16, -0.9, 0.9))
    r = 0.01 * z[:, 2]
    k: dict[str, Any] = {"trial_returns": [x, x[16:], r], "trials_are_aligned": True}
    reports = [_falsify(x, candidate_trial_index=index, **k) for index in (0, None)]
    assert reports[0] == reports[1]
    _assert_discarded_member(reports[0])
    with pytest.raises(ValueError, match="does not match"):
        _falsify(x, candidate_trial_index=1, **k)
    # Arm 1 really is superior, so borrowing it would have flipped the gate.
    assert _falsify(x[16:], candidate_trial_index=1, **k)["spa_candidate_in_better_models"] is True

    u = p[0].copy()
    u.iloc[48:] += 0.01
    panel = [p[0], u, p[2]]
    assert _falsify(u, trial_panel=panel)["spa_candidate_in_better_models"] is True
    for candidate in (p[0], p[0].iloc[:48]):
        _assert_discarded_member(_falsify(candidate, trial_panel=panel))


def test_r2_p1_3_shuffled_plain_candidate_is_ambiguous_against_a_sorted_frame() -> None:
    d, (a, b, _), _ = _codex_panel()
    frame = pd.DataFrame({"a": np.sort(a), "b": b}, index=d)
    t = frame.sample(frac=1, random_state=0)
    with pytest.raises(ValueError, match="Ambiguous dateless"):
        _falsify(t.a.to_numpy(), trial_panel=frame)
    rep = _falsify(t.a, trial_panel=frame)
    assert rep == _falsify(frame.a, trial_panel=frame)
    assert rep == _falsify(frame.a.to_numpy(), trial_panel=frame)
    assert rep["spa_scope"] == PANEL_SCOPE and rep["verdict"] == "DISCARD"


def _one_ulp_arms() -> tuple[np.ndarray, np.ndarray]:
    v = np.full(64, 1e12 + 0.1)
    h = np.spacing(v[0])
    x = v.copy()
    x[0] += h
    y = v + 2 * h
    y[0] += 3 * h
    return x, y


@pytest.mark.parametrize("index", [None, 0])
def test_r2_p1_4_one_ulp_wiggle_uses_centered_moments_and_fails_closed(index: int | None) -> None:
    x, y = _one_ulp_arms()
    kw: dict[str, Any] = {"trials_are_aligned": True, "candidate_trial_index": index}
    variance = res._compute_empirical_trial_sr_variance([x, y])
    assert variance is not None and variance == pytest.approx(9.54e32, rel=1e-2)
    for pbo in (None, 0.0):
        rep = _falsify(x, trial_returns=[x, y], pbo=pbo, **kw)
        assert 0.0 < rep["dsr"] < 0.95
        assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
        assert rep["gate_checks"]["4_dsr_pbo_credible"] is False
        _assert_discarded_member(rep)


def test_r2_p1_4_degenerate_spa_fails_closed_without_a_panel_too() -> None:
    from arch.bootstrap import SPA

    x, _ = _one_ulp_arms()
    # `arch` warns while constructing the test and then reports p=0.0.
    with pytest.warns(RuntimeWarning, match="loss differential has a variance of 0"):
        spa = SPA(np.zeros(T), -x.reshape(-1, 1), block_size=2, reps=300, seed=42)
    spa.compute()
    assert float(spa.pvalues["upper"]) == 0.0
    rep = _falsify(x, pbo=0.0)
    assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False
    assert rep["promoted"] is False and rep["verdict"] == "DISCARD"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_r2_p1_4_overflowing_higher_moments_do_not_raise() -> None:
    rep = _falsify(np.tile([1e100, 2e100], 32), pbo=0.0)
    assert rep["min_trl"] is None and rep["dsr"] == 0.0
    assert rep["gate_checks"]["4_dsr_pbo_credible"] is False
    assert rep["promoted"] is False


def test_r2_p2_1_explicit_pbo_cannot_vouch_for_an_invalid_panel() -> None:
    _, (a, b, _), _ = _codex_panel()
    rep = _falsify(b, trial_returns=[a, b, np.zeros(64)], trials_are_aligned=True, pbo=0.0)
    _assert_fail_closed(rep)
    assert rep["gate_checks"]["4_dsr_pbo_credible"] is False
    assert rep["verdict"] == "DISCARD"


# --- 8. Codex round-3 regressions (PR review of b2e8ead3) -------------------------------------


@pytest.mark.parametrize("n_trials", [3, 10])
def test_r3_p1_1_transformed_member_must_beat_its_source_in_the_joint_spa(n_trials: int) -> None:
    d, (a, b, c), p = _codex_panel()
    utc = [s.tz_localize("UTC") for s in p]
    ny = utc[0].tz_convert("America/New_York")
    aligned: dict[str, Any] = {"trial_returns": [a, b, c], "trials_are_aligned": True}
    dated: dict[str, Any] = {"trial_panel": p}
    dropped = np.delete(a, 23) - 1e-16
    cases: list[tuple[Any, dict[str, Any], str]] = [
        (ny.shift(1, freq="D"), {"trial_panel": utc}, SEPARATE_SCOPE),
        (ny.shift(1, fill_value=0.0055), {"trial_panel": utc}, SEPARATE_SCOPE),
        (2 * p[0], dated, SEPARATE_SCOPE),
        (p[0] - 1e-16, dated, SEPARATE_SCOPE),
        (p[0].drop(d[23]) - 1e-16, dated, SEPARATE_SCOPE),
    ]
    for kw in (aligned, dated):
        cases += [(2 * a, kw, SEPARATE_SCOPE), (a - 1e-16, kw, SEPARATE_SCOPE)]
        cases += [(dropped, kw, INVALID_SCOPE)]
    for candidate, kw, scope in cases:
        rep = _falsify(candidate, n_trials_total=n_trials, **kw)
        assert rep["spa_scope"] == scope
        assert rep["spa_candidate_in_better_models"] is False
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False
        assert rep["promoted"] is False and rep["verdict"] == "DISCARD"
        if scope == INVALID_SCOPE:
            assert rep["spa_p"] == rep["spa_p_upper"] == 1.0


def test_r3_p1_1_genuinely_superior_separate_candidate_still_passes() -> None:
    _, (a, b, c), p = _codex_panel()
    candidate = b + 0.001 * np.random.default_rng(1).standard_normal(T)
    for cand, kw in (
        (candidate, {"trial_returns": [a, b, c], "trials_are_aligned": True}),
        (pd.Series(candidate, index=p[0].index), {"trial_panel": p}),
    ):
        rep = _falsify(cand, **kw)
        assert rep["spa_scope"] == SEPARATE_SCOPE
        assert rep["spa_candidate_in_better_models"] is True
        assert rep["promoted"] is True and rep["verdict"] == "PROMOTE"


@pytest.mark.parametrize("wiggle", [0.0, 5e-13])
def test_r3_p1_1_candidate_constant_on_the_shared_window_fails_closed(wiggle: float) -> None:
    mat = _panel()
    # `arch` flags only an exact constant; the tiny wiggle would otherwise have a huge t-stat.
    flat = 0.01 + np.tile([wiggle, -wiggle], T // 2)
    values = np.where(np.arange(T) < 32, flat, mat[:, 0] + 0.001)
    late = pd.Series(values, index=DAYS + pd.Timedelta(days=32))
    rep = _falsify(late, trial_panel=_dated(mat))
    assert rep["spa_scope"] == SEPARATE_SCOPE and rep["pbo"] is not None
    assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
    assert rep["spa_candidate_in_better_models"] is False
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False


def test_r3_p1_2_reordered_positional_candidate_is_ambiguous() -> None:
    d, (a, b, c), _ = _codex_panel()
    frame = pd.DataFrame({"a": np.sort(a), "b": b}, index=d)
    t = frame.sample(frac=1, random_state=0)
    chronological = frame.a.to_numpy()
    kw: dict[str, Any] = {"trial_returns": [chronological, b], "trials_are_aligned": True}
    for candidate in (t.a.to_numpy(), chronological[::-1], t.a.to_numpy()[:-1]):
        with pytest.raises(ValueError, match="Ambiguous reordered candidate"):
            _falsify(candidate, **kw)
    rep = _falsify(chronological, **kw)
    assert rep["spa_scope"] == PANEL_SCOPE and rep["verdict"] == "DISCARD"
    # Dropped, shifted and sliced rows keep their order, so they stay (inexact) members.
    arms: dict[str, Any] = {"trial_returns": [a, b, c], "trials_are_aligned": True}
    for candidate in (np.delete(a, 23), np.r_[0.0055, a[:-1]], a[10:26]):
        rep = _falsify(candidate, **arms)
        assert rep["spa_scope"] == PANEL_SCOPE and rep["promoted"] is False
        assert rep["gate_checks"]["5_hansen_spa_significant"] is False


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_r3_p1_2_subsequence_equality_is_exact_across_dtypes(dtype: Any) -> None:
    x = np.array([2**54, 2**54 + 1, 5], dtype=dtype)
    assert res._is_subseq(x[[0, 2]], x) and not res._is_subseq(x[[2, 0]], x)
    assert res._is_subseq(np.array([2.0**54, 5.0]), x)
    assert not res._is_subseq(x[1:2], np.array([2.0**54]))
    assert not res._is_subseq(x[[0, 0]], x)


def test_r3_p1_3_overflowing_spa_variance_fails_closed() -> None:
    from arch.bootstrap import SPA

    h = 1e153 * (np.tile([1.0, -1.0], 32) + 0.025)
    with np.errstate(over="ignore", invalid="ignore"):
        spa = SPA(np.zeros(T), -h.reshape(-1, 1), block_size=2, reps=300, seed=42)
        spa.compute()
    assert not np.isfinite(spa._loss_diff_var).any() and float(spa.pvalues["upper"]) == 0.0
    aligned = {"trial_returns": _cols(_panel()), "trials_are_aligned": True}
    for action in ("ignore", "error"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            for kw in ({"pbo": 0.0}, aligned):
                rep = _falsify(h, **kw)
                assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
                assert rep["spa_candidate_in_better_models"] is False
                assert rep["gate_checks"]["5_hansen_spa_significant"] is False
                assert rep["promoted"] is False and rep["verdict"] == "DISCARD"


@pytest.mark.parametrize("value", [math.inf, math.nan, 0.0, -1.0])
def test_r3_p1_3_any_invalid_spa_variance_fails_closed(
    monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    from arch.bootstrap import SPA

    class BadVariance(SPA):
        def compute(self) -> None:
            super().compute()
            self._loss_diff_var[-1] = value

    arms = _codex_panel()[1]
    kw: dict[str, Any] = {"trial_returns": arms, "trials_are_aligned": True}
    assert _falsify(arms[1], **kw)["gate_checks"]["5_hansen_spa_significant"] is True
    monkeypatch.setattr("arch.bootstrap.SPA", BadVariance)
    rep = _falsify(arms[1], **kw)
    assert rep["spa_p"] == rep["spa_p_upper"] == 1.0
    assert rep["spa_candidate_in_better_models"] is False
    assert rep["gate_checks"]["5_hansen_spa_significant"] is False


@pytest.mark.filterwarnings("error")
def test_r3_p2_1_extreme_moments_discard_without_runtime_warnings() -> None:
    one_ulp, other = _one_ulp_arms()
    exact_base = np.full(T, 1e12)  # MinTRL's autocorrelation divides 0/0 on this one
    exact_base[0] += np.spacing(1e12)
    panel = {"trial_returns": [one_ulp, other], "trials_are_aligned": True}
    for candidate, kw in (
        (np.tile([1e100, 2e100], 32), {"pbo": 0.0}),
        (np.tile([1e150, -1e150], 32), {"pbo": 0.0}),
        (one_ulp, {"pbo": 0.0}),
        (exact_base, {"pbo": 0.0}),
        (one_ulp, panel),
    ):
        rep = _falsify(candidate, **kw)
        assert rep["promoted"] is False and rep["verdict"] == "DISCARD"
