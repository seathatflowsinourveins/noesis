"""Wave 89 upstream SOTA tests for discovery (Pandera/River/skchange/ruptures) & promotion merit.

Zero mocks, zero ``monkeypatch``, and zero holdout timestamps: all positive synthetic timestamps
are strictly ``<= 2026-09-25T23:59:59Z`` (post-cooloff promotion checks clamp ``<= 2026-09-30``),
explicitly exempting the in-memory post-wall negative control
``DISCOVERY_WALL_UTC_NS + BAR_DURATION_NS`` in
``test_discovery_validate_causal_bars_rejects_invalid_frames``.
"""

from __future__ import annotations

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

from tier0_sota import discovery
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
    # with VIX held flat at 15.0 and oscillating shocks so bar 136 triggers -1 strictly via ADWIN.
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
    shock_rets = [0.0] + [0.0002] * 65 + ([-0.20, 0.25] * 50)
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
    consumer_adwin = ADWIN(delta=0.01, clock=1)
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
    assert 136 in adwin_only_indices

    calm_reg = discovery.compute_causal_market_regime(_spy_vix_frame(calm_rets))
    shock_reg = discovery.compute_causal_market_regime(shock_df)
    assert -1 not in calm_reg.values()
    shock_ts = sorted(shock_reg)
    assert all(shock_reg[shock_ts[idx]] == -1 for idx in adwin_only_indices)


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
