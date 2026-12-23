"""The proof of a Gate 6 hurdle (edition 4, not registered): model, engines, stages, receipt."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm

from gate6_hurdle import engine_main, engine_second, proof
from gate6_hurdle.__main__ import main
from gate6_hurdle.model import (
    Cell,
    Estimate,
    fill_days,
    hac_t,
    max_lag,
    no_loss_chance,
    plain,
)
from gate6_hurdle.proof import Code, Engines, Registration

SOURCE = Path(__file__).parents[1] / "src/tier0_sota/research.py"
PLAIN = Cell(60, 2.0, 0.0, 0.0)
FLAT = Cell(60, 1.0, 0.5, 0.0)
DEPENDENT = Cell(60, 2.0, 0.25, 0.3)
THREE_CELLS = pytest.mark.parametrize(
    ("cell", "h"), [(PLAIN, 3.2), (FLAT, 3.0), (DEPENDENT, 3.6)], ids=["plain", "flat", "dependent"]
)
LEVEL = 0.00135 / 3990


def registration(**changes) -> Registration:
    fields: dict[str, Any] = {
        "unit": "trading_day",
        "n": (3000, 3100),
        "R": (20.0, 20.0),
        "z": (0.0, 0.0),
        "rho_day": (0.0, 0.0),
        "rho_day_source": "test only",
        "mood_correlation": (0.0, 0.0),
        "mood_days": (0.0, 0.0),
        "mood_source": "test only",
        "largest_loss": 1.0,
        "largest_loss_source": "test only",
        "K": 3990,
        "seed": 7,
    }
    return Registration(**(fields | changes))


def days(cell: Cell, seed: int) -> np.ndarray:
    x = np.empty(cell.n)
    fill_days(np.random.default_rng(seed), cell, x)
    return x


def test_t_value_equals_statsmodels_as_research_calls_it():
    source = SOURCE.read_text()
    assert "nw = max(1, int(4 * (n_s / 100.0) ** (2.0 / 9.0)))" in source
    assert 'fit(cov_type="HAC", cov_kwds={"maxlags": nw})' in source
    for n in (5, 27, 28, 48, 100, 273, 400):
        for z in (0.0, 0.5):
            x = days(Cell(n, 2.0, z, 0.2), n)
            nw = max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))
            fit = sm.OLS(x, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": nw})
            assert hac_t(x, max_lag(n)) == pytest.approx(float(fit.tvalues[0]), abs=1e-12)
    assert hac_t(np.zeros(50), 3) == -math.inf


@pytest.mark.parametrize("rho", [0.0, 0.3])
def test_made_up_days_have_the_stated_shares_and_correlations(rho):
    R, z, series = 2.0, 0.25, 6000
    x = np.array([days(Cell(200, R, z, rho), seed) for seed in range(series)])
    active, loss = x != 0.0, x < -0.5

    def near(sample: np.ndarray, expected: float) -> None:
        """Series are independent, so their means give the standard error."""
        means = sample.reshape(series, -1).mean(axis=1)
        assert abs(means.mean() - expected) < 4.5 * means.std() / math.sqrt(series)

    near(active, 1 - z)
    near(active[:, 0], 1 - z)
    near(loss, (1 - z) / (1 + R))
    near(loss[:, 0], (1 - z) / (1 + R))
    near(x, 0.0)
    near(x * x, (1 - z) * (R + 0.04))
    noise = np.where(active, x - np.where(loss, -R, 1.0), 0.0)
    near(noise * noise, (1 - z) * 0.04)
    for gap in (1, 2, 5):
        kept = rho**gap
        both = (1 - z) * (1 - z * (1 - kept))
        near(active[:, gap:] * active[:, :-gap], both)
        near(x[:, gap:] * x[:, :-gap], both * kept * (R + 0.04))
        near(noise[:, gap:] * noise[:, :-gap], both * kept * 0.04)


def test_refusal_examples_to_the_printed_digits():
    examples = {
        Cell(200, 2.0, 0.8, 0.0): ("1.017080e-06", "3.006"),
        Cell(200, 2.0, 0.8, 0.2): ("5.274050e-06", "15.588"),
        Cell(375, 10.0, 0.5, 0.0): ("2.652957e-08", "0.078"),
        Cell(375, 10.0, 0.5, 0.2): ("2.732108e-07", "0.807"),
    }
    for cell, printed in examples.items():
        chance = no_loss_chance(cell)
        assert (f"{chance:.6e}", f"{chance / LEVEL:.3f}") == printed
    assert no_loss_chance(Cell(50, 3.0, 0.0, 0.0)) == pytest.approx(0.75**50)


@THREE_CELLS
def test_chance_given_a_path_is_the_share_of_w_that_reaches_the_hurdle(cell, h):
    lag, width = max_lag(cell.n), 0.002
    w = np.arange(-9.0, 9.0, width) + width / 2
    density = np.exp(-w * w / 2) / math.sqrt(2 * math.pi) * width
    for seed in range(6):
        paths, (a, b) = engine_main.draw_paths(cell, h, 1, [seed])
        _, c0, c1, *_ = paths[0]
        t = np.array([hac_t(a + b * v + (c0 + c1 * v) / cell.n, lag) for v in w])
        for bar in (0.5, 2.0, 4.0):
            exact = engine_main.chance_given_path(paths, bar)[0]
            assert exact == pytest.approx(density[t >= bar].sum(), abs=2 * width)


def test_main_engine_weights_give_back_the_untilted_days():
    cell, draws = Cell(60, 2.0, 0.25, 0.3), 200_000
    paths, _ = engine_main.draw_paths(cell, 3.5, draws, [5])
    weight, results = paths[:, 0], paths[:, 1]
    assert weight.max() <= 20.0
    for values, expected in ((weight, 1.0), (weight * results, 0.0)):
        error = values.std() / math.sqrt(draws)
        assert error < 0.1
        assert abs(values.mean() - expected) < 4.5 * error


def test_main_engine_takes_one_independent_normal_out_of_the_noise():
    cell, rng = Cell(12, 2.0, 0.25, 0.4), np.random.default_rng(3)
    active = np.array([1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1], np.int8)
    loss = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], np.int8)
    noise, s, a, b = np.empty((4, cell.n))
    c0, c1 = engine_main._split_noise(rng, cell, active, loss, noise, s, a, b)
    days_apart = np.abs(np.subtract.outer(np.arange(cell.n), np.arange(cell.n)))
    shared = cell.rho**days_apart @ active
    spread = math.sqrt(active @ shared)
    assert c1 == pytest.approx(0.2 * spread)
    assert b == pytest.approx(0.2 * (active * shared / spread - spread / cell.n))
    x = active * (np.where(loss, -cell.R, 1.0) + 0.2 * noise)
    w = active @ noise / spread
    assert a + b * w + (c0 + c1 * w) / cell.n == pytest.approx(x)


def test_second_engine_redraws_a_block_given_both_neighbours():
    share, rho, draws = 0.3, 0.6, 20_000
    rng, states = np.random.default_rng(4), np.array([1, 0, 0, 1], np.int8)
    seen = np.zeros((2, 2))
    for _ in range(draws):
        engine_second._bridge(rng, states, 1, 3, share, rho)
        seen[states[1], states[2]] += 1
    step = rho * np.eye(2) + (1 - rho) * np.array([[1 - share, share]] * 2)
    exact = step[1][:, None] * step * step[:, 1]
    exact /= exact.sum()
    assert np.all(np.abs(seen / draws - exact) < 4.5 * np.sqrt(exact * (1 - exact) / draws))


@THREE_CELLS
def test_plain_simulation_and_both_engines_agree(cell, h):
    results = [
        plain(cell, h, 600_000, [1]),
        engine_main.tail(cell, h, 60_000, [2]),
        engine_second.tail(cell, h, [3]),
    ]
    assert results[0].ess >= 1000
    for i, one in enumerate(results):
        for other in results[:i]:
            assert abs(one.p - other.p) < 3 * math.hypot(one.se, other.se)


def test_grid_has_the_ends_the_lag_jumps_the_brackets_and_no_wide_gap():
    assert [n for n in range(2, 700) if max_lag(n) != max_lag(n - 1)] == [5, 28, 100, 273, 621]
    points = proof.n_grid(90, 300, 4.0, 0.5, [4.97])
    assert {90, 100, 273, 300} <= set(points)
    gaps = np.diff(points)
    assert all(gap <= max(1, min(10, n // 20)) for n, gap in zip(points, gaps, strict=False))
    k, q = 10, 1 / 5
    root = proof.days_until_tolerated(k, 4.0, 0.5, 4.97)
    m = root * 0.5
    assert m * q - k == pytest.approx(4.97 * math.sqrt(k * (1 - k / m)))
    assert {round(share * root) for share in (0.94, 0.97, 1.0)} <= set(points)
    cells = proof.grid(registration(n=(300, 300), R=(1, 2), z=(0, 0.25), rho_day=(0, 0.2)), [5.0])
    assert sorted({c.R for c in cells}) == pytest.approx([2 ** (i / 4) for i in range(5)])
    assert sorted({c.z for c in cells}) == pytest.approx([0, 0.0625, 0.125, 0.1875, 0.25])
    assert sorted({c.rho for c in cells}) == [0.0, 0.1, 0.2]


def scripted(find=5.48, tail=lambda cell, h: 0.5, second=lambda h: 0.5, second_se=0.0, seeds=None):
    """Engines that answer from a script, in shares of the level, and note every seed."""
    seeds = [] if seeds is None else seeds

    def find_(cell, level, start, draws, seed):
        seeds.append(tuple(seed))
        return find

    def tail_(cell, h, draws, seed):
        seeds.append(tuple(seed))
        return Estimate(tail(cell, h) * LEVEL, 0.01 * LEVEL, 500.0)

    def second_(cell, h, seed):
        seeds.append(tuple(seed))
        return Estimate(second(h) * LEVEL, second_se * LEVEL, 5.0)

    return Engines(find_, tail_, second_)


def test_candidate_is_the_found_hurdle_plus_the_cushion():
    assert proof.certify(registration(), scripted())["h_gate6"] == 5.50


def test_grid_is_held_to_095_of_the_level():
    engines = scripted(tail=lambda cell, h: 0.93 if h < 5.505 else 0.5)
    result = proof.certify(registration(), engines)
    assert result["h_gate6"] == 5.51
    assert [r["h"] for r in result["rounds"]] == [5.50, 5.51]


def test_dense_check_sees_a_day_count_that_the_grid_leaves_out():
    reg = registration()
    on_grid = {c.n for h in (5.50, 5.51) for c in proof.grid(reg, [proof.norm.isf(LEVEL), h])}
    hidden = next(n for n in range(3001, 3021) if n not in on_grid)
    engines = scripted(tail=lambda cell, h: 1.2 if cell.n == hidden and h < 5.505 else 0.5)
    result = proof.certify(reg, engines)
    assert result["h_gate6"] == 5.51
    assert result["rounds"][0]["dense_worst_n"] == hidden


def test_every_stage_and_round_draws_afresh():
    seeds: list[tuple[int, ...]] = []
    engines = scripted(tail=lambda cell, h: 1.2 if h < 5.515 else 0.5, seeds=seeds)
    result = proof.certify(registration(), engines)
    assert len(result["rounds"]) == 3
    assert len(seeds) == len(set(seeds))


def test_hurdle_never_falls_below_the_normal_floor():
    result = proof.certify(registration(), scripted(find=3.0))
    assert result["h_gate6"] == result["h_floor"] == 4.97


def test_second_engine_steps_the_hurdle_up_or_stops_the_proof():
    up = proof.certify(
        registration(), scripted(second=lambda h: 0.95 if h < 5.505 else 0.5, second_se=0.03)
    )
    assert up["h_gate6"] == 5.51
    apart = proof.certify(registration(), scripted(second=lambda h: 0.2, second_se=0.01))
    assert (apart["h_gate6"], apart["reason"]) == (None, Code.ENGINES_DISAGREE)
    assert apart["rounds"][-1]["engines"]["second"].p == 0.2 * LEVEL


REFUSALS = {
    "unit": ({"unit": "single_trade"}, Code.METHOD_UNREGISTERED, "single_trade"),
    "rho_source": ({"rho_day_source": None}, Code.METHOD_UNREGISTERED, "rho_day"),
    "no_mood_correlation": ({"mood_correlation": None}, Code.METHOD_UNREGISTERED, "missing"),
    "no_mood_days": ({"mood_days": None}, Code.METHOD_UNREGISTERED, "missing"),
    "mood_correlation": ({"mood_correlation": [0, 0.05]}, Code.METHOD_UNREGISTERED, "no engine"),
    "mood_days": ({"mood_days": [0, 40]}, Code.METHOD_UNREGISTERED, "no engine"),
    "mood_source": ({"mood_source": None}, Code.METHOD_UNREGISTERED, "moods"),
    "loss_source": ({"largest_loss_source": ""}, Code.NO_SOURCED_GAP, "largest loss"),
    "zero_loss": ({"n": [200, 200], "R": [2, 2], "z": [0.8, 0.8]}, Code.ZERO_LOSS, "3.006 times"),
}


@pytest.mark.parametrize(("changes", "code", "words"), REFUSALS.values(), ids=REFUSALS)
def test_a_refused_registration_gives_a_receipt_with_the_reason(tmp_path, changes, code, words):
    source, target = tmp_path / "registration.json", tmp_path / "receipt.json"
    source.write_text(json.dumps(registration(**changes)._asdict()))
    assert main([str(source), str(target)]) == 1
    receipt = json.loads(target.read_text())
    assert receipt["h_gate6"] is None
    assert receipt["reason"] == code
    assert words in receipt["detail"]


@pytest.mark.parametrize(
    "changes",
    [{"n": [400, 200]}, {"z": [0, 1]}, {"R": [0, 1]}, {"K": 0}, {"K": 1.5}, {"rho_day": 0.2}]
    + [{"largest_loss": math.nan}, {"unknown": 1}, {"n": [100.0, 200]}, {"R": [1, math.inf]}]
    + [{"mood_days": []}, {"mood_correlation": [0]}],
)
def test_a_malformed_registration_is_an_error_without_a_receipt(tmp_path, changes):
    source, target = tmp_path / "registration.json", tmp_path / "receipt.json"
    source.write_text(json.dumps(registration()._asdict() | changes))
    with pytest.raises(SystemExit) as stop:
        main([str(source), str(target)])
    assert stop.value.code == 2
    assert not target.exists()


def test_receipt_is_the_same_twice_private_and_never_written_over(tmp_path):
    fields = registration(n=(60, 61), R=(1.0, 1.0), z=(0.2, 0.2), K=1, seed=1)

    def run(name: str, reg: Registration) -> bytes:
        source, target = tmp_path / f"{name}.in", tmp_path / name
        source.write_text(json.dumps(reg._asdict()))
        assert main([str(source), str(target)]) == 0
        assert target.stat().st_mode & 0o777 == 0o600
        return target.read_bytes()

    first = run("first", fields)
    assert run("again", fields) == first
    receipt = json.loads(first)
    assert receipt["method"]["registered"] is False
    assert receipt["registration"]["mood_source"] == "test only"
    assert json.loads(run("changed", fields._replace(seed=2)))["grid"] != receipt["grid"]
    with pytest.raises(SystemExit):
        main([str(tmp_path / "first.in"), str(tmp_path / "first")])
    assert (tmp_path / "first").read_bytes() == first


def test_a_proof_without_an_end_writes_nothing(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="no hurdle after 100 rounds"):
        proof.certify(registration(n=(3000, 3000)), scripted(tail=lambda cell, h: 2.0))
    monkeypatch.setattr(proof, "MAX_ROUNDS", 0)
    source, target = tmp_path / "registration.json", tmp_path / "receipt.json"
    fields = registration(n=(60, 60), R=(1.0, 1.0), K=1)._asdict()
    source.write_text(json.dumps(fields))
    assert main([str(source), str(target)]) == 3
    assert not target.exists()


def test_result_does_not_depend_on_the_order_in_which_points_are_worked_out():
    def backwards(function, jobs):
        return [function(*job) for job in reversed(jobs)][::-1]

    reg = registration(n=(60, 61), R=(1.0, 1.0), K=1)
    assert proof.certify(reg, spread=backwards) == proof.certify(reg)
