"""H131: the check of the test itself, on invented results."""

import numpy as np
import polars as pl
import pytest

from h131.power import GAINS, check, history, without_gain
from h131.test_h131_verdicts import AGAIN, BACK, DAYS, arm, follow_ups


def test_every_arm_is_moved_to_zero():
    noise = np.random.default_rng(131).normal(0.3, 1, (3, 300))
    parts = [
        follow_ups("S_smallgap", AGAIN, noise[0]),
        follow_ups("S_smallgap", AGAIN, noise[1], side=-1),
        follow_ups("X_pre", AGAIN, noise[2]),
    ]
    n, net, cost, kept_n, kept = without_gain(pl.concat(parts), DAYS)
    small, joint = arm("S_smallgap", AGAIN), arm("joint", AGAIN)
    assert net.sum(0) == pytest.approx(np.zeros(80), abs=1e-9)
    assert (n[:, small].sum(), kept_n[:, small].sum(), n[:, joint].sum()) == (600, 300, 300)
    assert cost[:, small] == pytest.approx(np.full(300, 0.2))
    # without its short trades the arm is as far from zero as they are on the other side
    middle = (noise[0].mean() + noise[1].mean()) / 2
    assert kept[:, small].mean() == pytest.approx(noise[0].mean() - middle)


def test_marks_2_to_4_in_a_history():
    noise = np.random.default_rng(131).normal(0, 1, (5, 300))
    parts = [
        follow_ups("L_large", AGAIN, noise[0] / 5),
        follow_ups("L_large", BACK, noise[1] / 5, cost=0.25),
        follow_ups("X_post", BACK, noise[2, :20] / 9, days=DAYS[:20]),
        follow_ups("S_smallgap", AGAIN, 0.5 + noise[3] / 5, side=-1),
        follow_ups("S_smallgap", AGAIN, -0.5 + noise[4] / 5),
    ]
    result = history(0, without_gain(pl.concat(parts), DAYS))
    confirmed = np.array([confirmed for _, confirmed in result])
    assert not result[0][0]  # no gain, no name

    def seen(cell, variant):
        return [gain for gain, x in zip(GAINS, confirmed[:, arm(cell, variant)], strict=True) if x]

    assert seen("L_large", AGAIN)[-3:] == [0.15, 0.20, 0.30]
    assert seen("L_large", BACK) == [0.30]  # a smaller gain does not pay its costs twice
    assert seen("X_post", BACK) == []  # too few trades
    assert seen("S_smallgap", AGAIN) == []  # the long trades alone lose


def test_the_check_and_the_smallest_gain():
    noise = np.random.default_rng(131).normal(0, 1, (2, 300))
    parts = [
        follow_ups("L_large", AGAIN, noise[0] / 5, cost=0.01),
        follow_ups("X_pre", BACK, noise[1] * 9),
    ]
    summary, arms = check(pl.concat(parts), DAYS, histories=20, processes=2)
    assert summary["histories"] == 20 and summary["sound"] == (summary["named"] <= 1)
    seen = arms["m"].to_list()
    assert seen[arm("L_large", AGAIN)] == 0.05 and seen[arm("X_pre", BACK)] is None
    assert arms["at 0.30"][arm("L_large", AGAIN)] == 1
