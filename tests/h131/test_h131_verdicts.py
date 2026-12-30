"""H131, study 1: sums per session, bounds, marks and verdicts, on invented results."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from h131.verdicts import (
    ARMS,
    CELLS,
    VARIANTS,
    bounds,
    daily,
    enough,
    follow_ups_for_the_account,
    judge,
    names,
    redraw,
    verdict,
)

DAYS = [dt.date(2025, 4, 15) + dt.timedelta(days=k) for k in range(300)]  # 200 are tuning days
AGAIN, BACK = ("re-enter at once", 15), ("reverse at once", None)


def follow_ups(cell, variant, gross, cost=0.1, days=DAYS, side=1, sharp=True):
    """One trade a day."""
    leg, hold = variant
    marks = {"cell": cell, "leg": leg, "hold": hold, "side": side, "sharp": sharp}
    columns = {name: pl.lit(value) for name, value in marks.items()}
    table = pl.DataFrame({"date": days, "gross_r": np.broadcast_to(gross, len(days))})
    net = pl.col("gross_r") - cost
    return table.with_columns(net_r=net, stop_dist=pl.lit(0.67), **columns).cast({"hold": pl.Int64})


def arm(cell, variant, events="every"):
    return ARMS.index((cell, *variant, events))


def test_sums_per_session_and_the_joint_arms():
    parts = [("L_large", 1.0, True), ("X_pre", 2.0, False), ("S_smallgap", 4.0, True)]
    parts = [follow_ups(cell, AGAIN, x, 0, DAYS[:1], 1, sharp) for cell, x, sharp in parts]
    table = daily(pl.concat([*parts, parts[0]]), DAYS[:2], pl.col("net_r"))
    expected = np.zeros((2, 80))
    for cell, every, sharp in [("L_large", 2, 2), ("X_pre", 2, 0), ("S_smallgap", 4, 4)]:
        expected[0, [arm(cell, AGAIN), arm(cell, AGAIN, "sharp")]] = every, sharp
    expected[0, [arm("joint", AGAIN), arm("joint", AGAIN, "sharp")]] = 4, 2  # no small caps
    assert table.tolist() == expected.tolist()


def test_bounds_against_a_plain_loop():
    rng = np.random.default_rng(131)
    count = rng.integers(0, 4, (50, 3)) * 1.0
    total, weights = rng.normal(0.1, 1, (50, 3)) * count, redraw(50, reps=300)
    mean, low, high = bounds(total, count, weights)

    def mean_and_error(s, n):
        mean = s.sum() / n.sum()
        return mean, sum((a - mean * b) ** 2 for a, b in zip(s, n, strict=True)) ** 0.5 / n.sum()

    for k in range(3):
        middle, error = mean_and_error(total[:, k], count[:, k])
        t = []
        for weight in weights.astype(int):
            days = np.repeat(np.arange(50), weight)
            again, its_error = mean_and_error(total[days, k], count[days, k])
            t.append((again - middle) / its_error)
        ends = middle - np.quantile(t, [0.95, 0.05]) * error
        assert [mean[k], low[k], high[k]] == pytest.approx([middle, *ends])


def test_mark_3():
    late, count = np.arange(200) >= 100, np.zeros((200, 4))
    count[:30], count[100:130] = 1, 1
    count[0] += [40, 39, 40, 940]  # 100, 99, 100 and 1,000 trades
    count[129, 2:] = 0  # one holdout day less
    count[128, 2] = 2
    assert count.sum(0).tolist() == [100, 99, 100, 999]
    assert enough(count, late).tolist() == [True, False, False, False]


GOOD: dict = {"tested": True, "named": True, "named_gross": True, "net": 0.2}
GOOD |= {"tuning": 0.2, "holdout": 0.2, "double_cost": 0.1, "long_only": None, "upper_no_fee": 0.3}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "confirmed"),
        ({"long_only": 0.1}, "confirmed"),
        ({"tested": False}, "too few events"),
        ({"tuning": -0.1}, "fragile"),
        ({"holdout": 0.0}, "fragile"),
        ({"double_cost": -0.1}, "fragile"),
        ({"long_only": -0.1}, "fragile"),
        ({"named": False, "net": 0.0}, "too small for the costs"),
        ({"named": False, "upper_no_fee": 0.09}, "below 0.10 R"),
        ({"named": False}, "not settled"),
        ({"named": False, "named_gross": False, "net": -0.1}, "not settled"),
    ],
)
def test_the_first_verdict_that_fits(change, expected):
    assert verdict(GOOD | change) == expected


def test_every_verdict_from_trades():
    noise = np.random.default_rng(131).normal(0, 1, (6, 300))
    parts = [
        follow_ups("L_large", AGAIN, 0.6 + noise[0]),
        follow_ups("L_large", BACK, 0.3 + noise[1] / 3, cost=0.35),
        follow_ups("S_smallgap", AGAIN, 1.0 + noise[2], side=-1),
        follow_ups("S_smallgap", AGAIN, -0.1 + noise[3] / 9),
        follow_ups("X_pre", AGAIN, 0.6 + noise[4, :99], days=DAYS[:99]),
        follow_ups("X_post", AGAIN, noise[5] / 9, sharp=False),
        follow_ups("X_post", BACK, 0.2 + noise[5]),
    ]
    arms = judge(pl.concat(parts), DAYS, reps=2_000)
    expected = {
        arm("L_large", AGAIN): "confirmed",
        arm("L_large", BACK): "too small for the costs",
        arm("S_smallgap", AGAIN): "fragile",  # only the short trades earn anything
        arm("X_pre", AGAIN): "too few events",
        arm("X_post", AGAIN): "below 0.10 R",
        arm("X_post", BACK): "not settled",
        arm("joint", AGAIN, "sharp"): "confirmed",
    }
    assert {k: arms["verdict"][k] for k in expected} == expected
    assert set(arms.filter(trades=0)["verdict"]) == {"too few events"}

    row, x = arms.row(arm("L_large", AGAIN), named=True), 0.6 + noise[0]
    means = {"gross": x.mean(), "net": x.mean() - 0.1, "double_cost": x.mean() - 0.2}
    means |= {"no_fee": x.mean() - 0.08}  # 2 x 0.0067 USD, by a stop distance of 0.67
    means |= {"tuning": x[:200].mean() - 0.1, "holdout": x[200:].mean() - 0.1}
    means |= {"trades": 300, "days": 300, "holdout_days": 100}
    assert {name: row[name] for name in means} == pytest.approx(means)
    assert row["lower"] < row["net"] < row["upper"] and row["long_only"] is None
    longs = arms["long_only"][arm("S_smallgap", AGAIN)]
    assert longs == pytest.approx(noise[3].mean() / 9 - 0.2)
    assert arms["lower"][arm("X_pre", AGAIN)] is None


def test_arms_with_three_trades_do_not_blind_the_test():
    noise = np.random.default_rng(131).normal(0, 1, (17, 300))
    parts = [follow_ups("L_large", AGAIN, 0.3 + noise[0])]
    for k, (leg, hold, events) in enumerate(VARIANTS):
        rare = follow_ups("X_pre", (leg, hold), noise[k + 1, :3], days=DAYS[k::99][:3])
        parts += [rare] if events == "every" else []
    trades = pl.concat(parts)
    assert judge(trades, DAYS, reps=500)["verdict"][arm("L_large", AGAIN)] == "confirmed"
    assert not names(daily(trades, DAYS, pl.col("net_r")), reps=500).any()  # with them: nothing


def test_an_unknown_cost_stops_the_arms_that_need_it():
    noise = np.random.default_rng(131).normal(0, 1, (3, 300))
    parts = [follow_ups(cell, AGAIN, 1 + x) for cell, x in zip(CELLS, noise, strict=False)]
    one = follow_ups("L_large", AGAIN, 1.0, days=DAYS[:1], sharp=False)  # not sharp, no cost
    trades = pl.concat([*parts, one.with_columns(net_r=pl.lit(None, pl.Float64))])
    arms = judge(trades, DAYS, reps=500)
    confirmed = np.flatnonzero(arms["verdict"] == "confirmed").tolist()
    sharp = [arm(cell, AGAIN, "sharp") for cell in (*CELLS[:3], "joint")]
    assert confirmed == sorted([*sharp, arm("S_smallgap", AGAIN), arm("X_pre", AGAIN)])
    large = arms.row(arm("L_large", AGAIN), named=True)
    assert (large["trades"], large["net"], large["upper"], large["named"]) == (
        301,
        None,
        None,
        False,
    )


def test_follow_ups_for_the_account():
    noise = np.random.default_rng(131).normal(0, 0.1, 300)
    wave = np.where(np.arange(300) % 2, 1.0, -1.0)
    parts = [
        follow_ups("L_large", AGAIN, 0.4 + wave + noise, 0),
        follow_ups("L_large", BACK, 0.3 + wave / 2 + noise, 0),  # less on average, but steadier
        follow_ups("X_pre", AGAIN, 0.1 + noise, 0),
        follow_ups("X_post", AGAIN, noise - 0.1, 0),
        follow_ups("S_smallgap", AGAIN, 0.1 + noise, 0),
    ]
    arms = judge(pl.concat(parts), DAYS, reps=500)
    assert arms["strength"][arm("L_large", BACK)] > arms["strength"][arm("L_large", AGAIN)]

    def rules(*confirmed):
        given = pl.int_range(80).is_in(confirmed)
        verdicts = pl.when(given).then(pl.lit("confirmed")).otherwise(pl.lit("fragile"))
        return follow_ups_for_the_account(arms.with_columns(verdict=verdicts))

    joint = arm("joint", AGAIN, "sharp")
    assert rules() == {}
    # a joint gain counts where the cell itself earns, never in small caps
    assert rules(joint) == {"L_large": (*AGAIN, True), "X_pre": (*AGAIN, True)}
    one, two = arm("L_large", AGAIN), arm("L_large", BACK)
    assert rules(joint, one) == {"L_large": (*AGAIN, False), "X_pre": (*AGAIN, True)}
    assert rules(one, two) == {"L_large": (*BACK, False)}
    assert rules(arm("S_smallgap", AGAIN)) == {"S_smallgap": (*AGAIN, False)}
