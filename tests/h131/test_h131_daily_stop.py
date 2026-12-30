"""H131, study 2 and question 3, on days and trades small enough to work out by hand."""

import numpy as np
import polars as pl
import pytest

from h131.account import ARMS
from h131.daily_stop import after_a_line, compare, decide
from h131.test_h131_verdicts import DAYS
from h131.verdicts import LAST_TUNING


def account(cell="L_large", **arms):
    """One trade of one share a day and arm. It costs 1 USD and brings the given sum after that.
    A full trade would risk 10 USD. An arm that is not named does what A does, C2 what C does."""
    usd = {arm: np.broadcast_to(arms.get(arm, arms["A"]) * 1.0, len(DAYS)) for arm in ARMS}
    usd["C2"] = arms.get("C2", usd["C"])
    table = pl.concat(pl.DataFrame({"date": DAYS, "arm": arm, "usd": x}) for arm, x in usd.items())
    marks = {"side": 1, "shares": 1, "entry_price": 100.0, "stop_dist": 1.0, "budget": 1_000}
    marks = {name: pl.lit(value) for name, value in (marks | {"cell": cell}).items()}
    return table.with_columns(exit_price=pl.col("usd") + 101, **marks)


def result(tables):
    return dict(decide(tables).select("arm", "result").iter_rows())


def test_figures_worked_out_by_hand():
    usd = np.zeros(300)
    usd[:5], usd[299] = [-300, 100, -200, 50, 950], 300  # 200 tuning days, then 100
    row = compare(account(A=usd), DAYS, reps=200).row(0, named=True)
    expected = {"usd": 3, "tuning": 3, "holdout": 3, "double_cost": 2, "gain": 0}
    expected |= {"drawdown": -400, "days_different": 0}  # a first loss is a drawdown too
    assert {name: row[name] for name in expected} == pytest.approx(expected)
    assert row["worst_days"] == pytest.approx(-500 / 15)  # 5% of 300 days
    # from the highest point, +400, down to -900
    assert compare(account(A=-usd), DAYS, reps=200)["drawdown"][0] == pytest.approx(-1300)
    # nothing can be said about an arm that never differs
    assert np.isnan(row["visible"]) and not row["named"]


def test_rounding_noise_is_no_difference():
    usd = np.arange(300.0)
    row = compare(account(A=usd, N=usd + 1e-10), DAYS, reps=200).row(2, named=True)
    assert row["days_different"] == 0 and np.isnan(row["visible"])


def test_a_change_needs_every_mark():
    day, noise = np.arange(300), np.random.default_rng(131).normal(100, 500, 300)
    often, rarely = np.where(day % 10 == 0, 300, 0), np.where(day % 12 == 0, 400, 0)
    arms = {"N": noise + often, "B": noise + rarely, "F": noise - often, "C": noise + 1000}
    trades = account(A=noise, **arms, C2=noise + 1000 + often)
    table = compare(trades, DAYS, reps=2_000)
    assert table["against"].to_list() == ["A", "A", "A", "A", "A", "C"]
    assert table["days_different"].to_list() == [0, 30, 30, 25, 300, 30]
    assert table["gain"].to_list() == pytest.approx([0, -30, 30, 400 * 25 / 300, 1000, 30])
    assert table["gain_double_cost"].to_list() == pytest.approx(table["gain"].to_list())
    assert table["named"].to_list() == [False, False, True, True, False, True]
    yes = "may be proposed in L_large"
    expected = {"A": "only shown", "F": "no difference shown", "N": yes}
    expected |= {"B": "too few days", "C": "only shown", "C2": yes}
    assert result({"all four": table, "without small caps": table}) == expected

    # the same gain is worth nothing if the account loses in one of the two periods
    for start, end in ((0, 200), (200, 300)):
        loss = np.where((day >= start) & (day < end), 5000, 0)
        same = compare(account(A=noise - loss, N=noise - loss + often), DAYS, reps=2_000)
        same = {"all four": same, "without small caps": table}
        assert result(same)["N"] == "loses money itself"

    # and it must be a gain at double cost, without small caps, and for C2 against A as well
    dear = pl.when(arm="N").then(pl.col("exit_price") + 31).otherwise("exit_price")
    dear = compare(trades.with_columns(exit_price=dear), DAYS, reps=2_000)
    small = compare(account(A=noise), DAYS, reps=200)
    for tables in ((dear, table), (table, small)):
        tables = dict(zip(("all four", "without small caps"), tables, strict=True))
        assert result(tables)["N"] == "not at double cost or not without small caps"
    weak = account(A=noise + 90, C=noise + 50, C2=noise + 50 + often)
    weak = compare(weak, DAYS, reps=2_000)
    weak = {"all four": weak, "without small caps": weak}
    assert result(weak)["C2"] == "not better than today's rule"


def test_the_holdout_can_decide_alone():
    noise = np.random.default_rng(131).normal(100, 500, 300)
    trades = account(A=noise, N=noise + np.where(np.arange(300) % 3 == 0, 300, 0))
    table = compare(trades.filter(pl.col("date") > LAST_TUNING), DAYS[200:], reps=2_000)
    tables = {"all four": table, "without small caps": table}
    assert table["tuning"].is_nan().all() and result(tables)["N"] == "may be proposed in L_large"


def test_a_change_is_proposed_only_where_it_helped():
    noise = np.random.default_rng(131).normal(100, 500, 300)
    gain = np.where(np.arange(300) % 5 == 0, 300, 0)
    evening = account("X_post", A=noise, N=noise + gain)
    trades = pl.concat([evening, account("L_large", A=noise, N=noise - gain / 9)])
    table = compare(trades, DAYS, reps=2_000)
    row = table.row(2, named=True)
    assert (row["gain X_post"], row["gain L_large"]) == pytest.approx((60, -60 / 9))
    assert row["gain X_post in R"] == pytest.approx(6)
    tables = {"all four": table, "without small caps": table}
    assert result(tables)["N"] == "may be proposed in X_post"


def test_question_3_worked_out_by_hand():
    monday, tuesday, friday = DAYS[:3]
    rows = [
        (monday, "large", 600, 1.0),  # before the line
        (monday, "large", 605, -1.0),  # from its first minute on: after
        (monday, "large", 629, -2.0),
        (monday, "small", 700, 9.0),  # after, but nothing to compare it with
        (tuesday, "large", 629, 0.0),  # no line on this day
        (tuesday, "large", 630, 7.0),  # another half-hour
        (tuesday, "small", 610, 7.0),  # another cell
        (friday, "small", 689, 7.0),  # the line comes later, but in another half-hour
        (friday, "large", 601, 7.0),  # the first minute after its range
    ]
    trades = pl.DataFrame(rows, ["date", "cell", "entry_min", "net_r"], orient="row")
    trades = trades.with_columns(
        range_start=pl.when(net_r=7.0, cell="large").then(596).otherwise(570)
    )
    result = after_a_line(trades, {monday: 605, friday: 800}, DAYS, reps=100)
    assert (result["trades"], result["compared"], result["days"]) == (3, 2, 1)
    assert np.isnan(result["mean_low"])  # no range for so few trades
    assert result["mean"] == pytest.approx((-1 - 2 + 9) / 3)
    assert result["gap"] == pytest.approx(-1.5 - 0.5)  # two trades at -1.5, usual are 0.5


def test_first_minutes_are_one_group_at_any_hour():
    """After an early close the after-hours range starts at 13:15 instead of 16:15."""
    late, early = DAYS[:2]
    rows = [(late, 975, 980, 1.0), (late, 975, 990, 5.0), (early, 795, 800, -1.0)]
    trades = pl.DataFrame(rows, ["date", "range_start", "entry_min", "net_r"], orient="row")
    result = after_a_line(trades.with_columns(cell=pl.lit("X_post")), {early: 800}, DAYS, reps=100)
    assert (result["trades"], result["compared"], result["gap"]) == (1, 1, -2)


def test_question_3_finds_a_planted_gap():
    rng, rows, acts = np.random.default_rng(131), [], {}
    for day in DAYS:
        total = 0.0
        for minute in np.sort(rng.integers(575, 955, 12)).tolist():
            cell = rng.choice(["large", "small"])
            gap = -0.4 * (minute >= acts.get(day, 9999))
            net = rng.normal(0, 1) - 0.5 * (cell == "small") + 0.001 * minute + gap
            total += net
            rows.append((day, cell, minute, net))
            if total <= -1:
                acts.setdefault(day, minute + 1)  # a line acts from the next minute on
    trades = pl.DataFrame(rows, ["date", "cell", "entry_min", "usd"], orient="row")
    trades = trades.with_columns(range_start=570)
    result = after_a_line(trades, acts, DAYS, "usd", reps=1_000)
    assert result["gap_low"] < -0.4 < result["gap_high"] < -0.2
    assert result["mean_low"] < result["mean"] < result["mean_high"]


def test_question_3_without_a_line():
    trades = {"date": DAYS[:1], "cell": "large", "entry_min": 600, "range_start": 570, "net_r": 1.0}
    trades = pl.DataFrame(trades)
    result = after_a_line(trades, {}, DAYS, reps=100)
    assert result["trades"] == 0 and np.isnan(result["gap"]) and np.isnan(result["gap_low"])
