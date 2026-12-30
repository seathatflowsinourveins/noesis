"""H131: the tables that decide nothing, against plain loops and figures worked out by hand."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from h131 import reported
from h131.sql import load
from h131.test_h131_two_builds import invented
from h131.test_h131_verdicts import AGAIN, BACK, DAYS, follow_ups

LEGS = {
    "re-enter at once": 1,
    "re-enter on reclaim": 1,
    "reverse at once": -1,
    "reverse on break": -1,
}


@pytest.fixture(scope="module")
def market():
    """Tables of SQL as {key: row}, the bars of every stock and day, and its rules."""
    candidates, bars, settled = invented(days=30)
    con = load(candidates, bars, settled, "trades.sql", "reported.sql")
    names = ("first_trade", "follow_up", "move_before", "move_after", "flag", "missed")
    names = (*names, "random_order", "random_follow_up")
    tables = {}
    for name in names:
        rows = con.table(name).pl().rows(named=True)
        extra = [key for key in ("leg", "hold", "wait") if rows and key in rows[0]]
        key = lambda row, extra=extra: tuple(row[x] for x in ("date", "symbol", *extra))  # noqa: E731
        tables[name] = {key(row): row for row in rows}
        assert len(tables[name]) == len(rows)
    paths: dict = {}
    for row in bars.rows(named=True):
        paths.setdefault((row["date"], row["symbol"]), {})[row["minute"]] = row
    rules = {(row["date"], row["symbol"]): row for row in candidates.rows(named=True)}
    outs = {key[:2]: t for key, t in tables["first_trade"].items() if t["exit_reason"] == "stop"}
    return tables, paths, rules, outs


def test_moves_before_and_after_a_stop_out(market):
    tables, paths, rules, outs = market
    before, after = {}, {}
    for key, t in outs.items():
        path, rule, side, out = paths[key], rules[key], t["side"], t["exit_min"]
        stop, start = float(t["entry_price"]) - side * rule["stop_dist"], rule["range_start"]
        hour = [bar for m, bar in path.items() if max(out - 60, start) <= m < out]
        best = max(b["high"] for b in hour) if side == 1 else min(b["low"] for b in hour)
        before[key] = side * (best - stop) / best
        for wait in (1, 5, 15, 30, None):
            at = rule["session_end"] - 1 if wait is None else out + wait
            if at < rule["session_end"]:
                price = path[max(m for m in path if out <= m <= at)]["close"]
                move = side * (price - float(t["exit_price"]))
                bps = 1e4 * move / float(t["exit_price"])
                after[(*key, wait)] = (move / rule["stop_dist"], bps)
    assert len(before) > 200 and {key[2] for key in after} == {1, 5, 15, 30, None}
    got = {key: float(row["move"]) for key, row in tables["move_before"].items()}
    assert got == pytest.approx(before, abs=1e-6)
    for k, name in enumerate(("move_r", "move_bps")):
        got = {key: float(row[name]) for key, row in tables["move_after"].items()}
        assert got == pytest.approx({key: moves[k] for key, moves in after.items()}, abs=1e-5)


def test_marks_of_the_follow_ups(market):
    tables, paths, rules, _ = market
    marks, trades = {}, tables["follow_up"]
    for key, t in trades.items():
        there = sorted(m for m in paths[key[:2]] if t["entry_min"] <= m <= t["exit_min"])
        end = rules[key[:2]]["session_end"]
        old = t["exit_reason"] == "session end" and end - t["exit_min"] > 6
        turn = "re-enter" if key[2].startswith("re-enter") else "reverse"
        other = trades.get((*key[:2], f"{turn} at once", key[3]), {})
        same = [other.get(x) == t[x] for x in ("entry_min", "entry_price")]
        gap = any(b - a > 4 for a, b in zip(there, there[1:], strict=False))
        marks[key] = (gap, old, all(same) and not key[2].endswith("at once"))
    names = ("long_gap", "old_price", "same_as_at_once")
    assert {key: tuple(row[x] for x in names) for key, row in tables["flag"].items()} == marks
    assert np.array(list(marks.values())).sum(0).min() > 5


def test_follow_ups_that_never_became_a_trade(market):
    tables, paths, rules, outs = market
    missed = {}
    for key, t in outs.items():
        rule, out = rules[key], t["exit_min"]
        later = [m for m in paths[key] if out < m < rule["session_end"]]
        for leg, turn in LEGS.items():
            if (*key, leg, None) in tables["follow_up"]:
                continue
            last = min(out + 30, rule["session_end"] - 1)
            asked = min(later, default=0) if leg.endswith("at once") else last
            banned = t["side"] * turn == -1 and rule["no_short_from"] <= asked
            reason = "short sale not allowed" if banned else "price not reached in time"
            missed[(*key, leg)] = reason if later else "no later bar"
    assert {key: row["reason"] for key, row in tables["missed"].items()} == missed
    assert len(set(missed.values())) == 3


def test_random_entries(market):
    tables, _, rules, _ = market
    orders, real = tables["random_order"], tables["first_trade"]
    assert set(orders) == set(real)
    for key, order in orders.items():
        rule, minute = rules[key[:2]], real[key]["entry_min"]
        assert rule["range_start"] + 5 <= order["live_from"] < rule["session_end"]
        assert abs(order["live_from"] - minute) <= 30
    sides = [order["side"] for order in orders.values()]
    assert abs(np.mean(sides)) < 0.15 and set(sides) == {1, -1}
    follow = tables["random_follow_up"].values()
    assert {row["leg"] for row in follow} == {"re-enter at once", "reverse at once"}
    assert {row["hold"] for row in follow} == {15, None}


def test_the_whole_set():
    noise = np.random.default_rng(131).normal(0, 1, (300, 5))
    luck = reported.whole_set(noise, reps=500).row(0, named=True)
    noise[:, 3] += 0.5
    noise[:, 1] = 0
    gain = reported.whole_set(noise, reps=500).row(0, named=True)
    best = noise[:, 3]
    assert (gain["best_column"], gain["splits"], gain["overfitting"]) == (3, 56, 0)
    assert gain["daily_sharpe"] == pytest.approx(best.mean() / best.std(ddof=1))
    assert gain["hansen_p_consistent"] < 0.01 < 0.1 < luck["hansen_p_consistent"]
    assert luck["deflated_sharpe"] < 0.5 < gain["deflated_sharpe"]
    assert reported.whole_set(noise[:, :2]).is_empty()  # one arm is no choice


def test_best_days_and_other_blocks():
    steady, lucky = np.full(300, 1.0) + np.arange(300) % 2, np.zeros(300)
    lucky[:20] = 10.0
    table = reported.other_checks(np.column_stack([steady, lucky, -steady]), reps=200)
    assert table["best_days"].to_list() == [pytest.approx(30 / 450), 0.75, None]
    for block in (1, 10):
        assert table[f"named_block_{block}"].to_list() == [True, True, False]


def test_how_often_a_line_is_touched():
    days: dict = {"arm": ["A"] * 4, "usd": [-1_400.0, -999.0, 50.0, 80.0]}
    days |= {"line 0.5%": [600, 610, 620, None], "line 1.0%": [600, 640, None, None]}
    row = reported.daily_lines(pl.DataFrame(days)).row(0, named=True)
    assert row == {"arm": "A", "line 0.5%": 0.75, "line 1.0%": 0.5, "recovered": 0.5}


def test_follow_ups_in_groups():
    gross = np.arange(300.0)
    trades = pl.concat([follow_ups("L_large", AGAIN, gross), follow_ups("X_pre", BACK, 1.0)])
    trades = trades.with_columns(symbol=pl.lit("S"), entry_price=pl.lit(20.0))
    stop_outs = trades.select("date", "symbol", "cell", "side")
    level = {"range_high": pl.lit(33.5), "range_low": pl.lit(67.0), "stop_dist": pl.lit(0.67)}
    move = pl.when(cell="L_large").then(pl.lit(0.02))  # none in the other cell
    late = pl.col("date") >= dt.date(2026, 1, 1)
    marks = [stop_outs.with_columns(**level), stop_outs.drop("side").with_columns(move=move)]
    marks += [trades.select("date", "symbol", "cell", "leg", "hold", long_gap=late)]
    spy = pl.DataFrame({"date": DAYS, "atr": np.arange(300) % 3 + 1.0})
    table = reported.follow_ups(trades, *marks, spy).filter(events="every", cell="L_large")
    new_year = DAYS.index(dt.date(2026, 1, 1))
    expected = {  # number of trades and their mean
        ("side", "long"): (300, 149.5),
        ("volatility", "low"): (100, 148.5),
        ("volatility", "middle"): (100, 149.5),
        ("volatility", "high"): (100, 150.5),
        ("half-year", "2025 H2"): (184, gross[77:new_year].mean()),
        ("stop width", "2.0%"): (300, 149.5),
        ("price", "20 to 100"): (300, 149.5),
        ("move before", "2 to 4%"): (300, 149.5),
        ("long gap", "no"): (new_year, gross[:new_year].mean()),
    }
    rows = table.select("by", "part", "number", "gross").iter_rows()
    got = {(by, part, k): x for by, part, *both in rows for k, x in enumerate(both)}
    want = {(*key, k): x for key, both in expected.items() for k, x in enumerate(both)}
    assert got == pytest.approx(want)
    everything = reported.follow_ups(trades, *marks, spy)
    joint = everything.filter(cell="joint", by="side", events="sharp")
    assert joint["net"].to_list() == pytest.approx([149.4, 0.9])
    nothing_known = everything.filter(cell="X_pre", by="move before")
    assert nothing_known["part"].to_list() == [None, None]
