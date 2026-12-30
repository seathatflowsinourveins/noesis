"""H131, study 1: from trades with costs to one verdict per follow-up.

The rules are in evals/prewall_h131_prereg.json. The arrays have a row per session and a column per
arm; a session without an event counts as zero. R is the distance from the entry to the stop.
"""

import datetime as dt
from functools import cache

import numpy as np
import polars as pl
import polars.selectors as cs
from arch.bootstrap import SPA, StationaryBootstrap, StepM

from h131.costs import BROKER

c = pl.col
CELLS = ("L_large", "S_smallgap", "X_pre", "X_post")
JOINED = ("L_large", "X_pre", "X_post")  # small caps would hide a gain in the other three
LEGS = ("re-enter at once", "re-enter on reclaim", "reverse at once", "reverse on break")
EVENTS = ("every", "sharp")
VARIANTS = [(leg, hold, events) for leg in LEGS for hold in (15, None) for events in EVENTS]
ARMS = [(cell, *variant) for cell in (*CELLS, "joint") for variant in VARIANTS]
LAST_TUNING = dt.date(2025, 10, 31)


def daily(trades, days, value):
    """The sum of `value` per session and arm."""
    sharp = trades.filter("sharp").with_columns(events=pl.lit("sharp"))
    every = trades.with_columns(events=pl.lit("every"))
    sums = pl.concat([every, sharp]).group_by("date", "cell", "leg", "hold", "events")
    row, table = {day: i for i, day in enumerate(days)}, np.zeros((len(days), 4, len(VARIANTS)))
    for day, cell, *variant, x in sums.agg(value=value.sum()).iter_rows():
        table[row[day], CELLS.index(cell), VARIANTS.index(tuple(variant))] = x
    return with_joint(table)


def cost_gaps(trades, days):
    """For every arm: does one of its trades need a cost that is not known?"""
    return daily(trades, days, c("net_r").is_null()).any(0)


def with_joint(table):
    """80 columns: the 64 arms of the four cells, then the 16 joint arms, each the sum of three."""
    joint = table[:, [CELLS.index(cell) for cell in JOINED]].sum(1)
    return np.hstack([table.reshape(len(table), -1), joint])


@cache
def redraw(sessions, reps=10_000, block=5, seed=131):
    """How often each session is drawn, a row per history. Runs of sessions stay together."""
    histories = StationaryBootstrap(block, np.arange(sessions), seed=seed).bootstrap(reps)
    return np.stack([np.bincount(days, minlength=sessions) for (days,), _ in histories]) * 1.0


def bounds(total, count, weights):
    """The mean per trade and its one-sided 95% bounds, studentised over the redrawn histories."""

    def mean_and_error(s, n, ss, sn, nn):
        n = np.where(n > 0, n, np.nan)
        return s / n, np.sqrt(np.maximum(ss - 2 * s / n * sn + (s / n) ** 2 * nn, 0)) / n

    parts = (total, count, total**2, total * count, count**2)
    mean, error = mean_and_error(*(part.sum(0) for part in parts))
    again, its_error = mean_and_error(*(weights @ part for part in parts))
    its_error[~(its_error > 1e-6 * error)] = np.inf  # no spread left: only rounding noise
    low, high = np.nanquantile(np.nan_to_num((again - mean) / its_error), [0.05, 0.95], axis=0)
    return mean, mean - high * error, mean - low * error


def enough(count, late):
    """Mark 3 per arm: at least 100 trades, and trades on at least 30 holdout days."""
    return (count.sum(0) >= 100) & ((count[late] > 0).sum(0) >= 30)


def names(total, reps=10_000, block=5, size=0.05):
    """For every arm: does StepM say that it beats standing down? The tool expects losses, and no
    columns without a result."""
    used = np.flatnonzero(total.any(0))
    if not used.size:
        return total.any(0)
    test = StepM(np.zeros(len(total)), -total[:, used], size, block, reps, "stationary", seed=131)
    test.compute()
    return np.isin(range(total.shape[1]), used[np.array(test.superior_models, int)])


def first_step(total, reps=10_000, seed=131, size=0.05):
    """The same for the first step of that test alone, and its critical value."""
    used = np.flatnonzero(total.any(0))
    if not used.size:
        return total.any(0), np.nan
    test = SPA(np.zeros(len(total)), -total[:, used], 5, reps, "stationary", seed=seed)
    test.compute()
    named = np.isin(range(total.shape[1]), used[np.array(test.better_models(size), int)])
    return named, test.critical_values(size)["consistent"]


def verdict(row):
    """The first verdict that fits, in the order of the plan."""
    if not row["tested"]:
        return "too few events"
    if row["named"]:
        marks = [row[mark] for mark in ("tuning", "holdout", "double_cost", "long_only")]
        return "confirmed" if all(x is None or x > 0 for x in marks) else "fragile"
    if row["named_gross"] and row["net"] <= 0:
        return "too small for the costs"
    return "below 0.10 R" if row["upper_no_fee"] < 0.10 else "not settled"


def judge(trades, days, reps=10_000, size=0.05):
    """One row per arm. trades: follow-ups from with_costs(); days: all registered sessions.

    An arm that fails mark 3 or needs an unknown cost is not tested. With a handful of trades it
    could not be confirmed, but it would make the test blind to all the others.
    """
    longs, late = trades.filter(cell="S_smallgap", side=1), np.array(days) > LAST_TUNING
    there, after_costs, before = c("gross_r").is_not_null(), c("net_r"), c("gross_r")
    fee = 2 * BROKER / c("stop_dist")  # our present broker does not charge this part
    values = (there, after_costs, before, after_costs + fee)
    gaps = cost_gaps(trades, days)
    n, net, gross, no_fee = (daily(trades, days, value) for value in values)
    long_n, long_net = (daily(longs, days, value) for value in values[:2])
    net, no_fee = net * ~gaps, no_fee * ~gaps
    weights, some = redraw(len(days), reps), np.where(gaps | (n.sum(0) < 100), np.nan, 1)
    _, low, high = bounds(net, n, weights)

    def mean(total, count=n, where=slice(None)):
        with np.errstate(invalid="ignore"):
            return np.where(gaps, np.nan, total[where].sum(0) / count[where].sum(0))

    figures = {"days": (n > 0).sum(0), "holdout_days": (n[late] > 0).sum(0), "cost_known": ~gaps}
    figures["tested"] = tested = enough(n, late) & ~gaps
    figures |= {"gross": mean(gross), "net": mean(net), "lower": low * some, "upper": high * some}
    figures |= {"double_cost": mean(2 * net - gross), "tuning": mean(net, where=~late)}
    figures |= {"holdout": mean(net, where=late), "long_only": mean(long_net, long_n)}
    figures |= {"no_fee": mean(no_fee), "upper_no_fee": bounds(no_fee, n, weights)[2] * some}
    spread = (weights @ net / len(days)).std(0)
    with np.errstate(invalid="ignore"):
        figures["strength"] = net.mean(0) / spread
    for name, table in (("named", net), ("named_gross", gross)):
        figures[name] = names(table * tested, reps, size=size)
    arms = pl.DataFrame(ARMS, ["cell", "leg", "hold", "events"], orient="row")
    arms = arms.with_columns(trades=n.sum(0).astype(int), **figures).with_columns(
        cs.float().fill_nan(None)
    )
    return arms.with_columns(verdict=pl.Series(map(verdict, arms.iter_rows(named=True))))


def follow_ups_for_the_account(arms):
    """What arms C and C2 trade in each cell: {cell: (leg, hold, after sharp stop-outs only)}.

    The strongest arm that is confirmed in the cell. If there is none, the strongest confirmed joint
    arm whose variant earns money in that cell too.
    """
    rules, confirmed = {}, arms.filter(verdict="confirmed").sort("strength", descending=True)
    for cell in CELLS:
        earns = arms.filter(c("net") > 0, cell=cell).select("leg", "hold", "events")
        joint = confirmed.filter(cell="joint") if cell in JOINED else confirmed.clear()
        joint = joint.join(
            earns, on=earns.columns, how="semi", nulls_equal=True, maintain_order="left"
        )
        for row in [*confirmed.filter(cell=cell).rows(named=True), *joint.rows(named=True)][:1]:
            rules[cell] = (row["leg"], row["hold"], row["events"] == "sharp")
    return rules
