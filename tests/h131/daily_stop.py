"""H131, study 2 and question 3: is another daily rule better than today's, and why?

The rules are in evals/prewall_h131_prereg.json. The input comes from account.period().
"""

import numpy as np
import polars as pl

from h131.account import ARMS
from h131.verdicts import CELLS, JOINED, LAST_TUNING, first_step, names, redraw

c = pl.col
TESTED = ("F", "N", "B", "C2")  # not C: study 1 chose its follow-ups on the same days
ACCOUNTS = {  # the first one decides
    "all four": CELLS,
    "without small caps": JOINED,
    "large only": ("L_large",),
}
USD = {"X_pre": 12_000, "X_post": 12_000}  # outside regular hours, as in the live session table


def daily(trades, sessions, value):
    """The sum of `value` per session and arm. Rounded, because sums of the same trades can differ
    in the last digits."""
    row, table = {day: i for i, day in enumerate(sessions)}, np.zeros((len(sessions), len(ARMS)))
    for day, arm, x in trades.group_by("date", "arm").agg(value.sum()).iter_rows():
        table[row[day], ARMS.index(arm)] = x
    return table.round(6)


def gains(table):
    """Every arm minus the one it is compared with: C2 minus C, the others minus A."""
    return table - table[:, [0, 0, 0, 0, 0, 4]]


def compare(trades, sessions, reps=10_000, size=0.05):
    """One row per arm of one account, in USD a day, with its gain in every cell.

    trades: those of account.period(). At double cost the same trades pay their cost once more.
    """
    usd = daily(trades, sessions, c("usd"))
    before_costs = c("side") * (c("exit_price") - c("entry_price")) * c("shares")
    twice, gain = 2 * usd - daily(trades, sessions, before_costs), gains(usd)
    redrawn = redraw(len(usd), reps) @ gain / len(usd)
    tested = gain * np.isin(ARMS, TESTED)
    _, critical = first_step(tested, reps, size=size)
    visible = (critical + 0.84) * redrawn.std(0)  # seen in 80% of cases
    visible = np.where(tested.any(0), visible, np.nan)
    path = np.vstack([np.zeros(len(ARMS)), usd.cumsum(0)])
    worst = np.sort(usd, axis=0)[: int(np.ceil(0.05 * len(usd)))]
    low, high = np.quantile(redrawn, [0.05, 0.95], axis=0)
    figures, earns = {"usd": usd.mean(0)}, np.full(len(ARMS), True)
    late = np.array(sessions) > LAST_TUNING
    for name, part in (("tuning", usd[~late]), ("holdout", usd[late])):
        figures[name] = part.mean(0) if len(part) else np.full(len(ARMS), np.nan)
        earns &= (part.sum(0) > 0) | (len(part) == 0)
    figures |= {"double_cost": twice.mean(0), "gain": gain.mean(0), "low": low, "high": high}
    figures |= {"gain_double_cost": gains(twice).mean(0), "visible": visible}
    figures |= {"gain_on_a": (usd - usd[:, :1]).mean(0), "days_different": (gain != 0).sum(0)}
    figures |= {"worst_days": worst.mean(0), "named": names(tested, reps, size=size)}
    figures |= {"drawdown": (path - np.maximum.accumulate(path)).min(0)}
    full_risk = c("budget") / c("entry_price") * c("stop_dist")  # half a trade earns half its R
    for cell in CELLS:
        rows = trades.filter(cell=cell)
        for name, value in (
            (f"gain {cell}", c("usd")),
            (f"gain {cell} in R", c("usd") / full_risk),
        ):
            figures[name] = gains(daily(rows, sessions, value)).mean(0)
    against = ["A", "A", "A", "A", "A", "C"]
    return pl.DataFrame({"arm": ARMS, "against": against, **figures, "earns": earns})


def decide(tables):
    """tables: compare() by account. Per arm: may a change be proposed, and where, or why not?"""
    smaller = tables["without small caps"].select("arm", gain_without_small_caps="gain")
    table = tables["all four"].join(smaller, on="arm", how="left", maintain_order="left")
    holds = (c("gain_double_cost") > 0) & (c("gain_without_small_caps") > 0)
    result = pl.when(~c("arm").is_in(TESTED)).then(pl.lit("only shown"))
    for ok, reason in (  # the first one that fits
        (c("days_different") >= 30, "too few days"),
        (c("named"), "no difference shown"),
        (c("earns"), "loses money itself"),
        (holds, "not at double cost or not without small caps"),
        (c("gain_on_a") > 0, "not better than today's rule"),
    ):
        result = result.when(~ok).then(pl.lit(reason))
    better = (pl.when(c(f"gain {cell}") > 0).then(pl.lit(cell)) for cell in CELLS)
    better = pl.lit("may be proposed in ") + pl.concat_str(
        better, separator=", ", ignore_nulls=True
    )
    return table.with_columns(result=result.otherwise(better))


def after_a_line(trades, acts_from, sessions, value="net_r", reps=10_000):
    """Question 3. Mean result of the trades opened once a line acts, and its gap to other trades.

    acts_from: {date: first minute in which the line acts}. The others are trades of the same cell
    and clock half-hour on days on which the line did not act yet; the first minute after the range
    is one group of its own, whatever the hour (early closes). The groups are weighted by the number
    of trades after the line; those without such others are not compared. With fewer than 30 trades
    no range is given.
    """
    acts = pl.DataFrame({"date": acts_from.keys(), "acts": acts_from.values()})
    acts = acts.cast({"date": pl.Date, "acts": pl.Int64})
    first_minute = c("entry_min") == c("range_start") + 5
    time = pl.when(first_minute).then(-1).otherwise(c("entry_min") // 30)
    group = pl.struct("cell", time=time).rank("dense") - 1
    x = trades.join(acts, on="date", how="left").with_columns(group=group)
    x = x.with_columns(late=(c("entry_min") >= c("acts")).fill_null(False))
    grid = np.zeros((2, 2, len(sessions), x["group"].max() + 1))  # late, (sum, number), day, group
    row = {day: i for i, day in enumerate(sessions)}
    sums = x.group_by("late", "date", "group").agg(c(value).sum(), pl.len())
    for late, day, g, total, number in sums.iter_rows():
        grid[int(late), :, row[day], g] = total, number

    def figures(grid):
        (before, before_n), (after, after_n) = grid
        both = (before_n > 0) & (after_n > 0)
        usual = np.divide(before, before_n, out=np.zeros_like(before), where=both)
        gap = np.where(both, after - after_n * usual, 0).sum(-1)
        compared = np.where(both, after_n, 0).sum(-1)
        return after.sum(-1) / after_n.sum(-1), gap / compared, compared

    with np.errstate(invalid="ignore"):
        mean, gap, compared = figures(grid.sum(2))
        again = np.tensordot(redraw(len(sessions), reps), grid, axes=(1, 2))
        again = figures(np.moveaxis(again, 0, 2))
    after = x.filter("late")
    result = {"trades": after.height, "compared": int(compared), "days": after["date"].n_unique()}
    result |= {"mean": mean, "gap": gap}
    for name, values in zip(("mean", "gap"), again[:2], strict=True):
        ends = np.nanquantile(values, [0.05, 0.95]) if after.height >= 30 else (np.nan, np.nan)
        result |= {f"{name}_low": float(ends[0]), f"{name}_high": float(ends[1])}
    return result


def question_3(days, taken, every, sessions, reps=10_000):
    """after_a_line() for three lines, over all cells and for each one.

    days, taken: of arm N. every: all first trades, with or without room in the account.
    """
    rows, kinds = [], (("taken", taken, "net_r"), ("taken", taken, "usd"), ("all", every, "net_r"))
    for line in ("0.5%", "1.0%", "1.5%"):
        acts = dict(days.select("date", f"line {line}").drop_nulls().iter_rows())
        for name, trades, value in kinds:
            marks = {"line": f"-{line}", "trades": name, "unit": value}
            for cell in ("all", *trades["cell"].unique().sort()):
                part = trades if cell == "all" else trades.filter(cell=cell)
                figures = after_a_line(part, acts, sessions, value, reps)
                rows.append(marks | {"cell": cell, "after": figures.pop("trades")} | figures)
    return pl.DataFrame(rows, infer_schema_length=None)
