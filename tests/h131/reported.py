"""H131: tables that decide nothing.

The rules are under "reported_only" in evals/prewall_h131_prereg.json. Means over fewer than 100
trades or stop-outs are left out.
"""

import numpy as np
import polars as pl
import polars.selectors as cs
from arch.bootstrap import SPA
from ml4t.diagnostic.evaluation import stats
from scipy.stats import kurtosis, skew
from skfolio.model_selection import CombinatorialPurgedCV

from h131.verdicts import JOINED, LAST_TUNING, names

c = pl.col
TRIALS = 3998  # of the whole project so far, these 85 included
STOP_OUT = ["date", "symbol", "cell"]


def whole_set(total, reps=10_000):
    """Is the best arm only the luckiest? total: a row per session, a column per arm. One row."""
    used = total[:, total.any(0)]
    if used.shape[1] < 2:
        return pl.DataFrame()
    hansen = SPA(np.zeros(len(used)), -used, 5, reps, "stationary", seed=131)
    hansen.compute()
    sharpe = used.mean(0) / used.std(0, ddof=1)
    best = used[:, sharpe.argmax()]
    deflated = stats.deflated_sharpe_ratio_from_statistics(
        float(sharpe.max()),
        len(best),
        TRIALS,
        1 / len(best),
        skewness=float(skew(best)),
        excess_kurtosis=float(kurtosis(best)),
    )
    splits = CombinatorialPurgedCV(8, 3, purged_size=2, embargo_size=2).split(used)
    parts = [(used[a].mean(0), used[np.concatenate(b)].mean(0)) for a, b in splits]
    overfitting = stats.compute_pbo(*(np.array(part) for part in zip(*parts, strict=True)))
    result = {f"hansen_p_{kind}": float(p) for kind, p in hansen.pvalues.items()}
    result |= {"best_column": int(np.flatnonzero(total.any(0))[sharpe.argmax()])}
    result |= {"daily_sharpe": sharpe.max(), "deflated_sharpe": deflated.probability}
    return pl.DataFrame([result | {"overfitting": overfitting.pbo, "splits": len(parts)}])


def other_checks(total, reps=10_000):
    """Per arm: the names of StepM with other blocks, and the share of the result that its best 5%
    of days brought (empty for an arm that lost)."""
    best = np.sort(total, axis=0)[-int(np.ceil(0.05 * len(total))) :].sum(0)
    whole = total.sum(0)
    share = np.divide(best, whole, out=np.full(len(whole), np.nan), where=whole > 0)
    blocks = {f"named_block_{block}": names(total, reps, block) for block in (1, 10)}
    return pl.DataFrame(blocks | {"best_days": share}).with_columns(cs.float().fill_nan(None))


def daily_lines(days):
    """Per arm of account.period(): the share of sessions that touch each line, and how many of
    those that touched -1.00% ended above it."""
    recovered = (c("usd") > -1_000).filter(c("line 1.0%").is_not_null())
    lines = cs.starts_with("line").is_not_null().mean()
    return days.group_by("arm", maintain_order=True).agg(lines, recovered=recovered.mean())


def means(trades, *keys, **figures):
    """The mean of each figure, for every stop-out and for the sharp ones alone."""
    events = (("every", trades), ("sharp", trades.filter("sharp")))
    tables = [
        rows.group_by(*keys, events=pl.lit(name)).agg(number=pl.len(), **figures)
        for name, rows in events
    ]
    return pl.concat(tables).filter(c("number") >= 100).sort(pl.all())


def by_arm(trades, *keys):
    """means() of the follow-ups, before and after costs, per cell and for the joint arms."""
    joint = trades.filter(c("cell").is_in(JOINED)).with_columns(cell=pl.lit("joint"))
    figures = {"gross": c("gross_r").mean(), "net": c("net_r").mean()}
    return means(pl.concat([trades, joint]), "cell", "leg", "hold", *keys, **figures)


def random_entries(trades):
    return by_arm(trades)


def moves(move_after):
    """The mean move after a stop-out, by the minutes since then (empty: to the session end)."""
    figures = {"move_r": c("move_r").mean(), "move_bps": c("move_bps").mean()}
    return means(move_after, "cell", "wait", **figures)


def three(value, low, high, *names):
    below, middle, above = map(pl.lit, names)
    return (
        pl.when(value < low)
        .then(below)
        .when(value <= high)
        .then(middle)
        .when(value > high)
        .then(above)
    )


def follow_ups(trades, candidates, move_before, flag, spy):
    """Every arm by side, market volatility, half-year, stop width, price, size of the move before
    the stop-out, and long gaps. spy: date and atr, its average true range in percent."""
    level = pl.when(side=1).then("range_high").otherwise("range_low")
    width = (100 * c("stop_dist") / level).round(2).cast(pl.String)
    width = candidates.select(*STOP_OUT, width=width)
    rows = trades.join(width, on=STOP_OUT, validate="m:1")
    rows = rows.join(move_before, on=STOP_OUT, validate="m:1")
    trade = [*STOP_OUT, "leg", "hold"]
    rows = rows.join(flag, on=trade, nulls_equal=True, validate="1:1")
    rows = rows.join(spy, on="date", validate="m:1")
    if rows.height != trades.height or rows["atr"].has_nulls():
        raise ValueError("a follow-up without its marks")
    tuning = spy.filter(c("date") <= LAST_TUNING)["atr"]
    thirds = [tuning.quantile(k / 3, "linear") for k in (1, 2)]
    groups = {
        "side": pl.when(side=1).then(pl.lit("long")).otherwise(pl.lit("short")),
        "volatility": three(c("atr"), *thirds, "low", "middle", "high"),
        "half-year": pl.format("{} H{}", c("date").dt.year(), (c("date").dt.month() + 5) // 6),
        "stop width": c("width") + "%",
        "price": three(c("entry_price"), 20, 100, "below 20", "20 to 100", "above 100"),
        "move before": three(c("move"), 0.02, 0.04, "below 2%", "2 to 4%", "above 4%"),
        "long gap": pl.when("long_gap").then(pl.lit("yes")).otherwise(pl.lit("no")),
    }
    marked = (rows.with_columns(by=pl.lit(by), part=x.cast(pl.String)) for by, x in groups.items())
    return pl.concat(by_arm(table, "by", "part") for table in marked)


def counts(flag, missed, unsettled):
    """Per cell and kind of trade: trades with a mark, orders that never became a trade, and
    entry minutes in which no recorded trade reaches the order."""
    kind = ["cell", "leg"]
    marks = flag.filter(c("hold").is_null()).group_by(kind)
    marks = marks.agg(pl.len().alias("trades"), cs.boolean().sum())
    reasons = missed.group_by(*kind, "reason").len().pivot("reason", index=kind, values="len")
    for table in (reasons, unsettled.group_by(kind).agg(unsettled=pl.len())):
        marks = marks.join(table, on=kind, how="full", coalesce=True)
    return marks.fill_null(0).sort(kind)
