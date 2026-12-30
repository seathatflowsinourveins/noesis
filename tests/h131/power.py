"""H131: the no-effect check, and the smallest gain that study 1 can confirm. Tuning days only.

The "power_rule" in evals/prewall_h131_prereg.json holds the rules.
"""

from functools import partial
from multiprocessing import get_context

import numpy as np
import polars as pl
from arch.bootstrap import StationaryBootstrap

from h131.verdicts import ARMS, cost_gaps, daily, enough, first_step, with_joint

c = pl.col
GAINS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)  # R per trade
LIMIT = 0.065  # without any gain, an arm may be named in at most this share of the histories


def without_gain(trades, days):
    """Trades, net R and cost per session and arm, each arm's mean net R taken off its trades.

    The last two tables leave out the short trades in small caps, which mark 4 does not count.
    """
    net, there = c("net_r"), c("gross_r").is_not_null()
    kept = trades.filter((c("cell") != "S_smallgap") | (c("side") == 1))
    asked = (
        (trades, there),
        (trades, net),
        (trades, c("gross_r") - net),
        (kept, there),
        (kept, net),
    )
    own = [daily(table, days, value)[:, :64] for table, value in asked]
    n, total, cost, kept_n, kept_total = own
    mean = np.divide(total.sum(0), n.sum(0), out=np.zeros(64), where=n.any(0))
    tables = (n, total - n * mean, cost, kept_n, kept_total - kept_n * mean)
    known = ~cost_gaps(trades, days)
    return [known * with_joint(table.reshape(len(days), 4, 16)) for table in tables]


def history(number, tables, size=0.05, holdout=223):
    """One history as long as the study, drawn from the tuning days. For every gain: does the first
    step of StepM name an arm, and which of those arms also meet marks 2 to 4?"""
    sessions, days = len(tables[0]), []
    for part, length in enumerate((sessions, holdout)):
        rng = np.random.default_rng([131, number, part])
        draw = StationaryBootstrap(5, np.arange(sessions), seed=rng).bootstrap(1)
        days.append(next(iter(draw))[0][0][:length])
    late = np.arange(sessions + holdout) >= sessions
    n, zero, cost, kept_n, kept = (table[np.concatenate(days)] for table in tables)
    tested, result = enough(n, late), []
    for gain in GAINS:
        net = zero + gain * n
        named, _ = first_step(net * tested, 1_000, 131 + number, size)
        good = (net[~late].sum(0) > 0) & (net[late].sum(0) > 0)
        good &= (net.sum(0) > cost.sum(0)) & (kept.sum(0) + gain * kept_n.sum(0) > 0)
        result.append((named.any(), named & good))
    return result


def check(trades, days, histories=1_000, processes=12, **options):
    """Is the test sound without any gain, and what does each arm need? One row per arm; m is the
    smallest gain that is confirmed in at least 80% of the histories."""
    one = partial(history, tables=without_gain(trades, days), **options)
    with get_context("spawn").Pool(processes) as pool:
        found = pool.map(one, range(histories), chunksize=5)
    share = np.mean([[confirmed for _, confirmed in result] for result in found], axis=0)
    named = sum(bool(result[0][0]) for result in found)
    arms = pl.DataFrame(ARMS, ["cell", "leg", "hold", "events"], orient="row")
    seen = [
        next((g for g, x in zip(GAINS, row, strict=True) if g and x >= 0.8), None)
        for row in share.T
    ]
    arms = arms.with_columns(m=pl.Series(seen, dtype=pl.Float64))
    arms = arms.with_columns(**{f"at {gain:.2f}": share[k] for k, gain in enumerate(GAINS)})
    return {"named": named, "histories": histories, "sound": named <= LIMIT * histories}, arms


def at_a_sound_level(*args, **options):
    """check() at 5%, or at the first lower level of StepM that names few enough arms."""
    for size in (0.05, 0.04, 0.03, 0.02, 0.01):
        summary, arms = check(*args, size=size, **options)
        if summary["sound"]:
            break
    return arms.with_columns(size=pl.lit(size), **{name: pl.lit(x) for name, x in summary.items()})
