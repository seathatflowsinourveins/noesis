"""H131: both builds on random invented days, and what only the NautilusTrader build reports."""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from h131.cases import DATE, START, answers, by_sql, cases, compare
from h131.nautilus import study1
from tier0_sota.discovery import PreWallViolationError

GAPS = """
four missing minutes in a row are a gap
bars 99.5 100 99.4 100, -*4, 99.8*2
gap: True

three are none, nor are minutes before the entry or after the exit
bars 99.5, -*5, 99.5 100 99.4 100, -*3, 99 99 98.9 98.9, -*5, 99
first: 6 100 > 10 99 stop -1.00
gap: False
"""


def invented(days):
    """Random walks in cents: jumps, ties, halts, thin names, flat bars, early closes, bans."""
    rng = np.random.default_rng(131)
    n, length = 20 * days, 130
    chance, minute = rng.random((3, n, length)), np.arange(length)
    moves = rng.normal(0, rng.choice([3, 10, 30], (n, 1, 1)), (n, length, 4)).astype(int)
    # moves: from the last close to the open, then three inside the bar
    moves[..., 0] *= np.where(chance[0] < 0.05, 5, chance[0] < 0.5)
    moves[chance[1] < 0.05, 1:] = 0
    walk = 10_000 + moves.reshape(n, -1).cumsum(1).reshape(n, length, 4)
    first, last, high, low = walk[..., 0], walk[..., 3], walk.max(2), walk.min(2)
    wide, tie = np.maximum(high - first, first - low), chance[2] < 0.1
    high, low = np.where(tie, first + wide, high), np.where(tie, first - wide, low)
    halt = rng.integers(5, 2 * length, (n, 1))
    there = (minute < halt) | (minute >= halt + rng.choice([5, 25, 45], (n, 1)))
    there &= (minute < 5) | (np.arange(n)[:, None] % 5 > 0) | (rng.random((n, length)) > 0.35)
    row, at = np.nonzero(there)
    top, bottom, side = high[:, :5].max(1), low[:, :5].min(1), np.sign(last[:, 4] - first[:, 0])
    dates = np.datetime64(DATE) + np.arange(n) // 20
    names, zero = np.array([f"S{k % 20}" for k in range(n)]), START - 5
    candidates = {"date": dates, "symbol": names, "cell": "large", "side": side}
    candidates |= {"rank": np.arange(n) % 20 + 1, "range_start": zero}
    candidates |= {"range_high": top / 100, "range_low": bottom / 100}
    candidates |= {"session_end": zero + length - rng.choice([0, 4, 40], n)}
    share = rng.choice([0.002, 0.01], n)  # the narrow stops are often hit in the entry minute
    candidates |= {"stop_dist": (np.where(side > 0, top, bottom) * share / 100).round(6)}
    candidates |= {"no_short_from": zero + rng.integers(0, 4 * length, n)}
    bars = {"symbol": names[row], "date": dates[row], "minute": zero + at}
    prices = {"open": first, "high": high, "low": low, "close": last}
    bars |= {name: x[row, at] / 100 for name, x in prices.items()}
    candidates = pl.DataFrame(candidates).cast({pl.Int64: pl.Int32})  # as DuckDB hands them over
    return candidates, pl.DataFrame(bars), answers(candidates, [True, False, None])


def test_both_builds_agree_on_random_days_and_answers():
    tables, key = invented(days=15), ["date", "symbol", "leg", "hold"]
    columns = [*key, "side", "entry_min", "entry_price", "exit_min", "exit_price", "exit_reason"]
    columns = [
        *columns,
        "gross_r",
        pl.when(leg="first").then(pl.col("sharp", "bar_best", "bar_worst")),
    ]
    sql, engine = (build(*tables).select(columns).sort(key) for build in (by_sql, study1))
    assert sql.height > 900
    assert_frame_equal(sql, engine, check_dtypes=False, abs_tol=1e-6)


@pytest.mark.parametrize("name", cases(GAPS))
def test_trades_with_a_gap_are_flagged(name):
    says, gives = compare(GAPS, name, study1)
    assert gives == says


def test_sealed_dates_are_refused():
    tables = [table.with_columns(date=dt.date(2026, 10, 2)) for table in invented(days=1)]
    with pytest.raises(PreWallViolationError):
        study1(*tables)
    assert by_sql(*tables).is_empty()


def test_errors_are_raised():
    candidates, bars, settled = invented(days=1)
    with pytest.raises(RuntimeError, match="engine errors"):
        study1(candidates.with_columns(stop_dist=float("nan")), bars, settled)
    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):  # two answers for one trade
        study1(candidates, bars, pl.concat([settled, settled]))
