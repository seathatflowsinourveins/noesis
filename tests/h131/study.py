"""H131: from the prices of one or two periods to the tables of the results page.

    python -m h131.study FOLDER tuning [holdout]

FOLDER/tuning and FOLDER/holdout hold the input of trades.sql (candidates, bars, settled) as
.parquet files, FOLDER/costs.csv the measured costs, FOLDER/spy.csv the average true range of SPY
in percent (date, atr). The tables go to FOLDER/results/tuning, then to FOLDER/results/holdout.
The holdout may be opened only after the tuning results are published.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from h131 import daily_stop, power, reported
from h131.account import ARMS, period
from h131.costs import WAY_OUT, with_costs
from h131.nautilus import study1
from h131.sql import load
from h131.verdicts import CELLS, LAST_TUNING, daily, follow_ups_for_the_account, judge

c = pl.col
PERIODS = {"tuning": ("2024-01-23", "2025-10-31"), "holdout": ("2025-11-11", "2026-10-01")}
KNOWN = (-0.01, 0.19)  # percent a trade before costs that the published rule should earn
OPEN = ["holdout", "holdout_days", "tested", "named", "named_gross", "verdict"]  # until the holdout
INPUT = ("candidates", "bars", "settled")
MORE = ("move_before", "move_after", "random_follow_up", "flag", "missed")


def sessions(periods):
    parts = (xc.get_calendar("XNYS").sessions_in_range(*PERIODS[name]) for name in periods)
    return [day.date() for part in parts for day in part]


def both_builds(folder, processes):
    """All tables of one period. The trades are those of NautilusTrader, once they match SQL."""
    tables = {name: pl.read_parquet(folder / f"{name}.parquet") for name in INPUT}
    con = load(*tables.values(), "trades.sql", "reported.sql")
    tables |= {name: con.table(name).pl() for name in MORE}
    sql = pl.concat([con.table(x).pl() for x in ("first_trade", "follow_up")], how="diagonal")
    days = [(x.partition_by("date", as_dict=True), x.clear()) for x in tables.values()][1:3]
    jobs = [
        (part, *(day.get(date, none) for day, none in days))
        for date, part in tables["candidates"].partition_by("date", as_dict=True).items()
    ]
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
        trades = pl.concat(pool.map(study1, *zip(*jobs, strict=True), chunksize=2), how="diagonal")
    key = ["date", "symbol", "cell", "leg", "hold"]
    trades, sql = trades.sort(key), sql.sort(key)
    sharp = pl.when(leg="first").then("sharp")
    same = [*key, "side", "entry_min", "exit_min", "exit_reason", sharp]
    for columns, gap in ((same, 0), (["entry_price", "exit_price"], 1e-4), (["gross_r"], 0.01)):
        pair = (table.select(columns) for table in (sql, trades))
        assert_frame_equal(*pair, check_dtypes=False, rel_tol=0, abs_tol=gap)
    unsettled = sql.filter("open_question").unique(key[:4]).select(key[:4])
    unsettled = unsettled.join(tables["settled"], on=key[:4], how="anti")
    return tables | {"trades": trades, "unsettled": unsettled}


def study_2(trades, arms, days, bars, reps, size, processes):
    """The daily stop in three accounts, and question 3."""
    paid = pl.all_horizontal(c("opening stop", *WAY_OUT.values()).is_not_null())
    if left_out := set(trades["cell"]) - set(trades.filter(paid)["cell"]):
        print("Left out of the account, because a cost is unknown:", left_out)
    rules, tables, answers, lines = follow_ups_for_the_account(arms), {}, [], []
    for name, cells in daily_stop.ACCOUNTS.items():
        mine, account = trades.filter(paid, c("cell").is_in(cells)), pl.lit(name).alias("account")
        confirmed = {cell: rule for cell, rule in rules.items() if cell in cells}
        rule = {"confirmed": confirmed, "usd": daily_stop.USD}
        states, taken = period(days, mine, bars, processes=processes, **rule)
        lines.append(reported.daily_lines(states).select(account, pl.all()))
        table = daily_stop.compare(taken, days, reps, size)
        if not tables:
            gains = daily_stop.gains(daily_stop.daily(taken, days, c("usd")))
            gains *= np.isin(ARMS, daily_stop.TESTED)
        states, taken_n = states.filter(arm="N"), taken.filter(arm="N")
        line = states.select("date", acts="line 1.5%")
        blocked = taken_n.join(line, on="date").filter(c("entry_min") >= c("acts"))
        if taken.filter(arm="A").height != taken_n.height - blocked.height:
            raise ValueError("arm A is not arm N without the trades after the line")
        usd_per_r = blocked.select(c("shares") * c("stop_dist")).sum().item() / len(days)
        in_r = pl.when(arm="N").then(c("visible") / usd_per_r)
        tables[name] = table.with_columns(visible_in_r=in_r, blocked=pl.lit(blocked.height))
        answer = daily_stop.question_3(states, taken_n, mine.filter(leg="first"), days, reps)
        answers.append(answer.select(account, pl.all()))
    yield "daily stop", daily_stop.decide(tables)
    for name in ("without small caps", "large only"):
        yield f"daily stop, {name}", tables[name]
    yield "question 3", pl.concat(answers)
    yield "daily lines", pl.concat(lines)
    yield "daily stop, all arms together", reported.whole_set(gains, reps)


def all_tables(root, periods, reps, histories, processes):
    days, costs = sessions(periods), pl.read_csv(root / "costs.csv").rename({"cost_bps": "bps"})
    parts = [both_builds(root / name, processes) for name in periods]
    data = {name: pl.concat(part[name] for part in parts) for name in parts[0]}
    trades = with_costs(data["trades"], costs)

    percent = 100 * c("side") * (c("exit_price") / c("entry_price") - 1)
    first = trades.filter(leg="first").group_by("cell", holdout=c("date") > LAST_TUNING)
    first = first.agg(c("gross_r", "net_r").mean(), trades=pl.len(), gross_percent=percent.mean())
    yield "first", first.sort("cell", "holdout")
    known = first.filter(cell="P_published", holdout=False)["gross_percent"].item()
    if not KNOWN[0] <= known <= KNOWN[1]:
        raise SystemExit(f"The published rule earns {known:.3f}% a trade. Find out why first.")

    ours = trades.filter(c("cell").is_in(CELLS))
    follow = ours.filter(c("leg") != "first")
    if "holdout" in periods:
        size = pl.read_csv(root / "results" / "tuning" / "power.csv")["size"][0]
        arms = judge(follow, days, reps, size)
        yield "arms", arms
        net = daily(follow, days, c("net_r")) * arms["tested"].to_numpy()
        yield "arms, other checks", arms[:, :4].hstack(reported.other_checks(net, reps))
        yield "all arms together", reported.whole_set(net, reps)
        yield from study_2(ours, arms, days, data["bars"], reps, size, processes)
    else:
        yield "arms", judge(follow, days, reps).drop(OPEN)
        yield (
            "power",
            power.at_a_sound_level(
                follow, days, histories, processes, holdout=len(sessions(["holdout"]))
            ),
        )
    marks = (data[name] for name in ("candidates", "move_before", "flag"))
    spy = pl.read_csv(root / "spy.csv", try_parse_dates=True)
    yield "groups", reported.follow_ups(follow, *marks, spy)
    yield "random entries", reported.random_entries(with_costs(data["random_follow_up"], costs))
    yield "moves", reported.moves(data["move_after"])
    yield "counts", reported.counts(data["flag"], data["missed"], data["unsettled"])


def main(root, *periods, reps=10_000, histories=1_000, processes=12):
    folder, results = Path(root) / "results" / periods[-1], {}
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in all_tables(Path(root), periods, reps, histories, processes):
        table.write_csv(folder / f"{name}.csv")
        results[name] = table
    return results


if __name__ == "__main__":
    with pl.Config(tbl_rows=200, tbl_cols=40, tbl_width_chars=250, float_precision=3):
        for title, result in main(*sys.argv[1:]).items():
            print(title, result)
