"""H131: trades worked out by hand, written as text, and the builds that must give them.

The opening range runs from 98 to 100, so a long waits at 100. One R is 1.00 USD unless a case sets
"stop". Minute 0 is 09:35, the first minute after the range. Every case also runs mirrored at 99, as
a short, and once without a side, which must give no trade.

Bars, from minute 0 on: "open high low close", or one price if all four are equal. "-" is a minute
without a trade, "*9" means nine times. Trades: entry minute and price > exit minute and price,
reason, R. "15" marks a follow-up with the 15-minute exit. "hit", "missed": the recorded trades
say that the stop was, or was not, hit after the entry in its minute; otherwise they are silent.
"long", "short": only that side; prices of a short are written as its mirror image. "bar": best
and worst price of the exit minute. "gap": four or more minutes in a row missing in the trade.
"""

import datetime as dt
import re
from functools import cache

import numpy as np
import polars as pl

from h131.nautilus import study1
from h131.sql import load

DATE, START = dt.date(2024, 7, 8), 575


def by_sql(candidates, bars, settled):
    con = load(candidates, bars, settled, "trades.sql")
    tables = [con.table_function(name).pl() for name in ("first_trades", "follow_ups")]
    return pl.concat(tables, how="diagonal")


BUILDS = [by_sql, study1]


def answers(candidates, options):
    """The table "settled" with a random one of the options for every trade; None means no row."""
    legs = "first", "re-enter at once", "re-enter on reclaim", "reverse at once", "reverse on break"
    table = candidates[["date", "symbol", "cell"]].join(pl.DataFrame({"leg": legs}), how="cross")
    given = np.random.default_rng(131).choice(options, table.height).tolist()
    return table.with_columns(stop_hit=pl.Series(given, dtype=pl.Boolean)).drop_nulls("stop_hit")


def cases(table):
    blocks = (block.strip().partition("\n") for block in table.split("\n\n"))
    return {name: text for name, _, text in blocks}


def chart(text):
    """[(minute, open, high, low, close)], with the five minutes of the opening range."""
    items = [x.partition("*") for x in ", ".join(re.findall("^bars (.+)", text, re.M)).split(", ")]
    signs = enumerate(prices for prices, _, times in items for _ in range(int(times or 1)))
    after = [(k, *([float(x) for x in sign.split()] * 4)[:4]) for k, sign in signs if sign != "-"]
    return [(k - 5, *[98 + 0.4 * k, 98.4 + 0.4 * k] * 2) for k in range(5)] + after


@cache
def trades(table, build, answer):
    """All cases of a table in one run: {(case, side, leg): the trade as the table writes it}."""
    candidates, bars, who, got = [], [], {}, {}
    for name, text in cases(table).items():
        rule = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", text)}
        for side in (1, -1, 0):
            symbol = f"S{len(who)}"
            who[symbol] = name, side
            candidates.append(
                {"date": DATE, "symbol": symbol, "rank": 1, "side": side}
                | {"cell": "P_published" if "published" in rule else "large"}
                | {"range_start": START - 5, "range_high": 100.0, "range_low": 98.0}
                | {"session_end": START + rule.get("end", 60), "stop_dist": rule.get("stop", 1.0)}
                | {"no_short_from": START + rule["ban"] if "ban" in rule else None}
            )
            for minute, *ohlc in chart(text):
                if side == -1:
                    ohlc = [198 - ohlc[k] for k in (0, 2, 1, 3)]
                bars.append((symbol, DATE, START + minute, *(round(x, 2) for x in ohlc)))
    schema = ["symbol", "date", "minute", "open", "high", "low", "close"]
    bars = pl.DataFrame(bars, schema, orient="row")
    candidates = pl.DataFrame(candidates, infer_schema_length=None)
    for t in build(candidates, bars, answers(candidates, [answer])).iter_rows(named=True):
        name, side = who[t["symbol"]]
        prices = (float(t[k] or 0) for k in ("entry_price", "exit_price", "bar_best", "bar_worst"))
        a, b, best, worst = (f"{198 - x if side == -1 else x:.6g}" for x in prices)
        leg = t["leg"] + (f" {t['hold']}" if t["hold"] else "")
        way = f"{t['entry_min'] - START} {a} > {t['exit_min'] - START} {b} {t['exit_reason']}"
        got[name, side, leg] = f"{way} {t['gross_r']:+.2f}"
        if leg == "first":
            got[name, side, "sharp"], got[name, side, "gap"] = f"{t['sharp']}", f"{t.get('gap')}"
            got[name, side, "bar"] = f"{best} {worst}"
    return got


def compare(table, name, build):
    """What a case says and what the build gives, both as {(condition, leg, side): trade}."""
    says, gives = {}, {}
    line = "^(hit |missed |long |short |)(.+): (.+)"
    for only, leg, trade in re.findall(line, cases(table)[name], re.M):
        got = trades(table, build, {"hit ": True, "missed ": False}.get(only))
        for side in {"long ": [1, 0], "short ": [-1, 0]}.get(only, [1, -1, 0]):
            says[only, leg, side] = trade if side else "none"
            gives[only, leg, side] = got.get((name, side, leg), "none")
    return says, gives
