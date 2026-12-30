"""H131, study 2, on NautilusTrader: one account per day with a budget, costs and a daily rule."""

from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from multiprocessing import get_context

import polars as pl
import polars.selectors as cs
from nautilus_trader import model as nm
from nautilus_trader.execution import FeeModel

from h131.costs import WAY_OUT, per_share
from h131.nautilus import MIN, PREC, USD, VENUE, Desk, c, loud, run
from tier0_sota.research import _validate_strict_fit_cutoff
from tier0_sota.risk import DailyDrawdownBreaker

START = Decimal(100_000)  # USD each morning
LINES = (0.005, 0.010, 0.015, 0.025)  # daily losses that an arm reacts to
ARMS = ("A", "F", "N", "B", "C", "C2")


class Fees(FeeModel):
    """Books the cost of every order as its commission."""

    def __init__(self, book, bad, times):
        self.book, self.bad, self.times = book, bad, times

    @loud
    def get_commission(self, order, shares, at, instrument):
        t = vars(self.book[instrument.id])
        bps = t["entry_bps"] if order.linked_order_ids else t[WAY_OUT[t["why"]]]
        fee = per_share(float(at), bps, order.side == nm.OrderSide.SELL)
        return nm.Money(self.times * float(shares) * fee, USD)


class Account(Desk):
    """A desk with one budget and the daily rule of one arm."""

    def __init__(self, book, bad, arm):
        super().__init__(book, bad)
        if book:
            self.minutes = range(self.minutes[0], self.minutes[-1] + 1)
        self.arm, self.breaker = arm, DailyDrawdownBreaker(start_equity=START)
        self.hit, self.low, self.skipped = {}, START, 0  # hit: the minute from which a line counts

    @loud
    def on_minute(self, event):
        minute, running = self.clock.timestamp_ns() // MIN, self.breaker.allow_entry()
        held = [self.book[p.instrument_id] for p in self.cache.positions_open()]
        equity = self.portfolio.equity(VENUE)[USD].as_decimal()  # open result in, costs paid out
        balance = self.portfolio.account(VENUE).balance_total(USD).as_decimal()
        self.breaker.update(realized_pnl=balance - START, unrealized_pnl=equity - balance)
        self.low = min(self.low, equity)
        for line in LINES:
            if equity <= START * (1 - Decimal(str(line))):
                self.hit.setdefault(line, minute % 1440)
        if self.arm == "F" and running and not self.breaker.allow_entry():
            for t in held:
                self.close_at_next_open(t)
        self.n_open = sum(t.end > minute for t in held)
        super().on_minute(event)

    def shares(self, t):
        """Size of a trade that triggers in this minute; 0 if the arm does not take it."""
        part, names, stopped = 1, 99, self.arm != "N" and not self.breaker.allow_entry()
        if self.arm == "B" and 0.005 in self.hit:
            part, names = (0.25, 3) if 0.010 in self.hit else (0.5, 10)
        if self.arm == "C2" and t.leg != "first":
            stopped = 0.025 in self.hit
        shares = round(part * t.budget * 10**PREC) // round(t.level * 10**PREC)
        if stopped or t.rank > names or not shares:
            return 0
        if self.n_open >= 3:
            self.skipped += 1
            return 0
        self.n_open += 1
        return shares


def study2(date, trades, bars, arm, times=1, confirmed=None, usd=None):
    """One day of one account: every trade again, in its entry minute and at its entry price.

    trades: rows of with_costs(). usd: size of a trade by cell, where it is not 20,000 USD.
    confirmed: the follow-up that C and C2 trade, {cell: (leg, hold, after sharp stop-outs only)}.
    Returns the trades taken and the day. r: result in units of the risk of a full trade.
    """
    _validate_strict_fit_cutoff(f"{date}")
    if arm not in ARMS:
        raise ValueError(arm)
    keep = c("leg") == "first"
    for cell, (leg, hold, sharp) in (confirmed or {}).items() if arm in ("C", "C2") else ():
        rule = (c("cell") == cell) & (c("leg") == leg) & c("hold").eq_missing(hold)
        keep |= rule & (c("sharp") | (not sharp))
    orders = trades.filter(keep, c("date") == date).with_columns(
        go="entry_min",
        until=c("entry_min") + 1,
        level="entry_price",
        budget=c("cell").replace_strict(usd or {}, default=20_000),
    )
    old = ["entry_min", "entry_price", "exit_min", "exit_price", "exit_reason", "gross_r", "net_r"]
    orders = orders.drop(old).sort("go", "rank", "cell", "symbol")
    desk, fees = (lambda *a: Account(*a, arm)), (lambda *a: Fees(*a, times))
    done, desk = run(orders, bars, desk=desk, fees=fees, cash=START)
    done = done.with_columns(net_r=c("usd") / c("shares") / c("stop_dist"))
    total = done["usd"].sum()
    r = (done["usd"] * done["entry_price"] / done["budget"] / done["stop_dist"]).sum()
    day = {"date": date, "arm": arm, "times": times, "usd": total, "r": r, "trades": done.height}
    day |= {"skipped": desk.skipped, "low": min(float(desk.low - START), total)}
    return done, day | {f"line {line:.1%}": desk.hit.get(line) for line in LINES}


def one_session(job):
    date, trades, bars, arms, times, rules = job
    runs = [study2(date, trades, bars, arm, k, **rules) for k in times for arm in arms]
    marks = [{"arm": pl.lit(day["arm"]), "times": pl.lit(day["times"])} for _, day in runs]
    done = [done.with_columns(**mark) for (done, _), mark in zip(runs, marks, strict=True)]
    return [day for _, day in runs], pl.concat(done)


def period(sessions, trades, bars, arms=ARMS, times=(1,), processes=6, **rules):
    """One row per session, arm and cost level, 0 USD if it has no trades; and the trades taken."""
    if set(trades["date"]) - set(sessions):
        raise ValueError("a trade on a day that is no session")
    days = [(table.partition_by("date", as_dict=True), table.clear()) for table in (trades, bars)]
    jobs = [
        (date, *(day.get((date,), none) for day, none in days), arms, times, rules)
        for date in sessions
    ]
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(one_session, jobs, chunksize=4))
    days = pl.DataFrame([row for rows, _ in parts for row in rows], infer_schema_length=None)
    return days.cast({cs.starts_with("line"): pl.Int64}), pl.concat(done for _, done in parts)
