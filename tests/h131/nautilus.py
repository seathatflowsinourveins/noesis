"""H131, study 1, on NautilusTrader: every first trade and every follow-up on its own.

The input tables and the columns of a trade are those of trades.sql. Every order is a "ticket" with
its own copy of the instrument. Its bars start in the minute in which the order goes live, so the
first price it meets is an open. The entry is a native stop order. The protective stop is linked to
it and goes live inside the engine at the moment of the fill, so it can fire in the entry bar.
"""

import io
from collections import defaultdict
from decimal import Decimal
from types import SimpleNamespace

import polars as pl
import polars.selectors as cs
from nautilus_trader import model as nm
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig, LogLevel
from nautilus_trader.config import PortfolioConfig, RiskEngineConfig
from nautilus_trader.core import UUID4
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.persistence import BarDataWrangler
from nautilus_trader.trading import Strategy, StrategyConfig

from tier0_sota.research import _validate_strict_fit_cutoff

MIN, PREC = 60_000_000_000, 6  # nanoseconds in a minute, decimals of a price
USD, VENUE, LAST = nm.Currency.from_str("USD"), nm.Venue("XNAS"), nm.TriggerType.LAST_PRICE
SIDE = {1: nm.OrderSide.BUY, -1: nm.OrderSide.SELL}
CONFIG = StrategyConfig(strategy_id=nm.StrategyId("H131-1"))
KEY, DAY, OHLC = ["date", "symbol", "cell"], ["symbol", "date"], ["open", "high", "low", "close"]
c = pl.col


def price(x):
    return nm.Price(x, PREC)


def loud(call):
    """The engine swallows Python errors in callbacks. Keep them, so that run() can fail."""

    def wrapped(self, *args):
        try:
            return call(self, *args)
        except Exception as error:
            self.bad.append(f"{call.__name__}: {error!r}")
            raise

    return wrapped


class Desk(Strategy):
    """Sends each order when it goes live, keeps the stop at its distance, closes on time."""

    def __new__(cls, *_):
        return super().__new__(cls, CONFIG)

    def __init__(self, book, bad):
        super().__init__(CONFIG)
        self.book, self.bad = book, bad
        self.go, self.end = defaultdict(list), defaultdict(list)
        for t in book.values():
            self.go[t.go].append(t)
            self.end[t.end].append(t)
        self.minutes = sorted(self.go | self.end)

    def on_start(self):
        for minute in self.minutes:
            self.clock.set_time_alert_ns(f"{minute}", minute * MIN, self.on_minute)

    @loud
    def on_minute(self, _):  # an alert comes after all bars that end at the same moment
        minute = self.clock.timestamp_ns() // MIN
        for t in self.end.get(minute, ()):
            self.close(t, "session end")
        for t in self.go.get(minute, ()):
            if shares := self.shares(t):
                self.enter(t, shares)

    def shares(self, t):
        return 1

    def enter(self, t, shares):
        new, now, size = self.order_factory, self.clock.timestamp_ns(), nm.Quantity.from_int(shares)
        t.entry_id, t.stop_id = new.generate_client_order_id(), new.generate_client_order_id()
        both, lasts = {"order_list_id": new.generate_order_list_id()}, nm.TimeInForce

        def stop_order(name, side, level, until, **links):
            own = (t.iid, name, SIDE[side], size, price(level), LAST, until, False, False)
            links |= both
            return nm.StopMarketOrder(new.trader_id, new.strategy_id, *own, UUID4(), now, **links)

        links = {"contingency_type": nm.ContingencyType.OTO, "linked_order_ids": [t.stop_id]}
        links |= {"expire_time": t.until * MIN + 1}  # 1 ns later, or it would miss the last bar
        entry = stop_order(t.entry_id, t.side, t.level, lasts.GTD, **links)
        level = max(t.level - t.side * t.stop_dist, 1e-6)
        stop = stop_order(t.stop_id, -t.side, level, lasts.GTC, parent_order_id=t.entry_id)
        self.submit_order_list([entry, stop])

    @loud
    def on_order_filled(self, event):
        t, at = self.book[event.instrument_id], event.last_px
        if event.client_order_id != t.entry_id:
            return
        if at != price(t.level):  # filled after a jump: the stop distance counts from the fill
            self.modify_order(t.stop_id, trigger_price=price(float(at) - t.side * t.stop_dist))
        if t.hold:
            name, due = f"exit {t.iid}", (event.ts_event - 1) // MIN + t.hold
            self.clock.set_time_alert_ns(name, due * MIN, lambda _: self.close_at_next_open(t))

    @loud
    def close_at_next_open(self, t):  # the next bar handed over is the next traded minute's open
        self.subscribe_bars(nm.BarType.from_str(f"{t.iid}-1-MINUTE-LAST-EXTERNAL"))

    @loud
    def on_bar(self, bar):
        self.unsubscribe_bars(bar.bar_type)
        self.close(self.book[bar.bar_type.instrument_id], "time")

    def close(self, t, why):
        self.cancel_all_orders(t.iid)
        if self.cache.positions_open(instrument_id=t.iid):
            t.why = why
            self.close_all_positions(t.iid)

    def on_order_rejected(self, event):
        self.bad.append(f"{type(event).__name__}: {event.reason}")

    on_order_denied = on_order_modify_rejected = on_order_modify_denied = on_order_rejected


def feed(tickets, bars):
    """Engine bars per ticket: each minute's open as a bar with one price, then the minute bar."""
    x = bars.join(tickets.select("tid", "side", "day", "go", "end", "stop_hit", *DAY), on=DAY)
    x = x.with_columns(t=c("day") + c("minute")).filter(c("t") >= c("go"), c("t") < c("end"))
    done, opens = (c("t") + 1) * MIN, [c("open").alias(k) for k in OHLC]
    # The engine takes the extreme nearer to the open first, on a tie the low. A settled ticket gets
    # its bars in two parts: from the open to one extreme, then to the other one and the close.
    free, settled = x.filter(c("stop_hit").is_null()), x.filter(c("stop_hit").is_not_null())
    turn = pl.when((c("side") == 1) == c("stop_hit")).then("high").otherwise("low")
    high, low = pl.max_horizontal("open", turn), pl.min_horizontal("open", turn)
    parts = [
        x.select("tid", *opens, ts=c("t") * MIN + 1000, n=0),
        free.select("tid", *OHLC, ts=done, n=1),
        settled.select("tid", "open", high=high, low=low, close=turn, ts=done, n=1),
        settled.select("tid", turn.alias("open"), "high", "low", "close", ts=done, n=2),
    ]
    number, ts = pl.Decimal(38, 16), c("ts").cast(pl.UInt64)
    x = pl.concat(parts).sort("tid", "ts", "n").with_columns(c(OHLC).cast(number).round(PREC))
    volume = pl.lit(4_000_000_000).cast(number)  # the engine fills a quarter of it at each price
    x = x.select("tid", *OHLC, volume=volume, ts_event=ts, ts_init=ts)
    return {tid: part.drop("tid") for (tid,), part in x.group_by("tid", maintain_order=True)}


def run(orders, bars, desk=Desk, fees=None, cash=10**12):
    """One row per order that became a trade, and the desk that traded them."""
    day, short = c("date").dt.epoch("d").cast(pl.Int64) * 1440, c("side") == -1
    until = pl.min_horizontal("until", "session_end", pl.when(short).then("no_short_from"))
    orders = orders.filter(until > c("go")).with_row_index("tid")
    # "at the next open" is a stop order that any price triggers
    level = c("level").fill_null(pl.when(short).then(1e6).otherwise(1e-6))
    tickets = orders.with_columns(day=day, go=day + c("go"), until=day + until, level=level)
    tickets = tickets.with_columns(end=day + c("session_end"))
    config = BacktestEngineConfig(
        logging=LoggerConfig(stdout_level=LogLevel.OFF, bypass_logging=True),
        run_analysis=False,
        risk_engine=RiskEngineConfig(bypass=True),  # its default refuses 100 orders in a second
        portfolio=PortfolioConfig(equity_curve=False),
    )
    engine, book, bad, out = BacktestEngine(config), {}, [], []
    for row in tickets.iter_rows(named=True):
        iid = nm.InstrumentId.from_str(f"{row['symbol']}-{row['tid']}.{VENUE}")
        book[iid] = SimpleNamespace(**row, iid=iid, why="stop")
    engine.add_venue(
        *(VENUE, nm.OmsType.NETTING, nm.AccountType.MARGIN, [nm.Money(cash, USD)], USD),
        fee_model=fees(book, bad) if fees else MakerTakerFeeModel(Decimal(0), Decimal(0)),
        bar_adaptive_high_low_ordering=True,
    )
    data, desk = feed(tickets, bars), desk(book, bad)
    for iid, t in book.items():
        engine.add_instrument(nm.Equity(iid, iid.symbol, USD, PREC, price(10**-PREC), 0, 0))
        if t.tid in data:
            data[t.tid].write_ipc_stream(raw := io.BytesIO())
            t.last = data[t.tid]["ts_event"][-1] // MIN - 1  # start of the session's last bar
            wrangler = BarDataWrangler(f"{iid}-1-MINUTE-LAST-EXTERNAL", PREC, 0)
            engine.add_data(wrangler.process_record_batch_bytes(raw.getvalue()))
    if book:
        engine.add_strategy(desk)
        engine.run(start=desk.minutes[0] * MIN, end=desk.minutes[-1] * MIN)
    if left := bad + engine.cache.positions_open():
        raise RuntimeError(f"engine errors or open positions: {left[:3]}")
    for p in engine.cache.positions_closed():
        t = book[p.instrument_id]
        came, went = (p.ts_opened - 1) // MIN, (p.ts_closed - 1) // MIN
        went = t.last if t.why == "session end" else went
        prices = [round(float(x), PREC) for x in (p.avg_px_open, p.avg_px_close)]
        size, usd = int(float(p.peak_qty)), float(p.realized_pnl)
        out.append((t.tid, came - t.day, went - t.day, *prices, t.why, size, usd))
    engine.dispose()
    whole, real = pl.Int64, pl.Float64
    schema = {"tid": pl.UInt32, "entry_min": whole, "exit_min": whole, "entry_price": real}
    more = {"exit_price": real, "exit_reason": pl.String, "shares": whole, "usd": real}
    done = pl.DataFrame(out, schema | more, orient="row")
    gross = c("side") * (c("exit_price") - c("entry_price")) / c("stop_dist")
    return orders.join(done, on="tid").drop("tid").with_columns(gross_r=gross), desk


def study1(candidates, bars, settled):
    """Every first trade and, after a stop-out, four follow-ups with two exits, each on its own.

    settled: from the recorded trades, whether the entry minute hit the stop after the entry. The
    published rule, cell P_published, has no follow-ups.
    """
    _validate_strict_fit_cutoff(f"{candidates['date'].max()}")  # 2 to 15 October 2026 are sealed
    candidates = candidates.cast({cs.integer(): pl.Int64, cs.decimal(): pl.Float64})
    distance = c("stop_dist").round(PREC, mode="half_away_from_zero")  # as DuckDB rounds
    trigger = pl.when(c("side") == 1).then("range_high").otherwise("range_low")
    first = candidates.filter(c("side") != 0).with_columns(leg=pl.lit("first"), stop_dist=distance)
    none, start = pl.lit(None, pl.Int64), c("range_start") + 5
    first = first.with_columns(level=trigger, hold=none, go=start, until="session_end")
    answers = {"on": [*KEY, "leg"], "how": "left", "validate": "m:1"}
    first, _ = run(first.join(settled, **answers), bars)
    first = first.join(last_minutes(first, bars), on=KEY)
    first = first.with_columns(sharp=c("sharp") & (c("exit_reason") == "stop"))
    stops = first.filter(c("exit_reason") == "stop", c("cell") != "P_published")
    stops = stops.with_columns(go=c("exit_min") + 1)
    legs = [  # leg, side against the first trade, level to wait for
        ("re-enter at once", 1, pl.lit(None, pl.Float64)),
        ("re-enter on reclaim", 1, c("bar_best")),
        ("reverse at once", -1, pl.lit(None, pl.Float64)),
        ("reverse on break", -1, c("bar_worst")),
    ]
    orders = []
    for leg, turn, level in legs:
        until = c("session_end") if leg.endswith("at once") else c("go") + 30
        order = stops.with_columns(leg=pl.lit(leg), side=c("side") * turn, level=level, until=until)
        order = order.select(*candidates.columns, "sharp", "leg", "level", "go", "until")
        orders += [order.with_columns(hold=pl.lit(hold, pl.Int64)) for hold in (15, None)]
    after, _ = run(pl.concat(orders).join(settled, **answers), bars)
    trades = pl.concat([first, after], how="diagonal")
    return with_gaps(trades.drop("go", "until", "level", "shares", "usd"), bars)


def last_minutes(first, bars):
    """Both ends of each trade's last minute, and whether the price was still at the entry price or
    better in the two minutes before it, at its open, or at the last close before it (sharp)."""
    x = bars.join(first.select(*KEY, "side", "entry_min", "entry_price", "exit_min"), on=DAY)
    now, came, went = c("minute"), c("entry_min"), c("exit_min")
    x = x.filter(now.is_between(came, went)).sort("minute")
    best, worst = (pl.when(c("side") == s).then("high").otherwise("low") for s in (1, -1))
    held = [c("side") * (at - c("entry_price")) > -1e-7 for at in (best, c("open"), c("close"))]
    two_before, at_open, last_close = (
        held[0].filter(now.is_between(went - 2, went - 1)).any(),  # true for the entry minute
        held[1].filter(now == went).any(),
        held[2].filter(now < went).last(),
    )
    sharp = (came == went).first() | two_before | at_open | last_close
    return x.group_by(KEY).agg(sharp=sharp, bar_best=best.last(), bar_worst=worst.last())


def with_gaps(trades, bars):
    """Adds "gap": four or more minutes in a row without a trade between entry and exit."""
    gaps = (c("minute").diff().fill_null(0) > 4).cum_sum().over(DAY)
    gaps = bars.sort("minute").select(*DAY, c("minute").cast(pl.Int64), gaps=gaps)
    for end in ("entry_min", "exit_min"):
        so_far = gaps.rename({"minute": end, "gaps": f"gaps_{end}"})
        trades = trades.join(so_far, on=[*DAY, end], how="left", validate="m:1")
    flag = c("gaps_exit_min") > c("gaps_entry_min")
    return trades.with_columns(gap=flag).drop("gaps_entry_min", "gaps_exit_min")
