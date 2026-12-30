"""H131: what a trade costs, from the measured gap of its two orders and the fees."""

import polars as pl

c = pl.col
BROKER = 0.0035 + 0.0030 + 0.0002  # USD per share: broker, exchange, clearing
WAY_OUT = {"stop": "protective stop", "time": "15-minute exit", "session end": "session-end exit"}


def per_share(at, bps, sale):
    """Cost of one share on one side: gap and broker; a sale also pays SEC and FINRA."""
    return at * (bps + 0.28 * sale) * 1e-4 + BROKER + 0.0002 * sale


def with_costs(trades, costs, times=1):
    """Adds the cost gap of the entry and the net result in R. costs: cell, type, bps and n.

    Both stay empty for a trade that needs a cost measured on fewer than 100 orders (n).
    """
    if missing := set(trades["cell"]) - set(costs["cell"]):
        raise ValueError(f"no costs for {missing}")
    known = costs.with_columns(bps=pl.when(c("n") >= 100).then("bps"))
    trades = trades.join(known.pivot("type", index="cell", values="bps"), on="cell", how="left")
    after = pl.coalesce(  # right after a stop-out
        pl.when(c("leg").str.starts_with(turn), sharp).then(f"{turn} {kind} stop-out")
        for turn in ("re-enter", "reverse")
        for kind, sharp in (("sharp", c("sharp")), ("other", ~c("sharp")))
    )
    waits = pl.when(after.is_not_null()).then(pl.max_horizontal(after, "opening stop"))
    entry = pl.when(c("leg").str.ends_with("at once")).then(after)
    entry = entry.when(c("opening stop").is_not_null(), c("leg") != "first").then(waits)
    entry = entry.when(leg="first").then("opening stop")
    way_out = pl.coalesce(pl.when(c("exit_reason") == k).then(v) for k, v in WAY_OUT.items())
    sale = {side: (c("side") == side).cast(pl.Int8) for side in (-1, 1)}
    cost = per_share(c("entry_price"), entry, sale[-1])
    cost += per_share(c("exit_price"), way_out, sale[1])
    return trades.with_columns(entry_bps=entry, net_r=c("gross_r") - times * cost / c("stop_dist"))
