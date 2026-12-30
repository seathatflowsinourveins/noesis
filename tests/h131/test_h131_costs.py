"""H131: the cost of every order type against figures worked out by hand."""

import polars as pl
import pytest

from h131.costs import with_costs

COSTS = {"opening stop": 1.0, "protective stop": 2.0, "15-minute exit": 4.0}
COSTS |= {"session-end exit": 8.0, "re-enter sharp stop-out": 16.0, "re-enter other stop-out": 32.0}
COSTS |= {"reverse sharp stop-out": 64.0, "reverse other stop-out": 0.5}
LEGS = ["first", "re-enter at once", "re-enter on reclaim", "reverse at once", "reverse on break"]


def costs(*cells, few=()):
    """The table of costs. few: types with one measured order too few."""
    rows = [(cell, kind, bps, 100 - (kind in few)) for cell in cells for kind, bps in COSTS.items()]
    return pl.DataFrame(rows, ["cell", "type", "bps", "n"], orient="row")


@pytest.mark.parametrize(
    ("leg", "side", "sharp", "why", "expected"),
    [  # In and out at 100 with a stop 2.50 away. Fees are 0.0164 USD a share, a basis point 0.01.
        ("first", 1, False, "stop", 0.01856),  # (1 + 2) x 0.01 + 0.0164 = 0.0464, by 2.50
        ("first", -1, True, "session end", 0.04256),  # 1 + 8
        ("re-enter at once", 1, True, "time", 0.08656),  # 16 + 4
        ("re-enter at once", -1, False, "stop", 0.14256),  # 32 + 2
        ("re-enter on reclaim", 1, True, "time", 0.08656),  # 16 + 4
        ("reverse at once", 1, True, "session end", 0.29456),  # 64 + 8
        ("reverse at once", -1, False, "stop", 0.01656),  # 0.5 + 2
        ("reverse on break", 1, True, "stop", 0.27056),  # 64 + 2
        ("reverse on break", 1, False, "stop", 0.01856),  # 1 + 2: the opening stop costs more
    ],
)
def test_cost_of_every_order_type(leg, side, sharp, why, expected):
    trade = {"cell": "large", "leg": leg, "side": side, "sharp": sharp, "exit_reason": why}
    trade |= {"entry_price": 100.0, "exit_price": 100.0, "stop_dist": 2.5, "gross_r": 0.5}
    for times in (1, 2):
        net = with_costs(pl.DataFrame([trade]), costs("large"), times)["net_r"].item()
        assert net == pytest.approx(0.5 - times * expected)


def test_fees_follow_the_price_and_the_sale_pays_more():
    # Long: buy at 100 for 0.01 + 0.0067, sell at 200 for 0.0456 + 0.0069. Together 0.0692 USD.
    # Short: sell at 100 for 0.0128 + 0.0069, buy at 200 for 0.04 + 0.0067. Together 0.0664 USD.
    trade = {"cell": "large", "leg": "first", "sharp": False, "exit_reason": "stop"}
    more = {"entry_price": 100.0, "exit_price": 200.0, "stop_dist": 1.0}
    trades = [trade | more | {"side": side, "gross_r": 100.0 * side} for side in (1, -1)]
    net = with_costs(pl.DataFrame(trades), costs("large"))["net_r"].to_list()
    assert net == pytest.approx([100 - 0.0692, -100 - 0.0664])


@pytest.mark.parametrize(
    ("few", "known"),
    [
        ("opening stop", ["re-enter at once", "reverse at once"]),
        ("re-enter sharp stop-out", ["first", "reverse at once", "reverse on break"]),
        ("reverse sharp stop-out", ["first", "re-enter at once", "re-enter on reclaim"]),
        ("reverse other stop-out", [*LEGS]),  # these are sharp
        ("protective stop", []),
        ("15-minute exit", [*LEGS]),  # no such exit here
    ],
)
def test_a_cost_needs_100_measured_orders(few, known):
    trades = pl.DataFrame({"leg": LEGS, "cell": "large", "side": 1, "sharp": True})
    trades = trades.with_columns(entry_price=100.0, exit_price=97.5, stop_dist=2.5, gross_r=-1.0)
    trades = trades.with_columns(exit_reason=pl.lit("stop"))
    result = with_costs(trades, costs("large", few=[few]))
    assert result.filter(pl.col("net_r").is_not_null())["leg"].to_list() == known


def test_a_cell_without_costs_is_an_error():
    with pytest.raises(ValueError, match="no costs for {'pre'}"):
        with_costs(pl.DataFrame({"cell": ["large", "pre"]}), costs("large"))
