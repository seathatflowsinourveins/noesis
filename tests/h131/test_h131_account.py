"""H131, study 2: one account a day against results worked out by hand.

Every name waits at 100 with its stop 2.50 away, so a full trade is 200 shares and a stop-out costs
500 USD, 0.5% of the account. The table runs without costs. Minute 0 is 09:35.
"""

import datetime as dt
import re

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from h131.account import period, study2
from h131.cases import DATE, START, answers, cases
from h131.costs import with_costs
from h131.nautilus import study1
from h131.test_h131_costs import costs
from h131.test_h131_two_builds import invented
from tier0_sota.discovery import PreWallViolationError

# One sign a minute. "E" breaks out: in at 100. "S" and "s" fall to the stop at 97.50, "S" from the
# entry price, "V" does both. "-" is a minute without a trade, all others are bars with one price.
BARS = {"E": [99, 100, 99, 100], "S": [100, 100, 97.5, 97.5], "s": [99, 99, 97.5, 97.5]}
FLAT = {".": 99, "=": 100, "+": 100.0001, "u": 101, "d": 98, "a": 99.5001, "b": 99.55, "X": 92.5}
BARS |= {sign: [price] * 4 for sign, price in FLAT.items()} | {"V": [99.6, 100, 97.5, 99]}
# The number in a name is its rank. Trades: name, shares, minutes of entry and exit; "+" marks the
# follow-up "re-enter at once". "lines": minutes from which -0.5%, -1.0%, -1.5% and -2.5% count.
TABLE = """
three are open: the fourth is skipped for good; a place counts as free from the next minute on
A1 E====
B2 E====
C3 ES
D4 .E===
E5 ..E==
A N trades: A1 200 0-4, B2 200 0-4, C3 200 0-1, E5 200 2-4
A N day: usd -500.00, low -500.00, skipped 1, lines 2

in the same minute the better rank goes first
A4 E=
B3 E=
C2 E=
D1 E=
A N trades: B3 200 0-1, C2 200 0-1, D1 200 0-1
A N day: usd 0.00, low 0.00, skipped 1, lines

whole shares only; the lowest point of the day can lie above its result or below
A1 Ed=
B2 u==
A N trades: A1 200 0-2, B2 198 0-2
A N day: usd -198.00, low -598.00, skipped 0, lines 2

-1.50% counts when it is hit exactly
A1 ES
B2 ES
C3 ..ES
D4 ....E=
E5 ..E===
A C C2 trades: A1 200 0-1, B2 200 0-1, C3 200 2-3, E5 200 2-5
A C C2 F day: usd -1500.00, low -1500.00, skipped 0, lines 2 2 4
F trades: A1 200 0-1, B2 200 0-1, C3 200 2-3, E5 200 2-4
N trades: A1 200 0-1, B2 200 0-1, C3 200 2-3, D4 200 4-5, E5 200 2-5

two cents above, it does not
A1 ES
B2 ES
C3 ..ES
D4 ....E=
E5 ..E+++
A F N trades: A1 200 0-1, B2 200 0-1, C3 200 2-3, D4 200 4-5, E5 200 2-5
A F N day: usd -1499.98, low -1499.98, skipped 0, lines 2 2

open losses count, and the stop holds for the day after they are gone
A1 ES
B2 ..Ed=u
C3 ..Ed=u
D4 .....E=
F6 ES
A trades: A1 200 0-1, B2 200 2-5, C3 200 2-5, F6 200 0-1
A N day: usd -600.00, low -1800.00, skipped 0, lines 2 2 4
F trades: A1 200 0-1, B2 200 2-4, C3 200 2-4, F6 200 0-1
F day: usd -1000.00, low -1800.00, skipped 0, lines 2 2 4
N trades: A1 200 0-1, B2 200 2-5, C3 200 2-5, D4 200 5-6, F6 200 0-1

F closes at the next open, a halted stock when it trades again
A1 ES
B2 ES
C3 ..ES
E5 ..E=u=
G7 ..E---u=
A trades: A1 200 0-1, B2 200 0-1, C3 200 2-3, E5 200 2-5, G7 200 2-7
A day: usd -1500.00, low -1500.00, skipped 0, lines 2 2 4
F trades: A1 200 0-1, B2 200 0-1, C3 200 2-3, E5 200 2-4, G7 200 2-6
F day: usd -1100.00, low -1500.00, skipped 0, lines 2 2 4

B: half and ten names from -0.50%, a quarter and three from -1.00%, nothing from -1.50%
A1 ES
B2 ......ES
C3 ....EX
D4 ..ES
E4 ....E=
J10 ..ES
K11 ..E=
Z1 ........E=
B trades: A1 200 0-1, B2 50 6-7, C3 50 4-5, D4 100 2-3, J10 100 2-3
B day: usd -1500.00, low -1500.00, skipped 0, lines 2 4 8
A trades: A1 200 0-1, D4 200 2-3, J10 200 2-3, K11 200 2-3
A day: usd -1500.00, low -1500.00, skipped 0, lines 2 4 4

B: no step is undone
A1 ES
B2 ..Eu
C3 ....E=
B trades: A1 200 0-1, B2 100 2-3, C3 100 4-5
B day: usd -400.00, low -500.00, skipped 0, lines 2

C trades the follow-ups, also of a name that found no room
A1 .ES===
B2 E=====
C3 E=====
E5 ESS
A F N B trades: B2 200 0-5, C3 200 0-5, E5 200 0-1
A F N B day: usd -500.00, low -500.00, skipped 1, lines 2
C C2 trades: A1+ 200 3-5, B2 200 0-5, C3 200 0-5, E5 200 0-1, E5+ 200 2-2
C C2 day: usd -1000.00, low -1000.00, skipped 1, lines 2 3

C2 goes on with follow-ups after -1.50%; from -2.50% it opens nothing and closes nothing
A1 ES=S
B2 ES=S
C3 ES====
D4 ..ES=
C trades: A1 200 0-1, B2 200 0-1, C3 200 0-1
C day: usd -1500.00, low -1500.00, skipped 0, lines 2 2 2
C2 trades: A1 200 0-1, A1+ 200 2-3, B2 200 0-1, B2+ 200 2-3, C3 200 0-1, C3+ 200 2-5
C2 day: usd -2500.00, low -2500.00, skipped 0, lines 2 2 2 4

C2 is still open at -2.00%
A1 EX=S
D4 ..ES=
C2 trades: A1 200 0-1, A1+ 200 2-3, D4+ 200 4-4
C2 day: usd -2000.00, low -2000.00, skipped 0, lines 2 2 2
"""
CASES = cases(TABLE)
AGAIN = {"large": ("re-enter at once", None, False)}


def rows(names, answer=None):
    """Study 1 after costs, and its bars, for {"cell name": one sign a minute}."""
    candidates, bars = [], []
    for cell_and_name, chart in names.items():
        *cell, name = cell_and_name.split()
        candidates.append(
            {"date": DATE, "symbol": name, "cell": "".join(cell) or "large", "side": 1}
            | {"rank": int(name[1:]), "range_start": START - 5, "session_end": START + 60}
            | {"range_high": 100.0, "range_low": 98.0, "stop_dist": 2.5, "no_short_from": None}
        )
        minutes = [(k, BARS[sign]) for k, sign in enumerate(chart) if sign != "-"]
        minutes += [(k - 5, [98, 100, 98, 100]) for k in range(5)]
        bars += [(name, DATE, START + k, *map(float, prices)) for k, prices in minutes]
    schema = ["symbol", "date", "minute", "open", "high", "low", "close"]
    bars = pl.DataFrame(bars, schema, orient="row")
    candidates = pl.DataFrame(candidates)
    trades = study1(candidates, bars, answers(candidates, [answer]))
    return with_costs(trades, costs(*trades["cell"].unique())), bars


def told(done):
    """The trades as the table writes them."""
    return ", ".join(
        f"{t['symbol']}{'+' * (t['leg'] != 'first')} {t['shares']} "
        f"{t['entry_min'] - START}-{t['exit_min'] - START}"
        for t in done.sort("symbol", "entry_min").iter_rows(named=True)
    )


@pytest.mark.parametrize("name", CASES)
def test_worked_out_by_hand(name):
    trades, bars = rows(dict(re.findall("^([A-Z][0-9]+) ([^ ]+)$", CASES[name], re.M)))
    for arms, what, expected in re.findall("^([ABCFN2 ]+) (trades|day): (.+)$", CASES[name], re.M):
        for arm in arms.split():
            done, day = study2(DATE, trades, bars, arm, 0, AGAIN)
            assert day["r"] == pytest.approx(day["usd"] / 500, abs=0.01)  # half a trade counts half
            lines = [day[f"line {x}%"] for x in (0.5, 1.0, 1.5, 2.5)]
            lines = "".join(f" {x - START}" for x in lines if x)
            result = f"usd {day['usd']:.2f}, low {day['low']:.2f}, skipped {day['skipped']}"
            got = told(done) if what == "trades" else f"{result}, lines{lines}"
            assert got == expected, (arm, what)


def test_only_the_confirmed_follow_up_is_traded():
    trades, bars = rows({"A1": "ES==", "B2": "E...s=="})  # A1 falls at once, B2 slowly
    for confirmed, expected in [
        (None, "A1 200 0-1, B2 200 0-4"),
        ({"pre": ("re-enter at once", None, False)}, "A1 200 0-1, B2 200 0-4"),
        ({"large": ("re-enter at once", None, True)}, "A1 200 0-1, A1+ 200 2-3, B2 200 0-4"),
        (AGAIN, "A1 200 0-1, A1+ 200 2-3, B2 200 0-4, B2+ 200 5-6"),
    ]:
        assert told(study2(DATE, trades, bars, "C", 0, confirmed)[0]) == expected


def test_cells_share_one_account_with_their_own_size():
    # 99 USD do not buy a share at 100, so D0 takes no place. Q2 is the fourth.
    trades, bars = rows({"pre Q2": "E=", "pre P1": "ES", "tiny D0": "E=", "B2": "E=", "A1": "E="})
    done, day = study2(DATE, trades, bars, "A", 0, usd={"pre": 12_000, "tiny": 99})
    assert told(done) == "A1 200 0-1, B2 200 0-1, P1 120 0-1"
    assert (day["usd"], day["r"], day["skipped"]) == pytest.approx((-300, -1, 1))


def test_costs_in_usd():
    # In at 100, out at 97.50. A share: 100 x 1 bp + 0.0067 = 0.0167 to buy, 97.50 x 2.28 bp
    # + 0.0069 = 0.02913 to sell. Together 0.04583, for 200 shares 9.166 USD.
    # Out at 100 as the session ends: 100 x 8.28 bp + 0.0069 = 0.0897, together 21.28 USD.
    for chart, gross, cost in (("ES", -500, 9.166), ("E=", 0, 21.28)):
        trades, bars = rows({"A1": chart})
        for times in (1, 2):
            day = study2(DATE, trades, bars, "A", times)[1]
            assert (day["usd"], day["low"]) == pytest.approx((gross - times * cost,) * 2, abs=0.01)


def test_how_arm_f_leaves():
    # -1000 and three open trades at 98: below -1.50% as minute 4 begins. B2 opens beyond its stop
    # (0.04469 USD a share), C3 never trades again (0.104744), D4 is closed at its open (0.066828).
    trades, bars = rows({"A1": "ES", "B2": "..EdX", "C3": "..Ed", "D4": "..Edu", "E5": "ES"})
    done = study2(DATE, trades, bars, "F")[0].sort("symbol")[1:4]
    assert done["exit_reason"].to_list() == ["stop", "session end", "time"]
    expected = [-3 - 0.04469 / 2.5, -0.8 - 0.104744 / 2.5, 0.4 - 0.066828 / 2.5]
    assert done["net_r"].to_list() == pytest.approx(expected, abs=1e-4)


def test_lines_count_the_costs_paid_so_far():
    # Open loss -400 - 99.98 with "a", -400 - 90 with "b". Two entries have cost 2 x 3.34 USD.
    # Exits would cost about 24 more, too much for "b", but nobody has paid them yet.
    for sign, times, hit in [("a", 0, False), ("a", 1, True), ("b", 1, False), ("b", 2, True)]:
        trades, bars = rows({"A1": "Ed=", "B2": f"E{sign}="})
        day = study2(DATE, trades, bars, "N", times)[1]
        assert day["line 0.5%"] == (START + 2 if hit else None), (sign, times)


def test_answers_from_the_recorded_trades_reach_the_account():
    trades, bars = rows({"A1": "V="}, answer=False)  # the stop was not hit after the entry
    assert told(study2(DATE, trades, bars, "A", 0)[0]) == "A1 200 0-1"


def test_the_account_repeats_the_trades_of_study_1():
    candidates, bars, settled = invented(days=3)
    trades = with_costs(study1(candidates, bars, settled), costs("large"), times=2)
    rule = {"large": ("reverse on break", 15, False)}
    done = pl.concat([study2(day, trades, bars, "C2", 2, rule)[0] for day in set(trades["date"])])
    key = ["date", "symbol", "leg", "hold"]
    columns = [*key, "entry_min", "entry_price", "exit_min", "exit_price", "exit_reason", "net_r"]
    same = trades.join(done, on=key, how="semi", nulls_equal=True).sort(key)
    assert set(done["leg"]) == {"first", "reverse on break"}
    assert_frame_equal(done.sort(key).select(columns), same.select(columns), abs_tol=1e-3)


def test_a_period_has_a_row_for_every_session_and_its_trades():
    # A1 and B2 jump from 100 to 92.50 and lose 1500 USD each, so arm A opens nothing more
    trades, bars = rows({"A1": "EX=", "B2": "EX=", "C3": "..E=", "D4": "..E="})
    later = DATE + dt.timedelta(days=1)
    days, done = period([DATE, later], trades, bars, arms=["A", "N"], times=[0], processes=2)
    result = [(DATE, "A", -3000, 2), (DATE, "N", -3000, 4), (later, "A", 0, 0), (later, "N", 0, 0)]
    assert days.select("date", "arm", "usd", "trades").rows() == result
    kept = "A1 200 0-1, B2 200 0-1"
    assert told(done.filter(arm="A")) == kept
    assert told(done.filter(arm="N")) == f"{kept}, C3 200 2-3, D4 200 2-3"
    with pytest.raises(ValueError, match="no session"):
        period([later], trades, bars)


def test_wrong_input_is_refused():
    trades, bars = rows({"A1": "ES"})
    with pytest.raises(ValueError, match="C3"):
        study2(DATE, trades, bars, "C3")
    with pytest.raises(PreWallViolationError):
        study2(dt.date(2026, 10, 2), trades, bars, "A")
