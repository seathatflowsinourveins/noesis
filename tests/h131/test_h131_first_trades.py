"""H131: first trades worked out by hand. The notation is that of cases.py."""

import pytest

from h131.cases import BUILDS, cases, compare

TABLE = """
a touch fills and a touch stops
bars 99.5 100 99.4 99.6, 99.6 99.7 99 99.2
first: 0 100 > 1 99 stop -1.00

one cent short of the trigger
bars 99.5 99.99 99.4 99.6, 99.6*3
first: none

jump over the trigger: the stop counts from the fill, already in the rest of that bar
bars 100.5 102 99.5 100.3, 100.3
first: 0 100.5 > 0 99.5 stop -1.00
missed first: 0 100.5 > 0 99.5 stop -1.00

jump over the stop
bars 99.5 100 99.4 100, 98.2 98.5 98 98.4
first: 0 100 > 1 98.2 stop -1.80

R counts in stop distances
set stop=2
bars 99.5 100 99.4 100, 98.5
first: 0 100 > 1 98.5 session end -0.75

in and out in one bar, as the high is nearer to the open
bars 99.6 100 99 99.5, 99.5
first: 0 100 > 0 99 stop -1.00
sharp: True
missed first: 0 100 > 1 99.5 session end -0.50
hit first: 0 100 > 0 99 stop -1.00

the low is nearer to the open and over before the entry
bars 99.4 100 99 99.5, 99.6*2
first: 0 100 > 2 99.6 session end -0.40
missed first: 0 100 > 2 99.6 session end -0.40
hit first: 0 100 > 0 99 stop -1.00

the low is over, but the close is beyond the stop
bars 99.4 100 98.9 98.95, 98.95
first: 0 100 > 0 99 stop -1.00

both equally far from the open, so the low came first
bars 99.5 100 99 99.5, 99.6*2
long first: 0 100 > 2 99.6 session end -0.40
short first: 0 100 > 0 99 stop -1.00
hit first: 0 100 > 0 99 stop -1.00
missed first: 0 100 > 2 99.6 session end -0.40

in at the open, so the whole bar counts
bars 100 101.5 99 99.8, 99.8
first: 0 100 > 0 99 stop -1.00

a halt before the entry
bars 99.5*2, -*3, 100.4 100.5 100.2 100.3
first: 5 100.4 > 5 100.3 session end -0.10

a halt before the stop
bars 99.5 100 99.4 100, -*4, 98 98.3 97.9 98.1
first: 0 100 > 5 98 stop -2.00

the last trade long before the session ends
bars 99.5 100 99.4 100, 100.2
first: 0 100 > 1 100.2 session end +0.20

an early close, later bars do not count
set end=2
bars 99.5 100 99.4 100, 100.1, 90*3
first: 0 100 > 1 100.1 session end +0.10

an order dies with the session
set end=2
bars 99.5*2, 101*3
first: none

no new short from the minute of the entry on
set ban=1
bars 99.5, 99.5 100 99.4 100, 100.1
long first: 1 100 > 2 100.1 session end +0.10
short first: none

no new short later, an open one stays
set ban=2
bars 99.5, 99.5 100 99.4 100, 100.1
first: 1 100 > 2 100.1 session end +0.10

sharp: stopped out in the second minute after the entry minute
bars 99.5 100 99.4 100, 99.9 99.9 99.5 99.6, 99.6 99.6 99 99.1
first: 0 100 > 2 99 stop -1.00
sharp: True

not sharp: one minute later, and always below the entry price in between
bars 99.5 100 99.4 100, 99.9 99.9 99.5 99.6, 99.6, 99.6 99.6 99 99.1
first: 0 100 > 3 99 stop -1.00
sharp: False
bar: 99.6 99

sharp: back at the entry price two minutes before the stop-out minute
bars 99.5 100 99.4 100, 99.9*3, 99.9 100 99.8 99.8, 99.8, 99.8 99.8 99 99.1
first: 0 100 > 6 99 stop -1.00
sharp: True

not sharp: back at the entry price three minutes before
bars 99.5 100 99.4 100, 99.9*3, 99.9 100 99.8 99.8, 99.8*2, 99.8 99.8 99 99.1
first: 0 100 > 7 99 stop -1.00
sharp: False

sharp: the stop-out minute opens at the entry price
bars 99.5 100 99.4 100, 99.9*4, 100 100 99 99.1
first: 0 100 > 5 99 stop -1.00
sharp: True

not sharp: later prices of the stop-out minute do not count
bars 99.5 100 99.4 100, 99.9*4, 99.9 100.2 98.9 99
first: 0 100 > 5 99 stop -1.00
sharp: False
bar: 100.2 98.9

sharp: the last close before missing minutes was at the entry price
bars 99.5 100 99.4 100, 99.9*3, 99.9 100.1 99.9 100, -*5, 98.5 98.6 98.4 98.5
first: 0 100 > 10 98.5 stop -1.50
sharp: True

not sharp: the last close was a cent lower
bars 99.5 100 99.4 100, 99.9*3, 99.9 100.1 99.9 99.99, -*5, 98.5 98.6 98.4 98.5
sharp: False

not sharp: back at the trigger price, but not at the fill
bars 100.5 100.6 100.4 100.4, 100.2*3, 100.2 100.2 99.5 99.6
first: 0 100.5 > 4 99.5 stop -1.00
sharp: False

not sharp: no stop-out
bars 99.5 100 99.4 100, 100 101.5 99.5 101
first: 0 100 > 1 101 session end +1.00
sharp: False
"""


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("name", cases(TABLE))
def test_worked_out_by_hand(name, build):
    says, gives = compare(TABLE, name, build)
    assert gives == says
