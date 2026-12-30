"""H131: the trades after a stop-out, worked out by hand. The notation is that of cases.py."""

import pytest

from h131.cases import BUILDS, cases, compare

TABLE = """
four follow-ups with two exits each
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2 99.4 99.1 99.3, 99.3*3, 99.3 100.1 99.3 99.9
bars 99.9*10, 99.8*4, 99.7*7, 99.5 99.6 98.8 98.9, 98.9*14, 98.7, 98.7 98.7 98.4 98.5
first: 0 100 > 1 99 stop -1.00
bar: 100.1 98.8
re-enter at once 15: 2 99.2 > 17 99.8 time +0.60
re-enter at once: 2 99.2 > 44 98.5 session end -0.70
re-enter on reclaim 15: 6 100.1 > 21 99.7 time -0.40
re-enter on reclaim: 6 100.1 > 28 99.1 stop -1.00
reverse at once 15: 2 99.2 > 17 99.8 time -0.60
reverse at once: 2 99.2 > 44 98.5 session end +0.70
reverse on break 15: 28 98.8 > 43 98.7 time +0.10
reverse on break: 28 98.8 > 44 98.5 session end +0.30

the next open is already above the best price of the stop-out minute
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 100.5 100.6 100.4 100.5, 100.7
re-enter at once: 2 100.5 > 3 100.7 session end +0.20
re-enter on reclaim: 2 100.5 > 3 100.7 session end +0.20
reverse on break: none

the next open is already below its worst price
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 98.5 98.6 98.4 98.5, 98.3
reverse at once: 2 98.5 > 3 98.3 session end +0.20
reverse on break: 2 98.5 > 3 98.3 session end +0.20
re-enter on reclaim: none

waiting orders in their last minute, 30 minutes after the stop-out
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.3*29, 99.3 100.1 98.8 99.3, 99.3
re-enter on reclaim: 31 100.1 > 32 99.3 session end -0.80
hit re-enter on reclaim: 31 100.1 > 31 99.1 stop -1.00
reverse on break: 31 98.8 > 31 99.8 stop -1.00
missed reverse on break: 31 98.8 > 32 99.3 session end -0.50

one minute later they are gone
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.3*30, 99.3 100.1 98.8 99.3, 99.3
re-enter on reclaim: none
reverse on break: none

a halt does not stop their clock
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, -*31, 100.5 100.6 98.5 100.5
re-enter at once: 33 100.5 > 33 99.5 stop -1.00
re-enter on reclaim: none
reverse on break: none

the 15-minute exit waits for the end of a halt
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2*8, -*13, 99.6 99.7 99.5 99.6, 99.5
re-enter at once 15: 2 99.2 > 23 99.6 time +0.40

a timed exit whose open is beyond the stop is a stop-out
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2*15, 98 98.1 97.9 98
re-enter at once 15: 2 99.2 > 17 98 stop -1.20
reverse at once 15: 2 99.2 > 17 98 time +1.20

a timed exit comes before the rest of its minute
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2*15, 99 99 98 98.1
re-enter at once 15: 2 99.2 > 17 99 time -0.20
re-enter at once: 2 99.2 > 17 98.2 stop -1.00

the session ends as the 15 minutes do
set end=17
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2, 99.3*14, 99.5
re-enter at once 15: 2 99.2 > 16 99.3 session end +0.10

a stop-out in the last minute leaves no time
set end=2
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 98.5*3, 100.5
first: 0 100 > 1 99 stop -1.00
re-enter at once: none
re-enter on reclaim: none
reverse at once: none
reverse on break: none

no short after the stop-out
set ban=2
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2, 99.3 100.1 98.8 99.3, 99.3
first: 0 100 > 1 99 stop -1.00
long re-enter at once: 2 99.2 > 4 99.3 session end +0.10
long reverse at once: none
long reverse on break: none
short re-enter at once: none
short re-enter on reclaim: none
short reverse at once: 2 99.2 > 4 99.3 session end -0.10

the published rule has no follow-ups
set published=1
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.3 100.1 98.8 99.3
first: 0 100 > 1 99 stop -1.00
re-enter at once: none
re-enter on reclaim: none
reverse at once: none
reverse on break: none

a waiting short is cancelled, an open one stays
set ban=3
bars 99.5 100 99.4 100, 100 100.1 98.8 98.9, 99.2, 99.3 100.1 98.8 99.3, 99.3
long reverse at once: 2 99.2 > 4 99.3 session end -0.10
long reverse on break: none
short re-enter at once: 2 99.2 > 4 99.3 session end +0.10
short re-enter on reclaim: none
"""


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("name", cases(TABLE))
def test_worked_out_by_hand(name, build):
    says, gives = compare(TABLE, name, build)
    assert gives == says
