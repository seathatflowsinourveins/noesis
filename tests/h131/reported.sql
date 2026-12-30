-- H131: tables that decide nothing (DuckDB). Runs after trades.sql, on the same input.
CREATE TEMP TABLE first_trade AS FROM first_trades();
CREATE TEMP TABLE follow_up AS FROM follow_ups();
CREATE TEMP TABLE stop_out AS SELECT f.*, c.stop_dist, c.range_start, c.session_end, c.no_short_from
FROM first_trade f JOIN candidates c USING (date, symbol, cell) WHERE exit_reason = 'stop' AND cell <> 'P_published';

-- The move before a stop-out: from the best price of the 60 minutes before its minute, not earlier than the range, to the stop.
CREATE TEMP TABLE move_before AS
SELECT s.date, s.symbol, s.cell, (max(b.best) - s.side * s.entry_price + s.stop_dist) / abs(max(b.best)) AS move
FROM stop_out s LEFT JOIN signed_bars b
ON b.symbol = s.symbol AND b.date = s.date AND b.side = s.side AND b.minute BETWEEN greatest(s.exit_min - 60, s.range_start) AND s.exit_min - 1
GROUP BY s.date, s.symbol, s.cell, s.side, s.entry_price, s.stop_dist;

-- The move after it, to the last close some minutes after the end of its minute, or before the session ends (wait is NULL).
-- Seen from the first trade: positive means that the price came back.
CREATE TEMP TABLE move_after AS
SELECT date, symbol, cell, sharp, wait, side * (price - exit_price) / stop_dist AS move_r, 1e4 * side * (price - exit_price) / exit_price AS move_bps
FROM (SELECT s.*, wait, arg_max(b.close, b.minute) AS price
      FROM stop_out s, (VALUES (1), (5), (15), (30), (NULL)) waits(wait) JOIN bars b
      ON b.symbol = s.symbol AND b.date = s.date AND b.minute >= s.exit_min AND b.minute < s.session_end AND b.minute <= coalesce(s.exit_min + wait, b.minute)
      WHERE wait IS NULL OR s.exit_min + wait < s.session_end GROUP BY ALL);

-- The two at-once follow-ups after random entries: same names and days, a random side, and a minute within 30 minutes of the real entry.
CREATE MACRO dice(what, cell, date, symbol) AS ('0x' || left(md5(concat_ws('|', '131', what, cell, strftime(date, '%Y-%m-%d'), symbol)), 8))::BIGINT;
CREATE TEMP TABLE random_order AS
SELECT f.date, f.symbol, f.cell, 'first' AS leg, if(dice('side', f.cell, f.date, f.symbol) % 2 = 0, 1, -1) AS side, NULL::DOUBLE AS level,
       least(greatest(f.entry_min + dice('minute', f.cell, f.date, f.symbol) % 61 - 30, c.range_start + 5), c.session_end - 1)::INTEGER AS live_from,
       c.session_end AS live_until, NULL::INTEGER AS hold
FROM first_trade f JOIN candidates c USING (date, symbol, cell) WHERE f.cell <> 'P_published';
CREATE TEMP TABLE random_stop_out AS FROM run_and_judge('random_order') WHERE exit_reason = 'stop';
CREATE TEMP TABLE random_follow_order AS
SELECT s.date, s.symbol, s.cell, a.leg, s.side * a.turn AS side, NULL::DOUBLE AS level, s.exit_min + 1 AS live_from, NULL::INTEGER AS live_until, x.hold
FROM random_stop_out s, (VALUES ('re-enter at once', 1), ('reverse at once', -1)) a(leg, turn), (VALUES (15), (NULL)) x(hold);
CREATE TEMP TABLE random_follow_up AS
SELECT r.*, s.sharp, c.stop_dist FROM run_orders('random_follow_order') r JOIN random_stop_out s USING (date, symbol, cell) JOIN candidates c USING (date, symbol, cell);

-- Per follow-up: four or more minutes in a row are missing, the exit at the session end is older than five minutes, or a waiting
-- order made the same trade as the one at once.
CREATE TEMP TABLE flag AS
WITH gaps AS (
    SELECT date, symbol, cell, leg, hold, max(minute - before) > 4 AS long_gap FROM (
        SELECT f.*, b.minute, lag(b.minute) OVER (PARTITION BY f.date, f.symbol, f.cell, f.leg, f.hold ORDER BY b.minute) AS before
        FROM follow_up f JOIN bars b ON b.symbol = f.symbol AND b.date = f.date AND b.minute BETWEEN f.entry_min AND f.exit_min)
    GROUP BY ALL
)
SELECT f.date, f.symbol, f.cell, f.leg, f.hold, coalesce(g.long_gap, false) AS long_gap, f.exit_reason = 'session end' AND s.session_end - 1 - f.exit_min > 5 AS old_price,
       f.leg NOT LIKE '%at once' AND coalesce((o.entry_min, o.entry_price) = (f.entry_min, f.entry_price), false) AS same_as_at_once
FROM follow_up f JOIN stop_out s USING (date, symbol, cell)
JOIN gaps g ON (g.date, g.symbol, g.cell, g.leg) = (f.date, f.symbol, f.cell, f.leg) AND g.hold IS NOT DISTINCT FROM f.hold
LEFT JOIN follow_up o ON (o.date, o.symbol, o.cell, o.side) = (f.date, f.symbol, f.cell, f.side) AND o.hold IS NOT DISTINCT FROM f.hold AND o.leg LIKE '%at once';

-- Follow-ups that never became a trade, and why.
CREATE TEMP TABLE missed AS
SELECT s.date, s.symbol, s.cell, a.leg, s.sharp,
       CASE WHEN next_min IS NULL THEN 'no later bar'
            WHEN s.side * a.turn = -1 AND s.no_short_from <= if(waits, least(s.exit_min + 30, s.session_end - 1), next_min) THEN 'short sale not allowed'
            ELSE 'price not reached in time' END AS reason
FROM stop_out s, (VALUES ('re-enter at once', 1, false), ('re-enter on reclaim', 1, true), ('reverse at once', -1, false), ('reverse on break', -1, true)) a(leg, turn, waits)
LEFT JOIN LATERAL (SELECT min(minute) AS next_min FROM bars b WHERE b.symbol = s.symbol AND b.date = s.date AND b.minute > s.exit_min AND b.minute < s.session_end) ON true
WHERE NOT EXISTS (FROM follow_up f WHERE (f.date, f.symbol, f.cell, f.leg) = (s.date, s.symbol, s.cell, a.leg));
