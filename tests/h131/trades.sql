-- H131: the opening-range breakout and its follow-up trades on one-minute bars (DuckDB).
--
-- Input   candidates(date, symbol, cell, rank, side, range_start, range_high, range_low, session_end, stop_dist, no_short_from)
--         bars(symbol, date, minute, open, high, low, close)
--         settled(date, symbol, cell, leg, stop_hit)   what the recorded trades say where one bar holds the entry and the stop
-- Use     FROM input_errors();      must return no row before any trade is trusted
--         FROM first_trades();      the first trade of every candidate
--         FROM follow_ups();        four follow-ups with two exits each, after every stop-out (sharp_only := true: after sharp ones)
--         FROM open_questions();    entries that still need a row in settled; ask twice: first trades, then follow-ups
--
-- Minutes count from midnight, New York time, and name the START of a one-minute bar. A minute without trades has no row.
-- side: 1 long, -1 short, 0 no order. stop_dist: distance of the protective stop in USD, one R.
-- no_short_from: first minute in which Rule 201 forbids opening a short, or NULL.

-- Every bar twice: as a long sees it, and as a short sees it, with all prices times -1. "Higher is better" then holds
-- for both, so the fill rules are written once. best_first: the good extreme came before the bad one. The extreme nearer
-- to the open comes first; a tie means the low came first. DECIMAL keeps equal prices equal.
CREATE OR REPLACE VIEW signed_bars AS
WITH b AS (
    SELECT symbol, date, minute, open::DECIMAL(18, 6) AS o, high::DECIMAL(18, 6) AS h, low::DECIMAL(18, 6) AS l, close::DECIMAL(18, 6) AS c
    FROM bars WHERE date <= DATE '2026-10-01'    -- later dates are sealed
)
SELECT symbol, date, 1 AS side, minute, o AS open, h AS best, l AS worst, c AS close, h - o < o - l AS best_first FROM b
UNION ALL
SELECT symbol, date, -1, minute, -o, -l, -h, -c, h - o >= o - l FROM b;

-- One order, then its protective stop, its timed exit or the end of the session. All fill rules are here.
-- orders(date, symbol, cell, leg, side, level, live_from, live_until, hold): level NULL means "at the next open";
-- hold NULL means "until the session ends", otherwise out at the first open at least that many minutes after the entry minute.
CREATE OR REPLACE MACRO run_orders(orders) AS TABLE
WITH live AS (
    SELECT q.date, q.symbol, q.cell, q.leg, q.side, q.live_from, q.hold, c.session_end, (q.side * q.level)::DECIMAL(18, 6) AS level,
           least(q.live_until, c.session_end, if(q.side = -1, c.no_short_from, NULL)) AS live_until, c.stop_dist::DECIMAL(18, 6) AS risk
    FROM query_table(orders) q JOIN candidates c USING (date, symbol, cell)
), entered AS (    -- the first bar that reaches the level; filled there, or at the open if that is already beyond
    SELECT live.*, min(minute) AS entry_min, arg_min(greatest(open, level), minute) AS entry,
           arg_min(level > open AND worst <= level - risk, minute) AS open_question    -- entry inside a bar that also reaches the stop
    FROM live JOIN signed_bars USING (symbol, date, side)
    WHERE minute >= live_from AND minute < live_until AND best >= coalesce(level, open)
    GROUP BY ALL
), held AS (       -- the part of each bar after the entry: where it starts, how low it gets, where it closes
    SELECT entered.*, entry - risk AS stop, minute, close, if(minute = entry_min, entry, open) AS start,
           coalesce(minute >= entry_min + hold, false) AS due,                   -- the timed exit takes the open of this bar
           CASE WHEN due THEN open
                WHEN minute > entry_min OR entry = open THEN worst               -- the trade lives through the whole bar
                WHEN coalesce(stop_hit, best_first) THEN worst                   -- the low came after the entry
                ELSE close END AS lowest                                         -- the low was over before the entry
    FROM entered JOIN signed_bars USING (symbol, date, side) LEFT JOIN settled USING (date, symbol, cell, leg)
    WHERE minute >= entry_min AND minute < session_end
), closed AS (     -- whichever comes first, the stop or the timed exit; otherwise the last close of the session
    SELECT date, symbol, cell, leg, side, hold, entry_min, entry, risk, coalesce(open_question, false) AS open_question,
           min(minute) FILTER (lowest <= stop) AS stop_min, min(minute) FILTER (due) AS due_min, max(minute) AS last_min,
           arg_min(least(start, stop), minute) FILTER (lowest <= stop) AS stop_px, arg_min(start, minute) FILTER (due) AS due_px,
           arg_max(close, minute) AS last_px
    FROM held GROUP BY ALL
), reasoned AS (
    SELECT *, CASE WHEN stop_min <= coalesce(due_min, stop_min) THEN 'stop' WHEN due_min IS NOT NULL THEN 'time' ELSE 'session end' END AS exit_reason,
           CASE exit_reason WHEN 'stop' THEN stop_min WHEN 'time' THEN due_min ELSE last_min END AS exit_min,
           CASE exit_reason WHEN 'stop' THEN stop_px WHEN 'time' THEN due_px ELSE last_px END AS exit
    FROM closed
)
SELECT date, symbol, cell, leg, side, hold, entry_min, abs(entry) AS entry_price, exit_min, abs(exit) AS exit_price, exit_reason,
       (exit - entry) / risk AS gross_r, open_question
FROM reasoned;

-- Trades with their stop-out: sharp, and both ends of the exit minute seen from the trade (bar_best, bar_worst).
-- sharp: the price lost the whole stop distance within three minutes. It was still at the entry price or better in the two minutes
-- before the stop-out minute, at the open of that minute, or at the last close before it.
CREATE OR REPLACE MACRO run_and_judge(orders) AS TABLE
WITH path AS (
    SELECT t.*, b.minute, b.close, b.best, b.worst, t.side * t.entry_price AS entry, exit_reason = 'stop' AS stopped,
           CASE minute WHEN entry_min THEN entry WHEN exit_min THEN b.open ELSE b.best END AS seen    -- never a price from before the entry
    FROM run_orders(orders) t JOIN signed_bars b ON b.symbol = t.symbol AND b.date = t.date AND b.side = t.side AND b.minute BETWEEN entry_min AND exit_min
)
SELECT date, symbol, cell, leg, side, hold, entry_min, entry_price, exit_min, exit_price, exit_reason, gross_r, open_question,
       coalesce(bool_or(stopped AND minute >= exit_min - 2 AND seen >= entry) OR arg_max(stopped AND close >= entry, minute) FILTER (minute < exit_min), false) AS sharp,
       arg_max(side * best, minute) AS bar_best, arg_max(side * worst, minute) AS bar_worst
FROM path GROUP BY ALL;

-- The first trade of every candidate.
CREATE OR REPLACE MACRO first_trades() AS TABLE
WITH first_orders AS (
    SELECT date, symbol, cell, 'first' AS leg, side, if(side = 1, range_high, range_low) AS level,
           range_start + 5 AS live_from, session_end AS live_until, NULL::INTEGER AS hold
    FROM candidates WHERE side <> 0
)
FROM run_and_judge('first_orders');

-- One follow-up per arm and exit after each stop-out. Orders go live when the stop-out minute is over. Reclaim and break wait
-- 30 minutes at the two ends of that minute.
CREATE OR REPLACE MACRO follow_ups(sharp_only := false) AS TABLE
WITH arms(leg, turn, waits) AS (VALUES ('re-enter at once', 1, false), ('re-enter on reclaim', 1, true), ('reverse at once', -1, false), ('reverse on break', -1, true)),
exits(hold) AS (VALUES (15), (NULL)),
follow_orders AS (
    SELECT date, symbol, cell, leg, side * turn AS side, if(waits, if(turn = 1, bar_best, bar_worst), NULL) AS level,
           exit_min + 1 AS live_from, if(waits, exit_min + 31, NULL) AS live_until, exits.hold
    FROM (SELECT * EXCLUDE (leg, hold) FROM first_trades()), arms, exits
    WHERE exit_reason = 'stop' AND (sharp OR NOT sharp_only) AND cell <> 'P_published'    -- the published rule has first trades only
)
FROM run_orders('follow_orders');

-- Entries inside a bar that also reaches the protective stop. The recorded trades of that minute must say whether the stop was hit
-- after the entry; until then "the extreme nearer to the open came first" stands in. The answers for first trades decide which
-- follow-ups exist, so those are asked only when no first trade is left open. entry_price is the trigger price here.
CREATE OR REPLACE MACRO open_questions() AS TABLE
WITH first_open AS (
    SELECT date, symbol, cell, leg, side, entry_min, entry_price FROM first_trades() ANTI JOIN settled USING (date, symbol, cell, leg)
    WHERE open_question
), follow_open AS (
    SELECT date, symbol, cell, leg, side, entry_min, entry_price FROM follow_ups() ANTI JOIN settled USING (date, symbol, cell, leg)
    WHERE open_question AND hold IS NULL AND NOT EXISTS (FROM first_open)
)
SELECT o.*, o.entry_price - o.side * c.stop_dist::DECIMAL(18, 6) AS stop_price
FROM (FROM first_open UNION ALL FROM follow_open) o JOIN candidates c USING (date, symbol, cell);

-- Each row is an input error that would silently give wrong trades. Comparing the range with the bars themselves also
-- exposes a wrong time zone, a wrong day and split-adjusted bars.
CREATE OR REPLACE MACRO input_errors() AS TABLE
WITH seen AS (
    SELECT c.*, count(b.minute) AS n_bars, count(DISTINCT b.minute) AS n_minutes,
           max(high) FILTER (b.minute BETWEEN range_start AND range_start + 4) AS high, min(low) FILTER (b.minute BETWEEN range_start AND range_start + 4) AS low,
           bool_and((b.low > 0 AND b.low <= b.open AND b.low <= b.close AND b.high >= b.open AND b.high >= b.close) IS TRUE) AS sound
    FROM (SELECT *, count(*) OVER (PARTITION BY date, symbol, cell) AS copies FROM candidates) c
    LEFT JOIN bars b USING (symbol, date)
    GROUP BY ALL
)
SELECT date, symbol, cell, CASE
    WHEN copies > 1 THEN 'candidate listed twice'
    WHEN n_bars > n_minutes THEN 'bar listed twice'
    WHEN (high, low) IS DISTINCT FROM (range_high, range_low) THEN 'range differs from the bars'
    WHEN NOT sound THEN 'bar with a missing or impossible price'
    WHEN (stop_dist > 0 AND side IN (-1, 0, 1) AND session_end > range_start + 5) IS NOT TRUE THEN 'value missing or impossible'
END AS problem
FROM seen WHERE problem IS NOT NULL;
