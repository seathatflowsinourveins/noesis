# H131: what to do after a stop-out and after a daily loss

Status: **registered plan, 30 December 2026.** This is research, not trading advice. No return or profit has been computed for this study. What we did before the freeze is listed under "Are there enough cases?".

`evals/prewall_h131_prereg.json` holds the detailed rules and the fingerprint (SHA-256) of this page as frozen. Both files are published before the first run. Later changes are listed at the end, with date and reason.

## The questions

A **stop-out** is a trade closed at a loss by its protective stop. To **re-enter** is to trade the same side again, to **reverse** is to trade the other side, to **stand down** is to do nothing.

1. **After a stop-out:** does re-entering or reversing earn more than standing down, after costs? We ask it twice: after every stop-out, and only after sharp ones (the whole stop distance lost within three minutes).
2. **After a daily loss:** today we open no new trade once the account is down 1.50% on the day. Is that better than no stop, than cutting size in steps, or than allowing only the follow-ups that passed question 1?
3. **Why:** do the trades that the daily stop blocks lose money? If not, the stop costs money. Are they worse than other trades at the same time of day? If not, an early loss says nothing about the trades after it.

The owner's claim: right after a sharp stop-out, the best move is often to re-enter or reverse, so stopping for the day locks in the loss.

## What is already known

Careful with one word: in our older studies below, a "reversal" is a trade against the last sharp move. After a sharp stop-out, this page calls that re-entering. Reversing here means going with the move.

- **Here, no direct test.** No earlier study measured trades opened after a stop-out on their own. In the one comparison of 0 and 60 seconds of waiting, no trade ever had to wait ([ADR-0007](../../adr/ADR-0007.md)). With reversals after a volume climax (a burst of volume at the end of a sharp move) switched on, study H112 did 0.16% a trade worse ([ADR-0016](../../adr/ADR-0016.md)), but its first stops never fired (`evals/prewall_h113_prereg.json`). H113 did 0.005% better, with only 21 reversals (ADR-0007).
- **Here, against re-entering:** after a volume climax, trades against the move lost 0.07 to 0.18% on average after costs. Costs were most of the loss ([ADR-0044](../../adr/ADR-0044.md)). In a second study none of 18 such groups was positive after costs ([run of 2 December](../prewall-early-entry/run-20261202.md)).
- **Here, for re-entering:** in an older result, 647 such trades gained 0.05 R each on average by the close (R is the distance to the stop), and the 131 with the most volume gained 0.17 R. The source names no costs ([ADR-0040](../../adr/ADR-0040.md)).
- **Elsewhere, for re-entering:** a study of 2000 to 2002 picked liquid US stocks that had fallen by more than 4% within an hour, and by more than eight times their usual hourly move. These falls averaged 8% (NYSE) and 12% (NASDAQ). In the next hour the stocks regained 1.0% and 1.9%. After the spread, buyers kept 1.6% on NASDAQ. On the NYSE they kept 0.4%, which is at the edge of chance ([Zawadowski, Andor and Kertész](https://arxiv.org/abs/cond-mat/0406696)).
- **Elsewhere, for re-entering, but not at once:** small caps that had fallen 9 to 10% lost another half percent in the next minute. Over the rest of the day they won back a part of the fall, before costs ([study of 2016 and 2017](http://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2025-Greece/papers/201intradia.pdf), table A.3). Days with a fall of more than 11% were left out, which flatters the rebound.
- **Elsewhere, costs decide:** a rule that reversed a Nasdaq-100 fund at each crossing of its average price of the day gained 671% from 2018 to 2023 before slippage. That was only about 2.6 cents per share and round trip ([Zarattini and Aziz, 2023](https://concretumgroup.com/wp-content/uploads/2026/02/Volume-Weighted-Average-Price.pdf)). In a [repeat of that test](https://telonicstrading.com/research-vwap.html), one cent of slippage per fill cut the gain from 458% to 1%. In commodity futures held for up to a month, re-entering after a stop added nothing ([Fan and Zhang, table 7](https://doi.org/10.1002/fut.22507)).

## Data

| Item | Choice |
|---|---|
| Prices | One-minute bars of the consolidated US tape, for tickers of one to four letters, funds and vanished companies included. Outside regular hours, more than a third of the picks are funds, going by FirstRate Data's public list. Of the busier tickers that vanished since 2024, 97% have bars on the last day on which FINRA, the brokers' regulator, lists them ([coverage check](../delisted-history/coverage-20261230.md)) |
| Splits | Bars keep the prices of their own day. The last close, average volume and average range are adjusted for past splits only, never for later ones. Our split-adjusted file has 23 splits wrong or missing. There [the data provider's list](../delisted-history/coverage-20261230.md) decides |
| Sessions | 690, from 2 January 2024 to 1 October 2026. The first 14 only build averages |
| Tuning | 23 January 2024 to 31 October 2025 (447 sessions), for the checks and the first results. The next six sessions stay unused |
| Holdout | 11 November 2025 to 1 October 2026 (223 sessions), opened once, after the tuning results are published |
| Sealed | 2 to 15 October 2026, not used here. The code refuses these days: minute files are opened by exact date, and the yearly daily files are cut after 1 October when they are loaded |

Most of the earlier studies H109 to H126 already used the holdout dates and all ten sealed days. H125 tested nearly this entry rule and was discarded ([#186](https://github.com/seathatflowsinourveins/noesis/pull/186)). A pass here is therefore weaker evidence than one on untouched data.

## The entry rule

The entry is published, not ours: the five-minute opening-range breakout by Zarattini, Barbon and Aziz ([SSRN 4729284](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4729284)). A [preprint of December 2026](https://doi.org/10.5281/zenodo.25454712) repeated it for 2016 to 2026: the average trade gained 0.08 to 0.09% before the spread and lost 0.20 to 0.24% after it. Its stop is much tighter than ours, so our result can differ. But our entry may well lose money after costs too. Then hardly any change to the daily stop can pass (see its first pass mark).

Our changes to the published rule are marked with a star.

- **Universe:** opening price above 5 USD, 14-day average volume of at least 1,000,000 shares, 14-day average true range (the usual daily price range) above 0.50 USD.
- **Selection:** volume of the first five minutes at least equal to its 14-day average for the same minutes (this holds in every group below); then the 20 names with the highest ratio.
- **Entry:** a stop order at the high of the first five minutes if that candle rose, or at the low if it fell. No order if it closed unchanged.
- **Protective stop\*:** the distance our own code uses today ([ADR-0007](../../adr/ADR-0007.md)). In regular hours that is 1.50% of the price, or 2.00% for a lively stock, whose one-minute bars in the range move more than 1.5% on average. Outside regular hours it is 1.25% or 1.50%. This distance is one risk unit, **R**.
- **Exit:** at the stop, or at the end of the session: 09:30 for pre-market, 16:00 for regular hours, 20:00 for after-hours (earlier on short days).

This trade is called the **first trade**. A trade after its stop-out is a **follow-up**.

We test four groups of stocks, called cells:

| Cell | Range starts | Universe |
|---|---|---|
| Large, regular hours | 09:30 | Published filters, plus price of at least 20 USD\* and 100 million USD average daily value\* |
| Small-cap gap | 09:30 | Instead of the published filters\*: price 2 to 20 USD, average daily value 1 to 15 million USD, open at least 10% away from the last close, at least 250,000 USD traded in the range |
| Pre-market | 08:15\*, after late reports of overnight trades | Published filters, at least 250,000 USD traded in the range\*, ranked by dollars traded\* |
| After-hours | 16:15\*, after the closing auction | As pre-market |

The published rule with its own universe and its own, much tighter stop (10% of the average true range) is also run, without follow-ups. It only checks our program (see "Known answers" below) and is no evidence for or against a follow-up.

## Are there enough cases?

| Cell, tuning days | Stop-outs | Sharp stop-outs | Days with a sharp one |
|---|---|---|---|
| Large, regular hours | 2,620 | 407 | 252 |
| Small-cap gap | 1,466 | 1,131 | 383 |
| Pre-market | 1,683 | 562 | 289 |
| After-hours | 1,131 | 524 | 249 |

- **Sharp** means that the price lost the whole stop distance within three minutes. In the large cell that is about one stop-out in six. In small caps it is three in four, because 2% in three minutes is normal there. This is why every stop-out is tested as well.
- **Most stop-outs are small moves.** In the large cell only 145 of 2,620 came after the price had moved more than 4% against the trade within an hour. The rebounds reported elsewhere followed much larger falls, 8 to 12% on average. So a poor result here would say little about such falls.
- **Rules are tested per cell, not per stock.** A stock that was traded at all typically had one or two stop-outs in these 21 months.
- **An account with large stocks alone rarely reaches -1.50%.** One stop-out costs it 0.3 to 0.4%, so it takes four or five on one day. In trials on invented prices it almost never found that the daily stop does harm, even when every blocked trade earned 0.50 R. So study 2 trades all four cells in one account. There the test (pass mark 2 below) noticed the harm in 97% of the trials if every blocked trade earned 0.20 R, and in 35% if it earned 0.10 R. All four pass marks together are harder to meet. With 0.20 R per blocked trade they held in about 75% of the trials if the other trades earned 0.05 R each, in about half if the others earned nothing, and never if the others lost their costs.

**What we did before the freeze:**

- We chose the stocks of all days, holdout included, from their opening ranges. We tried two rankings outside regular hours. Correcting the 23 splits and a rounding error in the volumes then took 18 of 58,567 rows out, brought 16 in and gave 175 another rank.
- On tuning days we counted how often first trades were stopped out, how sharply, after how large a move, and whether the stop lay beyond the other end of the range. For this we also looked up 4,277 entry minutes in the recorded trades (see "Fills and costs").
- After these counts we changed two rules: what counts as sharp, and the price at which the two waiting follow-ups enter. Trials on invented results led to three more: we added the joint arms of study 1, the account of study 2 now trades all four cells, and its double cost is charged to the same trades instead of a new run.
- We tested the quote download on 100 simulated orders of the published rule. This test stored the price up to 60 seconds after some of the stop-outs, but printed none of them.
- A separate study of entry limits had already measured, on the same tuning days, how prices move in the seconds after breakouts of the published rule and what its stops cost.
- We did not look at what any trade earned.

## Fills and costs

- Decisions use completed bars only. A stop order fills at its price, or at the bar's open if the market jumped past it. After missing minutes, such as a trading halt, orders fill at the first bar that trades.
- If one bar touches both the entry and the protective stop, the bar cannot tell which came first. We look it up in the recorded trades of that minute. About one in three small-cap first trades needs this.
- **Cost per side** is how much worse the real quote was than the price we book, one second after the order could act. It includes spread and slippage. We average it over up to 500 random orders from tuning days for each cell and order type (up to 1,000 for the protective stop). Orders right after a stop-out are measured separately. An arm that needs a cost with fewer than 100 measured orders cannot be confirmed.
- **Fees** add 0.0067 USD per share and side, the price of a broker with commissions, plus the regulators' fees on sales. Our present broker charges no commission. In small caps these 0.0067 USD cost about 0.14 R per trade, so study 1 is also shown without them.
- Both studies are shown at one and two times this cost, study 1 also before costs. The quotes are requested, and the cost in R is published, before any result is printed.
- We open no short sale once a stock has traded 10% below its last official close in regular hours, nor on the following day. This is stricter than SEC Rule 201, which then only forbids selling short at or below the best bid. Our stop and market orders could not be filled under that rule.

## Study 1: after a stop-out

Every tested variant is called an **arm**. In each arm, a stop-out of a first trade gets at most one follow-up, with the same stop distance.

| Arm | Follow-up trade |
|---|---|
| Stand down | None. This is the benchmark, with result zero |
| Re-enter at once | Same side, at the next minute's open |
| Re-enter on reclaim | Same side, if price reaches the best price of the stop-out minute again within 30 minutes (after a long trade: that minute's high) |
| Reverse at once | Opposite side, at the next minute's open |
| Reverse on break | Opposite side, if price reaches the worst price of the stop-out minute again within 30 minutes (after a long trade: that minute's low) |

Each follow-up is run with two exits (after 15 minutes or at the session end) and for two sets of events (every stop-out or sharp ones only). That makes 4 x 2 x 2 = 16 variants. Each is tested in every cell and once more as a **joint arm** over the three cells without small caps: 16 x 5 = **80 arms.** In trials on invented results, a joint arm noticed a true gain once it was 0.10 to 0.20 R per trade (every stop-out), or mostly 0.15 to 0.20 R (sharp ones). Single cells often needed 0.30 R or more. Small caps always did, because costs are high there and results vary widely. In a joint arm they would hide a gain in the other three cells. The result of an arm on a day is the sum of its results in R after costs, and zero on a day without events.

**Reported, but not used for decisions:** the average price move after the stop-out (15 and 60 seconds; 1, 5, 15 and 30 minutes; to the session end); follow-ups after random entries; all results by side, market volatility, half-year, stop width, price and size of the move in the hour before.

## Study 2: after a daily loss

One simulated account starts every day with 100,000 USD and trades all four cells, because the daily limit covers the whole day and every trade. It copies two live limits for normal size: 20% of the account per trade, and 12% outside regular hours. Live also allows 60% in all. We simplify this to at most three trades at once, first come, first served. For now, live itself buys one share per signal ([ADR-0045](../../adr/ADR-0045.md)). The same account is also run without small caps, and with large stocks only.

| Arm | Rule (closed and open trades together, checked every minute) |
|---|---|
| A: today's live rule | At -1.50%, no new trades that day. Open trades keep their stops. Uses the real `DailyDrawdownBreaker` |
| F: today's simulator rule | At -1.50%, close everything and stop |
| N: no daily stop | None, as in our code for paper trading |
| B: cut back in steps | From -0.50%: half the size, and only the 10 highest-ranked stocks of each cell. From -1.00%: a quarter of the size, and only the top 3. At -1.50%: as A. No step is undone the same day |
| C: confirmed follow-ups | As A, plus in each cell the best follow-up that study 1 confirmed there. If there is none: the best joint arm that was confirmed and earned money in that cell too |
| C2: confirmed follow-ups beyond the stop | As C, but these trades continue after -1.50%, until -2.50%. Simulation only |

If study 1 confirms nothing, C and C2 equal A and are reported as such. If it does, they still use the same days as study 1, so they are no second confirmation. We compare C2 with C, because the two differ only after -1.50%. C itself is shown next to A, but not tested again.

**Why test (question 3).** We take the trades that arm N opens after it was down 0.50%, 1.00% or 1.50% on the day. A stop at that line would block exactly these. We compare their average result, in R after costs and with every trade counting the same, with zero, and with that of arm N's trades of the same cell and half-hour on days that were not yet down that far *by that minute*. We do not compare with days that never got there, because at that minute nobody knows which days those will be.

In trials on invented prices, about 70% of the trades blocked at -1.50% were after-hours trades, and half of all blocked trades opened more than four hours after the line was hit. So the figures of study 2 and of question 3 are also shown by cell, in R and in USD.

## Tests

With 80 arms, some will look good by luck. `StepM` (library `arch`) allows for that: it names the arms that beat standing down, with at most a 5% chance of naming even one that was only lucky. For this it redraws the days 10,000 times, in blocks of about five (stationary bootstrap). The same kind of redraws gives the highest average that still fits the data (a one-sided 95% bound). The verdict "below 0.10 R" uses it.

Reported only: Hansen's test, the deflated Sharpe ratio for the project's running total of trials, the probability of overfitting on date-aligned splits, the worst 5% of days and the maximum drawdown.

## Pass marks

**A follow-up arm is confirmed** only if all of these hold:

1. `StepM` names it, after costs, on all 670 days (tuning and holdout). The test covers all arms that meet mark 3. No rule was fitted to results, so the tuning days count too.
2. Its average is positive in tuning and in the holdout, and over all 670 days also at double cost.
3. It has at least 100 trades, and trades on at least 30 holdout days.
4. In small caps, the average of its long trades alone is also positive (all 670 days, after costs), because many small caps cannot be borrowed.

If any rule changes after the first tuning result, the holdout alone decides, here and for the daily stop: all four marks are then taken on its 223 days, and **m** (see "Checks on the study itself") is worked out again for them. A stricter `StepM` after the no-effect check does not count as such a change. A confirmed joint arm counts only in those of its three cells where the same variant earned money on average too.

| Verdict | Given if (the first that fits) |
|---|---|
| Too few events | Mark 3 fails, or fewer than 100 orders could be measured for a cost that the arm needs |
| Confirmed | All four marks hold |
| Fragile | `StepM` names it after costs, but mark 2 or 4 fails |
| Too small for the costs | `StepM` names it before costs, and its average after costs is zero or less |
| Below 0.10 R | Its average per trade is very likely below 0.10 R, even without the 0.0067 USD. It can still be above zero |
| Not settled | None of the above. The data could only have shown a gain of its **m** or more |

Only "confirmed" speaks for a follow-up. Every other verdict means "stand down". Even "confirmed" only means "worth a six-gate test" ([ADR-0016](../../adr/ADR-0016.md)) and changes no live or paper setting.

**A change to the daily stop may be proposed** only if all of these hold:

1. The better arm (see mark 2) itself earns money after costs, in tuning and in the holdout. With a losing rule, trading less always looks better. With a winning rule, trading more does, so a change is read together with question 3 and the worst 5% of days.
2. `StepM` names F, N or B as better than A, or C2 as better than C, on the average daily result. The average of C2 must also be higher than that of A.
3. Its average is also higher if the same trades pay double cost, and also in the account without small caps. Live refuses most of those, so they alone must not decide.
4. The two arms differ on at least 30 days.

A change is proposed only for those cells in which it raised the average daily result. The results page shows the effect on the worst 5% of days, and the owner decides. Before anything changes, the same result must also hold on 2016 to 2023, for which we have no data yet.

**Otherwise the daily stop at -1.50% stays as it is.** For each arm the results page then names the first reason that fits: the arms differ on too few days; no difference was shown; the better arm loses money itself; its gain does not hold at double cost or without small caps; or C2 does not beat today's rule. It also gives the smallest difference that the test alone would notice in about 80% of cases. None of these reasons means that the stop works.

## Checks on the study itself

- **Known answers:** hand-computed trades on invented bars (jumps, halts, early closes, entry and stop in one minute) and the paper's worked example (Builders FirstSource, 23 January 2024, run on its own because it is not among our stocks of that day). Before costs, the average trade of the published rule on tuning days should earn about 0.09% of its entry price, as in the preprint. Outside -0.01% to 0.19%, nothing else is computed until we know why.
- **Two programs:** first and follow-up trades are computed in SQL and in NautilusTrader and must match. The published numbers come from NautilusTrader.
- **No-effect check:** we set every arm to earn exactly zero after costs and draw 1,000 artificial histories from the tuning days. `StepM` may name an arm in at most 65 of them; a sound test does so in about 50. If it is more, the test is made stricter in both studies before the holdout opens.
- **Planted effect:** we then add a known gain of 0.05 to 0.30 R per trade. The smallest gain at which an arm is confirmed in at least 800 of the 1,000 histories is called its **m**. Both checks are published before the holdout opens.

## What this study cannot show

- It covers one published entry with a fixed stop, not our scanner's signals or its trailing stop. Our live code reverses only after a large gain, a volume climax or a change of market direction. Those cases are not tested here.
- Our live entry check refuses prices below 10 USD, about 70% of the small-cap picks, and wide spreads. It also opens nothing between 18:00 and 20:30, when 5% of this study's after-hours trades start.
- Small caps are tested in regular hours only. Outside regular hours, 95% of the orders are in names that trade at least 100 million USD a day. Nothing is tested from 16:00 to 16:15 and from 20:00 to 08:15, so a fall in the first minutes after the close, for example on earnings, is not seen.
- Orders are live the moment the opening range ends, as if ranking the stocks took no time. About 40% of first trades start in that first minute.
- Our code waits 25 to 60 seconds before it re-enters after a loss. Minute bars cannot show which wait is best.
- Short sales assume that shares could be borrowed, at no extra fee. Stops outside regular hours assume that a limit order always fills.
- Tickers longer than four letters are missing, for example GOOGL, CMCSA and BRK/B, and prices are not adjusted for dividends or spin-offs.
- Orders of 20,000 USD are assumed not to move the price, although quotes often show less.

## Changes

None yet.
