# H131: results

Status: **finished; the answers are in [section 3](#3-both-periods-together).** The study asks what to do after a stop-out and after a daily loss. The [plan](preregistration-h131.md) was registered on 30 December 2026, before sections 1, 2 and 3 were published in this order. This is research, not trading advice.

One **R** is the distance from the entry to the protective stop. The words cell, first trade and follow-up are explained in the plan.

## 1. What a trade costs

Published on 30 December 2026, before any result was printed. We drew 15,302 orders at random from the tuning days (23 January 2024 to 31 October 2025) and read the quote that was in force one second after each order could act. Every order had a usable quote. For three of them the first valid quote after that second was used.

Cost per side in basis points (hundredths of a percent) of the booked price, without fees. The second number is twice the standard error.

| Order | Large | Small-cap gap | Pre-market | After-hours | Published rule |
|---|---|---|---|---|---|
| Entry at the breakout | 8.5 ± 1.2 | 42.9 ± 7.9 | 7.6 ± 2.2 | 6.9 ± 3.6 | 17.5 ± 2.8 |
| Protective stop | 8.3 ± 1.1 | 50.1 ± 9.4 | 12.9 ± 3.4 | 9.4 ± 8.0 | 18.9 ± 2.7 |
| Exit after 15 minutes | 6.5 ± 0.8 | 33.7 ± 5.9 | 10.7 ± 1.5 | 16.0 ± 7.4 | |
| Exit at the session end | 2.0 ± 0.3 | 17.8 ± 4.0 | 10.3 ± 2.4 | 9.3 ± 2.0 | 3.6 ± 0.7 |
| Re-enter right after a sharp stop-out | 19.6 ± 3.4 | 55.4 ± 8.7 | 25.3 ± 5.3 | 29.9 ± 4.6 | |
| Re-enter right after another stop-out | 8.6 ± 1.0 | 32.7 ± 5.6 | 14.6 ± 2.3 | 19.7 ± 3.2 | |
| Reverse right after a sharp stop-out | 14.3 ± 3.7 | 52.3 ± 7.3 | 22.0 ± 3.6 | 30.4 ± 5.2 | |
| Reverse right after another stop-out | 6.3 ± 0.8 | 23.8 ± 4.0 | 9.9 ± 1.6 | 12.9 ± 2.1 | |

Each number rests on 334 to 1,000 orders, so no cost is unknown. The exact values are in `docs/evidence/handbook-ablation/h131-costs.csv`.

Average cost of a whole trade, entry and exit with all fees, in R:

| Trades | Large | Small-cap gap | Pre-market | After-hours | Published rule |
|---|---|---|---|---|---|
| First trades | 0.10 | 0.59 | 0.17 | 0.15 | 1.33 |
| Follow-ups after every stop-out | 0.11 | 0.62 | 0.25 | 0.30 | |
| Follow-ups after sharp stop-outs | 0.15 | 0.65 | 0.33 | 0.34 | |
| Fees of a broker with commissions, included above (first trades) | 0.01 | 0.14 | 0.02 | 0.02 | 0.12 |

What this means:

- **The minute after a sharp stop-out is the dearest time to trade.** The same order then costs 1.5 to 2.4 times as much as after any other stop-out.
- **In small caps a trade must gain about 0.6 R before costs just to break even.** In large stocks 0.1 R is enough.
- **The published rule costs more than its whole risk,** because its stop is only 0.42% away from the entry on average. In percent of the price a round trip costs 0.40% with fees and about 0.35% without. The [preprint of December 2026](https://doi.org/10.5281/zenodo.25454712) finds 0.33% for spreads alone from 2024 to 2026.

## 2. The tuning days

Published on 30 December 2026, before any holdout price after the opening range was read. Period: 23 January 2024 to 31 October 2025.

**In short: no follow-up made money after costs, in any cell.** Re-entering and reversing lost 0.07 to 0.72 R per trade on average. Before costs, 72 of the 80 averages lie within 0.1 R of zero. So on average the price did not move enough after a stop-out, in either direction, to pay for a trade.

Average result per trade in R, after costs. In brackets: the highest average that still fits the data (one-sided 95% bound). Each average covers at least 257 trades.

| Follow-up, exit | Stop-outs | Large | Pre-market | After-hours | These three together | Small-cap gap |
|---|---|---|---|---|---|---|
| Re-enter at once, 15 minutes | every | -0.12 (-0.09) | -0.26 (-0.22) | -0.25 (-0.14) | -0.19 (-0.16) | -0.67 (-0.59) |
| Re-enter at once, 15 minutes | sharp | -0.19 (-0.07) | -0.38 (-0.28) | -0.24 (0.00) | -0.28 (-0.18) | -0.72 (-0.61) |
| Re-enter at once, session end | every | -0.11 (-0.07) | -0.29 (-0.24) | -0.25 (-0.11) | -0.19 (-0.16) | -0.64 (-0.51) |
| Re-enter at once, session end | sharp | -0.15 (+0.03) | -0.41 (-0.29) | -0.27 (+0.01) | -0.29 (-0.18) | -0.68 (-0.51) |
| Re-enter on reclaim, 15 minutes | every | -0.13 (-0.10) | -0.31 (-0.27) | -0.31 (-0.22) | -0.22 (-0.19) | -0.62 (-0.50) |
| Re-enter on reclaim, 15 minutes | sharp | -0.15 (-0.04) | -0.45 (-0.32) | -0.27 (-0.05) | -0.30 (-0.19) | -0.63 (-0.47) |
| Re-enter on reclaim, session end | every | -0.13 (-0.09) | -0.36 (-0.31) | -0.21 (-0.04) | -0.21 (-0.17) | -0.62 (-0.48) |
| Re-enter on reclaim, session end | sharp | -0.22 (-0.03) | -0.51 (-0.38) | -0.11 (+0.27) | -0.29 (-0.15) | -0.64 (-0.44) |
| Reverse at once, 15 minutes | every | -0.09 (-0.06) | -0.28 (-0.23) | -0.33 (-0.25) | -0.20 (-0.17) | -0.56 (-0.44) |
| Reverse at once, 15 minutes | sharp | -0.09 (+0.03) | -0.35 (-0.23) | -0.37 (-0.20) | -0.29 (-0.20) | -0.61 (-0.46) |
| Reverse at once, session end | every | -0.07 (-0.01) | -0.24 (-0.14) | -0.33 (-0.21) | -0.17 (-0.13) | -0.54 (-0.40) |
| Reverse at once, session end | sharp | -0.12 (+0.09) | -0.28 (+0.05) | -0.38 (-0.16) | -0.27 (-0.14) | -0.64 (-0.47) |
| Reverse on break, 15 minutes | every | -0.11 (-0.08) | -0.30 (-0.24) | -0.44 (-0.33) | -0.22 (-0.19) | -0.67 (-0.52) |
| Reverse on break, 15 minutes | sharp | -0.08 (+0.03) | -0.38 (-0.22) | -0.60 (-0.36) | -0.36 (-0.26) | -0.70 (-0.52) |
| Reverse on break, session end | every | -0.09 (-0.04) | -0.24 (-0.12) | -0.44 (-0.33) | -0.20 (-0.15) | -0.64 (-0.46) |
| Reverse on break, session end | sharp | -0.17 (0.00) | -0.27 (+0.16) | -0.62 (-0.40) | -0.35 (-0.20) | -0.72 (-0.50) |

- **No arm can be confirmed any more,** because pass mark 2 asks for a gain in tuning and in the holdout. The holdout can still change the other verdicts, and question 3 needs it.
- **Sharp stop-outs did not help.** In 35 of 40 comparisons the follow-ups after sharp ones did worse than those after every stop-out.
- **First trades lost money too:** 0.08 R in large stocks, 0.18 R pre-market, 0.16 R after-hours and 0.59 R in small caps. Before costs they earned between -0.01 and +0.02 R.

### Checks on the study

| Check | Result | Required |
|---|---|---|
| Worked example of the paper | Short at 174.44 USD, out at 167.63, +13.62 R in both programs | The same trade |
| Two programs | All 73,609 trades equal | All equal |
| Published rule, average trade before costs | +0.034% (standard error 0.028) | -0.01% to +0.19% |
| No-effect check | The test names an arm in 52 of 1,000 histories | At most 65 |

The published rule earns less here than the 0.09% of the preprint, but the difference is little more than two standard errors. Its stop is so close that entry and stop often fall into the same minute. We look up the recorded trades of that minute. If we assumed that a stop is never hit in the entry minute, the average would be 0.117%.

The smallest gain per trade that this study would confirm in 80% of cases (**m**):

| Stop-outs | Large | Pre-market | After-hours | These three together | Small-cap gap |
|---|---|---|---|---|---|
| Every | 0.15 R | 0.30 R | Above 0.30 R | 0.20 to 0.30 R | Above 0.30 R |
| Sharp ones | 0.20 R to above 0.30 R | Above 0.30 R | Above 0.30 R | Above 0.30 R | Above 0.30 R |

These values are high outside regular hours and in small caps, because a gain must also hold at double cost.

Fingerprints (SHA-256) of the full tables: arms `c96b42cdfc78997e733173cf266d171c32d3848cc3406f9e538fe9d8982def9c`, power check `89c3015ade158c284cb3b5d50d8990e2f7f7e9fd9c3fd56f9ceb7b5c9d0394cd`.

## 3. Both periods together

Published on 31 December 2026. The holdout, the days kept back for the final check (11 November 2025 to 1 October 2026), was opened once, on 30 December at 23:36 UTC, after section 2 was public. No rule was changed, so the verdicts rest on all 670 days of both periods.

**In short,** for one published entry (a breakout from a five-minute opening range), not for our own scanner's signals:

1. **After a stop-out, stand down:** do not re-enter or reverse. All 80 kinds of follow-up lost money on average after costs, in the tuning days and again in the holdout. For 78 of them even an average of zero no longer fits the data. Even before costs the test finds no gain.
2. **The daily stop at -1.50% stays as it is.** No other rule could pass, because with this entry every rule loses money. Without a daily stop the simulated account lost 94 USD a day more. Without small caps it was 20 USD, and with large stocks alone there was no difference.
3. **An early loss says little about the later trades of the day.** Trades opened after -1.50%, typically about six hours later, lost 0.17 R on average, about as much as other trades at the same time of day. Nearly all that the stop saves is trading costs: 89 of the 94 USD a day.

### After a stop-out

Average result per trade in R, after costs, over all 670 days. In brackets: the highest average that still fits the data (one-sided 95% bound). Each average covers at least 435 trades. Sharp: the whole stop distance was lost within three minutes. The [plan](preregistration-h131.md#study-1-after-a-stop-out) describes the follow-ups.

| Follow-up, exit | Stop-outs | Large | Pre-market | After-hours | These three together | Small-cap gap |
|---|---|---|---|---|---|---|
| Re-enter at once, 15 minutes | every | -0.12 (-0.10) | -0.26 (-0.23) | -0.28 (-0.21) | -0.20 (-0.18) | -0.66 (-0.60) |
| Re-enter at once, 15 minutes | sharp | -0.20 (-0.11) | -0.38 (-0.30) | -0.28 (-0.12) | -0.29 (-0.23) | -0.70 (-0.62) |
| Re-enter at once, session end | every | -0.11 (-0.07) | -0.29 (-0.25) | -0.25 (-0.15) | -0.19 (-0.16) | -0.57 (-0.43) |
| Re-enter at once, session end | sharp | -0.16 (-0.03) | -0.42 (-0.32) | -0.25 (-0.06) | -0.29 (-0.20) | -0.56 (-0.37) |
| Re-enter on reclaim, 15 minutes | every | -0.12 (-0.10) | -0.32 (-0.29) | -0.33 (-0.26) | -0.22 (-0.20) | -0.68 (-0.59) |
| Re-enter on reclaim, 15 minutes | sharp | -0.19 (-0.11) | -0.45 (-0.35) | -0.33 (-0.18) | -0.33 (-0.26) | -0.70 (-0.58) |
| Re-enter on reclaim, session end | every | -0.12 (-0.08) | -0.36 (-0.31) | -0.26 (-0.15) | -0.22 (-0.18) | -0.65 (-0.53) |
| Re-enter on reclaim, session end | sharp | -0.21 (-0.06) | -0.53 (-0.42) | -0.23 (0.00) | -0.33 (-0.23) | -0.63 (-0.48) |
| Reverse at once, 15 minutes | every | -0.10 (-0.08) | -0.25 (-0.21) | -0.33 (-0.27) | -0.20 (-0.18) | -0.60 (-0.52) |
| Reverse at once, 15 minutes | sharp | -0.11 (-0.03) | -0.31 (-0.21) | -0.40 (-0.28) | -0.28 (-0.22) | -0.66 (-0.56) |
| Reverse at once, session end | every | -0.08 (-0.04) | -0.21 (-0.14) | -0.31 (-0.22) | -0.17 (-0.13) | -0.62 (-0.51) |
| Reverse at once, session end | sharp | -0.14 (+0.01) | -0.25 (-0.03) | -0.40 (-0.24) | -0.27 (-0.18) | -0.72 (-0.59) |
| Reverse on break, 15 minutes | every | -0.12 (-0.10) | -0.27 (-0.23) | -0.41 (-0.33) | -0.22 (-0.20) | -0.71 (-0.61) |
| Reverse on break, 15 minutes | sharp | -0.12 (-0.04) | -0.35 (-0.23) | -0.55 (-0.38) | -0.35 (-0.27) | -0.75 (-0.62) |
| Reverse on break, session end | every | -0.10 (-0.06) | -0.22 (-0.13) | -0.37 (-0.26) | -0.19 (-0.15) | -0.67 (-0.52) |
| Reverse on break, session end | sharp | -0.16 (-0.02) | -0.28 (0.00) | -0.54 (-0.34) | -0.33 (-0.22) | -0.74 (-0.56) |

- **All 80 get the verdict "below 0.10 R":** an average gain of 0.10 R per trade or more is very unlikely, even without commissions.
- **The test (`StepM`) finds no kind of follow-up better than doing nothing,** neither after costs nor before. So none would pass even if trading were free. Blocks of 1 or 10 days instead of 5 change nothing.
- **Before costs there is hardly any effect.** 73 of the 80 averages lie within 0.1 R of zero, the other seven lower, down to -0.21 R. Costs would have to be 72% lower before even one of the 80 reached zero. With our present broker, which charges no commission, the averages after costs are still -0.07 to -0.60 R, and at double cost -0.17 to -1.39 R.
- **Sharp stop-outs were the worse case again,** in 36 of 40 comparisons after costs, but only in 25 before them. Orders cost most right after a sharp stop-out.
- **It made no difference how the stopped trade had begun.** We also drew random first trades (same stocks and days, random side and minute) and ran the two at-once follow-ups after their stop-outs. Without small caps these averaged -0.04 to +0.02 R before costs, after the real first trades -0.01 to +0.01 R. After costs they lost 0.17 to 0.32 R and 0.17 to 0.29 R.
- **No subgroup stands out after costs.** We split the results by side, market volatility, half-year, stop width, price, size of the move before the stop-out and trading pauses. Of 1,480 groups with at least 100 trades, 35 are above zero. 17 of these contain only trades with a pause of four minutes or more, which nobody can know beforehand. The best other group gained 0.21 R, all of it from one single trade; without that trade the group lost money.
- **Before costs one split does stand out:** pre-market follow-ups held to the session end. Long ones lost 0.11 to 0.21 R, short ones gained 0.05 to 0.17 R, in both periods. After costs the short ones still lost 0.05 to 0.22 R.
- **After moves of more than 4%,** where other studies found rebounds, re-entering at once and holding to the session end gained 0.12 R before costs and lost 0.11 R after them (539 trades without small caps). Only after-hours it stayed above zero (+0.19 R, 184 trades). That can be luck: pre-market the same group lost 0.66 R.

First trades, average in R. One R is 1.3 to 1.9% of the price in our four groups of stocks, but only 0.45% for the published rule:

| Period | Large | Pre-market | After-hours | Small-cap gap | Published rule |
|---|---|---|---|---|---|
| Tuning, before costs | +0.02 | 0.00 | -0.01 | 0.00 | +0.14 |
| Tuning, after costs | -0.08 | -0.18 | -0.16 | -0.59 | -1.19 |
| Holdout, before costs | +0.07 | +0.02 | -0.01 | +0.17 | +0.25 |
| Holdout, after costs | -0.03 | -0.15 | -0.16 | -0.40 | -0.85 |

Large stocks in the holdout came closest to earning their costs (-0.03 R, one standard error from zero).

### After a daily loss

One simulated account starts each day with 100,000 USD and holds at most three trades at once, from all four cells. Average day in USD, after costs:

| Rule | Tuning | Holdout | All days | Against A (90% range) | Against A at double cost | Worst 5% of days | Result |
|---|---|---|---|---|---|---|---|
| A: no new trades from -1.50% (today's live rule) | -540 | -271 | -450 |  |  | -2,806 | The benchmark |
| F: close everything at -1.50% | -531 | -255 | -439 | +12 (-17 to +39) | +10 | -2,040 | No difference was shown |
| N: no daily stop | -636 | -361 | -544 | -94 (-127 to -61) | -183 | -3,758 | No difference was shown (the test looks only for gains; it lost more) |
| B: fewer and smaller trades from -0.50% and -1.00%, then as A | -516 | -159 | -397 | +53 (-1 to +100) | +137 | -2,214 | No difference was shown |

C and C2 would add confirmed follow-ups to A. None was confirmed, so both equal A, and C2 gets the registered result "too few days". F, N and B differ from A on 298, 302 and 524 days.

Result of A by cell, then gain or loss against A, in USD a day and in brackets in R a day. Here R is the risk of a full-size trade, so a trade of half the size counts half:

| Rule | Large | Pre-market | After-hours | Small-cap gap |
|---|---|---|---|---|
| A itself | -11 (-0.04) | -91 (-0.61) | -55 (-0.35) | -294 (-0.74) |
| F against A | -1 (0.00) | 0 (0.00) | 0 (0.00) | +12 (+0.03) |
| N against A | -26 (-0.08) | 0 (0.00) | -41 (-0.27) | -27 (-0.07) |
| B against A | +18 (+0.05) | 0 (0.00) | +23 (+0.15) | +11 (+0.03) |

- **Every rule loses money in both periods.** So none could pass, because a better rule must also earn money itself.
- **How much the stop saves depends on the small caps,** which make up 65% of A's loss. Without them N lost 20 USD a day more than A (8 to 32) and F 3. With large stocks alone N made no difference (+2, -5 to +9): there the account lost 84 USD a day and hit -1.50% on only 9% of the days.
- **Cutting back in steps (B) loses less only because it risks less money** (about 17% less). Per dollar at risk it lost 0.20 USD, A 0.19. Without small caps the test does find B better than A (+32 USD a day, +8 to +54). With all four cells the answer depends on one single trade: without its day the test would find B better there too. B still loses money in both accounts.
- **The smallest gain the test would notice** in about 80% of cases: 51 USD a day for F, 62 for N (0.12 R per blocked trade), 95 for B. So a real gain of B's size can go unnoticed.
- **Today's rule does not cap the day at -1.50%.** On its worst 5% of days the account lost 2.8% on average, because open trades run on to their own stops. Closing everything at the line (F) made these days milder (2.0%) at about the same average result.
- **How often the lines were hit** under rule A: -0.50% on 82% of the days, -1.00% on 64%, -1.50% on 45%, -2.50% on 6%. Of the days that touched -1.00%, 25% ended above it. Without small caps the account hit -1.50% on 16% of the days.

### Question 3: the trades after the line

Rule N shows what the stop would block. Average result per trade after costs, with 90% ranges in brackets:

| Trades opened after | Number | Average in R | Average in USD | Difference in R to the same cell and half-hour on days not yet down that far |
|---|---|---|---|---|
| -0.50% | 3,441 | -0.16 (-0.21 to -0.10) | -38 | +0.03 (-0.08 to +0.13) |
| -1.00% | 2,409 | -0.19 (-0.23 to -0.15) | -45 | -0.09 (-0.21 to +0.01) |
| -1.50% | 1,617 | -0.17 (-0.22 to -0.12) | -39 | -0.02 (-0.09 to +0.05) |
| -1.50%, large | 415 | -0.12 (-0.21 to -0.03) | -42 | -0.06 (-0.18 to +0.06) |
| -1.50%, after-hours | 1,093 | -0.16 (-0.22 to -0.11) | -25 | +0.01 (-0.06 to +0.09) |
| -1.50%, small-cap gap | 109 | -0.43 (-0.74 to -0.11) | -168 | -0.24 (-0.98 to +0.37) |

- **Most of these are late trades.** Two thirds of those after -1.50% opened after the close. We also split them by time, but only after seeing the results: in the first hour after the line they did 0.18 R worse than the others (-0.37 to +0.01), in the next three hours 0.17 R better (-0.03 to +0.36), later the same. Both may be chance.
- By cell, only small caps after -0.50% differ clearly, and they did better (+0.75 R, +0.23 to +1.28). Pre-market has no row, because those trades come first in the day.
- Counting all first trades, also those for which the account had no room, the difference after -1.50% is -0.01 R (-0.06 to +0.04, 5,081 trades). The comparison leaves out 35, 10 and 5 trades (in the order of the lines) that have no such partner.
- **On the owner's claim** that re-entering or reversing is often the best move after a sharp stop-out, so that stopping locks in the loss: we found neither. Follow-ups after sharp stop-outs lost 0.11 to 0.75 R. The new trades after the line lost money too, so stopping helped on 204 of the 302 days on which it changed something, and hurt on 98. But we could not show that they were worse than other trades. So with an entry that earns money, the same stop could cost money.

### What follows

- **Follow-up rule:** the evidence supports one rule only, "stand down after a stop-out". That needs one switch, not a table of follow-ups.
- **Daily stop:** no change is proposed. Closing everything (F) made the worst days milder, but the plan asks for a better average from a rule that earns money.
- **Next question:** the entry. Before costs first trades earn less than their costs of 0.10 R (large stocks) to 0.58 R (small caps). None of the stopping and re-entering rules tested here repairs that.
- **Not shown:** anything about follow-ups that start later than 30 minutes after the stop-out, rebounds after very large falls (8 to 12%), our scanner's own signals or the three cases in which our live code reverses. The plan lists [the other limits](preregistration-h131.md#what-this-study-cannot-show).

### Added after publication

Two later reviews of other pages led to these notes (31 December 2026). They change no figure and no verdict.

- **Funds inside "Small-cap gap":** 373 of its 2,931 first trades were in funds, mostly leveraged ones. Before costs they gained 0.57 R (95% range +0.17 to +0.97), the companies lost 0.01 R (-0.14 to +0.13). After the cell's average costs the funds stood at +0.03 R (-0.39 to +0.44), the companies at -0.60 R. The follow-ups lost after costs in both parts, apart from one small group (133 re-entries in funds after sharp stop-outs, held to the session end: +0.13 R). We made this split afterwards, so it is a lead for the next question, not a result.
- **An inaccuracy in the plan:** it calls 12% of the account outside regular hours a live limit. That limit exists only in our simulator and in paper trading. Live allows 20% at any hour. The simulated account keeps the 12% that was registered.

### Also reported

Average price move after a stop-out in R. Positive means back in the direction of the first trade.

| Time after the stop-out | Large, every | Large, sharp | Pre-market, every | Pre-market, sharp | After-hours, every | After-hours, sharp | Small-cap gap, every | Small-cap gap, sharp |
|---|---|---|---|---|---|---|---|---|
| 1 minute | 0.00 | +0.02 | -0.02 | -0.03 | +0.03 | +0.10 | +0.02 | +0.03 |
| 5 minutes | 0.00 | -0.02 | -0.01 | -0.04 | +0.04 | +0.07 | 0.00 | +0.02 |
| 15 minutes | -0.01 | -0.09 | -0.03 | -0.12 | +0.13 | +0.22 | +0.06 | +0.11 |
| 30 minutes | -0.01 | -0.09 | -0.08 | -0.13 | +0.15 | +0.24 | +0.09 | +0.16 |
| To the session end | 0.00 | -0.02 | -0.08 | -0.16 | +0.21 | +0.36 | -0.11 | -0.04 |

- Each row counts only stop-outs with that much time left in the session. Pre-market these are 1,546 of 2,554 after 30 minutes. The last row counts all.
- **After-hours prices came back after sharp stop-outs,** by 0.22 R after 15 minutes (two standard errors from zero) and 0.36 R by the session end, about what a follow-up costs there (0.34 R). But 0.10 R was gone by the next minute's open, and two in three re-entries were stopped out again. Re-entering at once kept 0.07 R before costs and lost 0.25 R after them.
- The registered figures for 15 and 60 seconds are held back for now.
- **Could the best result be more than luck?** Hansen's test finds no sign of it (p = 1.00 for the 80 follow-ups, 0.12 for the daily rules). The deflated Sharpe ratio, for the project's 3,998 trials, is 0.00 and 0.00. The probability of overfitting is 0.00 and 0.00. Here that only means that whatever lost least on one part of the days was always in the better half on the other part.
- **Maximum drawdown,** the deepest fall of the running sum of all days: 323,000 USD with A, 314,000 with F, 384,000 with N, 292,000 with B. It can exceed 100,000 USD, because the account starts fresh every morning. How much the best days add is not given, because every sum is negative.
- **Special cases:** entering on reclaim was the same trade as entering at once in 779 of 7,650 cases, reversing on break in 1,539 of 7,831. The ban on short sales left 1,176 of 10,682 stop-outs without a reversal (616 in small caps) and 71 without a re-entry. Of 35,376 follow-ups held to the session end, 2,478 span a pause of four minutes or more, and 154 end at a price more than five minutes old. For the 32,446 first trades these are 7,132 and 1,139. Every entry minute of a follow-up could be settled.

### Checks and files

- All 112,850 trades of both periods are equal in SQL and NautilusTrader.
- Another program, written independently and only from the plan, found one mistake in question 3: on days with an early close, the first minute after the range was not kept as one group. We corrected this and ran again. Now all verdicts and figures agree. Only question 3 changed, by at most 0.006 R or 0.90 USD.
- All 80 kinds of follow-up with every figure: `docs/evidence/handbook-ablation/h131-arms.csv`.
- [The detailed tables](https://github.com/seathatflowsinourveins/noesis/tree/9bc1f23042ea6a91aa40640c16cf9b464729f4d2/docs/evidence/handbook-ablation/h131-tables) (subgroups, random entries, price moves, daily rules, question 3) and [the code with its 168 tests](https://github.com/seathatflowsinourveins/noesis/tree/9bc1f23042ea6a91aa40640c16cf9b464729f4d2/tests/h131) are kept in a commit outside the main branch, because the study is finished. `trades.sql` there has the registered fingerprint. Groups with fewer than 100 trades are left out of all tables.
- Fingerprints (SHA-256) of the unrounded tables, not of the published files: arms `caa31403a56ca224e1a8be9b38bf3a0adcea770310548a55ca2f20051e56f3b3`, daily stop `512e06882a9e312061a6cb90928604e375e09532f140056de5c8630fde843cc7`, question 3 `3ad0d93321a229bb22a4c435428aa164870ce779bd01402f5ddf07cea3bf2ac0`.

## Changes to the plan

No rule changed. Two registered figures, the prices 15 and 60 seconds after a stop-out, are held back for now (31 December 2026).
