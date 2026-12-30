# H131: results

Status: **costs and tuning days published, holdout still closed.** The plan was [registered](preregistration-h131.md) on 30 December 2026. This page grows in three steps: costs, then the tuning days with both checks, then the holdout. This is research, not trading advice.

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

## Changes to the plan

None.
