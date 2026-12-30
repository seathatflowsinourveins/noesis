# H131: results

Status: **costs measured, no result computed yet.** The plan was [registered](preregistration-h131.md) on 30 December 2026. This page grows in three steps: costs, then the tuning days with both checks, then the holdout. This is research, not trading advice.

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

## Changes to the plan

None.
