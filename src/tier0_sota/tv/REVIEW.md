# TradingView & Pine v6 Fail-Closed Review Contract (`src/tier0_sota/tv/`)

Folder-scoped review contract for Claude Code `/code-review`, `/eval-builder`, and opposite-family reviewers whenever files under `src/tier0_sota/tv/` (or paired Pine v6 contracts under `pine/**/*.pine`) are modified. Inherits all root invariants in `REVIEW.md` and enforces the stricter TradingView, Pine v6, and execution-boundary checks below.

## Severity & Merge Policy

- **P0 / P1 (Block Before Merge):** Any self-invented TA indicator math replacing official Pine v6 or NautilusTrader/ML4T upstreams, non-causal `request.security()` / repainting leak, Rule 612 rounding or `risk.py` mutation, SEC Reg SHO Rule 201 SSR bypass, `semi_auto_confirmed != false`, `order_eligible != False`, `paper_only != True`, `LIVE_EXECUTION_ENABLED != "false"`, missing SIP NBBO/borrow/SSR or collared `STOP_LIMIT` non-fill accounting, promotion/significance claims below `mature_n >= 30`, OR any violation of **Section 8 (Real SOTA Substance Over Name-Only Compliance — Institutional 2-Pane Chart Readability & Anti-Lagging Gates)**.
- **P2 (Fix or Explicitly Track):** Missing negative-control boundary tests, schema pin documentation lag, or non-blocking telemetry wording drift.

## Fail-Closed Review Checklist

### 1. Zero Self-Invented TA Math vs Official Pine v6 Upstreams
- All Pine scripts MUST pin `//@version=6` and source indicator math exclusively from official TradingView Pine v6 libraries and built-in studies:
  - Official Pine v6 libraries: `TradingView/ta/14`, `TradingView/TechnicalRating/3`, `TradingView/RelativeValue/3`, and `PineCoders/Time/5` (all admitted in `upstream-map.toml`).
  - Official TradingView built-in studies (distinct from library imports): `STD;VWAP`, `STD;Relative%1Volume%1at%1Time`, `STD;UP_DOWN_Volume`, `STD;Technical%1Ratings`, plus native Pine `ta.*` functions.
- Reject hand-rolled Python TA indicators (custom VWAP accumulators, True Range loops, custom RVOL/TechnicalRating clones) across `src/tier0_sota/tv/` and `src/tier0_sota/live/` when upstream `TradingView/ta/10`, `TradingView/TechnicalRating/3`, `NautilusTrader v2`, or `ml4t-engineer` provides the primitive (`ast-grep` rules `no-handrolled-vwap-or-true-range-loop` and `no-banned-library-import` banning `talib`, `pandas_ta`, `tradingview_ta`, `pynecore`).
- Pine validation uses official TradingView Streamable HTTP MCP (`https://mcp.tradingview.com/mcp`, OAuth 2.1, zero CDP `:9223`) or offline MIT `pinescript-mcp==0.7.7` (`ADR-0027`).

### 2. Strictly Causal `request.security()` & Non-Repainting Invariants
- Every new or modified higher-timeframe `request.security()` call MUST use one of TradingView's two zero-divergence, non-repainting Pine v6 idioms:
  1. **Shifted-lookahead idiom:** `request.security(sym, tf, expr[1], gaps=barmerge.gaps_off, lookahead=barmerge.lookahead_on)` with an explicit `[1]` historical offset on EVERY series/tuple element.
  2. **Double-shifted realtime idiom:** `request.security(sym, tf, expr[barstate.isrealtime ? 1 : 0], gaps=barmerge.gaps_off, lookahead=barmerge.lookahead_off)[barstate.isrealtime ? 0 : 1]` (both inner AND outer `barstate.isrealtime` shifts so historical and realtime bars align identically at HTF boundaries).
- *(Retirement invariant: all four legacy monolithic `pine/tier0_*.pine` files are retired; `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` is the sole canonical Pine v6 companion and enforces the double-shifted realtime idiom with `mtf_delays_ignition=false`.)*
- Reject unshifted `barmerge.lookahead_on` (without an explicit `[1]` offset on every returned element), and reject unconditional `expr[1]` paired with `barmerge.lookahead_off` (which diverges historical `N-2` vs realtime `N-1`).
- Lower-timeframe `request.security_lower_tf(symbol, timeframe, expression, ignore_invalid_symbol, currency, ignore_invalid_timeframe, calc_bars_count)` does not accept `gaps=` or `lookahead=` parameters; downstream signal/alert evaluation MUST gate on `barstate.isconfirmed`.
- Strategy headers MUST preserve `calc_on_every_tick=false` and `process_orders_on_close=false`; reject any intrabar unconfirmed alert emission or future-bar look-ahead.

### 3. Reg-NMS Rule 612 Tick Rounding & Immutable Risk Kernel
- `src/tier0_sota/risk.py` MUST remain byte-immutable at SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` (`just z3` -> `Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1`).
- Every entry, stop, limit, collar, and trailing price computed in `bridge.py`, `tickets.py`, or `publisher.py` MUST quantize via `_risk.quantize_rule_612` using exact `Decimal` arithmetic:
  - Sub-penny `$0.0001` tick grid strictly below `$1.00`.
  - Penny `$0.01` tick grid at or above `$1.00`.
- Reject off-grid sub-penny prices `>= $1.00` (e.g., `$1.011`), floating-point quantization drift, and stop/collar distances violating the `<= 2.00%` risk cap.

### 4. SEC Reg SHO Rule 201 SSR (`T -> T+1`) Fail-Closed Short Gating
- Short (`SELL`) alerts, tickets, and staged presets MUST enforce SEC Reg SHO Rule 201 SSR (`T -> T+1` XNYS session carry-over via `date_to_session(..., direction="next")` — single advance on non-session dates; RTH-only `-10.0%` exact `Decimal` trigger surviving into `AFTER_HOURS`).
- Missing, explicit `null` (`"ssr_active_symbols": null`), malformed (`^\d{4}-\d{2}-\d{2}$` with zero `[:10]` truncation), or corrupt SSR ledgers/manifests MUST fail closed on short entries while NEVER blocking longs or protective exits.
- Ignore any untrusted row-dict `ssr_uptick_exempt` override.

### 5. Semi-Auto Staging, Advisory Boundary & Paper-Only Airgap
- Every TV alert, staged preset (`bridge.py`, `tickets.py`, `audit_status.py`, `schema_v1.json`, `staged_preset_v1.schema.json`), and governed publication artifact (`publisher.py` with `verify_schema_pins` SHA-256 verification) MUST enforce:
  - `semi_auto_confirmed=false` (strict Python `is False` on persisted presets, rejecting `True`, truthy ints, strings, or `None`; staged semi-auto presets locked to `qty == 1`).
  - `order_eligible=False` (`Literal[False]` immutable across all advisory, ranking, pre-gate, and after-alert surfaces — never `True` or `None`).
  - `paper_only=True` (strict `is True`) and `LIVE_EXECUTION_ENABLED="false"` fail-closed default.
  - Hard refusal of live broker endpoints (`api.alpaca.markets`) and forbidden live broker ports (`4001`, `7496`, `8798`, `8796`) via `refuse_live_endpoints`, with `MAC_BROKER_PORTS=0`.
- Strict JSON decoding MUST reject duplicate object keys (`_unique_object`), non-finite numbers (`NaN`/`Infinity`), and schema SHA-256 pin drift (`SCHEMA_PINS`).

### 6. Real SIP NBBO Spread, Borrow/ETB, SSR & Collared `STOP_LIMIT` Non-Fill Accounting
- Short (`SELL`) presets MUST require fresh, affirmative venue borrow evidence (`shortable is True` and `easy_to_borrow is True`, matching venue `borrow_source`, valid non-stale and non-future `borrow_as_of_utc`) and real SIP NBBO quote freshness (`0 <= age_s <= 5` on active SSR/repeg paths; reject synthetic, zero, inverted, or stale quotes).
- Off-hours sessions (`PRE_MARKET`, `AFTER_HOURS`, `OVERNIGHT`) MUST enforce `order_type == "STOP_LIMIT"` with strictly positive `limit_collar_bps > 0` (`bridge.py`, `publisher.py`, `schema_v1.json`).
- Post-alert evaluation, simulation parity, and TCA attribution MUST explicitly account for:
  1. Real SIP NBBO half-spread / bid-ask crossing costs,
  2. Short borrow availability / ETB rejection and SSR uptick constraints, and
  3. **Collared `STOP_LIMIT` non-fill outcomes** (when price gaps past the limit collar, the stop triggers without filling and leaves residual unhedged exposure; never silently book a fantasy fill at the stop trigger price).

### 7. Statistical Floors (`mature_n >= 30`) & Causal Evidence Integrity
- Any alert-after performance table, cohort hit rate, expectancy estimate, calibration adjustment, or promotion/demotion gate MUST require **`mature_n >= 30`** matured observations before claiming statistical significance, edge, or promotion readiness.
- Cohorts with `mature_n < 30` MUST be labeled insufficient-sample / immature and fail closed against automatic promotion or parameter locking.
- Preserve pre-wall PIT sealing (`FIT <= 2026-10-01`, sealed holdout `2026-10-02..2026-10-15`, causal wall `2026-10-15`) with zero future-bar leakage.

### 8. P1 Blocking Gate: Real SOTA Substance Over Name-Only Compliance (Institutional Chart Readability & Anti-Lagging Gates)
Using official upstream library names or compiling with `0` errors is **NEVER** sufficient for `APPROVE`. All peers, verifiers, and future sessions MUST enforce the **Institutional 2-Pane Early-Ignition Layout Contract** by full-window pixel inspection and reject any violation (`REQUEST_CHANGES`, P1). Run `tests/test_w61_pine_isticks_guard.py` to verify the tick-chart and confirmed-bar guards.
- **Unobstructed Price Pane (`price_pane_height >= 65%`):** Price candles MUST occupy at least `65%` of vertical chart height. Never crush price into `< 50%` height behind stacked sub-panes or an expanded idle Trading Panel drawer.
- **Strictly `max_lower_subpanes <= 1` (`STD;Volume%1Delta` ONLY on `1s`/`1m` execution charts):** Pane 1 (`<= 35%` height) holds ONLY official **`STD;Volume%1Delta`** for crisp, immediate intrabar orderflow sweeps.
- **Zero Default Overlay Tables/Cards Covering Candles (`i_show_card=false`):** `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` MUST default `i_show_card = input.bool(false, ...)` (opt-in only). Giant status tables covering live price candles are an automatic P1 block.
- **Zero Duplicate VWAP Lines (`i_plot_vwap=false`):** `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` MUST default `i_plot_vwap = input.bool(false, ...)` and gate `plot(i_plot_vwap ? vwap_val : na, ...)` so official `STD;VWAP` is the single VWAP line & price-axis badge on Pane 0.
- **Compact Right-Aligned `SVP` (`width <= 20%`) + Native Bottom-Overlay `STD;Volume`:** Official `Session Volume Profile` MUST be right-aligned at `<= 20%` width so POC/VAH/VAL frame price without smearing across candles, paired with native `STD;Volume` anchored as a compact Pane 0 bottom overlay (`<= 15%`).
- **Zero Lagging `Technicals` or Cumulative Brick-Wall `Rel vol` Sub-Panes on `1s`/`1m` Execution Charts:** Official **`STD;Technical%1Ratings`** (26-oscillator post-impulse consensus) and **`STD;Relative%1Volume%1at%1Time`** (cumulative daily brick-wall histogram) are **FORBIDDEN** as lower chart sub-panes on `1s`/`1m` early-ignition execution charts — they belong strictly in **Data Window / Pine Screener** agreement columns (`T0_TA14_*`).
- **Workspace Hygiene:** Collapse idle Trading Panel drawers (`Paper Trading` stays connected `$100,000.00`, `0` orders/positions, 1-click expandable) and default the right sidebar to the live ranked movers watchlist (`tier0_sota_rth_movers_live`).
- **Mandatory Pixel-Level CV Visual-Readability Verification:** Any live chart, TradingView layout, or dashboard UI deliverable MUST be verified via full-window screenshot inspection with `read_file` confirming pixel-level readability (zero clutter, zero candle overlap, zero horizontal truncation `overflowPx=0`, zero duplicate axis lines, zero lagging sub-panes). Claims based solely on `"compiled 0 errors"` or `"uses official upstream library"` MUST be rejected fail-closed.

## Required Verification Commands

```bash
shasum -a 256 src/tier0_sota/risk.py
just pine-ci
just tv-e2e
uv run --no-sync pytest -q tests/test_tv* tests/test_sota_upstream_convergence_gate.py
uv run --no-sync python scripts/sota_upstream_convergence_gate.py --report-only --json
uv run --no-sync ruff check src/tier0_sota/tv/ && uv run --no-sync ruff format --check src/tier0_sota/tv/
uv run --no-sync ty check src/tier0_sota/tv/
ast-grep scan --config sgconfig.yml --threads 4 < /dev/null
gitleaks detect --no-git --source . --config .gitleaks.toml --no-banner
```
