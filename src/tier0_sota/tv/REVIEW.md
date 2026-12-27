# TradingView & Pine v6 Fail-Closed Review Contract (`src/tier0_sota/tv/`)

Folder-scoped review contract for Claude Code `/code-review`, `/eval-builder`, and opposite-family reviewers whenever files under `src/tier0_sota/tv/` (or paired Pine v6 contracts under `pine/**/*.pine`) are modified. Inherits all root invariants in `REVIEW.md` and enforces the stricter TradingView, Pine v6, and execution-boundary checks below.

## Severity & Merge Policy

- **P0 / P1 (block before merge).** Block duplicated indicator math, Pine repainting, lookahead, a risk kernel change, SSR bypass, any relaxation of the paper-only flags, absent quote or borrow evidence, unmodelled non-fills, significance claims below the local sample floor, or violation of section 8.
- **P2 (Fix or Explicitly Track):** Missing negative-control boundary tests, schema pin documentation lag, or non-blocking telemetry wording drift.

## Fail-Closed Review Checklist

### 1. Pine v6 sources and scope

- Check the imports on lines 8–11 of `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` against [TradingView/ta/14](https://www.tradingview.com/script/BICzyhq0-ta/), [TradingView/TechnicalRating/3](https://www.tradingview.com/script/jDWyb5PG-TechnicalRating/), [TradingView/RelativeValue/3](https://www.tradingview.com/script/cZnSLls2-RelativeValue/) and the community library [PineCoders/Time/5](https://www.tradingview.com/script/tyeeNU9I-Time/). Check the release notes for each version. Native `ta.vwap` is a Pine built-in. Thresholds, combinations of signals and pane sizes are local decisions.
- Reject Python copies of indicator primitives already available from the pinned upstreams. See `rules/zero_self_invention.yml` and the [Pine v6 reference](https://www.tradingview.com/pine-script-reference/v6/).
- The [local MIT catalog](../../../tests/tv_pack_fixtures.py) checks names offline. Match it to the [release](https://github.com/paulieb89/pinescript-mcp/tree/f1edba9bbe7b42f3d0ce2ce40644d256ea70b1f0) and retain its [license](https://github.com/paulieb89/pinescript-mcp/blob/f1edba9bbe7b42f3d0ce2ce40644d256ea70b1f0/LICENSE). The [server package](https://github.com/paulieb89/pinescript-mcp/blob/f1edba9bbe7b42f3d0ce2ce40644d256ea70b1f0/pyproject.toml) pins dependencies affected by [MCP](https://github.com/modelcontextprotocol/python-sdk/security/advisories/GHSA-jpw9-pfvf-9f58), [FastMCP](https://github.com/advisories/GHSA-7xgj-8392-5q4r) and [Starlette](https://github.com/advisories/GHSA-82w8-qh3p-5jfq) advisories. Keep the server out of CI.
- Only a matching TradingView compiler result proves compilation.

#### TradingView MCP access

Under [ADR-0027](../../../docs/adr/ADR-0027.md#tradingview-mcp-access-and-limits), only the owner may configure the [TradingView Cloud MCP](https://www.tradingview.com/mcp/docs/) in a personal interactive client outside both repositories. Limit use to inspecting chart data for the owner. Disable model training and check the effective permissions before use.

- Verify that `lane-tv`, [`tv.mcp.json`](../../../.claude/mcp-lanes/tv.mcp.json), research plugins and shared profiles grant no TradingView access to bots, workers or subagents. Keep the retired `pinescript-mcp` server out of all lanes, CI and replay setup.
- Never share credentials or use a multi-user bot, workplace research workflow or CDP. Never store, share or bulk-download MCP data, collect it into datasets or use it to train models. Keep it out of Sim, Paper, compounding manifests and all trading decisions. No TradingView input may reach paper or live orders.
- Keep the governed layouts and alert `357055160` unchanged. Prefix agent-created alerts with `[T0-LIVE]`. Require **no webhook** on any alert an agent creates or edits. Check [alert restrictions](https://www.tradingview.com/mcp/docs/#create_alert) separately from sign-in.

Verify that `tv-pine-specialist` and both `claude-lane` launchers deny all 15 tools below by exact name, including the five Paper Trading reads. These safeguards grant no access. Recheck the list when the catalog changes.

- `mcp__tradingview__delete_watchlist`
- `mcp__tradingview__remove_from_watchlist`
- `mcp__tradingview__delete_alert`
- `mcp__tradingview__initiate_paper_account`
- `mcp__tradingview__create_paper_account`
- `mcp__tradingview__place_paper_order`
- `mcp__tradingview__modify_paper_order`
- `mcp__tradingview__cancel_paper_orders`
- `mcp__tradingview__close_paper_positions`
- `mcp__tradingview__update_paper_position_brackets`
- `mcp__tradingview__list_paper_accounts`
- `mcp__tradingview__get_paper_account_summary`
- `mcp__tradingview__list_paper_orders`
- `mcp__tradingview__list_paper_positions`
- `mcp__tradingview__list_paper_trades`

### 2. Confirmed bars and higher timeframes

- For a strictly higher timeframe, TradingView [documents](https://www.tradingview.com/pine-script-docs/concepts/repainting/) a one-bar history offset on each requested series with `barmerge.lookahead_on`. Reject unshifted lookahead. Reject unconditional `expr[1]` with `barmerge.lookahead_off` in higher-timeframe `request.security()` calls. Check equal-timeframe and tick-chart paths separately.
- The frozen companion uses two local realtime-dependent offsets with `lookahead_off`. The higher-timeframe values inform agreement and sizing telemetry only. Keep `mtf_delays_ignition=false`. Require historical, realtime and reload comparisons at timeframe transitions before claiming equivalent behavior. Static source tests do not establish this.
- Respect the [lower-timeframe API](https://www.tradingview.com/pine-script-docs/concepts/other-timeframes-and-data/). Gate chart alerts on `barstate.isconfirmed`.
- The companion declares an `indicator`. Its three `alertcondition` entries are display signals. Review bar-close gating, cooldown and alert frequency together. Keep strategies and orders out of the companion.

### 3. Reg-NMS Rule 612 Tick Rounding & Immutable Risk Kernel
- `src/tier0_sota/risk.py` MUST remain byte-immutable at SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` (`just z3` -> `Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1`).
- The following grid and stop cap are local controls. Check the [SEC relief order](https://www.sec.gov/files/rules/exorders/2026/34-105656.pdf#page=5) before changing scope or dates. Use `_risk.quantize_rule_612` with exact `Decimal` arithmetic.
  - Sub-penny `$0.0001` tick grid strictly below `$1.00`.
  - Penny `$0.01` tick grid at or above `$1.00`.
- Reject off-grid sub-penny prices `>= $1.00` (e.g., `$1.011`), floating-point quantization drift, and stop/collar distances violating the `<= 2.00%` risk cap.

### 4. Short-sale restrictions and local safeguards

- A `SELL` message in the chart is a display label. It carries no borrow evidence and cannot authorize a short sale. Review short-entry candidates separately in [scanner.py](../live/scanner.py) and [execution.py](../live/execution.py).
- [SEC Rule 201 guidance](https://www.sec.gov/rules-regulations/staff-guidance/trading-markets-frequently-asked-questions-7) describes the 10% regular-hours decline trigger and the price restriction for the rest of that day and the next trading day while a national best bid is available. The local XNYS calendar, Decimal arithmetic and persisted carry-over are implementation choices. Check the [boundary and holiday tests](../../../tests/test_wave15_ssr_and_ibkr_routing.py).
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
- For off-hours staging, preserve the local `STOP_LIMIT` scenario and positive collar. [Alpaca's extended-hours rules](https://docs.alpaca.markets/us/docs/orders-at-alpaca) allow limit orders with DAY or GTC. Never treat a staged stop-limit as an accepted order, protected quantity or fill. Keep it in the simulator.
- Post-alert evaluation, simulation parity, and TCA attribution MUST explicitly account for:
  1. Real SIP NBBO half-spread / bid-ask crossing costs,
  2. Short borrow availability / ETB rejection and SSR uptick constraints, and
  3. **Collared `STOP_LIMIT` non-fill outcomes** (when price gaps past the limit collar, the stop triggers without filling and leaves residual unhedged exposure; never silently book a fantasy fill at the stop trigger price).

### 7. Track evaluation and evidence

- Apply [ADR-0056](../../../docs/adr/ADR-0056.md) per track. Require at least 30 mature real-SIP alerts across at least 20 NYSE sessions and at least 60% coverage. Require both `0 <= CPCV PBO < 0.50` and `DSR >= 0.95`. Keep the full six-gate evaluation separate.
- The 30-alert floor is a project review threshold. It cannot establish statistical significance. Label immature results, preserve the denominators and keep promotion locked when evidence is missing.
- Preserve pre-wall PIT sealing (`FIT <= 2026-10-01`, sealed holdout `2026-10-02..2026-10-15`, causal wall `2026-10-15`) with zero future-bar leakage.

### 8. P1 blocking gate for the two-pane chart

These measurements are desk policy for the `1s` and `1m` views. Check the actual saved layout in Supercharts. Use a full-window image with identity, balances and order details hidden. An absent image leaves the layout unverified.
Run [the tick-chart guard](../../../tests/test_w61_pine_isticks_guard.py) before checking the saved layout.

1. Give the price pane at least 65% of chart height. Keep native `STD;VWAP` as the only VWAP line. Leave `i_plot_vwap=false` and `i_show_card=false`. Keep the Session Volume Profile on the right at up to 20% width. Overlay native volume at the bottom of the price pane with a target height of 15% and a maximum of 20%.
2. Use one lower pane, at most 35% high, containing only `STD;Volume%1Delta`. [Volume Delta](https://www.tradingview.com/support/solutions/43000725057-volume-delta/) estimates pressure from intrabar prices and volume. Do not interpret it as a venue trade classification. Keep Technical Ratings and Relative Volume at Time out of lower panes.
3. Collapse the trading drawer. Confirm candles and labels remain legible, the price scale has no duplicate VWAP badge, and no text is clipped. Verify the watchlist separately. [Layouts, watchlists and alerts have separate state](https://www.tradingview.com/support/solutions/43000692404-layouts-charts-drawings-indicators-and-their-interaction/).
4. The [MCP tools](https://www.tradingview.com/mcp/docs/) do not arrange panes. `create_alert` accepts simple price conditions. Review the three Pine conditions in the [chart alert UI](https://www.tradingview.com/pine-script-docs/concepts/alerts/). Check script, inputs, symbol, interval and bar-close frequency. Recreate affected alerts after a change because existing alerts keep a snapshot. Leave webhooks and broker connections off. Check active state and delivery separately.

### 9. Workspace data exports

The [tagged grid manifest](https://github.com/openbq-org/finos-workspace-plugins/blob/6dd7a6542bb3f08f59744b09aca8cc11523ecc40/ag-grid/package.json) names a private package with enterprise dependencies.
Keep `plugin` null in the TV cockpit and `plugins` empty in both TV summaries.
Check that rows and the catalog links survive. A catalog URL alone supplies no evidence of a running endpoint or an installed widget.

## Required Verification Commands

`just pine-ci` runs three suites against the checked-in MIT catalog. The console's `tv_pine_ci`
adds the tick-chart guard and runs all four suites directly with
[uv offline mode](https://docs.astral.sh/uv/reference/cli/#uv-run--offline).

```bash
shasum -a 256 src/tier0_sota/risk.py
uv run --offline --no-sync pytest -q tests/test_tv_pine_v6_and_bridge.py tests/test_zero_self_invention_strategies.py tests/test_wave38_tv_ta14_and_layout_manifest.py tests/test_w61_pine_isticks_guard.py
just tv-e2e
uv run --no-sync pytest -q tests/test_tv* tests/test_sota_upstream_convergence_gate.py
uv run --no-sync python scripts/sota_upstream_convergence_gate.py --report-only --json
uv run --no-sync ruff check src/tier0_sota/tv/ && uv run --no-sync ruff format --check src/tier0_sota/tv/
uv run --no-sync ty check src/tier0_sota/tv/
ast-grep scan --config sgconfig.yml --threads 4 < /dev/null
gitleaks dir --redact --config .gitleaks.toml --no-banner .
```
