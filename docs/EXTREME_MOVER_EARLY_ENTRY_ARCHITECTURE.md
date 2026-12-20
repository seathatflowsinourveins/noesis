# Extreme-Mover Early-Entry Architecture (`noesis`)

> **Governance:** Living architecture & empirical research specification backing [ADR-0042](adr/ADR-0042.md) (building on the 5-pillar foundation in [ADR-0041](adr/ADR-0041.md)), constrained by immutable `src/tier0_sota/risk.py` (`SHA-256: ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`), causal pre-wall PIT (`<= 2026-10-15`), `live_execution_enabled = False`, `paper_only = True`, and `unprotected_shares_count == 0`.

## 1. System Overview & End-to-End Pipeline

The multi-timeframe extreme-mover early-entry system integrates four vertical stages (`M1 -> M2 -> M3 -> M4`) strictly inside Tier-0 upstream engines (`alpaca-py`, `Polars`, `NautilusTrader v2`, Rust `hftbacktest`, `skfolio`, `edgartools`, `Pydantic v2`, `FastMCP`, and `Z3`):

```mermaid
flowchart LR
    M1["M1: Algo Trader Plus 10k RPM REST + Unlimited WS (SIP / BOATS)"] --> BUF["LiveMTFSyncBuffer (1s/5s/15s/1m/5m/15m/1h/1D)"]
    LAKE["Pre-Wall Disk-Z Lake (<= 2026-10-15, PIT Splits & SEC Filings)"] --> M2["M2: Causal Breaking-Point Detection & Nautilus/hftbacktest Playback"]
    BUF --> M2
    M2 --> M3["M3: PIT Quality/Liquidity/Confidence Auto-Leverage (Decimal, FINRA 4210)"]
    M3 --> M4E["M4: Guard Lossless Trailing (4_TIER_LOSSLESS_PROGRESSIVE, 4-Session Stops)"]
    M3 --> M4TV["M4: TV Movers-First Watchlist & FastMCP Advisory Surfacing"]
    M4E --> RSK["Immutable Risk Kernel (risk.py, Z3 5/5 UNSAT)"]
```

## 2. Market-Wide Syncing & Algo Trader Plus 10k RPM Data Plane (`M1`)

- **Decoupled Rate Budgets:** `AlgoTraderPlusBudgeter` (`ALGO_TRADER_PLUS_LIMIT_RPM = 10_000`) in `src/tier0_sota/live/scanner.py` dynamically synchronizes against Alpaca `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, and `Retry-After` headers via a `weakref.WeakSet` response hook, remaining strictly isolated from Trading `ProtectiveExitRateBudget` (`<= 1,000` rpm, `>= 10%` exit reserve).
- **Non-Truncating Pagination & 9+ Year Backfill:** `fetch_stock_bars_paginated`, `fetch_stock_trades_paginated`, and `scripts/backfill_extreme_mover_lake.py` iterate `next_page_token` cleanly across multi-symbol requests (`<= 10,000` bars/trades per page, `<= 1,000` corporate actions per page) and apply causal PIT split/reverse-split factors (`CorporateActionsClient`) reconciled against `/mnt/z/sota-data/prewall-lake/`.
- **Unlimited US Equities WebSocket & 21:00 ET SIP Handoff:** `sync_market_data_streams` and `LiveMTFSyncBuffer` in `src/tier0_sota/live/execution.py` stream US Equities (stocks and ETFs; zero crypto) across `DataFeed.SIP` and `DataFeed.BOATS` (`chunk_size = 1000` / `"*"` wildcard, with `2026-12-06 21:00 ET` 23x5 SIP cutover and `20:00–20:59 ET` BOATS dark-SIP handling) into the canonical 13-column `MTF_SYNC_SCHEMA` (`1s / 5s / 15s / 1m / 5m / 15m / 1h / 1D`) using Polars `group_by_dynamic(..., closed="left", label="left")` (`t_close_ns = timestamp_ns + interval_ns`).
- **Empirical Probe:** On `2026-10-15` `SPY` lake data, `MTF_SYNC_SCHEMA` yields `1,185` MTF rows; a `250,000`-row `join_asof` PIT split adjustment completes in `0.050s`.

## 3. Causal Breaking-Point Detection, Playback & 6-Gate Falsification (`M2`)

- **Sub-Minute Early-Second Detection:** `discovery.detect_early_second_breaking_points` consumes `MTF_SYNC_SCHEMA` across `1s / 5s / 15s / 1m` triggers and `1m..1D` context, strictly pre-filtering `t_close_ns <= as_of_ns` (`enforce_prewall=True` default for historical studies; `enforce_prewall=False` strictly for post-wall live WS stream evaluation) and classifying:
  - `EARLY_IGNITION` (initial causal volume impulse + directional displacement before critical breakout)
  - `CRITICAL_BREAKOUT` (breakout across prior 20-day / session critical boundary)
  - `POST_CRITICAL_CONTINUATION` (confirmed continuation impulses after critical breakout)
- **Historical Extreme-Mover Template Calibration (`<= 2026-10-15`):**
  - **`SLGL` Micro-Cap / Rule-612 & Reverse-Split Template:**
    - `2024-07-25` climax (`$0.60 -> $0.4499`, `15,033,429` volume)
    - `2024-12-23` sub-dollar Rule-612 crossing (`265` 1m bars `$0.406..$2.00`, `18,376,178` volume): emits `5` breaking-point signals (`EARLY_IGNITION`, `CRITICAL_BREAKOUT`, `3x POST_CRITICAL_CONTINUATION`), `rule612_boundary_crossed=True`, `8` `NautilusTrader v2 BacktestEngine` fills with `0` sub-penny fills `>= $1.00` (and `$0.0001` ticks preserved `< $1.00`), `unprotected_shares=0`.
    - `2025-05-02` / `2025-05-05` 1-for-10 reverse split (`$0.7748 -> $0.73` -> `$7.1067 -> $4.42`, `pit_split_adjusted=True`, `unprotected_shares=0`).
  - **`MRNA` Liquid Leader Template:**
    - `2026-08-19`: `802` 1m bars (`$116.02 -> $174.38`, `199,282,748` volume) + `published-orb/2026-08-19_0937.parquet` (`38,462` trades, `14,266` quotes) -> `1s` `NautilusTrader v2` replay (`2` fills, `unprotected_shares=0`) + Rust `hftbacktest` `RiskAdverseQueueModel` (`1,520,660` events, `19/20` passive fills, `fill_rate=0.95`, `markout_bps=+117.115`).
- **6-Gate Statistical Falsification (`research.evaluate_early_second_six_gate_falsification`):** Evaluates `LONG`, `SHORT`, and `COMBINED` independently across: (1) `hftbacktest` L1 queue markout (`min_l1_fills=16`), (2) `1x` & `2x` TCA cost survival, (3) `skfolio` `8/3` CPCV (`21` OOS paths `>= 16`, `cpcv_min_samples=48`), (4) `DSR >= 0.95` & `PBO < 0.50`, (5) Hansen `SPA p < 0.05`, and (6) Newey-West HAC `t`-stat vs HLZ hurdle.

## 4. PIT Quality & Confidence Auto-Leverage Model (`M3`)

- **Point-in-Time Fundamental & Liquidity Discipline:** `conviction.build_pit_fundamental_and_liquidity_profiles_from_frames` enforces `sec_accepted_ns <= min(as_of_ns, end_of_utc_day_ns(as_of_date))` and `known_from < as_of_date` (`<= 2026-10-15`), flagging dilution shelf filings (`S-1`, `S-3`, `S-3ASR`, `F-1`, `F-3`, `F-3ASR`, `424B1..5`, `EFFECT`) and Foreign Private Issuer float gaps.
- **Exact-`Decimal` Empirical-Bayes & Risk-Bounded Sizing:** `evaluate_symbol_opportunity_confidence` and `resolve_quality_confidence_auto_leverage` calibrate sizing strictly within `risk.py` (`initial_tranche_leverage <= Decimal("1.00")`, `-1.50%` daily drawdown fuse, FINRA 4210 `0.75` long / `0.90` short floors on leveraged ETFs, RTH house-money pyramid `<= 4.00x` after `BE+fee` lock, `15:50 ET` Reg-T trim `<= 2.00x`):
  - `MRNA` (`2026-10-15` PIT lake): `MAX_AUTO_LEVERAGE_EXTREME_VOLUME` (`confidence=0.933963`, `quality=95.7650`, `initial=0.9555`, `max=4.0000`, `TIER_1`, `sec_float=$9.90B`, `sec_shares=399,235,889`)
  - `NTNX`: `MAX_AUTO_LEVERAGE_EXTREME_VOLUME` (`confidence=0.926746`, `max=4.0000`)
  - `SUNB`: `STANDARD_CONVICTION` (`confidence=0.801678`, `max=2.00`)
  - `SLGL`: `SCARCE_OR_LOW_CONFIDENCE` (`confidence=0.220145`, `quality=16.7908`, `max=0.1797 <= 0.50`, `TIER_3 qty=1`)
  - `HONA` (`77` sessions < `100`): `SCARCE_OR_LOW_CONFIDENCE` (`confidence=0.119395`, `max=0.2016 <= 0.50`, `TIER_3 qty=1`)

## 5. Lossless Trailing Integration, Watchlist Ranking & MCP Surfacing (`M4`)

- **End-to-End `Guard` & Pyramid Wiring (`src/tier0_sota/live/execution.py`):**
  - `evaluate_live_mtf_early_second_signals` bridges `LiveMTFSyncBuffer` -> `detect_early_second_breaking_points` -> `evaluate_symbol_opportunity_confidence` -> `resolve_quality_confidence_auto_leverage` (`enforce_prewall=False` in live WS `run_execution` loops; `enforce_prewall=True` default for historical playback).
  - `Guard` carries `lossless_trailing_profile="4_TIER_LOSSLESS_PROGRESSIVE"`, `early_second_stage`, `mtf_sync_score`, and `auto_leverage_decision`, serializing them via `to_position_snapshot(session)` with 4-session stop profiles (`RTH` `STOP_MARKET` `0bp`; `PRE_MARKET`/`AFTER_HOURS` `STOP_LIMIT` `35bp`; `OVERNIGHT` `STOP_LIMIT` `50bp`) and `unprotected_shares_count == 0`.
  - `_pyramid_in_memory_preflight_reason` and `execute_house_money_pyramid_tranche` enforce `AutoLeverageDecision`: `SCARCE_OR_LOW_CONFIDENCE`, `DISARMED`, and leveraged/inverse ETFs are disarmed (`AUTO_LEVERAGE_PYRAMID_DISARMED`), while `MRNA`-caliber RTH entries and `PRE_MARKET` entries with `arm_rth_pyramid_on_open=True` scale after `BE+fee` lock up to `max_permitted_leverage` / `rth_pyramid_target_mult`.
  - `PendingReverseCandidate` forwards `early_second_stage`, `mtf_sync_score`, `lossless_trailing_profile`, and `auto_leverage_decision` across flatten-first climax reversals.
- **TradingView Watchlist Ranking & FastMCP (`src/tier0_sota/tv/tickets.py`, `scripts/nautilus_mcp_server.py`):**
  - `_build_order_level_row`, `build_half_auto_tickets`, `render_tv_movers_first_watchlist`, and `build_tv_watchlist_sync_payload` surface all 7 M4 ranking fields (`early_second_stage`, `mtf_sync_score`, `symbol_quality_score`, `confidence_score`, `auto_leverage_tier`, `max_permitted_leverage`, `lossless_trailing_profile`) and prioritize `MRNA`-caliber profiles ahead of weaker setups via `_sort_by_m4_priority` while preserving legacy insertion order and pinning `zero_cdp=True`, `paper_only=True`, `semi_auto_confirmed=False`, `live_execution_enabled=False`, `qty=1`.
  - `scripts/nautilus_mcp_server.py` (`11/11` read-only FastMCP tools) surfaces `lossless_trailing_profile` and M2/M3/M4 ranking across `get_engine_backbone_status`, `get_live_watchlist_manifest` and `rank_symbols_advisory` (with graceful bar-derived fallback when optional PIT tables are absent).

### Per-symbol protection and re-entry

**Live Tier 1** under [ADR-0029](adr/ADR-0029.md) covers unattended protection
and exits on owner-opened positions and their lineage. From first fill to
confirmed flat, require `unprotected_shares_count == 0`. Adapt the trail to
the symbol's volatility, spread, session and calibrated noise floor. Lossless
means continuous protection. Slippage and losses remain possible. A stop
breach takes precedence over a discretionary cut. Both use the existing exit
ladder, which retains control of any resting protective order.

**Before the first profit lock**, while shares are filled, `lock_tier == 0`
and gain protection is unarmed, [Guard](../src/tier0_sota/live/execution.py)
enforces `LIVE` exclusion on `EARLY_BELOW_ENTRY_V1` under
[ADR-0037](adr/ADR-0037.md). `LIVE` positions, adopted positions, and `PAPER`
positions with `TIER0_PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENABLED` off keep the
[non-noise cut](adr/ADR-0037.md) (requiring three adverse prints beyond the
symbol's calibrated trail, or one print with an opposing macro regime).
Harness-opened `PAPER` positions with the flag on may use
`EARLY_BELOW_ENTRY_V1` after a five-second settle grace, using a fresh NBBO
spread, measured spread or session fallback tolerance (vetoed when a fresh bid
is above a long fill or a fresh ask is below a short fill) and requiring two
adverse prints, an opposing macro regime or twice the spread tolerance. Neither
path modifies a resting broker stop; both route exits through the exit ladder.

**At a climax**, flatten first and verify broker flatness before admitting
an opposing leg. Prefer a verified easy-to-borrow (ETB) short. Otherwise
consider a long inverse ETF from [the routing map](../src/tier0_sota/live/paper_farm.py),
where `SQQQ` remains the fallback alongside existing `NVDS` (with `SOXS` for
semiconductor sector hints). Check the target's own quote, session eligibility
and opposing positions. Rapid auto re-entry requires fresh admission after the
lane cooldown, and an adverse cut gets the loss cooldown. Keep
`LIVE_EXECUTION_ENABLED=false` by default and autonomous Live Tier 3
owner-gated. The one-share E2E stage keeps sizing flags off under
[ADR-0045](adr/ADR-0045.md).

**After the exit**, fully autonomous 24/5 PAPER lanes remain ungated by
live merit and use upstream OSI strategy libraries. The linked handbook
learning section in [COMPOUNDING_SELF_REFLECTION_LOOP.md](COMPOUNDING_SELF_REFLECTION_LOOP.md#how-a-losing-preset-changes-the-handbook)
is **planned, not running** (no paper profit or loss may change a preset until
the paper ledger is reconciled with the broker by execution id): both host
compounding loops (`tier0-early-mover-compound` and `tier0-compounding-loop`)
are frozen (skipped by `ConditionPathExists=/etc/noesis/item111-d5-research-authorized`)
and do not write served tuning or calibration files, and fitting uses data up
to `2026-10-01` with `2026-10-02` to `2026-10-15` not read (exposed and closed
to further reads). JEV Trader stays in shadow while the planned thin wrapper
moves evaluation and non-deterministic reflection to Inspect AI, DSPy and GEPA.
