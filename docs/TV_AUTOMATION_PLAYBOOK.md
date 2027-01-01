# Tier-0 SOTA TradingView Automation Playbook

Display-only single-script pure-upstream Pine v6 companion (`141` LOC, `13/16` plot slots, `0` custom indicators, `i_show_card = false`, `i_plot_vwap = false`) enforcing the Institutional 2-Pane Early-Ignition Layout Contract (`Pane 0 >= 65%`: single `STD;VWAP`, compact right-aligned `SVP <= 20%`, native bottom-overlay `STD;Volume`, companion markers + `Pane 1 <= 35%` sole lower sub-pane: `STD;Volume%1Delta`; `STD;Technical%1Ratings` & `STD;Relative%1Volume%1at%1Time` strictly Data Window / Screener only) + Half-Automation order ticket staging & paper-only / Tier-2 live confirmation bridge (`semi_auto_confirmed = false`, `qty = 1`, `paper_only = true` for Paper Farm, `live_execution_enabled = false` for Tier-3 autonomous live, zero CDP `:9223`, zero hard-refused live endpoints). Governed by [ADR-0010](adr/ADR-0010.md), [ADR-0020](adr/ADR-0020.md), [ADR-0021](adr/ADR-0021.md), [ADR-0023](adr/ADR-0023.md), [ADR-0027](adr/ADR-0027.md), [ADR-0029](adr/ADR-0029.md), [ADR-0038](adr/ADR-0038.md), [ADR-0039](adr/ADR-0039.md), [ADR-0040](adr/ADR-0040.md), [ADR-0041](adr/ADR-0041.md), and [ADR-0042](adr/ADR-0042.md) ([EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md](EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md)).

---

## 1. Compliance, Paper-Only & Stage-5 Venue Posture

[ADR-0050](adr/ADR-0050.md) permits personal display only under [TradingView §§3, 12 and 27](https://www.tradingview.com/policies/). The local diagnostics below require independently authorized original synthetic inputs. No extraction, scraping, MCP collection, webhooks, routing, execution or changes to protected lists. The operating commands in section 6 describe existing interfaces outside that scope and grant no permission to run them.

- **Non-Repainting Pure-Upstream Pine v6:** The single canonical companion (`pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine`, `140` LOC) enforces `barstate.isconfirmed`, `gaps=barmerge.gaps_off`, `lookahead=barmerge.lookahead_off` with two-index HTF alignment, `mtf_delays_ignition = false`, and `0` self-invented indicators.
- **Fail-Closed Alert Bridge:** Every inbound alert validates against Draft 2020-12 `src/tier0_sota/tv/schema_v1.json` in `src/tier0_sota/tv/bridge.py` (`TvAlertV1`, `extra="forbid"`) with `qty = 1`, `semi_auto_confirmed = false`, `60s` re-entry cooldown, exact `Decimal` Rule-612 inward stops (`<= 2.00%` cap, Z3-proven in `evals/formal_risk_z3.py`), `MAX_INPUT_AGE_MS = 900_000` (15m) on `--live-intake`, and fail-closed live endpoint refusal (`paper-api` / Paper `:4002` only).
- **Zero Custom HTTP Server & Zero CDP Boundary:** `rules/zero_self_invention.yml` (`no-custom-dashboard-server`, `no-raw-http-socket-in-src`) prohibits custom Python HTTP webhook servers, and [ADR-0027](adr/ADR-0027.md) blocks TradingView Desktop CDP attachment (`:9223`), unofficial scrapers, and proprietary SaaS webhook relays (including TradersPost's commercial SaaS relay). Section 7 describes connector restrictions. Configured loopback destinations include (`FINOS Workspace :11420`, `OpenBB :16900`, `Caddy :18793/tv_sota_pack/`, `DuckDB SQL UI :4213`, `Grafana :13001`, `Dagster :13000`).
- **Paper-Only Capacity vs Dormant Stage-5 Reference Spec (`src/tier0_sota/engine.py:EXECUTION_VENUE_PROFILES`, [ADR-0020](adr/ADR-0020.md)):**

| Venue Profile | Environment | Rate Limit | Exit Reserve | Status |
|---|---|---:|---:|---|
| `ALPACA_PAPER_1000` (`PA1..PA3`) | `PAPER` | `1,000 rpm` / `25 rps` / lane (`3,000 rpm` total) | `100 rpm` / lane | Bash launcher default (`TIER0_ALPACA_RPM=1000` / `resolve_alpaca_paper_venue_profile()`, `6,000 rpm` combined Paper Farm, `paper_only = true`, `fnox --profile paper`) |
| `ALPACA_PAPER_200` (`PA1..PA3`) | `PAPER` | `200 rpm` / lane (`600 rpm` total) | `20 rpm` / lane | Standalone fallback (`TIER0_ALPACA_RPM=200` / `PaperFarmCoordinator(alpaca_rate_budget_max_rpm=None)` backward-compat, `paper_only = true`) |
| `IBKR_PAPER_4002` (`IBKR_DU_4002`) | `PAPER` | `3,000 rpm` (`50 rps`) | `300 rpm` | Overnight paper profile (`6,000 rpm` combined with `ALPACA_PAPER_1000` / `3,600 rpm` at `ALPACA_PAPER_200`) |
| `ALPACA_LIVE_PRO_LINE_1000` | `LIVE` ([ADR-0029](adr/ADR-0029.md)) | `1,000 rpm` (`25 rps`) | `100 rpm` | **Tier 1 & Tier 2 standing** (`just live-telemetry`, `just live-up`, `just tv-confirm-live <alert_id>` as in step 6b, `fnox --profile live`); **Tier 3 fail-closed** (`live_execution_enabled = false`, Key A `merit.py` + Key B `LIVE_EXECUTION_ENABLED`). `IBKR_LIVE_3000`, `ALPACA_LIVE_ELITE_SMART_ROUTER`, and `:4001/:7496/:8798/:8796` remain **hard-refused**. |

---

The Bash tickets, handles and E2E launchers supply `TIER0_ALPACA_RPM=1000` by default. Standalone tickets use Paper Farm’s standard 200 RPM profile when the setting is missing or invalid. Paper Farm validates configured profile names and numeric limits.

## 2. Single-Script Pure-Upstream Pine v6 Companion (`pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine`)

All four legacy custom Pine monoliths (`2,771` LOC, `142` plot slots) are retired (`0` custom indicators remaining in `pine/`). The single canonical companion exposes **3 display-only `alertcondition()` hooks** (`0` raw `alert()` calls, `tier0.tv-display-alert.v1`, `paper_only = true`, `semi_auto_confirmed = false`, `order_eligible = false`), `5` `T0_TA14_*` Pine Screener `display.data_window` columns, and delegates all Sim/Paper/Live execution and Rule-612 stop math strictly to `NautilusTrader v2` and immutable `src/tier0_sota/risk.py`.

| Component | Kind / Pane | Role & Upstream Libraries |
|---|---|---|
| `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` | `indicator()` / Pane 0 (`141` LOC, `13/16` slots) | Imports strictly official `TradingView/ta/14`, `TradingView/TechnicalRating/3`, `TradingView/RelativeValue/3`, and `PineCoders/Time/5`; `i_show_card = false`, `i_plot_vwap = false`, `mtf_delays_ignition = false`; `5` `T0_TA14_*` `display.data_window` Screener plots + `3` display-only `alertcondition()` hooks (`0` `alert()`). |
| Official TradingView Built-In Studies (Institutional 2-Pane) | Pane 0 `>=65%` + Sole Pane 1 `<=35%` (`0` custom Pine LOC) | Pane 0: single `STD;VWAP`, compact right-aligned `SVP` (`<=20%`), bottom-overlay `STD;Volume`. Pane 1 (sole lower sub-pane): `STD;Volume%1Delta`. `STD;Technical%1Ratings` and `STD;Relative%1Volume%1at%1Time` are restricted to Data Window / Screener columns ONLY (never lower chart sub-panes). |

---

## 3. Ticket Pack Outputs & Auto-Synced Portals

With the configured 45-second WSL2 `tier0-paper-farm-observe.timer` or on demand, `src/tier0_sota/live/runner.py` invokes `src/tier0_sota/tv/tickets.py:refresh_tickets_from_paths()` and writes the ticket pack under the native `$TIER0_DATA_ROOT/manifests/tv_sota_pack/` (configured read-only loopback URL `http://127.0.0.1:18793/tv_sota_pack/`):

1. The ticket pack retains the movers-first, landscape extreme movers and high-liquidity mid/large cap section files. The display publisher owns the private six-section watchlist and v2 sync payload. A reader must verify both files and their matching receipts before using the display.
2. `live_half_auto_tickets.json` + `LIVE_HALF_AUTO_ORDER_TICKETS.md` — Active extreme-mover tickets (strict `<60s` bar freshness + XNYS session match, `TvAlertV1`-validated) + standby Rule-612 presets + manual Pine staged section.
3. `tv_order_presets.json` + `TV_ORDER_PRESET_CARDS.md` — `3 x 4` NATR×Session matrix, 8 Omni presets, 4-tier R-lock ladder, copy-ready TV Order Panel cards, and venue order-handle parity metadata (`6,000 rpm` Paper Farm with `ALPACA_PAPER_1000` + `IBKR_PAPER_4002` / `3,600 rpm` at `ALPACA_PAPER_200`; `ALPACA_LIVE_PRO_LINE_1000` `1,000 rpm` ADR-0029 Tier 1–2 standing / Tier 3 gated).
4. `staged_scan_presets.json` — Scanner-owned `tier0.staged-tv-presets.v1` snapshot (isolated from manual history).
5. `staged_tv_presets.json` — Manual/Pine alert bridge history (`alert_id`-deduplicated, `semi_auto_confirmed = false`, `qty = 1`).
6. Keep [five-pillar research](adr/ADR-0052.md) offline. No sector, peer, classification or composite display or rank-derived action is authorized.
7. `tv_compounding_manifest.json` — Deterministic counts, Paper Farm lane mapping, and canonical pure-upstream SHA-256 digest feeding `paper_farm_live_performance_manifest.json`, Dagster (`:13000`), Grafana (`:13001`), `nautilus-engine` MCP, and `just reflect` (MLflow/Optuna/DSPy/XERJ).
8. `tv_half_auto_audit.duckdb` + `tv_staged_presets.parquet` — 30-column DuckDB audit log (incl. `venue_profile` and `status`) + atomic read-only Parquet mirror for DuckDB SQL UI (`http://127.0.0.1:4213/`).
9. `tier0_pure_upstream_sota_24x5.pine` — Local pack copy synced from `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine`. The Bash sync checks the canonical file against the committed Git tree and refuses redirected, incomplete or unexpected Pine sets. A local hash cannot prove cloud parity.
10. `finos_tv_cockpit.json` contains the local cockpit summary.

### Optional offline diagnostics

[ADR-0050](adr/ADR-0050.md) limits this path to original synthetic fixtures in a separate scratch pack. The ordinary refresh reports unavailable without these inputs. Never point the offline export at an operational pack. No scheduler or collector supplies these fixtures.

In the publisher CLI, `publish-diagnostics` takes `--movers`, `--release-dir`, private `--out-dir` and `--state-dir`, `--fixtures` (explicit arrays named `events`, `bars`, `seconds`), `--authorization` and its independently supplied `--authorization-sha256`. The authorization binds both input hashes, a source reference, the synthetic scope, issue time and expiry. The returned digest pins `tv_diagnostics_receipt.json`. Pass it as `--diagnostics-sha256` with `--diagnostics-dir` to the ticket refresh CLI using the same scan. It verifies `alert_after_performance_manifest.json`, `alert_after_performance.parquet` and `subminute_alert_receipts.json` before listing the files. Empty arrays are explicit measurements only within a verified fixture generation. No delivery or order authority follows.

---

## 4. Multi-Pane TradingView Layouts

### Layout A — Omni 4-Pane Active Trading (Default `09:30 ET`)

| Pane | Symbol & Timeframe | Indicator & Mode | Sync |
|---|---|---|---|
| **Top-Left** | `AMEX:SPY` (`5m`, Ext Hours ON) | `STD;VWAP` + `STD;Volume%1Delta` (`T0_MKT_STATUS`) | Independent |
| **Top-Right** | Active Mover (`1m`, Ext Hours ON) | Institutional 2-Pane: Pane 0 `STD;VWAP` + Right `SVP<=20%` + overlay `STD;Volume` + `tier0_pure_upstream_sota_24x5.pine` (`i_show_card=false, i_plot_vwap=false`) + Pane 1 `STD;Volume%1Delta` ONLY | Blue Sync |
| **Bottom-Left** | Active Mover (`15m`/`D`, Ext Hours ON) | `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` (`i_show_card=false, i_plot_vwap=false`) + `STD;VWAP` | Blue Sync |
| **Bottom-Right** | `AMEX:SOXS` / `NASDAQ:SQQQ` (`1m`, Ext Hours ON) | `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine` (`CRASH_DEFENSIVE_INVERSE`) | Independent |

### Layout B — 6-Pane Crash-Defensive Command Center (`VIX >= 25`)

1. `AMEX:SPY` (`5m` + `T0_MKT_STATUS`) | 2. `NASDAQ:QQQ` (`5m`) | 3. `NASDAQ:SOXX` (`5m` + `T0_MKT_STATUS`)
4. `AMEX:SOXS` (`1m` + `CRASH_DEFENSIVE_INVERSE`) | 5. `NASDAQ:SQQQ` (`1m` + `CRASH_DEFENSIVE_INVERSE`) | 6. Active ETB Leader Short (`1m`)

### Layout C — 2-Pane 24/5 Overnight Monitor (`20:00–04:00 ET`, IBKR)

`LAYOUT_C_OVERNIGHT_24X5_IBKR_2PANE` uses Omni and Darkpool on the left and Regime on the right. The strategy is separate. IBKR schedules `ibkr_overnight` with no BOATS fallback. Omni and Strategy show the bar period separately from the New York close event. A 19:00–20:00 bar ends at the overnight boundary and a 20:00–21:00 bar ends at the SIP boundary. Pine has no XNYS calendar verification. Use the ticket engine for holiday closures. For Alpaca from December 6, 2026, the close event determines the displayed schedule. The overnight badge reads `20:00-21:00 BOATS-ONLY` until 20:59 ET and `21:00-04:00 SIP 23x5` from 21:00 ET. BOATS remains the Alpaca fallback during SIP hours. Before cutover the full overnight window uses BOATS. The schedule cannot verify which feed supplied a quote. See [ADR-0013](adr/ADR-0013.md) and [ADR-0053](adr/ADR-0053.md).

- **Left (`65%`):** Active Mover (`1m`, Ext Hours ON) with `OVERNIGHT_24X5_IBKR` (`<= 1.00%` stop cap, `50 bps` `STOP_LIMIT` collar).
- **Right (`35%`):** `AMEX:SPY` or `NASDAQ:SOXX` (`5m`) with `T0_MKT_STATUS`.

---

## 5. Lossless R-Lock, Auto-Reverse, Short Routing & `3 x 4` Matrix

- **4-Tier Progressive R-Lock (`src/tier0_sota/engine.py`, `src/tier0_sota/risk.py`, `tickets.py`):**
  1. `T1 BE+` — Arms breakeven + fees/spread floor (`fee_buf`, `BE+10bp`).
  2. `T2 +1R Lock` — Locks `+0.45R` (`lock_at_1r`), tightens trail to `0.65x`.
  3. `T3 +2R Lock` — Locks `+1.35R` (`lock_at_2r`), tightens trail to `0.40x`.
  4. `T4 +3R / Fast-Sell` — Locks `+2.35R` (`lock_at_3r`), tightens trail to `0.25x`; `fast_sell_climax` triggers flatten-first auto-reverse short (`fast_sell_rev_trigger`).
- **Seamless Re-Entry:** `60s` minimum cooldown (`reentry_cooldown_secs >= 60`) after exit.
- **Short Borrow Routing:** Extreme movers with verified `shortable && easy_to_borrow` route as `DIRECT_SHORT_ETB`; non-ETB / unverified names fail closed to `INVERSE_HEDGE_SOXS_SQQQ` (`AMEX:SOXS` / `NASDAQ:SQQQ`). `ALPACA` `OVERNIGHT` `SELL` is refused (`ROUTE_IBKR_OR_INVERSE_HEDGE_SOXS_SQQQ`).

| Schedule (`NATR`) | Session | Order Type | Init Cap | Collar |
|---|---|---|---:|---:|
| `tight_near_lossless` (`<= 1.5%`) | `RTH` / `PRE\|AFTER` / `OVERNIGHT` | `STOP_MARKET` / `STOP_LIMIT` / `STOP_LIMIT` | `1.50%` / `1.25%` / `1.00%` | `0` / `35` / `50 bps` |
| `baseline` (`1.5%..3.0%`) | `RTH` / `PRE\|AFTER` / `OVERNIGHT` | `STOP_MARKET` / `STOP_LIMIT` / `STOP_LIMIT` | `2.00%` / `1.50%` / `1.00%` | `0` / `35` / `50 bps` |
| `wide_natr_adaptive` (`> 3.0%`) | `RTH` / `PRE\|AFTER` / `OVERNIGHT` | `STOP_MARKET` / `STOP_LIMIT` / `STOP_LIMIT` | `2.00%` / `1.50%` / `1.00%` | `0` / `35` / `50 bps` |

---

## 6. Operator Sync & Paper-Only Confirmation Commands

### WSL2 / Linux (`scripts/tv_console.sh` + `justfile` — Recommended)

```bash
# 1. Request a scan, preset bundle and local pack refresh. Check source and freshness separately.
just tv-sync

# 2. Land tv_sota_pack, SHA-sync pure-upstream companion, and copy tier0_pure_upstream_sota_24x5.pine to clipboard
bash scripts/tv_console.sh land ALPACA

# 3. For the six-section watchlist, use the private display publisher handoff with both receipts.

# 4. Copy the canonical pure-upstream Pine v6 companion or view copy-ready Order Panel cards
bash scripts/tv_console.sh copy-pure-upstream  # Pane 0 Pure Upstream Companion (<150 LOC)
bash scripts/tv_console.sh presets             # Copy-ready TV Order Preset cards

# 5. Inbound alert ingest (CLI / clipboard / stdin / file -> TvAlertV1 -> staged_tv_presets.json + DuckDB + Parquet)
bash scripts/tv_console.sh ingest-clip IBKR --live-intake
bash scripts/tv_console.sh ingest /path/to/alert.json IBKR --live-intake
bash scripts/tv_console.sh stage NVDA SELL 146.85 148.68 0.012 IBKR

# 6. Explicit human-confirmed PAPER-ONLY handoff (src/tier0_sota/live/execution.py::submit_confirmed_tv_preset_paper)
#    Strictly fnox exec --profile paper; supports --dry-run precheck first.
just tv-confirm-paper <16-hex-alert-id> --dry-run
bash scripts/tv_console.sh confirm-paper <16-hex-alert-id> --qty 1

# 6b. Explicit operator-confirmed ADR-0029 Tier-2 LIVE handoff on ALPACA_LIVE_PRO_LINE_1000
#     (frozen release + fnox --profile live; qty=1 default; Tier-3 autonomous remains fail-closed)
#     An order needs --expected-preset-sha256 and --price-limit, but only after the next
#     `just live-release`. The release before it prints no preset_sha256 and refuses --price-limit,
#     but still sends an order that names neither value.
#     First a dry run. It prints preset_sha256 (the ticket) and entry_limit (the limit price now).
#     The next scan can replace a scanner ticket (the timer runs every 45 seconds). Its old digest
#     is then refused.
#     If the current scan holds the symbol and side, --refresh-quote stages a ticket of its own.
#     That ticket stays valid for this session.
bash scripts/tv_console.sh confirm-live <SYMBOL> --refresh-quote --dry-run --qty 1
#     Then the order. --price-limit is the worst limit price you accept: the highest for a buy,
#     the lowest for a short. If the digest is not the one of the ticket or the price is
#     worse, nothing is sent.
just tv-confirm-live <16-hex-alert-id> --tv-qty 1 --expected-preset-sha256 <64-hex> --price-limit <price>

# 7. Audit the local summary, list configured portals, and run the offline TV checks
bash scripts/tv_console.sh audit
bash scripts/tv_console.sh portals
just tv-e2e
```

### Windows PowerShell (`scripts/tv_console.ps1`)

```powershell
. .\scripts\tv_console.ps1
tv-land                                        # Refresh tickets + sync pure-upstream companion + copy to clipboard
# Use the private display publisher handoff for the governed watchlist.
tv-copy-pure-upstream                          # Copy pure_upstream\tier0_pure_upstream_sota_24x5.pine
tv-presets                                     # Display copy-ready TV Order Preset cards
tv-ingest -Clipboard -Venue IBKR -LiveIntake   # Validate & stage TV alert JSON from clipboard
tv-stage -Symbol NVDA -Side SELL -Price 146.85 -StopPrice 148.68 -NatrPct 0.012
tv-confirm-paper -AlertId <16-hex-alert-id> -DryRun   # Paper-only fnox --profile paper precheck
tv-portals                                     # Open configured loopback URLs for FINOS :11420, OpenBB :16900, Grafana :13001, Dagster :13000, DuckDB :4213, Caddy :18793
tv-e2e                                         # May attempt a paper observation and refresh before optional checks
```

Bash `portals` prints URLs. PowerShell `tv-portals` opens them. Bash `e2e` reports INCOMPLETE for skipped steps, while `just tv-e2e` runs the offline checks only. PowerShell `tv-e2e` can print PASS after `-SkipTests`, `-SkipLiveScan`, an unavailable key or a failed observation. Check the individual steps. PowerShell leaves the standalone 200 RPM default in effect without explicit configuration. Its `tv-sync-pine` copies every matching Pine file and prints destination hashes without the Bash tree check.

> **Note:** On Windows, if the checkout's `.venv\Scripts\python.exe` is out of sync, `scripts/tv_console.ps1` automatically falls back to `uv run --no-sync python` or prints actionable repair/WSL2 instructions.

---

## 7. TradingView connector restrictions

Keep the repository’s four stdio MCP servers unchanged. This workflow has no TradingView connector step and makes no claim about hosted tool availability, compilation, alert delivery or account access. Use local source checks and synthetic fixtures. A local pack or matching digest cannot establish the state of a chart or watchlist.
