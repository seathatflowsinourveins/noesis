# Tier-0 SOTA Catalyst Schedule & Event-Intelligence System (`ADR-0043`)

> **Sole Source of Truth:** SOTA Upstream Convergence (`docs/adr/ADR-0043.md`) — strictly offline-first, point-in-time (`known_at_ns <= as_of_ns <= 2026-10-15T23:59:59Z`), OSI-licensed, zero handwritten HTML/JS/CSS or custom dashboard servers inside `src/` or `scripts/`.

## Overview

The Tier-0 Catalyst Schedule & Event-Intelligence System unifies six event-intelligence families into typed Pydantic v2 + `Decimal` contracts (`src/tier0_sota/catalysts.py`), feeds off-hot-path multi-model synthesis and XERJ `:9200` RAG (`src/tier0_sota/catalyst_research.py`), coordinates pre-planned Long/Short auto-entry, two-stage auto-leverage, and 4-tier progressive lossless trailing (`conviction.py`, `scanner.py`, `paper_farm.py`, `execution.py`, `engine.py`) while keeping `src/tier0_sota/risk.py` byte-identical, and renders purely through upstream portals.

```mermaid
flowchart LR
    F["R1 Feeds: IPO · SEC · FDA · Macro · Non-Market · PEAD"] --> P["PIT Store: Dagster + DuckDB + Parquet (<= 2026-10-15)"]
    P --> C["src/tier0_sota/catalysts.py (CatalystScheduleV1 + PrePlannedCatalystFactorV1)"]
    P --> R["R3 Off-Hot-Path: ml4t-research-operator + DSPy/GEPA + Inspect AI + XERJ :9200"]
    R --> C
    C --> L["R4 Execution Coordination: conviction.py + scanner.py + paper_farm.py + engine.py"]
    L --> K["Immutable risk.py (SHA-256 preserved, paper_only=True)"]
    C --> D["R2 Declarative Exports: finos_catalyst_schedule.json + Prometheus/OTel"]
    D --> O["OpenBB :6900 -> FINOS :1420 (lightweight-charts v5 plugin), Grafana :3001, Zensical :8010"]
```

## 1. Six Point-in-Time Catalyst Families (R1)

| `CatalystCategory` | Converged Upstream Sources | Key Forms / Events |
|---|---|---|
| `IPO_SCHEDULE` | `dgunning/edgartools`, `quantopian/exchange_calendars` | `S-1`, `S-1/A`, `F-1`, `F-1/A`, `424B4`, `CERT`, `EFFECT`, `RW`, 180-day lockup expiry |
| `SEC_FILING` | `dgunning/edgartools`, `H111` PIT panel | `8-K`, `10-Q`, `10-K`, `4`, `SC 13D`, `SC 13G`, `13F-HR`, `DEF 14A`, `25-NSE`, `S-3`/`424B5` |
| `FDA_CATALYST` | `FDA/openFDA`, `ClinicalTrials.gov v2`, `stockbee-episodic-pivot-analyzer` | `PDUFA`, `AdCom`, Phase 3 readouts, `FDA_EP` scoring, CRL/clinical-hold deductions |
| `MACRO_INCENTIVE` | `mortada/fredapi` (ALFRED vintages), `XNYS` OPEX | `CPIAUCSL`, `FEDFUNDS`, `UNRATE`, `BAMLH0A0HYM2`, `FOMC`, `BLS`, `BEA`, quarterly OPEX |
| `NON_MARKET_INCENTIVE` | `Federal Register`, `USASpending`, `alpacahq/alpaca-py`, `BrainDAO/mcp-polymarket` | CHIPS/DoD grants, sector tariffs, corporate actions, PIT prediction-market odds |
| `EARNINGS_PEAD` | `dgunning/edgartools`, `pead-screener`, `alpacahq/alpaca-py` | `8-K` Item `2.02` post-earnings drift & weekly consolidation breakouts |

Every `UpstreamCitationV1` enforces OSI-compliant SPDX licensing (`MIT`, `Apache-2.0`, `CC0-1.0`, `BSD-3-Clause`) and blocks firewalled sources (`yfinance`, `BSL-1.1`, `ELv2`, `SSPL`, `proprietary`).

## 2. Auto-Entry, Two-Stage Auto-Leverage & Lossless Trailing (R4)

- `PrePlannedCatalystFactorV1` provides bounded `Decimal` inputs: `long_incentive_score` (`0..100`), `short_incentive_score` (`0..100`), `net_directional_bias` (`-1..1`), `auto_leverage_multiplier_cap` (`0.25..2.00`), `binary_event_haircut` (`0..1`), `event_blackout_active`, and `trailing_tightness_mult` (`0.50..1.50`).
- **Two-Stage Auto-Leverage (`conviction.py`):** Amplifies aligned `LONG` or `SHORT` conviction (including inverse ETF routing such as `SQQQ`/`SOXS`/`SPXS` under stress/non-ETB regimes) while de-levering ahead of binary events (`binary_event_haircut` / `event_blackout_active`).
- **Lossless Trailing (`engine.py` + `execution.py` + `paper_farm.py`):** Coordinates catalyst tightening with 4-tier progressive R-lock trailing (`BE+fee`, `+1R`, `+2R`, `+3R`), house-money pyramiding, and 15:50 ET Reg-T trim while preserving `risk.py` SHA-256 (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`), `paper_only=True`, `live_execution_enabled=False`, and `unprotected_shares_count == 0`.

## 3. Declarative Portal & Observability Surfaces (R2)

- **Declarative Schedule Export (`src/tier0_sota/live/performance.py`):**
  - `build_finos_catalyst_schedule_export(...)` writes `tier0.finos-catalyst-schedule.v1` JSON (`openbb_rows`, `lwc_markers`, `incentive_factors`, `research_insights`, `upstream_citations`). Marker times in integer `UTCTimestamp` seconds are ascending; events in the same second share a time.
  - `build_openbb_catalyst_widget_specs()` exposes native `aggrid-table` and `iframe` widget specifications (zero `markdown`/`mermaid`/`reactflow`).
  - `export_catalyst_prometheus_metrics(...)` and `record_otel_metrics(...)` emit `tier0_catalyst_events_total`, `tier0_catalyst_feed_staleness_seconds`, and `tier0_catalyst_incentive_leverage_cap`.
- **OpenBB (`:6900`) & Checksum-Pinned FINOS Plugin (`:1420`):**
  - External OpenBB backend serves Catalyst Schedule tab endpoints & native `aggrid-table` / `iframe` widgets.
  - External checksum-pinned FINOS Workspace plugin (`catalyst-schedule@1.0.0`, `host: {api: 1, afm: "0.11"}`) bundles TradingView `lightweight-charts` v5 (`createChart`, `addSeries`, `createSeriesMarkers`) and passes `scripts.plugin_check --digest`.
- **Grafana (`:3001`) & Prometheus (`:9090`):**
  - `docker/grafana/dashboards/tier0_catalyst_intelligence.json` queries emitted `tier0_catalyst_*` metrics 1:1.
  - `docker/prometheus_rules.yml` defines `tier0_sota_catalyst_alerts` (`Tier0CatalystFeedStale`, `Tier0CatalystScheduleEmpty`, `Tier0CatalystLeverageCapDelevered`).
