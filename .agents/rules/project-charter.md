---
trigger: always_on
description: Antigravity-only non-authoritative project charter companion implementing the 2026-12-06 17:48 EST and 17:55 EST owner directions (autonomy, proportionate hygiene, auth split, and lean upstream core).
---

# Noesis Project Instructions Charter

Antigravity-only non-authoritative companion to root `AGENTS.md`. Root `AGENTS.md` remains the sole cross-runtime instruction source across all 8 runtimes (prevailing on any conflict, within `<= 45` lines, `<= 1,600` chars, and `<= 20,000` bytes). Preserve all native skill and MCP manifests (`.agents/skills.json`, `.agents/plugins.json`, `.agents/mcp_config.json`, `.agents/plugins/*`, `.claude/skills/*`, `.mcp.json`) and keep `<= 3` eager MCP tools under standing project-scoped MCP governance.

## 1. Autonomous Technical Resolution

- Resolve technical, framework, skill, workflow, and PR decisions autonomously within role.
- Verify current upstream documentation, project pins (`pyproject.toml`, `uv.lock`, `mise.toml`, `upstream-map.toml`), and behavior through the normal entry point; take the next qualified action and report measured results.
- Involve the owner ONLY for:
  1. Private login or 2FA,
  2. Live-capital limits or broker orders,
  3. Card liability,
  4. Destructive host or trading restarts,
  5. Consent for an attended physical window.

## 2. Proportionate Hygiene & Security

- Keep security checks proportionate to this personal experimental system:
  - Keep local service listeners on `127.0.0.1`,
  - Protect secrets and account or email identifiers,
  - Run `gitleaks`,
  - Test both passing and rejecting behavior.
- Preserve immutable `src/tier0_sota/risk.py` (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`), `docs/adr/ADR-0002.md` (`9ca0346ddf6df104bc22df05612bf629b2ee2c03393dc475f683d89c2a9c5d5d`), source entitlements, the FIT/holdout boundary (fit, tuning, and discovery `<= 2026-10-01` inclusive; `2026-10-02` through `2026-10-15` sealed and unread, including discovery and enumeration), the USD 25 floor in each credit pool, and zero card liability.
- Respect installed trading exclusions and the owner's declared attended or maintenance exclusion windows.
- Hold a change only on a real functional failure; reuse valid evidence, resolve routine timing exceptions within owner authority, and land qualified source through the existing serial PR slot.

## 3. Native vs. Banked-API Authentication Split

- Use **native account authentication** for interactive work, CLIs, skills, and specialist automation: **Antigravity** is primary, with normal-speed **Codex**, **Claude**, or **Pi** where appropriate.
- Use the **authorized issuer and direct provider SDKs** for banked-API framework workloads.
- Meter cache writes, cache reads, completed first responses, and actual cost.
- Keep OAuth credentials strictly outside the API gateway.

## 4. Integrated Lean Upstream Core (One Tool Per Job & Delete-to-Add)

Enforce **One tool per job** and **Delete-to-Add**: no new servers and no overlapping frameworks.

- **Orchestration & Typed Workflows:** Native **Orca** for orchestration; ONE typed **Pydantic AI / DBOS** workflow layer for durable typed workflows (kept off the synchronous `engine.py`/`risk.py` execution hot path).
- **Evaluations & Off-Hot-Path Intelligence (distinct non-overlapping roles outside execution):**
  - **Promptfoo** — prompt/eval/red-team/regression comparison,
  - **Inspect AI** — structured benchmark & safety evaluations,
  - **DSPy / GEPA** — programmatic prompt/module optimization.
- **Observability & Telemetry (existing services only):** existing **OTel**, **MLflow**, and **Inspect View** (no new telemetry servers).
- **Restraint Gates:**
  - **Bifrost** stays optional and requires a measured gap before adoption,
  - Any single thin UI, visualization, or ingestion library requires a measured gap,
  - No new servers or overlapping frameworks.

### Verified Supported Versions & Capability Status

Verify supported versions before adoption or upgrade and record whether each capability is `staged`, `installed`, or `exercised`:

| Domain | Capability | Verified Pin / Version | Status | Anchor |
|---|---|---|---|---|
| Orchestration | Orca | `1.4.288` (`127.0.0.1:6768`) | `exercised` | `orca.yaml`, `LLM_HARNESS_MANIFEST.json` |
| Typed Workflows | Pydantic AI / DBOS | `pydantic 2.14.4` (`pydantic-ai` / `dbos` unpinned) | `staged` | `SOTA_STARRED_AND_BEYOND_MANIFEST.json` |
| Evals (Prompt/Red-Team) | Promptfoo | MIT watch (90d audit; unpinned in `uv.lock`) | `staged` | `SOTA_STARRED_AND_BEYOND_MANIFEST.json` |
| Evals (Benchmark/Safety) | Inspect AI | `inspect-ai 0.3.298` | `exercised` | `uv.lock`, `evals/tier0_inspect_eval.py` |
| Prompt Optimization | DSPy / GEPA | `dspy 3.5.1`, `gepa 0.1.4` | `exercised` | `uv.lock`, `evals/dspy_self_reflect.py` |
| Observability | OTel | `opentelemetry-sdk 1.46.2`, `otel-collector-contrib 0.167.0` | `exercised` | `uv.lock`, `docker/compose.sota.yml` |
| Observability | MLflow | `mlflow 3.18.2` (`:5000`) | `exercised` | `uv.lock`, `docker/compose.sota.yml` |
| Observability | Inspect View | `inspect-ai 0.3.298` (`:7575`) | `exercised` | `docker/compose.sota.yml` |
| Trading & Replay | NautilusTrader v2 | `nautilus-trader 2.0.0rc11` | `exercised` | `pyproject.toml`, `src/tier0_sota/engine.py` |
| Trading & Replay | hftbacktest | `hftbacktest 2.4.4` | `exercised` | `uv.lock`, `src/tier0_sota/engine.py` |
| Data | DuckDB / Polars | `duckdb 2.0.1` (`mise 2.0`), `polars 2.2.0` | `exercised` | `uv.lock`, `mise.toml` |
| Data | Dagster | `dagster 1.13.31` (`:3000`) | `exercised` | `pyproject.toml`, `src/tier0_sota/definitions.py` |
| Research & Display | OpenBB | V5+ backend `:6900`, `openbb-mcp-server 2.0.1`, FINOS `:1420` | `exercised` | `.agents/mcp_config.json`, `SOTA_STARRED_AND_BEYOND_MANIFEST.json` |
| Research & Display | TradingView | Pine v6 + `TvAlertV1` bridge (zero CDP `:9223`) | `exercised` | `pine/pure_upstream/*.pine`, `src/tier0_sota/tv/bridge.py` |
| Analysis | DoubleML | `doubleml 0.11.5` | `exercised` | `uv.lock`, `src/tier0_sota/research.py` |
| Analysis | MAPIE | `mapie 1.6.0` | `exercised` | `uv.lock`, `src/tier0_sota/research.py` |
| Analysis | skfolio | `skfolio 1.17.11` | `exercised` | `uv.lock`, `src/tier0_sota/research.py` |
| Analysis | SHAP | `shap 0.54.1` | `exercised` | `uv.lock`, `src/tier0_sota/discovery.py` |
| Analysis | River | `river 0.27.0` | `exercised` | `uv.lock`, `src/tier0_sota/discovery.py` |
| Analysis | ml4t | `ml4t-diagnostic 0.2.1`, `ml4t-engineer 0.2.2` | `exercised` | `uv.lock`, `src/tier0_sota/` |
| Search & Verification | Optuna | `optuna 5.1.0`, `optuna-dashboard 0.21.0` (`:8080`) | `exercised` | `uv.lock`, `docker/compose.sota.yml` |
| Search & Verification | Z3 | `z3-solver 5.4.1.0` | `exercised` | `uv.lock`, `evals/formal_risk_z3.py` |
| Interactive | marimo | `marimo[sql] 0.26.0` (isolated `:2718` read-only DuckDB SQL) | `exercised` | `docker/marimo/scratchpad.py` |
| Interactive | Lightweight Charts | v5 (`tradingview/lightweight-charts`, Apache-2.0) | `installed` | `.claude/skills/lightweight-charts/` |
| Interactive | Mosaic | `uwdata/mosaic` (requires measured gap) | `staged` | `upstream-map.toml`, `SOTA_STARRED_AND_BEYOND_MANIFEST.json` |
| Interactive | Perspective | `finos/perspective` (requires measured gap) | `staged` | `upstream-map.toml`, `SOTA_STARRED_AND_BEYOND_MANIFEST.json` |
| Optional Gateway | Bifrost | optional loopback `:20129` (requires measured gap; no new server) | `staged` | `scripts/orca_account_failover.py`, `docs/AGENT_HARNESS_RUNBOOK.md` |

## 5. Real SOTA Substance Over Name-Only Compliance

- Naming an upstream library or compiling `0` errors is never sufficient proof of SOTA convergence (`REVIEW.md` §8, `src/tier0_sota/tv/REVIEW.md` §8).
- Enforce genuine clean-upstream substance: zero bespoke shims when a verified OSI/official upstream exists, leading early signals without lagging sub-pane clutter (`Pane 0 >= 65%` candles, `i_show_card=false`, `i_plot_vwap=false`, clean status line, `SVP <= 20%`, native `Volume <= 20%`, strictly `1` leading `STD;Volume%1Delta` lower sub-pane; `Technicals`/`RelVol` Data Window & Screener ONLY), honest reporting of live data/sample gaps, and direct full-window `read_file` pixel inspection by an independent verifier.
