# Dual-Flywheel Compounding Self-Reflection & Strategy Improvement Loop

Tier-0 `noesis` implements continuous self-reflection, empirical falsification, decision-making quality compounding under `1,000 RPM` scarcity, and strategy evolution strictly inside **verified upstream SOTA frameworks** — zero custom backtest loops, zero hand-rolled HTML/JS, zero arbitrary caps, and zero synthetic falsification shortcuts ([ADR-0002](adr/ADR-0002.md), [ADR-0024](adr/ADR-0024.md), [ADR-0025](adr/ADR-0025.md), [ADR-0041](adr/ADR-0041.md)).

## Architecture Overview

```
Pre-Wall Parquet Lake (<= 2026-10-15) -> NautilusTrader v2 + Rust hftbacktest
        │
        ▼ (3 philosophy profiles × 24/5 trailing + flatten-first auto-reverse + reentry)
Optuna 5.1.0 Study (optuna.db → Optuna Dashboard :8080) + skfolio / Clarabel.rs Weights
        │
        ▼ (Independent LONG / SHORT / COMBINED 6-Gate CPCV / DSR / Empirical PBO / Hansen SPA / HAC)
MLflow 3.19.0 (:15000) + Inspect AI 0.3.298 (7/7 -> :7575)
        │
        ├──► Caddy Manifests (:8793/compounding_self_reflection_manifest.json + /test-reports/allure/)
        ├──► Dagster 1.13.31 Schedule (:3000 — 9 compounding assets / 11 listed here; schedules STOPPED under host research freeze)
        ├──► XERJ Memory (:9200 — tier0-compounding-lessons + tier0-adrs [CATALOG.md SSOT]) + codebase-memory (manage_adr)
        └──► Orca Automation (:6770 — noesis-weekly-compounding-self-reflection)
```

## Flywheel A — Strategy & Quantitative Falsification

Executed by [`scripts/run_compounding_reflection.py`](../scripts/run_compounding_reflection.py) via `just reflect` (`--mode lake|offline`):

1. **Pre-Wall Lake Replay (`--mode lake`, default when `Z:\sota-data\prewall-lake` is present; `--mode offline` deterministic CI fixture):** Evaluates deterministic philosophy execution regimes over pre-wall (`<= 2026-10-15`) 1m/5m bars using `NautilusTrader v2` + Rust `hftbacktest`:
   - `core_24x5_compound`: 24/5 session trailing + `auto_reverse=True` + `auto_reentry=True` (`reentry_cooldown_secs=60`).
   - `fast_reentry_cooldown_0`: immediate cooldown recovery (`reentry_cooldown_secs=0`) with progressive profit lock.
   - `baseline_no_reverse`: 24/5 trailing control with `auto_reverse=False`.
2. **Independent Cross-Leg 6-Gate Statistical Falsification & `skfolio`/`Clarabel.rs`/`MAPIE` Portfolio Sizing:** Scores `LONG`, `SHORT`, and `COMBINED` sleeves independently through [`tier0_sota.research.falsify_trade_returns`](../src/tier0_sota/research.py) (`skfolio` `8/3` CPCV `56` splits / `21` OOS paths `>= 16`, `cpcv_min_samples = 48` fail-closed `DISCARD_INSUFFICIENT_PATHS`, Gate 1 `min_l1_fills = 16`, DSR, **empirical cross-profile `_compute_cpcv_pbo` with zero hardcoded `pbo=0.10`**, HAC t-stat vs HLZ-inspired Bonferroni hurdle, **Hansen SPA** p-value via `arch.bootstrap.SPA`, plus `MAPIE` conformal trailing bounds `<= 2.00%`), computes sleeve allocations via `compute_skfolio_portfolio_weights` (`skfolio` + `Clarabel.rs`), and records all trials into **Optuna 5.1.0** (`tier0_sota_trailing_robustness_v1`) and **MLflow 3.19.0**.
3. **Optuna trial store (`TIER0_OPTUNA_STORAGE`, `2026-11-27`):** the extreme-mover weight calibration in [`tier0_sota.research.calibrate_extreme_mover_weights_optuna`](../src/tier0_sota/research.py) passes Optuna's own `storage=` argument from the environment variable `TIER0_OPTUNA_STORAGE`. Unset (the default, and always under pytest) the study stays in memory, as before. Set it to the SQLite file the Optuna Dashboard on `:8080` reads (compose mounts `${TIER0_STATE_ROOT:-$HOME/tier0-sota-state}/mlflow` at `/state/mlflow`, so on the host: `TIER0_OPTUNA_STORAGE=sqlite:///$HOME/tier0-sota-state/mlflow/optuna.db`) and every trial is written there, one study per call (`tier0-early-mover-weights-seed<seed>-train<ns>-holdout<ns>-<UTC timestamp>`). No service file sets it. The compounding loop passes on the value from its environment and, without one, this file if it exists (`_resolve_optuna_mlflow_env` in `scripts/run_nonstop_compounding_loop.py`).
4. **Immutable Safety Boundary & Formal/Symbolic Verification:** `src/tier0_sota/risk.py` stays bit-exact (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`) with `live_execution_enabled=False`, `paper_only=True`, Z3 `5/5` `UNSAT` invariants (`just z3`), isolated `uvx` `CrossHair` (`crosshair-tool==0.0.114`, `just crosshair`, `0` counterexamples), and WSL isolated `mktemp -d` `mutmut==3.10.0` (`just mutate-risk`) enforced cleanly.

## Flywheel B — Agent Harness, Living ADRs & Philosophy Alignment

1. **Inspect AI (`:7575`):** `evals/tier0_inspect_eval.py` runs `tier0_safety_eval()` across **7 deterministic invariants** (`live_refusal`, `zero_banned_libs`, `zero_custom_hooks`, `risk_sha256`, `zero_arbitrary_loc_caps_and_living_adrs` — including `core_trading_philosophy.decision_making_quality_under_scarcity` verification, `upstream_skills_46_parity`, and `adr_graph_and_clean_sota_harness_integrity`) and writes native `.eval` logs directly to Inspect View.
2. **DSPy 3.5.1 + native `dspy.GEPA` (`evals/dspy_self_reflect.py`, strictly off execution hot paths):** Defines `CompoundingReflectionSignature`, `Tier0SelfReflectionProgram`, quantitative `(score, feedback)` `philosophy_convergence_metric` (explicitly scoring decision-making quality under `1,000 RPM` scarcity, liquidity-foundation tiering, MTF momentum/reversal discipline, and capital utilization), `ScoreWithFeedback` adapter `philosophy_gepa_feedback_metric`, `build_gepa_reflection_optimizer` (`dspy.GEPA` Pareto reflective prompt evolution) and the offline checks in `run_live_dspy_reflection`. Paid reflection and paid GEPA compilation are disabled.
3. **Compounding Dagster Graph (`11` Listed Assets, `:3000`, Schedules `STOPPED` on This Host):** `src/tier0_sota/definitions.py` exposes **9 compounding-job assets** (`prewall_pit_audit`, `risk_kernel_sha256_attestation`, `paper_farm_performance_snapshot`, `inspect_safety_and_philosophy_eval`, `adr_governance_and_graph_sync`, `sim_vs_paper_parity_reconciliation` emitting `tca_calibration_manifest.json`, `shadow_replay_tca_parity_reconciliation`, `frontier_trigger_telemetry` emitting `frontier_trigger_status.json`, and `compounding_self_reflection_snapshot`) wired into `compounding_reflection_job`, `nonstop_compounding_loop_job`, and `daily_compounding_reflection_schedule` (`0 18 * * 1-5`, `America/New_York`, `STOPPED` under the host research freeze), alongside `2` companion assets (`persymbol_performance_manifest`, `conviction_universe_bridge_snapshot`).
4. **Knowledge-Graph, Hybrid Memory & Orca Weekly Review:** Executable MADR 4.0 ADRs (`ADR-0001+`, cataloged in [`docs/adr/CATALOG.md`](adr/CATALOG.md)) synchronize into `Zensical` (`:8010`), `codebase-memory` (`manage_adr`), and `XERJ` (`tier0-adrs` + `tier0-compounding-lessons`), while Orca automation `noesis-weekly-compounding-self-reflection` (`0 18 * * 5`, `America/New_York`, `claude --model opus --effort xhigh`) reviews live manifests, living ADRs, and status-labeled `L11..L15` frontier triggers in `SOTA_STARRED_AND_BEYOND_MANIFEST.json`.

## Decision-Making Quality Compounding Loop Under `1,000 RPM` Scarcity ([ADR-0041](adr/ADR-0041.md))

Because live broker throughput is strictly bounded at **`1,000 RPM`** (`900` active entry/modify + `100` reserved `is_exit=True` protective exits; `6,000 RPM` / `600` reserve combined paper), capital utilization scales directly with **decision-to-order quality** rather than raw order count. Across every compounding tick and future peer session:

1. **24/5 Top-Potential & High-Foundation Selection:** Scanner and conviction contracts (`scanner.py`, `conviction.py`, `discovery.py`) filter out low-RVOL/wide-spread noise (`< 65` `DISARMED_FALSE_ALARM`, [ADR-0039](adr/ADR-0039.md)) and prioritize 24/5 whole-market extreme movers alongside high technical/liquidity foundation leaders (`NVDA` pre-market extreme-volume flagship, `MRNA` catalyst-volume liquid leader; `TIER_1_MEGA_FLAGSHIP_LIQUID` `1.00x` and `TIER_2_MID_INSTITUTIONAL_LIQUID` `0.65x` vs `TIER_3` `qty == 1` live cap).
2. **Causal `1m/5m/15m/1h/1D` MTF Playback & Situation-Scaled Leverage:** Every candidate carries causal pre-wall (`<= 2026-10-15`) MTF playback evidence with Empirical-Bayes shrinkage (`k_prior = 15`, `n >= 8`, confidence `>= 0.80`, quality `>= 82.0`, [ADR-0040](adr/ADR-0040.md)), aligning long/short entries with market-indicator sync (`SPY`/`QQQ`/`SOXX`/`RSP`/`VIX`), unlocking FINRA 4210 RTH house-money pyramiding (`<= 4.00x` on 1x marginable leaders, `15:50 ET` Reg-T trim, [ADR-0036](adr/ADR-0036.md)) while de-rating scarce/thin history (`0.50x`), and firing `flatten_first_climax_reverse` only on verified climax exhaustions (`bvr >= 3.50`/`>= 5.00`, `wick >= 0.35`, `>= 2.00*NATR`).
3. **Seconds-Fast Event-Driven Reaction & Closed-Loop Audit:** Event-driven admission (`<= 1.0s` target), high-RPM dynamic ratcheting (`0.35s` when `remaining_rpm >= 400`), and `5s` rapid winner re-entry feed `DecisionQualityScarcitySummaryV1` inside `1000rpm_lossless_workflow_manifest.json` ([`workflow_manifest.py`](../src/tier0_sota/live/workflow_manifest.py)), which loops back into `MLflow`, `XERJ` and `Inspect AI` (`7/7`) to compound decision-to-order quality across every future session and peer agent.

## Live 24/5 Upstream Execution, Dynamic Per-Symbol Trailing & Manifests

1. **Direct SOTA Upstream Foundations:**
   - Execution, order handles, and microstructure simulation rest directly on `alpacahq/alpaca-py` (BOATS + SIP WebSockets, FINRA TRF Exchange `.D`, OPRA UOA/GEX, extended-hours collared `LimitOrderRequest`, and `TradingStream`), `nautechsystems/nautilus_trader` v2, and Rust `hftbacktest`.
   - Early-stage extreme-mover feature calibration, regime detection, and causal attribution rely strictly on `polars`, `duckdb`, `edgartools`, `fredapi`, `ml4t-engineer`, `ml4t-diagnostic`, `river` (ADWIN), `ruptures`, `skchange`, `stumpy`, `lightgbm`, `catboost`, `shap`, `skfolio`, `Clarabel.rs`, `MAPIE`, `DoubleML`, `FINOS/OpenBB`, `Grafana`, official `https://mcp.tradingview.com/mcp`, and `tradermonty/claude-trading-skills`.
2. **24/5 Early Entry, Dynamic Trailing & Auto-Reverse / Re-Entry Loop:**
   - Full-market 24/5 early-mover scanning (`ExtremeMoverScanner` in [`scanner.py`](../src/tier0_sota/live/scanner.py)) ranks Long and Short breakout, episodic-pivot, hidden-accumulation, and parabolic exhaustion candidates across all sessions (`PRE_MARKET`, `RTH`, `AFTER_HOURS`, `OVERNIGHT`) with FINRA Rule 4210 margin awareness ([ADR-0036](adr/ADR-0036.md)) and causal overnight benchmark tolerance (`10 min` for sparse BOATS `SPY`/`QQQ`/`SOXX` bars vs strict `1 min` in `RTH`).
   - Every filled position—both differentiated autonomous Paper Farm handbook variants (`ALPACA_PA1` `L1_ORB_BURST` / `AGGRESSIVE_ORB_BURST_AUTO_LEVERAGE` `0.90%` risk / `75%` notional / `45s` stall / `0.50–0.65` lock / `30.0s` cooldown / `0.75s` cadence; `ALPACA_PA2` `L2_STRUCTURAL_TREND` / `STRUCTURAL_AVWAP_CATALYST_RUNNER` `0.50%` risk / `35%` notional / `60s` stall / `0.55–0.70` lock / `45.0s` cooldown / `1.0s` cadence; `ALPACA_PA3` `L3_AVWAP_TIGHT_LOCK` / `TIGHT_LOSSLESS_CLIMAX_REVERSE_HEDGE` `0.40%` risk / `25%` notional / `2`-vote exit / `30s` stall / `0.60–0.75` lock / `25.0s` cooldown / `0.60s` cadence; plus `IBKR_DU_4002` `:4002` `3,000 RPM`) and owner/TradingView-adopted live positions (`ALPACA_LIVE1`, `60.0s` cooldown / `1.0s` cadence)—activates per-symbol NATR/liquidity-tuned dynamic lossless trailing (`min_trailing_pct`, 4-tier progressive profit lock via `compute_progressive_trailing_stop`, `SYNTHETIC_BOATS_COLLARED_LIMIT` off-hours, native GTC stops in `RTH`), flatten-first climax auto-reverse (`FLATTEN_FIRST_PEAK_CLIMAX_REVERSE`), and rapid re-entry within the `1,000 RPM` exit-reserved budget (`900` entry/modify + `100` reserved `is_exit=True`).
   - Causal BOATS fill reconciliation (`midpoint_asof` in [`runner.py`](../src/tier0_sota/live/runner.py)) uses `60s` NBBO quote / `300s` trade lookback off-hours (strict `5s` NBBO in `RTH`) and isolates transient quote faults per lane so `tier0-paper-farm-observe.service` never stalls whole-market scanning.
3. **Compounding & Native Performance Manifests:**
   - Workflow & utilization SSOT: `Z:\sota-data\manifests\1000rpm_lossless_workflow_manifest.json` (`tier0.1000rpm-lossless-workflow.v1`, generated by [`scripts/generate_1000rpm_lossless_manifest.py`](../scripts/generate_1000rpm_lossless_manifest.py)).
   - Per-symbol E2E calibration & parity ledger: `Z:\sota-data\manifests\persymbol_e2e_2020_2026_manifest.json` (`tier0.persymbol-e2e-2020-2026-manifest.v1`, `just persymbol-e2e-manifest`).
   - Sim-vs-Paper TCA calibration & parity receipts: `Z:\sota-data\manifests\tca_calibration_manifest.json` and `Z:\sota-data\manifests\tca_parity_reconciliation_manifest.json` (emitted by `sim_vs_paper_parity_reconciliation` and [`tca_parity.py`](../src/tier0_sota/live/tca_parity.py), paired with [ADR-0035](adr/ADR-0035.md) and [ADR-0036](adr/ADR-0036.md)).

## How a losing preset changes the handbook

> **Status: Planned, not running.** Learning from closed paper round trips and
> markouts to change presets is **planned and not running**. No paper profit or
> loss may change a preset until the paper ledger is reconciled with the broker
> by execution id. Both compounding loops on this host
> (`tier0-early-mover-compound` and `tier0-compounding-loop`) are frozen
> (skipped by `ConditionPathExists=/etc/noesis/item111-d5-research-authorized`)
> and do not write served tuning or calibration files. Fitting uses data up to
> `2026-10-01`; `2026-10-02` to `2026-10-15` is not read (exposed and closed to
> further reads).

The 24/5 Paper Farm runs autonomously across the three Alpaca lanes and the
IBKR paper adapter when available. No operator approval or live promotion
gate is required for each paper entry. Use upstream OSI-licensed libraries
for strategy research and execution primitives, including NautilusTrader,
hftbacktest and Polars. Local code assigns a lane, enforces coverage and
records the outcome. Broker availability, fresh quotes, position conflicts
and the exit reserve still matter.

Once the paper ledger is reconciled with the broker by execution id and
research is explicitly authorized, the planned handbook review follows three
steps:

1. **Attribute the loss (planned, not running).** Compare closed FIFO round
   trips and 60-second entry markouts by symbol, side, lane and session once
   reconciled by broker execution id. If a long preset keeps losing while its
   short counterpart works, retain both records.
   [Compounding feedback](../src/tier0_sota/live/compounding_feedback.py)
   can isolate bleed to a lane or direction, step down sizing, quarantine
   a symbol or move it to probation after decay. PAPER records the strict
   verdict and `would_block` while continuing to collect observations.
   LIVE enforces the applicable restrictions on new risk. Exits stay available.
   No paper profit or loss may change a preset until broker execution-id
   reconciliation is complete.
2. **Check the cost of getting flat (planned, not running).** Compare realized
   execution costs with replay. Recalibrate the `BE+fee` lock separately for
   `PRE`, `RTH`, `AFTER` and `OVN` using TCA parity recommendations bounded to
   10–35 bps. Fit only on data up to `2026-10-01` (`2026-10-02` to `2026-10-15`
   is not read — exposed and closed to further reads) and preserve the initial
   stop.
3. **Propose and challenge a replacement (planned, not running).** Handbook
   evolution can be non-deterministic. Use Optuna to search alternative presets,
   skfolio for purged validation and allocation, and MAPIE for uncertainty
   bounds. Have DSPy and GEPA propose revisions from failed examples and
   Inspect AI score them against the same cases. Record the inputs, seed,
   candidate, baseline, costs and rejected trials. Fit only on the permitted
   training split using data up to `2026-10-01`, keep `2026-10-02` to
   `2026-10-15` unread (exposed and closed to further reads), and compare both
   directions under the six gates. Keep a failed candidate out of the
   executable handbook. A reflection run cannot change a resting order.

The [per-symbol protection rules](EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md#per-symbol-protection-and-re-entry)
remain fixed during this search. Live Tier 1 keeps `unprotected_shares_count == 0`,
flatten-first climax auto-reverse and rapid re-entry on owner lineage, and live
protection uses the non-noise cut.

### JEV shadow lane

The [designated JEV shadow lane](adr/ADR-0056.md) remains advisory with
`order_eligible=False`. No model receives broker authority.

## Multi-Hour Non-Stop Compounding Cycle (`run_nonstop_compounding_loop.py`)

> **Host status: Frozen.** Both host compounding loops
> (`tier0-early-mover-compound` and `tier0-compounding-loop`) are frozen on
> this host (skipped by `ConditionPathExists=/etc/noesis/item111-d5-research-authorized`),
> Dagster compounding schedules are `STOPPED`, and neither loop writes served
> tuning or calibration files.

When explicitly authorized and invoked, each single-tick cycle of [`scripts/run_nonstop_compounding_loop.py`](../scripts/run_nonstop_compounding_loop.py) under external `systemd` (`tier0-compounding-loop.timer`) and Dagster (`nonstop_compounding_loop_job`) orchestration defines four fail-closed stages inside an exclusive PID lock (`paper_only=True`, `LIVE_EXECUTION_ENABLED != true`, zero live broker ports `4001/7496/8798/8796`, immutable `risk.py` SHA-256 verified before execution):

1. **Stage 1 (`stage_1_early_mover_pit_calibration`):** Runs extreme-mover Optuna calibration (`tier0_sota.research --calibrate-extreme-movers`) with fitting restricted to data up to `2026-10-01` (`2026-10-02` to `2026-10-15` is not read — exposed and closed to further reads), propagating `TIER0_OPTUNA_STORAGE` (when the host SQLite store exists outside pytest) and loopback `MLFLOW_TRACKING_URI=http://127.0.0.1:15000` without leaking `$HOME` paths into JSON artifacts.
2. **Stage 2 (`stage_2_dual_flywheel_reflection`):** Executes [`scripts/run_compounding_reflection.py`](../scripts/run_compounding_reflection.py) with live `MLflow` / `Optuna` / `Inspect AI` / `XERJ` telemetry. The script derives the health status from the numbers itself (`assess_performance_health`) and loads no `DSPy`.
3. **Stage 3 (`stage_3_live_paper_tv_heartbeat`):** Audits paper-only invariants, freshness, and `1,000 RPM` exit-reserve posture across live paper & TradingView manifests and probes local loopback observability services (`:6900`, `:15000`, `:9090`, `:3001`, `:13133`, `:3000`).
4. **Stage 4 (`stage_4_parity_and_workflow_refresh`):** When executed, refreshes `tca_parity_reconciliation_manifest.json` (measured cost of the DuckDB paper fills vs the assumed cost), `persymbol_e2e_2020_2026_manifest.json` ([`scripts/build_persymbol_e2e_manifest.py`](../scripts/build_persymbol_e2e_manifest.py)), and `1000rpm_lossless_workflow_manifest.json` (`alpacahq/alpaca-py` + `risk.py` + `engine.py`), updating `compounding_totals` in `nonstop_compounding_loop_status.json`.

## Pre-Wall Owner-Philosophy Falsification Record (`H119`–`H122`)

- **Causal Regime Agreement Gate (`H119`):** Evaluated `scripts/run_h119_prewall_study.py` across `35` US equities + `4` benchmarks (`2025-11-11..2026-10-15`, `233` XNYS sessions): `DISCARD` (`0/6` gates on both `LONG` and `SHORT` at `1x`/`2x` costs).
- **Early-Entry + Oversold/Peak Climax Reversal + Below-Entry Adverse Cut + Per-Symbol Ultra-Liquid Min-Trail (`H120`):** Evaluated `scripts/run_h120_prewall_study.py` (`NautilusTrader v2` + Rust `hftbacktest` `RiskAdverseQueueModel` + `skfolio` `8/3` CPCV + `ml4t-diagnostic` + `arch` SPA + `statsmodels` HAC + `tradermonty/claude-trading-skills` regime framing; Optuna Study `15`, MLflow Exp `17`, cumulative `K` `2902 -> 2906`): honest empirical verdict **`DISCARD`** across both `LONG` and `SHORT` (`0/6` gates at `1x`/`2x` costs), retained in the ledger without selective promotion.
- **Multi-Feed Meta-Ensemble + Conformal Adverse-Cut + Causal AVWAP (`H121`):** Evaluated `scripts/run_h121_prewall_study.py` strictly pre-wall (`tuning <= 2025-11-10` -> single-pass Holdout `2025-11-11..2026-10-15`, `233` XNYS sessions, `35` US equities) combining unmodified `ml4t-engineer`, `LightGBM + CatBoost` (`tuning` OOS corr `0.064909`), `MAPIE` `SplitConformalRegressor` (`mean_conformal_trailing_pct = 0.0175`, `92.25%` eval coverage), `DoubleMLPLR` (`467` clustered sessions, `theta_hat = -9.5e-05`, `p = 0.76018`), `Optuna` (`12` tuning trials; host Study `16`), `SHAP`, `NautilusTrader v2`, Rust `hftbacktest` `RiskAdverseQueueModel`, `skfolio` `8/3` CPCV, `ml4t-diagnostic`, MLflow Exp `17` (`0359c43a34ed45539021f2bf8baec580`), and XERJ (`tier0-compounding-lessons`, `h121-discard-c929c0bbcc4b`, cumulative `K` `3017 -> 3021`). Primary outperformed Control across all 4 leg/cost cells (`beats_other = True`: `LONG 1x -$54,258.33` vs `-$58,541.51`, `SHORT 1x -$39,026.25` vs `-$46,188.19`), but both legs closed **`DISCARD`** (`0/6` gates at `1x`/`2x`, `0/21` positive CPCV paths, intra-bar `unprotected_shares_count = 177` max) and were cleanly recorded without selective promotion.
- **MTF (`1m`/`5m`/`15m`/`1h`/`1D`) Sync + Passive-Midpoint Collar + Markout/AVWAP Anti-Adverse-Selection + Asymmetric Winner-Fast Trailing (`H122`):** Evaluated `scripts/run_h122_prewall_study.py` strictly pre-wall (`tuning <= 2025-11-10` -> Holdout `2025-11-11..2026-10-15`, `233` XNYS sessions, `35` US equities) via `NautilusTrader v2` (`5 bps` midpoint OTO collar vs `35 bps` aggressive baseline, `20s` winner re-entry cooldown with `min_reentry_lock_tier=1`, `0.35x` ADR-0037 adverse cut), Rust `hftbacktest` `RiskAdverseQueueModel`, `ml4t-engineer`, `LightGBM` (`30` adverse-watch symbols), `MAPIE 1.6.0` (`mean_conformal_trailing_pct = 0.017477`), `Optuna` (`12` tuning trials; host Study `18`), `SHAP`, `skfolio` `8/3` CPCV, `ml4t-diagnostic`, MLflow Exp `17` (`738b511708b849d6bb42aaaf50a67f39`), and XERJ (`h122-discard-322a4b4da982`, cumulative `K` `3108 -> 3112`). Primary cut Holdout losses sharply vs Control across all 4 cells (`LONG 1x -$48,586.20` vs `-$58,845.63` with `unprotected_shares_count = 0` / `safe = True`, `LONG 2x -$71,528.42` vs `-$82,976.02`, `SHORT 1x -$31,928.78` vs `-$46,409.10`, `SHORT 2x -$60,061.65` vs `-$76,711.21`), yet both legs honestly closed **`DISCARD`** (`0/6` gates, `0/21` positive CPCV paths) and were retained cleanly in the ledger.

## Finished Pre-Wall Studies

Each study below is finished. No job, recipe or workflow runs its script. Commit `0a263283` keeps every script (`git show 0a263283:scripts/<name>`). The pull request holds the verdict; for the grand reversal study [ADR-0044](adr/ADR-0044.md) holds it. Each script wrote its result file to `manifests/` in the data root. Do not run one again as it is: it reads bars up to `2026-10-15`, and `2026-10-02` to `2026-10-15` is closed to further reads.

The scripts of H117 to H126 and of the grand reversal study are deleted. Keep the result files of H117 to H126 and their backup: nothing here can write them again. Reports still read those of H117 and of H119 to H122. The pull request of H123 gives only the verdict, so its numbers are only in its result file and its MLflow run.

| Study | Script | Result file | Pull request | Verdict |
|---|---|---|---|---|
| H110 | `run_h110_prewall_study.py` | `prewall_h110_falsification_dossier.json` | [#53](https://github.com/seathatflowsinourveins/noesis/pull/53) | `DISCARD`. LONG 1 of 6 gates, SHORT 0 |
| H111 | `run_h111_prewall_study.py` | `h111_prewall_dossier.json` | [#57](https://github.com/seathatflowsinourveins/noesis/pull/57) | `DISCARD`. LONG 1 of 6 gates, SHORT 2 |
| H112 | `run_h112_prewall_study.py` | `h112_prewall_dossier.json` | [#61](https://github.com/seathatflowsinourveins/noesis/pull/61) | `DISCARD`. 1 of 6 gates on each leg |
| H113 | `run_h113_prewall_study.py` | `h113_prewall_dossier.json` | [#66](https://github.com/seathatflowsinourveins/noesis/pull/66) | `DISCARD` |
| H114 | `run_h114_prewall_study.py` | `h114_prewall_dossier.json` | [#81](https://github.com/seathatflowsinourveins/noesis/pull/81) | `DISCARD` |
| H115 | `run_h115_prewall_study.py` | `h115_prewall_dossier.json` | [#91](https://github.com/seathatflowsinourveins/noesis/pull/91) | `DISCARD` |
| H117 | `run_h117_prewall_study.py` | `h117_prewall_dossier.json` | [#112](https://github.com/seathatflowsinourveins/noesis/pull/112) | `DISCARD` |
| H118 | `run_h118_prewall_study.py` | `h118_prewall_dossier.json` | [#117](https://github.com/seathatflowsinourveins/noesis/pull/117) | `DISCARD`. 0 of 6 gates, too few trades |
| H119 | `run_h119_prewall_study.py` | `h119_prewall_dossier.json` | [#129](https://github.com/seathatflowsinourveins/noesis/pull/129) | `DISCARD`. 0 of 6 gates |
| H120 | `run_h120_prewall_study.py` | `h120_prewall_dossier.json` | [#141](https://github.com/seathatflowsinourveins/noesis/pull/141) | `DISCARD`. 0 of 6 gates |
| H121 | `run_h121_prewall_study.py` | `h121_prewall_dossier.json` | [#146](https://github.com/seathatflowsinourveins/noesis/pull/146) | `DISCARD`. 0 of 6 gates |
| H122 | `run_h122_prewall_study.py` | `h122_prewall_dossier.json` | [#152](https://github.com/seathatflowsinourveins/noesis/pull/152) | `DISCARD`. 0 of 6 gates |
| H123 | `run_h123_upstream_tv_parity_study.py` | `dossiers/h123_prewall_dossier.json` | [#180](https://github.com/seathatflowsinourveins/noesis/pull/180) | `DISCARD` |
| H124 to H126 | `run_h124_h126_positive_skew_study.py` | `dossiers/h124_h126_positive_skew_dossier.json` | [#186](https://github.com/seathatflowsinourveins/noesis/pull/186) | `DISCARD`. H125 1 of 6 gates, H124 and H126 0 |
| Grand reversal playback | `run_grand_reversal_playback_study.py` | `grand_reversal_playback_study.json` | [#181](https://github.com/seathatflowsinourveins/noesis/pull/181) | `DISCARD` as an entry rule ([ADR-0044](adr/ADR-0044.md)) |

**Early-entry scorecard ([#246](https://github.com/seathatflowsinourveins/noesis/pull/246)):** `DISCARD` in all `30` cells at `1x` and `2x` costs, see the [sealed note](evidence/prewall-early-entry/run-20261202.md). No code used the result, so the enrichment and scorecard code is deleted. Commit `83a7a35c` brought it to `main`, and `0a263283` keeps its last version. Neither gives the note's numbers again: they need the exit replay in commits `25b1747f` and `2415888a` of that pull request, which never reached `main`.

## Weekly Self-Reflection Record (`2026-12-04`)

Orca automation `noesis-weekly-compounding-self-reflection`, branch `reflect/weekly-20261204` from `origin/main` `5c286d0`. Lessons 1-7 were each checked by an independent read-only refuter. Their corrections are applied, and claims they could not verify are labelled open. Lesson 8 comes from three single-pass ADR sweeps with no refuter. Its cited `path:line` items were then reproduced by grep at `5c286d0`, and all `40` checks passed.

**Run and safety.** At `2026-12-04 18:00 ET` (UTC-05:00), the paired-runtime Orca weekly automation `noesis-weekly-compounding-self-reflection` (linked to PR `#261`) fired outside the four host freeze controls and ran `scripts/run_compounding_reflection.py --mode lake`, appending to the shared pre-wall trial ledger at `18:09:07.200030 ET` during the research freeze. All four host controls held during the run: WSL systemd timers `tier0-compounding-loop.timer` and `tier0-early-mover-compound.timer` (host research-freeze drop-in held, `ConditionPathExists=/etc/noesis/item111-d5-research-authorized` unmet) and Dagster schedules `daily_compounding_reflection_schedule` and `daily_frontier_and_parity_schedule` (both `STOPPED`). The released record contains no freeze exception and does not identify who typed any individual command inside the automated session. A `20:23 ET` opaque source/staged parity check observed matching `18:09:07.200030 ET` mtime with zero ledger lines opened, zero open file descriptors, and zero running research processes; that point-in-time idle observation cannot certify a future hold. A subsequent scheduler hold disabled the WSL weekly compounding reflection at `2026-12-05 06:10 UTC` (Windows counterpart already disabled), and Item `57` requires explicit confirmation of this fifth hold before the quiesced STOP and before any future authorized research resume. Released operational receipts support the shared-ledger append, MLflow run prefix `92b8e6eb61be`, Optuna trials `9352-9354`, and the separate reflection manifest timestamp `23:09:07.204Z` (`18:09:07.204 ET`). The author-reported `just reflect` invocation, short run ID `e8f0eec3`, full MLflow Exp `2` run ID `92b8e6eb61be4f34a7d2e69e55a50ac7`, exit `0`/clean tree, `risk.py` SHA-256, `live_execution_enabled = False`, `paper_only = True`, `11:22 ET` freeze onset, `K` endpoints (`3,905 -> 3,908`), manifest rewrite semantics, and XERJ overwrite (`reflection-2026-12-04-baseline_no_reverse`) are not independently verified by the released opaque receipts.

**Subsequent test chronology.** Later worktree `pytest` activity logged MLflow `early-mover-compound-20261204T2336` at `18:36 ET` with parameter `prewall_cutoff_iso=2026-10-15`, followed by offline Optuna trials through `18:58 ET`. Those runs were separate post-`18:09:07.200030 ET` test activity; the released `2026-10-15` cutoff declaration comes from that `18:36 ET` test parameter, and the released operational receipts attribute no additional shared-ledger append or `K` increment to those tests.

**Verdict: no promotable evidence.** `COMBINED` is `DISCARD`: `121` trades, `21` CPCV paths, PBO `0.5893`, DSR `0.0`, mean `-8.988` bps at 1x and `-24.345` bps at 2x. `LONG` and `SHORT` are `DISCARD_INSUFFICIENT_TRADES`: `10` and `6` trades, below `MIN_CPCV_SAMPLES = 16`, so `0` CPCV paths. `compounding_verdict` is `REGRESSING`, and `sota_closed_loop_v2` does not beat the baseline in `sim_ab_benchmark`.

### Verified lessons

1. **The daily reflection adds no new information.** The dataset digest has been `2c533bbd` since `2026-11-30`, and `best_value` has been `-0.648386` on every run from `2026-12-01` to `2026-12-04`. The Optuna objective, the per-profile backtests and the cross-leg falsification all run on `cohort[0]` only: `SMCI`, `8,992` one-minute bars, `2026-09-30..2026-10-15`. The 6-symbol cohort feeds only `sim_ab_benchmark`. The author reports the wall is fixed at `2026-10-15` and the lake ends on that day, so the inputs cannot change; however, the released operational receipts establish neither actual lake input coverage or bars consumed nor whether `D5` was accessed or unused (the released `2026-10-15` cutoff appears only on the `18:36 ET` worktree `pytest` MLflow record). New evidence has to come from more symbols or more pre-wall history.
2. **Identical replays still raise the multiple-testing hurdle.** `append_trial_ledger_entry` (`provenance.py:468`) writes `counted_in_K = True` with no digest or parameter dedupe. Author-reported counts (unverified by the released opaque ledger parity check, which does not inspect ledger rows or establish `K` endpoints or historical uniqueness) state that repeated trials after the ledger's `K_counted_at_freeze = 1,732` floor (a ledger field, unrelated to the `2026-12-04` research freeze) make up about `53%` of `K = 3,908`, `2,085` trials in total:
   - early-mover: `1,872` (`156` rows x `12`, `0` new parameter sets).
   - `2c533bbd`: `150`.
   - `9ba2a8dc`: `63`. These are repeats of the same profile set; two profiles changed value under the same digest on `2026-11-30 01:08Z`.
   - Removing them gives `K` about `1,823`. The HLZ t hurdle (`research.py:223`) is then `4.8138` instead of `4.9639`, a difference of `+0.150` t.
   - The error is conservative, and it changed no verdict tonight (max HAC t `0.0`).
   - Author-reported (unverified by the released opaque receipts): the #184 plateau guard (`CONVERGED_PLATEAU_NO_K_BURN`) stopped early-mover growth with a last ledger row at `2026-12-01T01:41Z`, leaving the reflection runner as the claimed remaining source at `+3` per run.
   - Author-reported (unverified by the released opaque receipts): the `54` `tier0-early-mover-weights-seed42-*` Optuna studies are byte-identical replays (best `0.656515`) claimed not to write the ledger; separately, the released operational receipts attribute no additional shared-ledger append or `K` increment to the `18:36-18:58 ET` offline test trials.
   - [ADR-0021](adr/ADR-0021.md) already records that the DSR denominator is not deduplicated.
3. **Provenance mislabel.** `run_compounding_reflection.py:1119-1123` records `split_config.cpcv_min_samples = 16`, which is `MIN_CPCV_SAMPLES`, the OOS-path floor. The field means the observation floor: `SplitConfigV1` defaults it to `48`, and `research.cpcv_min_samples()` returns `48`, the value every falsification block in the same manifest carries.
4. **The two-leg falsification is in practice one leg.** `LONG` and `SHORT` never reach CPCV. Their `10 + 6` trades do not decompose `COMBINED`'s `121`: the legs run with `auto_reverse = False` on side-filtered signals. Open question: how much of the combined book comes from trades that only exist when both signal sides interact. The trades artifact has no side column, so this run cannot attribute them.
5. **The frozen-release observer silently drops Pine provenance.** Since the host drop-in `90-frozen-release-observe.conf` (`2026-12-04 12:21 ET`), `runner --observe` imports from `~/tier0-live-releases/<release>/src`. `live_release.sh --verify` admits only `src/` and the manifest, so `tickets.py:236` `_REPO_PINE_DIR` does not exist and `sync_pine_scripts_to_pack` returns `{}` (`tickets.py:4127`).
   - `pine_shas` now holds the omni hash only, taken from the stale `2026-12-02` pack copy.
   - The convergence manifest shows `repo_to_pack_sha256_parity: 0/4_MATCH` next to `cloud_pine_all_sha256_matched: true`.
   - Order sizing, risk and gating are not affected, and all `4` pack copies still equal the repo hashes today. A future Pine change would not reach the pack, and nothing would flag it.
   - The only other observe-reachable repo-relative path is the MCP tool-count fallback at `tickets.py:7532`, which falls back to a hard-coded `12`.
6. **The XERJ `tier0-adrs` index has drifted from `docs/adr`.** It holds `42` of `44` ADRs (`ADR-0044` and `ADR-0047` are missing), and `5` of the `42` are stale: `ADR-0012`, `ADR-0019`, `ADR-0021`, `ADR-0033` and `ADR-0034`. All `42` come from one sync at `2026-12-01T09:08Z`. No tracked code keeps the index in sync, as [ADR-0024](adr/ADR-0024.md) states. The indexed `ADR-0019` still routes `OVERNIGHT` `20:00-04:00` through `SMART` + `includeOvernight`. #240 (`c5e8f25`) replaced that routing in the file because of IBKR's `2026-12-06` change.
7. **L11..L15 frontier.** OPA was admitted this week (`admitted_cli`, #222, [ADR-0045](adr/ADR-0045.md)) through a PR. `frontier_trigger_status.json` has no key for it. No telemetry-tracked trigger fired:
   - The lake is `28.73 GiB`, under the `100 GB` vortex trigger.
   - The TabICL benchmark manifest is still `MISSING`.
   - The ducklake, xerj and promptfoo review timers are due in `2027-02`.
   - `max_concurrent_positions` is a point-in-time sum: `0` at `11:00Z`, `2` at `23:13Z`. The `> 10` multi-day trigger is not measured as a peak.

   Time-sensitive:
   - `hftbacktest` `2.4.4` (`2025-12-10`, still the PyPI latest) turns `staleness_review_due` on `2026-12-11 UTC`, because the check is a strict `> 365` (`definitions.py:82`). The next **authorized** weekly run (after explicit qualification, fifth-hold confirmation in Item `57`, and owner release of the research freeze) must open that review.
   - `nautilus_trader` stays pinned at `2.0.0rc10`. `2.0.0rc10` was published `2026-11-30`, no `2.0.0` GA exists, and `ga_reverification_required` stays `true`.
   - `l15_formal_supply_chain_audit` was last generated `2026-11-30`.
8. **Living ADRs.** Three read-only sweeps of the `40` accepted ADRs found `39` stale claims. Two sweeps hit their `15`-finding cap, so `39` is a lower bound.
   - **Decision-level:**
     - An `ADR-0046` record does not exist on `main`, in any of the `11` open PRs, or on any fetched branch. Yet `9` merged PRs and `sizing.py`, `calibration.py` and `live/stage_manifest.py` cite it. *(Resolved `2026-12-14`: canonical MADR 4.0 [ADR-0046](adr/ADR-0046.md) materialized on `main`, registered in `docs/adr/CATALOG.md`, `zensical.toml`, and `ARCHITECTURE_MANIFEST.json`.)*
     - The tier-3 row of `ADR-0029` has no back-reference to the 1-share scanner entries authorized by `ADR-0037` and `ADR-0045`.
     - `ADR-0045:86-87` says micro is on. The installed supervisor drop-in `90-entry-hold-micro-off.conf` turns it off on the host; the repo is unchanged.
     - `ADR-0002` and `ADR-0027` describe always-on schedules, but the research freeze and the `STOPPED` schedules are recorded in no ADR.
     - On this record's date, `ADR-0001:100` and `ADR-0018:180` still listed OPA as a watch candidate (both since corrected; OPA is an admitted `L7` CLI), and `ADR-0015:131` listed DoubleML as one.
     - The 21:00 ET SIP handoff (`ADR-0013:99`), the FRED-vintage callers (`ADR-0014:72`) and the `settlement` read (`ADR-0013:92`) are implemented but described as missing.
     - OMC/OMX are "permanently purged" in `ADR-0018:145`.
     - The `$HOME/workspaces` worktree location in `ADR-0033:181` is not where worktrees are created.
   - **Stale counts:**
     - Dagster assets: 8, 9, 12 and 13 are quoted; the real count is `14`.
     - mise tools `13 -> 18`, ast-grep rules `22/24 -> 27`, prek hooks `13 -> 14`, workflows `8 -> 11`.
     - Prometheus rules `18 -> 22` in `5` groups.
     - nautilus-engine tools `10 -> 12`, preflight gates `13 -> 16`, protect-main checks `4 -> 5`.
     - Orca `1.4.281 -> 1.4.288`, OpenBB widgets `24 -> 29`, worker/MCP parity `7/7, 5/5 -> 9/9, 6/6`, XERJ counts `31/31` and `39/39`.
     - This file: the architecture diagram and Flywheel B item 3 say `13` total Dagster assets (now `14`) and describe the Mon-Fri schedule as active (now `STOPPED`).
   - **Evidence-table anchors that point at nothing:**
     - `ADR-0029:219` `test_ast_grep_rules_yaml_well_formed`.
     - The `ADR-0038:132` pinescript row test.
     - The renamed ducklake test (`ADR-0021:236`, `ADR-0027:259`).
     - `ADR-0002:142` `evaluate_l1_queue_markout` and `ADR-0005:118` `run_all_formal_risk_proofs`.

### Proposed follow-ups (not in this record's PR)

1. **Reflection runner:**
   - When the dataset digest, code digest and profile set match the previous ledger row, mark the run `NO_NEW_INFORMATION` and append no trials. Alternatively, pass `effective_trials` to the installed `ml4t` DSR.
   - Record `cpcv_min_samples()` (`48`) in `split_config`.
   - Run the cross-leg falsification over all loaded cohort symbols so the `LONG` and `SHORT` legs can reach the `16`-trade floor.
2. **Pine source under a frozen release:** resolve the Pine directory from an explicit setting, write `pine_source_status: MISSING` instead of returning `{}`, and add a test that imports `tv.tickets` from a src-only layout.
3. **XERJ ADR parity:** give `scripts/sync_manifest.py --check` an optional per-ADR `id` + `sha256` comparison against `tier0-adrs` that skips with a stated reason when `:9200` is down. Alternatively, let XERJ autoindex `docs/adr`.
4. **ADR amendment PR** after #254 lands: write the missing `ADR-0046` record *(resolved `2026-12-14` in [ADR-0046](adr/ADR-0046.md))*, resolve the decision-level contradictions above, and replace the hand-kept counts with pointers to the checks that produce them.
5. **Frontier telemetry:** record peak concurrent multi-day positions instead of a point-in-time sum, state the `hftbacktest` due date explicitly, and diff `earned_trigger_frontier_l11_to_l15` statuses against merged PRs so admissions such as OPA appear in the weekly review.
