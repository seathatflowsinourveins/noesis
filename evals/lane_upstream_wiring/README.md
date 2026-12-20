# Wave 27 Lane-Upstream SOTA Wiring & Clean Merge Gates

Pure-stdlib declarative governance contract (`lane_upstream_contract.json`) and offline CLI verifier (`verify_lane_wiring.py`) tying **every repository lane** (harness, eval/durable-agent, trading execution/risk, trading research/backtest falsification, TradingView/cockpit, and cross-repo governance) across the three sovereign repositories (`noesis`, `mac-sota-ecosystem`, and `agy-sota-convergence`; legacy `native-agent-stack/.github` retired and permanently write-locked pending archive) directly to pinned upstream OSI repositories, native workflows, CI gates, banked-API workloads, and fail-closed clean merge criteria.

## 1. Cross-Repo Audit Summary (`2026-12-16`)

| Lane ID | Scope & Repo Paths | Verified Pinned Upstreams | Native Workflow & Peer Alignment | Allowed Banked Workloads |
|---|---|---|---|---|
| `harness_agentic_loop` | `.claude/**`, `.codex/**`, `.gemini/**`, `.agents/**`, `.mcp.json`, `REVIEW.md`, `LLM_HARNESS_MANIFEST.json`, `mise.*`, `pyproject.toml`, `upstream-map.toml`, `scripts/{check.*,sync_manifest.py,build_sota_tracking_manifest.py,sota_upstream_convergence_gate.py}` | `claude-code` (`2.1.347` pinned / `2.1.348` Mac live Wave 26), `codex` (`0.177.3`), `antigravity` (`1.5.30`), `gemini-cli` (`0.72.0`), `orca` (`1.4.308`), `uv` (`0.13.11` / `0.13.12`), `ruff` (`0.17.6`), `ty` (`1.2.0`), `prek` (`0.6.0` / `0.6.1`), `ast-grep` (`0.51.3`), `gitleaks` (`8.30.1`), `zizmor` (`1.33.1`), `trivy` (`0.77.0`), `deptry` (`0.25.1`), `pytest` (`9.2.0`), `codebase-memory-mcp` (`0.12.1`), `xerj` (`1.0.0-rc.105`) | Dual workhorses `gemini-4-neon` (`xhigh`) + `gpt-6.3-astra` (`xhigh`, `service_tier="default"`); selective Claude `/code-review` & `/eval-builder`, `--bare` headless isolation, Fable refused on every paid route, `6/6` stdio MCP parity, `0` custom hooks | `cross_family_eval`, `corpus_audit` |
| `eval_and_durable_agent` | `evals/**` (excl. prewall JSONs & `lane_upstream_wiring`), `.github/workflows/t4-promptfoo.yml`, `scripts/run_{compounding_reflection,promptfoo_live}.py`, `src/tier0_sota/catalyst_research.py` | `pydantic-ai-slim` (`2.81.0`), `dbos` (`3.7.0`), `inspect-ai` (`0.3.297`), `promptfoo` (`0.127.0`), `dspy` (`3.5.0`), `gepa` (`0.1.4`), `opentelemetry-sdk` (`1.46.1`), `opentelemetry-semantic-conventions` (`0.67b1` / `v0.1.0`), `mlflow` (`3.18.1`), `z3-solver` (`5.5.0.0`) | Off-hot-path only; pre-reserved USD pool ledger (`TIER0_BANKED_API_POOL_MONTHLY_CAP_USD`), hermetic `--offline` CI defaults, `DBOSDurability`, OTLP on `127.0.0.1:4318`, MLflow on `:15000` | `sec_catalyst`, `cross_family_eval`, `corpus_audit`, `dspy_reflect`, `edgar_catalyst`, `promptfoo_regression` |
| `trading_execution_and_risk` | `src/tier0_sota/{risk,sizing,engine,sim_modules,definitions,provenance,release_digest,conviction}.py`, `src/tier0_sota/live/**`, `policy/**`, `docker/**`, `ops/systemd/tier0-{wsl-24x5-daemon,ext4-restic-backup}.*` | `nautilus-trader` (`2.0.0rc10`), `alpaca-py` (`0.45.0`), `pydantic` (`2.14.4`), `polars` (`2.2.0`), `duckdb` (`2.0.1`), `exchange-calendars` (`4.13.4`), `pandas-market-calendars` (`5.7.0`), `dagster` (`1.13.31`) | Immutable Rule-612 `risk.py` SHA-256 (`ad8071dc...`), single-engine `BacktestEngine == LiveNode == IBKR :4002`, Reg SHO / LULD / CTB `SimulationModule`, paper-only broker guards | `[]` (strict zero-LLM hot path) |
| `trading_research_backtest_falsification` | `src/tier0_sota/{calibration,catalysts,catalyst_feeds,decision_quality_calibration,discovery,research,table2_event_enrichment}.py`, `evals/prewall_*_prereg.json`, `scripts/run_h*_prewall_study.py` | `hftbacktest` (`2.4.4`), `skfolio` (`1.15.6`), `clarabel` (`0.11.1`), `mapie` (`1.6.0`), `optuna` (`5.1.0`), `river` (`0.27.0`), `ruptures` (`1.1.10`), `stumpy` (`1.14.1`), `ml4t-diagnostic` (`0.2.1`), `ml4t-engineer` (`0.2.2`), `polars` (`2.2.0`), `duckdb` (`2.0.1`), `edgartools` (`6.4.0`), `arch` (`9.0.0`), `statsmodels` (`0.15.0`), `lightgbm` (`4.7.0`), `catboost` (`1.2.10`), `shap` (`0.54.1`), `shapiq` (`1.9.0`) | Strict causal PIT (fit, tuning, and discovery `<= 2026-10-01` inclusive; `2026-10-02` through `2026-10-15` sealed and unread; `t_ns + 60s`), `sqlglot` AST SQL guard, 6-gate falsification (`hftbacktest` L1, 1x/2x costs, `skfolio` 8/3 CPCV, DSR/PBO, SPA, HAC vs Bonferroni) | `[]` |
| `tradingview_and_cockpit` | `src/tier0_sota/{tv,openbb_backend,terminal}/**`, `pine/**`, `ops/openbb-{odp,mcp}/**`, `ops/systemd/tier0-openbb-*.service`, `scripts/tv_console.*` | `pinescript-mcp` (`0.7.7`, official `https://mcp.tradingview.com/mcp`), `finos-workspace` (`1.0.0`), `finos-workspace-plugins` (`2.3.0`), `openbb-core` (`2.0.1`), `openbb-platform-api` (`2.0.1`), `lightweight-charts` (`5.3.0`), `marimo` (`0.26.0` / Mac `0.26.1`) | Display-only TV bridge (`semi_auto_confirmed=False`, `order_eligible=False`, zero CDP scraping), Pine v6 `TradingView/ta/14` + `TechnicalRating/3` + `RelativeValue/3`, `127.0.0.1` loopback OpenBB/FINOS/marimo | `[]` |
| `cross_repo_org_governance` | `.github/**`, `.test_durations`, `docs/adr/**`, `tests/**`, `evals/lane_upstream_wiring/**`, `schemas/**`, `zensical.toml` | `zensical` (`0.1.4` / `0.1.5`), `pytest-split` (`0.11.0`), `opa` (`1.23.0`), `zizmor` (`1.33.1`) | 40-char Action SHAs, `harden-runner`, `0 P0 / 0 P1` opposite-family review, squash-delete merge, permanent write-lock & decoupling from retired `native-agent-stack/.github` | `[]` |

## 2. Supply-Chain Cooldown Holds Tracked by This Contract

- **`inspect-ai` (`0.3.297` promoted in `uv.lock`):** Resolved `GHSA-842h-2m37-r4xw` (`< 0.3.297`) after clearing the 7-day release cooldown (`2026-12-16T21:02Z`); active hold cleared.
- **`mlflow` (`3.18.1` promoted in `uv.lock`):** Resolved `CVE-2026-134164`, `CVE-2026-127056`, and OTel `1.46.0` pyfunc trace handling after clearing the 7-day release cooldown (`2026-12-16T06:02Z`); active hold cleared.

## 3. Clean Merge Gate Rules

Every PR across all lanes must satisfy:
1. Opposite-family adversarial code review (`google` <-> `openai` <-> `anthropic`) with **`0` P0** and **`0` P1** findings.
2. Zero `--admin` merge bypass (`gh pr merge --squash --delete-branch` only) and zero `--no-verify` commit bypass.
3. Zero legacy model downgrades (`gemini-2.*`, `gpt-6.[0-2]*`, `claude-4*`, etc.), banned wrappers (`OMC`, `OMX`, `OMO`, `OpenClaw`, `BMAD-METHOD`), or excluded packages.
4. Bitwise immutable `src/tier0_sota/risk.py` SHA-256 (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
5. All 5 required CI checks green (`Quality, AST, Formal Risk & Manifest Gate`, `Lockfile No-Downgrade & Compose Config Proof`, `Secret Scan (gitleaks)`, `Filesystem Vulnerability Scan (Trivy)`, `Workflow Security Audit (zizmor)`).
6. Enforce permanent write-lock and zero active cross-repo dependencies on retired legacy `native-agent-stack/.github` (`retired_legacy_org_pending_archive`, seal ref `msg_b5659d23366f`); active cross-repo governance spans strictly `noesis`, `mac-sota-ecosystem`, and `agy-sota-convergence`.

## 4. Offline CLI Usage

Run full parity, prohibited-pattern, repo critical-path coverage, and immutable `risk.py` SHA-256 verification:

```bash
python -m evals.lane_upstream_wiring.verify_lane_wiring --check [--now 2026-12-16T12:00:00Z] [--strict-cooldowns]
```

Resolve lane contracts, review rubrics, CI gates, and allowed banked-API workloads for a PR's changed files (note: touching any `trading` or `cockpit` lane forces `allowed_banked_api_pool_workloads = []` fail-closed even when mixed with `eval` paths):

```bash
python -m evals.lane_upstream_wiring.verify_lane_wiring \
  --files src/tier0_sota/tv/bridge.py evals/edgar_catalyst_workflow.py .github/workflows/ci.yml
```
