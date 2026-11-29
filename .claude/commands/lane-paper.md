---
description: Active paper compounding lane (4-account Noesis Paper Farm, DuckDB, MLflow, OTel/FINOS) via paper.mcp.json.
argument-hint: "[ibkr_paper_4002 | alpaca_paper_1000 | all]"
---
Execute compounding `paper` lane iteration for `$ARGUMENTS` (launch via `claude --mcp-config .claude/mcp-lanes/paper.mcp.json --strict-mcp-config`; never probe live ports `:4001/:7496/:8798/:8796` or read `.env*`):
1. Run `inspect_venue_profile` (`nautilus-engine`) and `just paper-farm` / `scripts/run_live_paper_farm.ps1 -Mode preflight` across `IBKR_DU_4002` (`:4002`, `3,000 rpm`) + 3 non-overlapping `ALPACA_PAPER_1000` (`1,000 rpm`/lane, `6,000 rpm` combined, `>= 10%` exit reserve; `live_execution_enabled = False`).
2. Compound real-time extreme-mover scanning, ETB/inverse routing, and 24/5 near-lossless trailing, flatten-first auto-reverse, and rapid re-entry execution inside `NautilusTrader v2` + `alpaca-py`.
3. Refresh isolated `DuckDB` + `MLflow` fill/TCA parity (`tca_parity`) manifests in `Z:\sota-data\manifests\` (`-Mode performance`) and verify live `FINOS`/`OpenBB`/`Grafana`/`OTel` (`:9464`), `Alertmanager` (`:9093`), + `Caddy` (`:8793`) telemetry.
4. Confirm untouched `risk.py` SHA-256 (`ad8071dc...`) and run E2E checks (`just check`).
5. Curated skills (22): `stockbee-episodic-pivot-analyzer`, `stockbee-momentum-burst-screener`, `stockbee-exhaustion-hammer-screener`, `vcp-screener`, `pead-screener`, `parabolic-short-trade-planner`, `breakout-trade-planner`, `position-sizer`, `exposure-coach`, `drawdown-circuit-breaker`, `pre-trade-discipline-gate`, `ml4t-monitoring-alerting`, `ml4t-backtest-tearsheet`, `ml4t-agent-state-memory`, `finos-develop-plugins`, `finos-administer-via-cli`, `dagster-docs-skill`, `tier0-upstream-dashboards-and-observability`, `tier0-upstream-convergence`, `tier0-code-intel-and-gates`, `skillevaluator`, `trading-skills-navigator` (agents: `paper-farm-operator`, `observability-operator`, `memory-rag-evolution`).
