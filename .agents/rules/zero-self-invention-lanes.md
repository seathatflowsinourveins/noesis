---
trigger: model_decision
description: Enforce pure-upstream zero-self-invention provenance, thin OSI trading/risk/TV/compounding integration, and clean-install verification across SIM, PAPER, TV, and LIVE lanes.
---

# Zero-Self-Invention & Thin Upstream Lane Context (W122)

1. **Pure-Upstream Runtime Rule (`upstream-map.toml` + `policy/zero_self_invention_future_gate.rego`):**
   - `100%` tracked runtime `.py` files must map in `upstream-map.toml` with `how` in `{"install", "integrate", "build-on"}` — sole `own-logic` is SHA-locked `src/tier0_sota/risk.py` (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
   - `[self_invention_debt_register].ratchet_cap` (`<= 6`) may only decrease via Delete-to-Add; never resurrect retired runners (`evals/sota_frameworks_power_router.py`, `evals/banked_api_failover.py`, `evals/tiers_review_policy.py`).

2. **Verified Thin OSI Stack Across All 4 Lanes (`SIM`, `PAPER`, `TV`, `LIVE`):**
   - **Execution, Risk & Lossless Protection:** `nautilus_trader==2.0.0rc10`, `alpaca-py==0.45.0`, `skfolio`, `mapie`, `z3-solver` (`max_stop_loss_pct <= 0.0200`, `unprotected_shares_count == 0`, latched `-1.50%` daily breaker, `>= 10%` exit rate reserve, fast sell just below entry on high-liquidity names, flatten-first auto-reverse, `60s` auto-reentry baseline, `live_execution_enabled = False` fail-closed default).
   - **Meta-Trend, Early Movers, Sudden Momentum & Compounding:** `ml4t-engineer`, `ml4t-diagnostic`, `skchange`, `ruptures`, `stumpy`, `river`, `optuna`, `mlflow`, `duckdb`, `polars` feeding evidenced per-symbol `SIM -> PAPER -> LIVE_ELIGIBLE` promotion and `LIVE -> SIM/PAPER` compounding feedback.
   - **TradingView Display & Alerts:** Pine v6 official libraries (`TradingView/ta/14`, `TechnicalRating/3`, `RelativeValue/3`, `PineCoders/Time/5`) + fail-closed Pydantic v2 `TvAlertV1` bridge (`zero CDP :9223`).

3. **Clean Upstream Install & Pre-PR Gate Commands:**
   - Install strictly from locked upstream manifests (`uv sync --locked --group dev`, `mise install`, zero global `pip`).
   - Verify before every PR: `opa test policy -v`, `python evals/formal_risk_z3.py`, `ast-grep scan --config sgconfig.yml`, `python scripts/sync_manifest.py --check`, `pytest tests/test_w63_zero_self_invention_provenance_gate.py tests/test_w122_opa_zsi_future_gate.py`, and `gitleaks dir --redact .`.
